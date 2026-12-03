import argparse, gc, sys, time
from pathlib import Path
import torch
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--lora", type=int, choices=[0, 8], default=8)
ap.add_argument("--verify-only", action="store_true", help="check the wrappers against diffusers in PyTorch, no export")
ap.add_argument("--only", help="comma-separated graph names to export")
args = ap.parse_args()

REPO = "Qwen/Qwen-Image-2.1"
OUT = Path(__file__).parent / "out" / ("transformer_8step" if args.lora else "transformer")
OUT.mkdir(parents=True, exist_ok=True)
SPLIT = 16

from diffusers import QwenImage21Transformer2DModel

t0 = time.time()
model = QwenImage21Transformer2DModel.from_pretrained(REPO, subfolder="transformer", torch_dtype=torch.bfloat16).eval()
if args.lora:
    from diffusers import QwenImage21Pipeline
    pipe = QwenImage21Pipeline.from_pretrained(REPO, transformer=model, text_encoder=None, vae=None, torch_dtype=torch.bfloat16)
    pipe.load_lora_weights("PrunaAI/Pruna-Qwen-Image-2.1", weight_name=f"p_qwen_image_2.1_{args.lora}step_v0.1.safetensors")
    pipe.fuse_lora(lora_scale=1.0)
    pipe.unload_lora_weights()
    del pipe
print(f"loaded{' + fused LoRA' if args.lora else ''} in {time.time() - t0:.0f}s", flush=True)
D = model.inner_dim
H = model.config.num_attention_heads


@torch.library.custom_op("hydro::mha", mutates_args=())
def mha(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, bias: torch.Tensor, num_heads: int) -> torch.Tensor:
    B, S, _ = q.shape
    split = lambda x: x.unflatten(-1, (num_heads, -1)).transpose(1, 2)
    o = F.scaled_dot_product_attention(split(q), split(k), split(v), attn_mask=bias)
    return o.transpose(1, 2).flatten(2)


@mha.register_fake
def _(q, k, v, bias, num_heads):
    return torch.empty_like(q)


def rope_real(x, cos, sin):
    a, b = x[..., 0::2].float(), x[..., 1::2].float()
    c, s = cos[None, :, None, :], sin[None, :, None, :]
    return torch.stack([a * c - b * s, a * s + b * c], dim=-1).flatten(-2).type_as(x)


def run_block(block, h, modulation, cos, sin, past_k, past_v, mask):
    mod1, mod2 = modulation.chunk(2, dim=-1)
    scale1, gate1 = mod1.chunk(2, dim=-1)
    x = block.img_norm1(h) * (1 + scale1[:, None])
    attn = block.attn
    q = attn.norm_q(attn.to_q(x).unflatten(-1, (H, -1)))
    k = attn.norm_k(attn.to_k(x).unflatten(-1, (H, -1)))
    v = attn.to_v(x).unflatten(-1, (H, -1))
    q, k = rope_real(q, cos, sin), rope_real(k, cos, sin)
    k_all = torch.cat([past_k, k], dim=1)
    v_all = torch.cat([past_v, v], dim=1)
    o = mha(q.flatten(2), k_all.flatten(2), v_all.flatten(2), mask[None, None].to(q.dtype), H)
    o = attn.to_out[0](o.type_as(q))
    h = h + gate1[:, None].tanh() * o
    scale2, gate2 = mod2.chunk(2, dim=-1)
    h = h + gate2[:, None].tanh() * block.img_mlp(block.img_norm2(h) * (1 + scale2[:, None]))
    if h.dtype == torch.float16:
        h = h.clip(-65504, 65504)
    return h, k, v


class Blocks(torch.nn.Module):
    def __init__(self, lo, hi):
        super().__init__()
        self.blocks = torch.nn.ModuleList(model.transformer_blocks[lo:hi])

    def forward(self, h, modulation, cos, sin, past_k, past_v, mask):
        ks, vs = [], []
        for i, block in enumerate(self.blocks):
            h, k, v = run_block(block, h, modulation, cos, sin, past_k[i][None], past_v[i][None], mask)
            ks.append(k[0])
            vs.append(v[0])
        return h, torch.stack(ks), torch.stack(vs)


class EmbedText(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.txt_in = model.txt_in

    def forward(self, text_embeds):
        return self.txt_in(text_embeds)


class EmbedImage(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.img_in, self.time_text_embed, self.modulation = model.img_in, model.time_text_embed, model.modulation

    def forward(self, latents, timestep):
        h = self.img_in(latents)
        temb = self.time_text_embed(timestep.to(h.dtype), h)
        return h, self.modulation(temb), temb


class Head(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.norm_out, self.proj_out = model.norm_out, model.proj_out

    def forward(self, h, temb):
        return self.proj_out(self.norm_out(h, temb, None))


def full_forward(text_embeds, latents, timestep, cos, sin, L):
    ht = EmbedText()(text_embeds)
    _, mod0, _ = EmbedImage()(latents, torch.zeros(1, dtype=latents.dtype))
    causal = torch.full((L, L + 1), float("-inf"))
    causal[:, 1:] = torch.triu(torch.full((L, L), float("-inf")), diagonal=1)
    dummy = torch.zeros(SPLIT, 1, H, 128, dtype=latents.dtype)
    ks, vs = [], []
    for lo in (0, SPLIT):
        ht, k, v = Blocks(lo, lo + SPLIT)(ht, mod0, cos[:L], sin[:L], dummy, dummy, causal)
        ks.append(k)
        vs.append(v)
    hi, mod, temb = EmbedImage()(latents, timestep)
    N = latents.shape[1]
    zero = torch.zeros(N, L + N)
    for j, lo in enumerate((0, SPLIT)):
        hi, _, _ = Blocks(lo, lo + SPLIT)(hi, mod, cos[L:], sin[L:], ks[j], vs[j], zero)
    return Head()(hi, temb)


torch.manual_seed(0)
L, gh, gw = 24, 16, 16
N = gh * gw
text_embeds = torch.randn(1, L, model.config.context_in_dim, dtype=torch.bfloat16)
latents = torch.randn(1, N, 64, dtype=torch.bfloat16)
timestep = torch.tensor([0.6], dtype=torch.bfloat16)
img_mask = torch.cat([torch.zeros(1, L, dtype=torch.bool), torch.ones(1, N // 4, dtype=torch.bool)], dim=1)
with torch.no_grad():
    ref = model(hidden_states=latents, encoder_hidden_states=text_embeds, timestep=timestep, img_shapes=[[(1, gh, gw)]],
                img_mask=img_mask, return_dict=False)[0][:, -N:]
    pad = torch.repeat_interleave(img_mask[0], torch.where(img_mask[0], 4, 1))
    rot = model.pos_embed([(1, gh, gw)], pad, device="cpu")
    cos, sin = rot.real.float(), rot.imag.float()
    got = full_forward(text_embeds, latents, timestep, cos, sin, L)
err = (got.float() - ref.float()).abs()
print(f"wrapper vs diffusers: max abs {err.max():.4f}, mean abs {err.mean():.5f}, ref mean abs {ref.float().abs().mean():.4f}", flush=True)
if args.verify_only:
    raise SystemExit

model.half()
gc.collect()
dt = torch.float16
S, P = 8, 4
dyn = torch.export.Dim
seq, past = dyn("seq", min=2, max=8192), dyn("past", min=1, max=4096)
graphs = {
    "embed_text": (EmbedText(), (torch.randn(1, S, model.config.context_in_dim, dtype=dt),), ["text_embeds"], ["h"],
                   {"text_embeds": {1: seq}}),
    "embed_image": (EmbedImage(), (torch.randn(1, S, 64, dtype=dt), torch.tensor([0.5], dtype=dt)), ["latents", "timestep"],
                    ["h", "modulation", "temb"], {"latents": {1: seq}, "timestep": None}),
    "head": (Head(), (torch.randn(1, S, D, dtype=dt), torch.randn(1, D, dtype=dt)), ["h", "temb"], ["velocity"],
             {"h": {1: seq}, "temb": None}),
}
for name, lo in (("blocks_a", 0), ("blocks_b", SPLIT)):
    ex = (torch.randn(1, S, D, dtype=dt), torch.randn(1, 4 * D, dtype=dt), torch.randn(S, 64), torch.randn(S, 64),
          torch.randn(SPLIT, P, H, 128, dtype=dt), torch.randn(SPLIT, P, H, 128, dtype=dt), torch.zeros(S, P + S))
    graphs[name] = (Blocks(lo, lo + SPLIT), ex, ["h", "modulation", "cos", "sin", "past_k", "past_v", "mask"], ["h_out", "k", "v"],
                    {"h": {1: seq}, "modulation": None, "cos": {0: seq}, "sin": {0: seq}, "past_k": {1: past},
                     "past_v": {1: past}, "mask": {0: dyn.AUTO, 1: dyn.AUTO}})
import onnxscript
from onnxscript import opset18 as op
import onnx
from onnx.defs import OpSchema

_P = OpSchema.FormalParameter
onnx.defs.register_schema(OpSchema("MHA", "hydro", 1, inputs=[_P("q", "T"), _P("k", "T"), _P("v", "T"), _P("bias", "T")],
                                   outputs=[_P("o", "T")], type_constraints=[("T", ["tensor(float16)", "tensor(float)"], "")],
                                   attributes=[OpSchema.Attribute("num_heads", OpSchema.AttrType.INT, "")]))
hydro = onnxscript.values.Opset("hydro", 1)


def mha_onnx(q, k, v, bias, num_heads: int):
    return hydro.MHA(q, k, v, bias, num_heads=num_heads)


def to_ort_mha(path):
    import onnx
    m = onnx.load(str(path), load_external_data=False)
    count = 0
    for n in m.graph.node:
        if n.domain == "hydro" and n.op_type == "MHA":
            q, k, v, bias = n.input
            n.domain, n.op_type = "com.microsoft", "MultiHeadAttention"
            del n.input[:]
            n.input.extend([q, k, v, "", "", bias])
            for a in n.attribute:
                if a.name == "num_heads":
                    break
            else:
                n.attribute.append(onnx.helper.make_attribute("num_heads", H))
            count += 1
    ops = [o for o in m.opset_import if o.domain != "hydro"]
    del m.opset_import[:]
    m.opset_import.extend(ops + ([onnx.helper.make_opsetid("com.microsoft", 1)] if not any(o.domain == "com.microsoft" for o in ops) else []))
    onnx.save(m, str(path))
    return count


only = set(sys.argv[sys.argv.index("--only") + 1].split(",")) if "--only" in sys.argv else None
for name, (mod, ex, ins, outs, dyns) in graphs.items():
    if only and name not in only:
        continue
    t = time.time()
    d = OUT / name
    d.mkdir(exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(mod, ex, str(d / "model.onnx"), input_names=ins, output_names=outs, dynamic_shapes=dyns,
                          dynamo=True, external_data=True, opset_version=20,
                          custom_translation_table={torch.ops.hydro.mha.default: mha_onnx})
    if name.startswith("blocks"):
        print(f"  {to_ort_mha(d / 'model.onnx')} attention nodes -> com.microsoft.MultiHeadAttention", flush=True)
    print(f"exported {name} in {time.time() - t:.0f}s", flush=True)
    gc.collect()
print("done")
