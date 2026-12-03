import gc, time
from pathlib import Path
import torch
from transformers import Qwen3VLForConditionalGeneration

REPO = "Qwen/Qwen-Image-2.1"
OUT = Path(__file__).parent / "out" / "text_encoder"
PARTS = [(0, 12), (12, 24), (24, 36)]

t0 = time.time()
full = Qwen3VLForConditionalGeneration.from_pretrained(REPO, subfolder="text_encoder", torch_dtype=torch.bfloat16).eval()
lm = full.model.language_model
print(f"loaded in {time.time() - t0:.0f}s", flush=True)


def rope(L, dtype):
    f = 1.0 / (5_000_000 ** (torch.arange(0, 128, 2, dtype=torch.float32) / 128))
    ang = torch.arange(L, dtype=torch.float32)[:, None] * f[None]
    ang = torch.cat([ang, ang], dim=-1)[None]
    return ang.cos().to(dtype), ang.sin().to(dtype)


def causal(L, dtype):
    return torch.triu(torch.full((L, L), float("-inf")), diagonal=1)[None, None].to(dtype)


class Part(torch.nn.Module):
    def __init__(self, lo, hi):
        super().__init__()
        self.first = lo == 0
        if self.first:
            self.embed = lm.embed_tokens
        self.layers = torch.nn.ModuleList(lm.layers[lo:hi])

    def forward(self, x, cos, sin, mask):
        h = self.embed(x) if self.first else x
        for layer in self.layers:
            out = layer(h, position_embeddings=(cos, sin), attention_mask=mask)
            h = out[0] if isinstance(out, tuple) else out
        return h


ids = torch.randint(1000, 50000, (1, 30))
with torch.no_grad():
    handle = lm.norm.register_forward_hook(lambda m, a, o: a[0])
    ref = full(input_ids=ids, attention_mask=torch.ones_like(ids), output_hidden_states=True).hidden_states[-1]
    handle.remove()
    cos, sin = rope(30, torch.bfloat16)
    m = causal(30, torch.bfloat16)
    h = ids
    for lo, hi in PARTS:
        h = Part(lo, hi)(h, cos, sin, m)
err = (h.float() - ref.float()).abs()
print(f"parts vs pipeline: max abs {err.max():.4f}, mean abs {err.mean():.5f}, ref mean abs {ref.float().abs().mean():.4f}", flush=True)

del full.lm_head
full.model.visual = None
gc.collect()
lm.half()
L = 8
dyn = torch.export.Dim("seq", min=2, max=4096)
for j, (lo, hi) in enumerate(PARTS):
    name = f"text_{'abc'[j]}"
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    first = torch.randint(1000, 50000, (1, L)) if lo == 0 else torch.randn(1, L, 4096, dtype=torch.float16)
    cos, sin = rope(L, torch.float16)
    ex = (first, cos, sin, causal(L, torch.float16))
    t = time.time()
    with torch.no_grad():
        torch.onnx.export(Part(lo, hi), ex, str(d / "model.onnx"), input_names=["input_ids" if lo == 0 else "hidden", "cos", "sin", "mask"],
                          output_names=["hidden_out"], dynamic_shapes=({1: dyn}, {1: dyn}, {1: dyn}, {2: dyn, 3: dyn}),
                          dynamo=True, external_data=True, opset_version=20)
    print(f"exported {name} in {time.time() - t:.0f}s", flush=True)
    gc.collect()
print("done")
