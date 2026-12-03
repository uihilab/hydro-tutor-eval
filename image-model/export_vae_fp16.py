import time
from pathlib import Path
import torch
from diffusers import AutoencoderKLQwenImage21
OUT = Path(__file__).parent / "out" / "vae_decoder_fp16"
OUT.mkdir(parents=True, exist_ok=True)
vae = AutoencoderKLQwenImage21.from_pretrained("Qwen/Qwen-Image-2.1", subfolder="vae", torch_dtype=torch.float16).eval()
mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1)
std = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1)
class Decoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.vae = vae
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)
    def forward(self, latents):
        z = (latents * self.std + self.mean).unsqueeze(2).to(torch.float16)
        return self.vae.decode(z, return_dict=False)[0][:, :, 0].float()
t = time.time()
with torch.no_grad():
    torch.onnx.export(Decoder().eval(), (torch.randn(1, 64, 32, 32),), str(OUT / "model.onnx"), input_names=["latents"], output_names=["image"],
                      dynamic_shapes={"latents": {2: torch.export.Dim("h", min=16, max=128), 3: torch.export.Dim("w", min=16, max=128)}},
                      dynamo=True, external_data=True, opset_version=20)
print(f"exported in {time.time() - t:.0f}s", sum(f.stat().st_size for f in OUT.iterdir()) / 2**30, "GB")
