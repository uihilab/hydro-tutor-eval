---
license: other
license_name: qwen-research
license_link: LICENSE
base_model: Qwen/Qwen-Image-2.1
tags: [onnx, webgpu, text-to-image, onnxruntime-web]
---
# HydroTutor image model (ONNX, WebGPU)

Built with Qwen. An ONNX conversion of **Qwen-Image 2.1** (text-to-image) for running fully in the browser with
onnxruntime-web on WebGPU, used by HydroTutor to draw lesson diagrams. Non-commercial research use only (see LICENSE
and NOTICE). Not an official Qwen release.

## What was changed
- PrunaAI's 8-step LoRA (`p_qwen_image_2.1_8step_v0.1`) fused into the transformer: 8 denoising steps, no CFG.
- Text encoder (Qwen3-VL language model): text-only, 3 parts, outputs the last decoder layer before the final norm.
- Transformer (7B): 5 graphs. The two block graphs are shared by the one-time text prefix pass and every denoising step
  (keys/values of the text are cached), with ORT's fused `com.microsoft.MultiHeadAttention`.
- Weights int4 (`MatMulNBits`, symmetric, block 32), activations fp16. VAE decoder fp16.

## Files
| Path | Size | Role |
|---|---|---|
| text_encoder/text_a, text_b, text_c | 2.4 / 1.3 / 1.3 GB | prompt -> text features (`input_ids` or `hidden`, `cos`, `sin`, `mask`) |
| transformer/embed_text, embed_image, head | 0.26 GB | projections, timestep modulation, output head |
| transformer/blocks_a, blocks_b | 1.9 GB each | 32 transformer blocks (`h`, `modulation`, `cos`, `sin`, `past_k`, `past_v`, `mask`) |
| vae_decoder | 0.5 GB | latents [1,64,H/16,W/16] -> RGBA [-1,1] |
| tokenizer/, pipeline_config.json | | prompt template, drop count, sigmas, RoPE settings |

The JavaScript pipeline that drives these graphs lives in the HydroTutor repository.

Each graph folder holds `model.onnx`, its weights split into ~500 MB files `model.onnx.data.N` (a browser cannot allocate one multi-GB buffer), and `files.json` listing them.
