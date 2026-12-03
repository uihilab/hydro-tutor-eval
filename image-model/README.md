# Picture model: Qwen-Image 2.1 -> ONNX for the browser

Converts Qwen-Image 2.1 (with PrunaAI's 8-step LoRA fused) into the ONNX graphs that
HydroTutor runs in the browser on WebGPU, and uploads them to the Hugging Face repo
`NextGen-Institute/qwen-image-2.1-onnx-hydrotutor`. Outputs go to `out/` (gitignored, ~60 GB with intermediates).
Needs a Python env with diffusers from main (QwenImage21Pipeline), peft, onnx, onnxscript, onnxruntime;
~32 GB RAM. The scripts are licensed under PolyForm Noncommercial 1.0.0 (`../LICENSE`); the converted weights are a derivative of Qwen-Image 2.1 and stay under its
license, so keep `hf/NOTICE` and the model's LICENSE with any copy.

| Step | Script | Result |
|---|---|---|
| 1 | `make_config.py` | `out/pipeline_config.json`, `out/tokenizer/` |
| 2 | `export_text_encoder.py` | text encoder in 3 fp16 parts (checks against the pipeline's own encoding) |
| 3 | `export_transformer.py --lora 8` | 5 transformer graphs, fp16, fused attention (checks the wrappers against diffusers) |
| 4 | `export_vae_fp16.py` | VAE decoder, fp16 |
| 5 | `quantize.py <dirs>` | int4 `MatMulNBits` copies (`*_q4`) of the text and block graphs |
| 6 | `chunk_data.py <dirs>` | `*_web` copies with weights in ~500 MB files + `files.json` (browsers cannot allocate one multi-GB buffer) |
| 7 | `upload_hf.py` | uploads the `*_web` folders, tokenizer, config, model card, NOTICE and LICENSE |

Measured on an RTX 5060 (8 GB), 768 px: ~70 s per picture (text encoder ~8 s, transformer load ~5.5 s,
8 steps x ~5.2 s, VAE ~12 s). PyTorch on CUDA (NF4) takes 12.5 s per picture.
