import json
from pathlib import Path
from transformers import AutoProcessor

OUT = Path(__file__).parent / "out"
proc = AutoProcessor.from_pretrained("Qwen/Qwen-Image-2.1", subfolder="processor")
proc.tokenizer.save_pretrained(str(OUT / "tokenizer"))
sys_prompt = "Comprehend and analyze the provided prompt."
drop_idx = len(proc.apply_chat_template([{"role": "system", "content": [{"type": "text", "text": sys_prompt}]}], tokenize=True, return_dict=False)[0])
cfg = {
    "prompt_template": f"<|im_start|>system\n{sys_prompt}<|im_end|>\n<|im_start|>user\n{{}}<|im_end|>\n<|im_start|>assistant\n",
    "drop_idx": drop_idx,
    "sigmas_8step": [1.0, 14 / 15, 6 / 7, 10 / 13, 2 / 3, 6 / 11, 0.4, 2 / 9],
    "vae_scale_factor": 16, "latent_channels": 64, "image_tokens_per_slot": 4,
    "transformer": {"num_layers": 32, "split": 16, "heads": 32, "head_dim": 128, "rope_theta": 10000, "axes_dims_rope": [16, 56, 56]},
    "text_encoder": {"num_layers": 36, "parts": [[0, 12], [12, 24], [24, 36]], "rope_theta": 5000000, "head_dim": 128, "hidden": 4096},
}
(OUT / "pipeline_config.json").write_text(json.dumps(cfg, indent=1))
print("drop_idx", drop_idx)
