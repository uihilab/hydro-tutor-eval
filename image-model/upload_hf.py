from pathlib import Path
from huggingface_hub import HfApi

REPO = "NextGen-Institute/qwen-image-2.1-onnx-hydrotutor"
OUT = Path(__file__).parent / "out"
api = HfApi()
api.create_repo(REPO, exist_ok=True)

from huggingface_hub import hf_hub_download
here = Path(__file__).parent
for local, remote in [(here / "hf" / "README.md", "README.md"), (here / "hf" / "NOTICE", "NOTICE"),
                      (Path(hf_hub_download("Qwen/Qwen-Image-2.1", "LICENSE")), "LICENSE"), (OUT / "pipeline_config.json", "pipeline_config.json")]:
    api.upload_file(path_or_fileobj=str(local), path_in_repo=remote, repo_id=REPO, commit_message=f"Add {remote}")

parts = {
    "out/tokenizer": "tokenizer",
    "out/text_encoder/text_a_web": "text_encoder/text_a",
    "out/text_encoder/text_b_web": "text_encoder/text_b",
    "out/text_encoder/text_c_web": "text_encoder/text_c",
    "out/transformer_8step/embed_text_web": "transformer/embed_text",
    "out/transformer_8step/embed_image_web": "transformer/embed_image",
    "out/transformer_8step/head_web": "transformer/head",
    "out/transformer_8step/blocks_a_web": "transformer/blocks_a",
    "out/transformer_8step/blocks_b_web": "transformer/blocks_b",
    "out/vae_decoder_web": "vae_decoder",
}
for local, remote in parts.items():
    api.upload_folder(repo_id=REPO, folder_path=str(Path(__file__).parent / local), path_in_repo=remote,
                      delete_patterns=["model.onnx.data"],
                      commit_message=f"Add {remote}")
    print("uploaded", remote, flush=True)
print("done", f"https://huggingface.co/{REPO}")
