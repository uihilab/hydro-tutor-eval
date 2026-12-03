# HydroTutor

HydroTutor is a browser-based hydrology tutor that answers questions and builds lessons on the learner's own computer,
with a local language model (Qwen3-4B), retrieval from a hydrology knowledge base, generated illustrations, charts,
quizzes, interactive simulations and narration.

This repository holds HydroTutor's evaluation data, outputs and results, its 22 simulations, and the scripts that
convert its image model for the browser.

| Folder | Contents |
|---|---|
| `data/` | The test set: 400 messages and 100 retrieval questions, with labels and the HydroLLM-Benchmark reference answers |
| `outputs/` | HydroTutor's response to every test message (`responses.jsonl`, `responses.csv`) and the 257 illustrations it generated |
| `results/` | Scores per item and summary tables |
| `scripts/` | Scoring code |
| `figures/` | Code that draws the evaluation figures from `results/` |
| `simulations/` | The 22 interactive simulations, each a standalone HTML page |
| `image-model/` | Conversion of Qwen-Image 2.1 to ONNX for WebGPU |

## Evaluation runs

All runs used Chrome with WebGPU on an NVIDIA RTX 5060 (8 GB).

- **R1:** all 400 messages through the complete system.
- **R2:** the 200 HydroLLM-Benchmark questions without retrieved passage text.
- **R3:** the 200 HydroLLM-Benchmark questions with one typo each, routing only.
- **Retrieval:** the 100 retrieval questions, search only (dense, BM25 and RRF).

## Figures

```
pip install -r requirements.txt
python figures/fig05_07_08.py
python figures/fig09.py
python figures/fig10_11.py
python figures/fig12.py
```

Images are written to `figures/output/`.

## Models

- Language model: Qwen3-4B (Transformers.js, WebGPU)
- Retrieval: [HydroEmbed-OpenQA-MiniLM-DualLoss](https://huggingface.co/HydroEmbed/HydroEmbed-OpenQA-MiniLM-DualLoss)
- Illustrations: Qwen-Image 2.1, converted to ONNX: [qwen-image-2.1-onnx-hydrotutor](https://huggingface.co/NextGen-Institute/qwen-image-2.1-onnx-hydrotutor)

## License

Code: PolyForm Noncommercial 1.0.0 (`LICENSE`). Data, outputs and results: CC BY-NC 4.0 (`LICENSE-DATA`, which also credits
the source datasets).
