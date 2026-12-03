import json
import math
import re
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
from rank_bm25 import BM25Okapi
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
KB = ROOT.parent / "public" / "kb"
MODEL = ROOT.parent / "public" / "models" / "hydroembed-openqa"
RESULTS = ROOT / "results"
CACHE = ROOT / "results" / "cache"
APP_K, APP_MAX_PER_DOC, DEPTH, RRF_K = 6, 2, 100, 60
BOOT, SEED = 2000, 2026


class Embedder:
    def __init__(self):
        self.tok = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
        self.tok.enable_truncation(256)
        self.tok.enable_padding()
        self.sess = ort.InferenceSession(str(MODEL / "onnx" / "model_quantized.onnx"), providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.sess.get_inputs()}

    def __call__(self, texts, batch=64):
        out = []
        for i in range(0, len(texts), batch):
            enc = self.tok.encode_batch(texts[i:i + batch])
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            feed = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self.inputs:
                feed["token_type_ids"] = np.zeros_like(ids)
            hidden = self.sess.run(None, feed)[0]
            pooled = (hidden * mask[..., None]).sum(1) / mask.sum(1, keepdims=True)
            out.append(pooled / np.linalg.norm(pooled, axis=1, keepdims=True))
        return np.vstack(out).astype(np.float32)


def load_index():
    chunks = json.loads((KB / "chunks.json").read_text(encoding="utf-8"))
    raw = (KB / "embeddings.bin").read_bytes()
    n, dim = len(chunks), 384
    q = np.frombuffer(raw, dtype=np.int8, count=n * dim).reshape(n, dim).astype(np.float32)
    scale = np.frombuffer(raw, dtype=np.float32, offset=n * dim, count=n)
    return chunks, q * scale[:, None]


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def rank_dense(qvec, vectors):
    return np.argsort(-(vectors @ qvec))


def rank_rrf(*rankings):
    score = {}
    for r in rankings:
        for pos, idx in enumerate(r[:1000]):
            score[idx] = score.get(idx, 0) + 1 / (RRF_K + pos + 1)
    return np.array(sorted(score, key=score.get, reverse=True))


def ndcg(rels, k):
    dcg = sum(r / math.log2(i + 2) for i, r in enumerate(rels[:k]))
    ideal = sorted(rels, reverse=True)
    n_rel = sum(rels) if sum(rels) else 1
    idcg = sum(1 / math.log2(i + 2) for i in range(min(k, int(n_rel))))
    return dcg / idcg if idcg else 0.0


def mrr(rels, k):
    return next((1 / (i + 1) for i, r in enumerate(rels[:k]) if r), 0.0)


def app_top(order, chunks, k=APP_K, max_per_doc=APP_MAX_PER_DOC):
    picked, per_doc = [], {}
    for idx in order:
        d = chunks[idx]["doc_id"]
        if per_doc.get(d, 0) < max_per_doc:
            per_doc[d] = per_doc.get(d, 0) + 1
            picked.append(idx)
            if len(picked) == k:
                break
    return picked


K_CURVE = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20]


def k_curve(order, q, chunks):
    gold, doc = set(q["gold_chunk_ids"]), q["gold_doc_id"]
    out = {}
    for k in K_CURVE:
        top = app_top(order, chunks, k=k)
        ids = {chunks[i]["id"] for i in top}
        out[f"doc_hit@{k}"] = float(any(chunks[i]["doc_id"] == doc for i in top))
        out[f"chunk_hit@{k}"] = float(bool(ids & gold))
        out[f"chunk_recall@{k}"] = len(ids & gold) / len(gold)
        rel = [1 if chunks[i]["id"] in gold else 0 for i in order[:k]]
        idcg = sum(1 / math.log2(r + 2) for r in range(min(k, len(gold))))
        out[f"chunk_mrr@{k}"] = mrr(rel, k)
        out[f"chunk_ndcg@{k}"] = sum(r / math.log2(i + 2) for i, r in enumerate(rel)) / idcg
        docs, seen = [], set()
        for i in order[:2000]:
            d = chunks[i]["doc_id"]
            if d not in seen:
                seen.add(d)
                docs.append(d)
            if len(docs) == k:
                break
        drel = [1 if d == doc else 0 for d in docs]
        out[f"doc_mrr@{k}"] = mrr(drel, k)
        out[f"doc_ndcg@{k}"] = ndcg(drel, k)
    return out


def score_question(order, q, chunks):
    gold, doc = set(q["gold_chunk_ids"]), q["gold_doc_id"]
    ids = [chunks[i]["id"] for i in order[:DEPTH]]
    rel = [1 if c in gold else 0 for c in ids]
    n_gold = len(gold)
    docs, seen = [], set()
    for i in order[:1000]:
        d = chunks[i]["doc_id"]
        if d not in seen:
            seen.add(d)
            docs.append(d)
    drel = [1 if d == doc else 0 for d in docs[:DEPTH]]
    top6 = app_top(order, chunks)
    dcg = sum(r / math.log2(i + 2) for i, r in enumerate(rel[:10]))
    idcg = sum(1 / math.log2(i + 2) for i in range(min(10, n_gold)))
    return {
        "chunk_recall@6_app": len({chunks[i]["id"] for i in top6} & gold) / n_gold,
        "chunk_hit@6_app": float(bool({chunks[i]["id"] for i in top6} & gold)),
        "chunk_mrr@10": mrr(rel, 10),
        "chunk_ndcg@10": dcg / idcg,
        "chunk_recall@100": sum(rel) / n_gold,
        "doc_hit@6_app": float(any(chunks[i]["doc_id"] == doc for i in top6)),
        "doc_mrr@10": mrr(drel, 10),
        "doc_ndcg@10": ndcg(drel, 10),
    }


def bootstrap(values, rng):
    v = np.asarray(values, dtype=float)
    means = rng.choice(v, size=(BOOT, len(v)), replace=True).mean(1)
    return v.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5)


def run():
    RESULTS.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    items = json.loads((ROOT / "data" / "test_set.json").read_text(encoding="utf-8"))["items"]
    questions = [q for q in items if "retrieval" in q["uses"]]
    chunks, vectors = load_index()
    pos = {c["id"]: i for i, c in enumerate(chunks)}
    embed = Embedder()

    bm25 = BM25Okapi([tokens(c["text"]) for c in chunks])
    qvecs = embed([q["question"] for q in questions])

    rows, curve_rows = [], []
    for q, qv in zip(questions, qvecs):
        hidden = {pos[c] for c in q["leak_chunk_ids"] if c in pos}
        keep = lambda order: np.array([i for i in order if i not in hidden])
        dense = keep(rank_dense(qv, vectors))
        bm = keep(np.argsort(-bm25.get_scores(tokens(q["question"]))))
        hybrid = rank_rrf(dense, bm)
        for name, order in [("dense", dense), ("bm25", bm), ("hybrid", hybrid)]:
            rows.append({"id": q["id"], "kind": q["kind"], "source": q["source"],
                         "variant": name, **score_question(order, q, chunks)})
            curve_rows.append({"id": q["id"], "variant": name, **k_curve(order, q, chunks)})
    curve = pd.DataFrame(curve_rows).groupby("variant").mean(numeric_only=True).T
    curve = curve[~curve.index.str.contains("ndcg")]
    curve.index.name = "metric"
    curve.round(4).to_csv(RESULTS / "retrieval_k_curve.csv")
    per_q = pd.DataFrame(rows)
    per_q = per_q[[c for c in per_q.columns if "ndcg" not in c]]
    per_q.to_csv(RESULTS / "retrieval_per_question.csv", index=False)

    rng = np.random.default_rng(SEED)
    metrics = [c for c in per_q.columns if "@" in c]
    per_q["question_type"] = np.where(per_q["kind"] == "heading_question", "phrased from heading", "natural")
    summary = []
    for group_name, group in [("all", per_q), *[(g, d) for g, d in per_q.groupby("question_type")]]:
        for variant, d in group.groupby("variant", sort=False):
            for m in metrics:
                mean, lo, hi = bootstrap(d[m], rng)
                summary.append({"group": group_name, "variant": variant, "metric": m, "n": len(d),
                                "mean": round(mean, 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4)})
    summary = pd.DataFrame(summary)
    summary.to_csv(RESULTS / "retrieval.csv", index=False)
    return per_q, summary


if __name__ == "__main__":
    _, s = run()
    print(s[s.group == "all"].pivot(index="metric", columns="variant", values="mean").round(3))
