import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from runlog import ROOT, load_items

RESULTS = ROOT / "results"
KB = ROOT.parent / "public" / "kb"
BOOT, SEED, WINDOW, SUPPORTED = 2000, 2026, 200, 0.5
ANSWER_KINDS = {"answer", "lesson"}
ROUTER_DECLINE = {"off_topic", "chat"}


def answer_text(turn):
    if not turn:
        return ""
    return "\n\n".join(sub["content"] for s in turn.get("sections") or [] for sub in s.get("subsections") or [] if sub.get("content"))


def outcome(rec):
    turn = rec.get("turn") or {}
    if turn.get("kind") in ANSWER_KINDS and answer_text(turn):
        return "answered"
    if turn.get("kind") in ROUTER_DECLINE:
        return "declined: router"
    if turn.get("kind") == "not_covered":
        return "declined: coverage check"
    return "failed"


def boot(values, rng):
    v = np.asarray([x for x in values if x == x], dtype=float)
    if not len(v):
        return np.nan, np.nan, np.nan
    m = rng.choice(v, size=(BOOT, len(v)), replace=True).mean(1)
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


class SemanticSimilarity:
    def __init__(self):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")

    def embed(self, texts):
        out = []
        for t in texts:
            words = t.split() or [""]
            wins = [" ".join(words[i:i + WINDOW]) for i in range(0, len(words), WINDOW)]
            e = self.model.encode(wins, normalize_embeddings=True).mean(0)
            out.append(e / np.linalg.norm(e))
        return np.array(out)

    def score(self, answers, references):
        return (self.embed(answers) * self.embed(references)).sum(1).tolist()


def passages_of(rec, chunks):
    ids = []
    for s in rec.get("searches") or []:
        for r in s.get("results") or []:
            if r["id"] not in ids:
                ids.append(r["id"])
    return "\n\n".join(chunks[i]["text"] for i in ids if i in chunks)


def grounding(mc, answers, docs):
    from minicheck_port import sentences
    flat, owner = [], []
    for k, (a, d) in enumerate(zip(answers, docs)):
        for s in sentences(a):
            flat.append((d, s))
            owner.append(k)
    probs = mc.score([d for d, _ in flat], [s for _, s in flat]) if flat else []
    per = [[] for _ in answers]
    for k, p in zip(owner, probs):
        per[k].append(p)
    return [(float(np.mean([p >= SUPPORTED for p in v])) if v else np.nan, float(np.mean(v)) if v else np.nan, len(v)) for v in per]


def floor_of(df):
    out = pd.Series("", index=df.index)
    for _, idx in df.groupby("kind").groups.items():
        idx = list(idx)
        sh = list(np.random.default_rng(SEED).permutation(idx))
        for k, a in enumerate(idx):
            b = sh[k] if sh[k] != a or len(idx) == 1 else sh[(k + 1) % len(idx)]
            out[a] = df.at[b, "answer"]
    return out


def paired(name, w, c, rng):
    w, c = np.asarray(w, float), np.asarray(c, float)
    mean, lo, hi = boot(w - c, rng)
    p = float(wilcoxon(w, c).pvalue) if len(w) > 1 and np.any(w != c) else np.nan
    return {"metric": name, "n": len(w), "with_retrieval": float(w.mean()), "closed_book": float(c.mean()),
            "difference": mean, "ci_low": lo, "ci_high": hi, "wilcoxon_p": p}


def run(main_run, closed_run, lessons_only=False):
    from minicheck_port import MiniCheck

    items = json.loads((ROOT / "data" / "test_set.json").read_text(encoding="utf-8"))["items"]
    chunks = {c["id"]: c for c in json.loads((KB / "chunks.json").read_text(encoding="utf-8"))}
    recs = {r["item"]["id"]: r for r in load_items(main_run)}
    rng = np.random.default_rng(SEED)
    sem, mc = SemanticSimilarity(), MiniCheck()
    RESULTS.mkdir(exist_ok=True)

    if lessons_only:
        return lessons(items, recs, chunks, sem, mc)
    rows = []
    for q in items:
        if q["source"] != "hydrollm" or "answer" not in q["uses"] or q["id"] not in recs:
            continue
        rec = recs[q["id"]]
        rows.append({"id": q["id"], "kind": q["kind"], "outcome": outcome(rec), "turn_kind": (rec.get("turn") or {}).get("kind"),
                     "answer": answer_text(rec.get("turn")), "reference": q["reference"], "passages": passages_of(rec, chunks)})
    per = pd.DataFrame(rows)
    print(f"answer quality: {len(per)} questions in {main_run}")

    out = []
    for kind, d in [("all", per), *per.groupby("kind")]:
        for o in ["answered", "declined: router", "declined: coverage check", "failed"]:
            out.append({"kind": kind, "outcome": o, "n": int((d.outcome == o).sum()), "share": float((d.outcome == o).mean())})
    pd.DataFrame(out).round(4).to_csv(RESULTS / "answer_outcomes.csv", index=False)

    sc = per[per.outcome == "answered"].copy()
    sc["answer_words"] = sc.answer.str.split().str.len()
    sc["similarity"] = sem.score(sc.answer.tolist(), sc.reference.tolist())
    sc["similarity_floor"] = sem.score(floor_of(sc).tolist(), sc.reference.tolist())
    g = grounding(mc, sc.answer.tolist(), sc.passages.tolist())
    sc["grounded"], sc["support_prob"], sc["sentences"] = zip(*g) if g else ([], [], [])
    keep = ["id", "kind", "outcome", "turn_kind"]
    per[keep].merge(sc[["id", "answer_words", "similarity", "similarity_floor", "grounded", "support_prob", "sentences"]],
                    on="id", how="left").round(4).to_csv(RESULTS / "answer_quality_per_item.csv", index=False)
    summary = []
    for kind, d in [("all", sc), *sc.groupby("kind")]:
        for m in ["similarity", "similarity_floor", "grounded", "support_prob", "answer_words"]:
            mean, lo, hi = boot(d[m], rng)
            summary.append({"kind": kind, "metric": m, "n": len(d), "mean": mean, "ci_low": lo, "ci_high": hi})
    pd.DataFrame(summary).round(4).to_csv(RESULTS / "answer_quality.csv", index=False)

    closed_dir = ROOT / "runs" / closed_run / "items"
    if closed_dir.exists():
        closed = {r["item"]["id"]: r for r in load_items(closed_run)}
        ans_c = {i: answer_text(r.get("turn")) for i, r in closed.items() if outcome(r) == "answered"}
        both = sc[sc.id.isin(ans_c)].copy()
        both["closed_answer"] = both.id.map(ans_c)
        both["similarity_closed"] = sem.score(both.closed_answer.tolist(), both.reference.tolist())
        gc = grounding(mc, both.closed_answer.tolist(), both.passages.tolist())
        both["grounded_closed"], both["support_prob_closed"], _ = zip(*gc) if gc else ([], [], [])
        e5 = [{"metric": "answered_rate", "n": len(per), "with_retrieval": float((per.outcome == "answered").mean()),
               "closed_book": float(np.mean([outcome(closed[i]) == "answered" if i in closed else False for i in per.id]))}]
        for kind, d in [("all", both), *both.groupby("kind")]:
            for m, mcl in [("similarity", "similarity_closed"), ("grounded", "grounded_closed"), ("support_prob", "support_prob_closed")]:
                ok = d[[m, mcl]].dropna()
                e5.append({"kind": kind, **paired(m, ok[m], ok[mcl], rng)})
        pd.DataFrame(e5).round(4).to_csv(RESULTS / "retrieval_effect.csv", index=False)
        both[["id", "kind", "similarity", "similarity_closed", "grounded", "grounded_closed", "support_prob", "support_prob_closed"]] \
            .round(4).to_csv(RESULTS / "retrieval_effect_per_item.csv", index=False)

    lessons(items, recs, chunks, sem, mc)


def lessons(items, recs, chunks, sem, mc):
    rng = np.random.default_rng(SEED)
    lrows = []
    for q in items:
        if q["kind"] != "lesson_request" or q["id"] not in recs:
            continue
        rec = recs[q["id"]]
        lrows.append({"id": q["id"], "hydrollm_id": q["hydrollm_id"], "kind": "lesson", "outcome": outcome(rec),
                      "turn_kind": (rec.get("turn") or {}).get("kind"), "answer": answer_text(rec.get("turn")),
                      "reference": q["reference"], "passages": passages_of(rec, chunks)})
    if lrows:
        les = pd.DataFrame(lrows)
        ls = les[les.outcome == "answered"].copy()
        ls["lesson_words"] = ls.answer.str.split().str.len()
        ls["similarity"] = sem.score(ls.answer.tolist(), ls.reference.tolist())
        ls["similarity_floor"] = sem.score(floor_of(ls).tolist(), ls.reference.tolist())
        gl = grounding(mc, ls.answer.tolist(), ls.passages.tolist())
        ls["grounded"], ls["support_prob"], ls["sentences"] = zip(*gl) if gl else ([], [], [])
        les[["id", "hydrollm_id", "outcome", "turn_kind"]].merge(
            ls[["id", "lesson_words", "similarity", "similarity_floor", "grounded", "support_prob", "sentences"]], on="id", how="left") \
            .round(4).to_csv(RESULTS / "lesson_quality_per_item.csv", index=False)
        lsum = [{"metric": "taught", "n": len(les), "mean": float((les.outcome == "answered").mean()), "ci_low": np.nan, "ci_high": np.nan}]
        for m in ["similarity", "similarity_floor", "grounded", "support_prob", "lesson_words"]:
            mean, lo, hi = boot(ls[m], rng)
            lsum.append({"metric": m, "n": len(ls), "mean": mean, "ci_low": lo, "ci_high": hi})
        pd.DataFrame(lsum).round(4).to_csv(RESULTS / "lesson_quality.csv", index=False)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    run(*(args[:2] if len(args) > 1 else ["r10", "r12"]), lessons_only="--lessons-only" in sys.argv)
    for f in ["answer_outcomes.csv", "answer_quality.csv", "retrieval_effect.csv", "lesson_quality.csv"]:
        if (RESULTS / f).exists():
            print(f"\n{f}\n" + pd.read_csv(RESULTS / f).to_string(index=False))
