import json
import re
import sys

import numpy as np
import pandas as pd
from nltk.tokenize import sent_tokenize
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu

from runlog import ROOT, load_items

RESULTS = ROOT / "results"
SEED, BOOT = 2026, 1000
rng = np.random.default_rng(SEED)
smooth = SmoothingFunction().method1


def words(t):
    return re.findall(r"[a-z0-9']+", str(t).lower())


def answer_text(turn):
    if not turn:
        return ""
    return "\n\n".join(sub["content"] for s in turn.get("sections") or [] for sub in s.get("subsections") or [] if sub.get("content"))


def distinct(toks_list, n):
    grams = [g for t in toks_list for g in zip(*[t[i:] for i in range(n)])]
    return len(set(grams)) / max(len(grams), 1)


def self_bleu(toks_list):
    return float(np.mean([sentence_bleu([t for j, t in enumerate(toks_list) if j != i], toks_list[i], smoothing_function=smooth)
                          for i in range(len(toks_list))]))


METRICS = {"distinct_1": lambda x: distinct(x, 1), "distinct_2": lambda x: distinct(x, 2), "self_bleu_4": self_bleu}
PERMS = {"distinct_1": 1000, "distinct_2": 1000, "self_bleu_4": 200}


def toks_of(texts, cut):
    return [words(t)[:cut] for t in texts]


def compare(group, cut, a_label, a_texts, b_label, b_texts):
    A, B = toks_of(a_texts, cut), toks_of(b_texts, cut)
    keep = [k for k in range(len(A)) if len(A[k]) >= max(4, cut // 2) and len(B[k]) >= max(4, cut // 2)]
    A, B = [A[k] for k in keep], [B[k] for k in keep]
    rows = []
    for metric, fn in METRICS.items():
        a, b = fn(A), fn(B)
        diffs = []
        for _ in range(PERMS[metric]):
            swap = rng.random(len(A)) < 0.5
            X = [B[k] if swap[k] else A[k] for k in range(len(A))]
            Y = [A[k] if swap[k] else B[k] for k in range(len(A))]
            diffs.append(fn(X) - fn(Y))
        p = float((np.abs(diffs) >= abs(a - b)).mean())
        rows.append({"comparison": group, "words_per_text": cut, "n": len(A), "metric": metric,
                     "a": a_label, "a_value": a, "b": b_label, "b_value": b, "difference": a - b, "p_value": p})
    return rows


def run(main_run="r10", closed_run="r12"):
    r1 = {r["item"]["id"]: r for r in load_items(main_run)}
    r2 = {r["item"]["id"]: r for r in load_items(closed_run)}
    answered = lambda rec: rec and (rec.get("turn") or {}).get("kind") in ("answer", "lesson") and answer_text(rec.get("turn"))

    rows = []
    indoc = [i for i, r in r1.items() if r["item"]["source"] in ("usgs", "hydrolearn", "libretexts", "nrcs") and answered(r)]
    if indoc:
        rows += compare("in-document", 100, "HydroTutor answers", [answer_text(r1[i]["turn"]) for i in indoc],
                        "authors' sections (reference)", [r1[i]["item"]["reference"] for i in indoc])
    both = [i for i in r2 if answered(r2[i]) and answered(r1.get(i))]
    rows += compare("HydroLLM", 100, "HydroTutor answers", [answer_text(r1[i]["turn"]) for i in both],
                    "closed-book answers", [answer_text(r2[i]["turn"]) for i in both])
    rows += compare("HydroLLM", 20, "HydroTutor answers", [answer_text(r1[i]["turn"]) for i in both],
                    "reference answers", [r1[i]["item"]["reference"] for i in both])
    pd.DataFrame(rows).round(4).to_csv(RESULTS / "text_variety.csv", index=False)

    lessons = {i: r for i, r in r1.items() if (r.get("turn") or {}).get("kind") == "lesson"}
    sect = {i: [" ".join(sub.get("content") or "" for sub in s.get("subsections") or []) for s in r["turn"]["sections"]] for i, r in lessons.items()}
    sect = {i: [s for s in v if len(words(s)) >= 30] for i, v in sect.items()}
    sect = {i: v for i, v in sect.items() if len(v) >= 2}
    grams = lambda t: set(zip(*[words(t)[k:] for k in range(4)]))
    ids = sorted(sect)
    per, within, across = [], [], []
    for li, i in enumerate(ids):
        other_lesson = sect[ids[(li + 1) % len(ids)]]
        w, a = [], []
        for k, s in enumerate(sect[i]):
            g = grams(s)
            if not g:
                continue
            rest = set().union(*[grams(x) for j, x in enumerate(sect[i]) if j != k])
            w.append(len(g & rest) / len(g))
            pool = set().union(*[grams(x) for x in other_lesson[:len(sect[i]) - 1]])
            a.append(len(g & pool) / len(g))
        sents = [x.strip().lower() for s in sect[i] for x in sent_tokenize(s) if len(x.split()) >= 5]
        repeated = len(sents) - len(set(sents))
        per.append({"id": i, "sections": len(sect[i]), "overlap_within": float(np.mean(w)), "overlap_other_lesson": float(np.mean(a)),
                    "repeated_sentences": repeated, "sentences": len(sents)})
        within += w
        across += a
    pl = pd.DataFrame(per)
    pl.round(4).to_csv(RESULTS / "lesson_repetition_per_lesson.csv", index=False)

    sec_words = int(np.median([len(words(s)) for v in sect.values() for s in v]))
    per_doc = max(2, round(np.mean([len(v) for v in sect.values()])))
    docs = {}
    for c in json.load(open(ROOT.parent / "public" / "kb" / "chunks.json", encoding="utf-8")):
        docs.setdefault(c["doc_id"], []).append((c["order"], c["text"]))
    long_docs = sorted(d for d, cs in docs.items() if sum(len(words(t)) for _, t in cs) >= per_doc * sec_words)
    human = []
    for d in rng.choice(long_docs, size=min(len(sect), len(long_docs)), replace=False):
        w = words(" ".join(t for _, t in sorted(docs[d])))
        blocks = [" ".join(w[b * sec_words:(b + 1) * sec_words]) for b in range(per_doc)]
        for k, blk in enumerate(blocks):
            g = grams(blk)
            rest = set().union(*[grams(x) for j, x in enumerate(blocks) if j != k])
            human.append(len(g & rest) / max(len(g), 1))

    def ci(v):
        v = np.asarray(v)
        b = [rng.choice(v, len(v)).mean() for _ in range(BOOT)]
        return v.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)
    rep = []
    for name, v in [("4-gram overlap with other sections of the same lesson", within),
                    ("4-gram overlap with sections of a different lesson (baseline)", across),
                    ("4-gram overlap between parts of one knowledge-base document (human baseline)", human)]:
        m, lo, hi = ci(v)
        rep.append({"metric": name, "n_sections": len(v), "value": m, "ci_low": lo, "ci_high": hi})
    rep.append({"metric": "lessons with an exact sentence repeated across sections", "n_sections": len(pl),
                "value": float((pl.repeated_sentences > 0).mean()), "ci_low": np.nan, "ci_high": np.nan})
    rep.append({"metric": "repeated sentences, share of all sentences", "n_sections": int(pl.sentences.sum()),
                "value": float(pl.repeated_sentences.sum() / max(pl.sentences.sum(), 1)), "ci_low": np.nan, "ci_high": np.nan})
    pd.DataFrame(rep).round(4).to_csv(RESULTS / "lesson_repetition.csv", index=False)


if __name__ == "__main__":
    run(*(sys.argv[1:3] if len(sys.argv) > 2 else ["r10", "r12"]))
    pd.set_option("display.width", 200)
    print(pd.read_csv(RESULTS / "text_variety.csv").to_string())
    print(pd.read_csv(RESULTS / "lesson_repetition.csv").to_string())
