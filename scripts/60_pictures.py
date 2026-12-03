import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from runlog import ROOT, load_items


RESULTS = ROOT / "results"
PUBLIC = ROOT.parent / "public"


def norm(s):
    return re.sub(r"[^a-z0-9 ]", "", str(s).lower()).strip()


def ned(a, b):
    import jiwer
    a, b = norm(a), norm(b)
    if not a and not b:
        return 0.0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1] / max(len(a), len(b))


def pictures(items):
    rows = []
    for rec in items:
        turn = rec.get("turn") or {}
        for i, s in enumerate(turn.get("sections") or []):
            for j, sub in enumerate(s.get("subsections") or []):
                r = sub.get("result") or {}
                if r.get("kind") not in ("generated", "asset") or not r.get("url"):
                    continue
                path = rec["folder"] / r["url"] if r["kind"] == "generated" else PUBLIC / r["url"].lstrip("/")
                rows.append({"id": rec["item"]["id"], "turn_kind": turn.get("kind"), "where": f"s{i + 1}.{j + 1}",
                             "kind": r["kind"], "path": str(path), "describe": sub.get("describe") or r.get("caption") or "",
                             "labels": sub.get("labels") or []})
    return pd.DataFrame(rows)


def ocr_labels(df, gpu):
    import easyocr
    reader = easyocr.Reader(["en"], gpu=gpu, verbose=False)
    out = []
    for r in df.itertuples():
        found = [t for _, t, _ in reader.readtext(r.path)]
        blob = norm(" ".join(found))
        for label in r.labels:
            best = min((ned(label, f) for f in found), default=1.0)
            exact = norm(label) in blob
            out.append({"id": r.id, "where": r.where, "label": label, "label_exact": exact,
                        "label_ned": 1 - (0.0 if exact else best), "ocr_text": " | ".join(found)})
    return pd.DataFrame(out)


def run(run_name="r10", device="cuda"):
    RESULTS.mkdir(exist_ok=True)
    items = load_items(run_name)
    df = pictures(items)
    if len(df):
        gen = df[(df.kind == "generated") & df.labels.apply(len).astype(bool)]
        labels = ocr_labels(gen, gpu=device == "cuda") if len(gen) else pd.DataFrame()
        df.drop(columns=["path"]).to_csv(RESULTS / "pictures_per_picture.csv", index=False)
        if len(labels):
            labels.to_csv(RESULTS / "picture_labels_per_label.csv", index=False)
        s = [{"group": "all", "metric": "pictures", "value": len(df)},
             {"group": "all", "metric": "library_share", "value": (df.kind == "asset").mean()}]
        for kind, g in df.groupby("kind"):
            s.append({"group": kind, "metric": "n", "value": len(g)})
        paints = [e["ms"] / 1000 for rec in items for e in rec.get("events") or [] if e.get("name") == "paint" and e.get("ok")]
        if paints:
            s += [{"group": "generated", "metric": "paint_s_mean", "value": float(np.mean(paints))},
                  {"group": "generated", "metric": "paint_s_median", "value": float(np.median(paints))}]
        if len(labels):
            s += [{"group": "generated", "metric": "labels_requested", "value": len(labels)},
                  {"group": "generated", "metric": "label_exact", "value": labels.label_exact.mean()},
                  {"group": "generated", "metric": "label_ned_score", "value": labels.label_ned.mean()}]
        pd.DataFrame(s).round(4).to_csv(RESULTS / "pictures.csv", index=False)
    return df


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "r10", device=sys.argv[2] if len(sys.argv) > 2 else "cuda")
    print(pd.read_csv(RESULTS / "pictures.csv").to_string(index=False))
