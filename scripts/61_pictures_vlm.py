import base64
import hashlib
import io
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import requests
from PIL import Image

from runlog import ROOT, load_items

sys.path.insert(0, str(ROOT / "scripts"))
pictures = __import__("importlib").import_module("60_pictures").pictures

RESULTS, CACHE = ROOT / "results", ROOT / "results" / "cache" / "vlm"
URL = "https://integrate.api.nvidia.com/v1/chat/completions"
MODEL = os.environ.get("VLM_MODEL", "google/gemma-4-31b-it")
MAX_INLINE = 170_000
SCORE = {"yes": 1.0, "partly": 0.5, "no": 0.0}
BOOT, SEED = 2000, 2026

PROMPT = """You are checking a picture made for a hydrology lesson.
The learner asked: {question}
The picture was supposed to show: {describe}
Requested labels: {labels}

Look only at the picture. Answer with ONLY this JSON object:
{{"relevance": "yes" | "partly" | "no",
  "labels": [{{"label": "<each requested label>", "present": true | false, "legible": true | false, "right_place": true | false}}],
  "garbled_text": true | false,
  "helps_question": "yes" | "partly" | "no",
  "note": "one short sentence on the main problem, or \\"\\" if none"}}
relevance: does it show what it was supposed to show? garbled_text: is there misspelled or nonsense text other
than the requested labels? helps_question: would it help the learner understand the answer?"""


def image_url(path):
    img = Image.open(path).convert("RGB")
    for side, quality in [(768, 85), (640, 80), (512, 75), (384, 70)]:
        im = img.copy()
        im.thumbnail((side, side))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=quality)
        b64 = base64.b64encode(buf.getvalue()).decode()
        if len(b64) <= MAX_INLINE:
            return f"data:image/jpeg;base64,{b64}"
    return f"data:image/jpeg;base64,{b64}"


def parse(text):
    i, j = text.find("{"), text.rfind("}")
    try:
        return json.loads(text[i:j + 1]) if i != -1 and j > i else None
    except json.JSONDecodeError:
        return None


def judge(row, question, key):
    labels = list(row.labels) if row.kind == "generated" else []
    prompt = PROMPT.format(question=question, describe=row.describe or "(no description)",
                           labels=", ".join(labels) if labels else "(none)")
    tag = hashlib.sha1(f"{MODEL}|{row.path}|{prompt}".encode()).hexdigest()[:16]
    cached = CACHE / f"{tag}.json"
    if cached.exists():
        return json.loads(cached.read_text(encoding="utf-8"))
    body = {"model": MODEL, "temperature": 0, "max_tokens": 600,
            "messages": [{"role": "user", "content": [{"type": "text", "text": prompt},
                                                      {"type": "image_url", "image_url": {"url": image_url(row.path)}}]}]}
    for attempt in range(6):
        try:
            r = requests.post(URL, headers={"Authorization": f"Bearer {key}", "Accept": "application/json"}, json=body, timeout=180)
        except (requests.Timeout, requests.ConnectionError):
            time.sleep(min(60, 5 * 2 ** attempt))
            continue
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(min(60, 5 * 2 ** attempt))
            continue
        r.raise_for_status()
        text = r.json()["choices"][0]["message"]["content"]
        out = {"raw": text, "parsed": parse(text)}
        CACHE.mkdir(parents=True, exist_ok=True)
        cached.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
        return out
    raise RuntimeError(f"gave up after rate limits or timeouts: {row.path}")


def safe_judge(row, question, key):
    try:
        return judge(row, question, key)
    except Exception as e:
        print(f"not judged: {row.path}: {e}", flush=True)
        return {"raw": "", "parsed": None}


def boot(v, rng):
    v = np.asarray([x for x in v if x == x], dtype=float)
    if not len(v):
        return np.nan, np.nan, np.nan
    m = rng.choice(v, size=(BOOT, len(v)), replace=True).mean(1)
    return v.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def run(run_name="r10"):
    key = os.environ.get("NVIDIA_API_KEY")
    env_file = ROOT / ".env"
    if not key and env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("NVIDIA_API_KEY="):
                key = line.split("=", 1)[1].strip().strip('"')
    if not key:
        sys.exit("NVIDIA_API_KEY is not set (get one at build.nvidia.com); skipping the vision-model ratings")
    items = load_items(run_name)
    questions = {rec["item"]["id"]: rec["item"]["question"] for rec in items}
    df = pictures(items)
    df = df[df.kind == "generated"].reset_index(drop=True)
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(int(os.environ.get("VLM_WORKERS", 8))) as pool:
        list(pool.map(lambda r: safe_judge(r, questions.get(r.id, ""), key), df.itertuples()))
    rows = []
    for k, r in enumerate(df.itertuples()):
        out = safe_judge(r, questions.get(r.id, ""), key)
        p = out["parsed"] or {}
        labels = [x for x in p.get("labels") or [] if isinstance(x, dict)]
        placed = [bool(x.get("present") and x.get("legible") and x.get("right_place")) for x in labels]
        n_labels = len(r.labels) if r.kind == "generated" else 0
        rows.append({"id": r.id, "where": r.where, "kind": r.kind, "n_labels": n_labels,
                     "valid": bool(p), "relevance": SCORE.get(str(p.get("relevance")).lower(), np.nan),
                     "labels_placed": np.mean(placed) if placed and n_labels else np.nan,
                     "garbled_text": float(bool(p.get("garbled_text"))) if p and r.kind == "generated" else np.nan,
                     "helps_question": SCORE.get(str(p.get("helps_question")).lower(), np.nan),
                     "note": p.get("note", "")})
        if k % 20 == 0:
            print(f"{k + 1}/{len(df)}", flush=True)
    per = pd.DataFrame(rows)
    per.to_csv(RESULTS / "pictures_vlm_per_picture.csv", index=False)

    rng = np.random.default_rng(SEED)
    s = [{"group": "all", "metric": "judge_valid_json", "n": len(per), "mean": per.valid.mean()}]
    for group, d in [("all", per), *per.groupby("kind")]:
        for m in ["relevance", "labels_placed", "garbled_text", "helps_question"]:
            mean, lo, hi = boot(d[m], rng)
            if mean == mean:
                s.append({"group": group, "metric": m, "n": int(d[m].notna().sum()), "mean": mean, "ci_low": lo, "ci_high": hi})
    pd.DataFrame(s).round(4).to_csv(RESULTS / "pictures_vlm.csv", index=False)
    return per


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "r10")
    print(pd.read_csv(RESULTS / "pictures_vlm.csv").to_string(index=False))
