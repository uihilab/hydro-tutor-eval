import sys

import numpy as np
import pandas as pd

from runlog import ROOT, RUNS, load_items

RESULTS = ROOT / "results"
TOKENIZER = "Qwen/Qwen3-4B"


def gpu_trace():
    g = pd.read_csv(RUNS / "_all" / "gpu.csv")
    return g.sort_values("epoch_ms").reset_index(drop=True)


def window(g, t0, t1):
    w = g[(g.epoch_ms >= t0) & (g.epoch_ms <= t1)]
    if len(w) < 2:
        return np.nan, np.nan
    energy_wh = np.trapezoid(w.power_w, w.epoch_ms / 1000) / 3600
    return float(w.memory_used_mib.max()), float(energy_wh)


def stage_name(s):
    if s is None:
        return None
    for key, name in [("Reading", "route"), ("Checking", "coverage"), ("Planning", "plan"), ("Painting", "paint"),
                      ("Writing quiz", "quiz"), ("final quiz", "quiz"), ("Writing", "write"), ("chart", "chart"),
                      ("picture", "picture_pick"), ("activity", "activity"), ("Reviewing", "review")]:
        if key in s:
            return name
    return "other"


def run(run_name="r10"):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    g = gpu_trace()
    items = load_items(run_name)
    calls, turns, stages = [], [], []
    for rec in items:
        item, turn = rec["item"], rec.get("turn") or {}
        for c in rec["calls"]:
            msgs = [{"role": m["role"], "content": m["content"]} for m in c["messages"]]
            prompt_text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            p = len(tok(prompt_text)["input_ids"])
            o = len(tok(c.get("output") or "")["input_ids"])
            ttft = c.get("ttftMs")
            mem, _ = window(g, c["start"], c["start"] + c["ms"])
            calls.append({"id": item["id"], "agent": c["agent"], "prompt_tokens": p, "output_tokens": o, "ms": c["ms"],
                          "ttft_ms": ttft, "peak_mem_mib": mem,
                          "prefill_tok_s": p / (ttft / 1000) if ttft else np.nan,
                          "decode_tok_s": (o - 1) / ((c["ms"] - ttft) / 1000) if ttft and c["ms"] > ttft and o > 1 else np.nan})
        if rec.get("start") and rec.get("turn_end"):
            mem, wh = window(g, rec["start"], rec["end"])
            n = rec.get("narration") or {}
            turns.append({"id": item["id"], "message_kind": item["kind"], "turn_kind": turn.get("kind"),
                          "latency_s": (rec["turn_end"] - rec["start"]) / 1000,
                          "narration_s": (rec["end"] - rec["turn_end"]) / 1000, "calls": len(rec["calls"]),
                          "peak_mem_mib": mem, "energy_wh": wh,
                          "narration_clips": len(n.get("segments") or [])})
            st = rec.get("stages") or []
            for a, b in zip(st, st[1:] + [{"t": rec["turn_end"], "stage": None}]):
                if a["stage"]:
                    stages.append({"id": item["id"], "turn_kind": turn.get("kind"), "stage": stage_name(a["stage"]),
                                   "seconds": (b["t"] - a["t"]) / 1000})
    calls, turns, stages = pd.DataFrame(calls), pd.DataFrame(turns), pd.DataFrame(stages)
    RESULTS.mkdir(exist_ok=True)
    calls.to_csv(RESULTS / "efficiency_calls.csv", index=False)
    turns.to_csv(RESULTS / "efficiency_turns.csv", index=False)
    stages.to_csv(RESULTS / "efficiency_stages.csv", index=False)

    return calls, turns, stages


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "r10")
