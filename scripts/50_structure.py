import json
import re
import sys
from collections import Counter

import numpy as np
import pandas as pd

from runlog import ROOT, load_items, parse_json

RESULTS = ROOT / "results"
REQUIRED = {"router": ["intent"], "designer": ["sections"], "quiz": [], "review": [], "chart_check": []}


def json_calls(items):
    rows = []
    for rec in items:
        calls = rec["calls"]
        i = 0
        while i < len(calls):
            c = calls[i]
            j = c.get("json")
            if j and j.get("attempt") == 1:
                retry = calls[i + 1] if i + 1 < len(calls) and (calls[i + 1].get("json") or {}).get("attempt") == 2 else None
                out1 = parse_json(c.get("output"))
                keys = REQUIRED.get(c["agent"], [])
                strict = out1 is not None and all(k in out1 for k in keys)
                ok1 = bool(j.get("parsed")) and (out1 is None or all(k in out1 for k in keys))
                ok2 = ok1 or bool(retry and (retry.get("json") or {}).get("parsed"))
                rows.append({"id": rec["item"]["id"], "agent": c["agent"], "as_written": strict, "first_try": ok1,
                             "after_retry": ok2, "retried": retry is not None})
                i += 2 if retry else 1
            else:
                i += 1
    return pd.DataFrame(rows)


def candidate_ids(prompt, block):
    m = re.search(block + r"[^\n]*\n(.*?)(\n\n|$)", prompt, re.S)
    if not m:
        return set()
    return set(re.findall(r"^- gameId: ([\w-]+)", m.group(1), re.M)) | set(re.findall(r"^- (p\d+):", m.group(1), re.M))


def plan_rows(items):
    rows = []
    for rec in items:
        for c in rec["calls"]:
            if c["agent"] != "designer":
                continue
            plan = parse_json(c.get("output"))
            if not plan:
                continue
            prompt = c["messages"][1]["content"]
            acts, pics = candidate_ids(prompt, "ACTIVITIES"), candidate_ids(prompt, "PICTURE LIBRARY")
            subs = [s for sec in plan.get("sections", []) for s in sec.get("subsections", [])]
            used_acts = [s.get("gameId") for s in subs if s.get("gameId")]
            used_pics = [s.get("picture") for s in subs if s.get("picture")]
            rows.append({"id": rec["item"]["id"], "sections": len(plan.get("sections", [])), "subsections": len(subs),
                         "visuals": sum(1 for s in subs if s.get("visual")),
                         "activity_refs": len(used_acts), "activity_refs_valid": sum(a in acts for a in used_acts),
                         "picture_refs": len(used_pics), "picture_refs_valid": sum(p in pics for p in used_pics)})
            break
    return pd.DataFrame(rows)


def chart_rows(items):
    rows = []
    for rec in items:
        turn = rec.get("turn") or {}
        delivered = sum(1 for s in turn.get("sections") or [] for sub in s.get("subsections") or []
                        if (sub.get("result") or {}).get("kind") == "chart")
        charts, cur = [], None
        for c in rec["calls"]:
            if c["agent"] != "chart":
                continue
            user = c["messages"][1]["content"]
            if not user.startswith("The chart should show:"):
                cur = {"draw_retries": 0, "data_repairs": 0}
                charts.append(cur)
            elif cur is not None:
                if "failed while drawing" in user or "That code failed" in user:
                    cur["draw_retries"] += 1
                elif "data is wrong" in user:
                    cur["data_repairs"] += 1
        for k, ch in enumerate(charts):
            rows.append({"id": rec["item"]["id"], "chart": k, "drew_first_try": ch["draw_retries"] == 0,
                         "data_ok_first_try": ch["data_repairs"] == 0, **ch})
        if charts:
            for r in rows[-len(charts):]:
                r["item_charts_planned"] = len(charts)
                r["item_charts_delivered"] = delivered
    return pd.DataFrame(rows)


def quiz_rows(items):
    rows = []
    for rec in items:
        turn = rec.get("turn") or {}
        if turn.get("kind") != "lesson":
            continue
        sec_text = {}
        for i, s in enumerate(turn.get("sections") or []):
            sec_text[i] = "\n\n".join(sub.get("content") or "" for sub in s.get("subsections") or [])
            for q in (s.get("quiz") or {}).get("items", []):
                rows.append({"id": rec["item"]["id"], "scope": "section", "context": sec_text[i], **q})
        whole = "\n\n".join(sec_text.values())
        for q in (turn.get("finalQuiz") or {}).get("items", []):
            rows.append({"id": rec["item"]["id"], "scope": "final", "context": whole, **q})
    d = pd.DataFrame(rows)
    if not len(d):
        return d

    def form(r):
        opts = r.get("options") or []
        a = r.get("answer")
        return (bool(str(r.get("question", "")).strip()) and len(opts) == 4 and isinstance(a, int) and 0 <= a < len(opts)
                and len({str(o).strip().lower() for o in opts}) == len(opts))
    d["well_formed"] = d.apply(form, axis=1)
    d["n_options"] = d.options.apply(lambda o: len(o or []))
    d["correct_is_longest"] = d.apply(lambda r: r.well_formed and len(str(r.options[r.answer])) == max(len(str(o)) for o in r.options), axis=1)
    return d


def run(run_name="r10", check_support=True):
    RESULTS.mkdir(exist_ok=True)
    items = load_items(run_name)

    j = json_calls(items)
    p = plan_rows(items)
    out = []
    for agent, g in [("all", j), *j.groupby("agent")]:
        out.append({"group": agent, "metric": "json_as_written", "value": g.as_written.mean(), "n": len(g)})
        out.append({"group": agent, "metric": "json_first_try", "value": g.first_try.mean(), "n": len(g)})
        out.append({"group": agent, "metric": "json_after_retry", "value": g.after_retry.mean(), "n": len(g)})
        out.append({"group": agent, "metric": "retry_rate", "value": g.retried.mean(), "n": len(g)})
    if len(p):
        out.append({"group": "designer", "metric": "activity_ids_valid", "value": p.activity_refs_valid.sum() / max(p.activity_refs.sum(), 1), "n": int(p.activity_refs.sum())})
        out.append({"group": "designer", "metric": "picture_ids_valid", "value": p.picture_refs_valid.sum() / max(p.picture_refs.sum(), 1), "n": int(p.picture_refs.sum())})
        for m in ["sections", "subsections", "visuals"]:
            out.append({"group": "designer", "metric": f"{m}_per_plan_mean", "value": p[m].mean(), "n": len(p)})
    pd.DataFrame(out).round(4).to_csv(RESULTS / "structured_output.csv", index=False)

    c = chart_rows(items)
    if len(c):
        c.to_csv(RESULTS / "charts_per_chart.csv", index=False)
        per_item = c.groupby("id").first()
        s = [{"metric": "charts_attempted", "value": len(c)},
             {"metric": "drew_first_try", "value": c.drew_first_try.mean()},
             {"metric": "data_ok_first_try", "value": c.data_ok_first_try.mean()},
             {"metric": "mean_data_repairs", "value": c.data_repairs.mean()},
             {"metric": "delivered_rate", "value": per_item.item_charts_delivered.sum() / per_item.item_charts_planned.sum()}]
        pd.DataFrame(s).round(4).to_csv(RESULTS / "charts.csv", index=False)

    q = quiz_rows(items)
    if len(q):
        if check_support:
            from minicheck_port import MiniCheck
            model = MiniCheck()
            ok = q[q.well_formed]
            claims = [f"{r.question} {r.options[r.answer]}" for r in ok.itertuples()]
            q.loc[ok.index, "answer_supported"] = model.score(ok.context.tolist(), claims)
        q.drop(columns=["context"]).to_json(RESULTS / "quizzes_per_item.json", orient="records", indent=1)
        s = [{"metric": "items", "value": len(q)}, {"metric": "well_formed", "value": q.well_formed.mean()},
             {"metric": "correct_is_longest", "value": q[q.well_formed].correct_is_longest.mean()},
             {"metric": "chance_longest", "value": float(np.mean(1 / q[q.well_formed].n_options))}]
        if "answer_supported" in q:
            s.append({"metric": "answer_supported_mean", "value": q.answer_supported.mean()})
            s.append({"metric": "answer_supported_over_0.5", "value": (q.answer_supported > 0.5).mean()})
        pd.DataFrame(s).round(4).to_csv(RESULTS / "quizzes.csv", index=False)
    return j, p, c, q


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else "r10", check_support="--no-support" not in sys.argv)
    for f in ["structured_output", "charts", "quizzes"]:
        try:
            print(f, "\n", pd.read_csv(RESULTS / f"{f}.csv").to_string(index=False))
        except FileNotFoundError:
            pass
