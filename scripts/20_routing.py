import sys

import numpy as np
import pandas as pd

from runlog import ROOT, load_items, route_of

RESULTS = ROOT / "results"
CLASSES = ["water_question", "followup", "off_topic", "chat"]
BOOT, SEED = 2000, 2026


def run(run_name="r10"):
    rows = []
    excluded = []
    for rec in load_items(run_name):
        item = rec["item"]
        if item.get("memory_topic") and not rec.get("memory_given"):
            excluded.append(item["id"])
            continue
        r = route_of(rec)
        rows.append({"id": item["id"], "kind": item["kind"], "source": item["source"],
                     "true_intent": item["route_intent"], "pred_intent": r["intent"],
                     "true_depth": item["route_depth"], "pred_depth": r["depth"],
                     "router_valid_json": r["valid"], "router_ms": round(r["router_ms"])})
    d = pd.DataFrame(rows)
    d["intent_ok"] = d.true_intent == d.pred_intent
    d["depth_ok"] = np.where(d.true_depth.notna(), d.true_depth == d.pred_depth, np.nan)
    RESULTS.mkdir(exist_ok=True)
    d.to_csv(RESULTS / "routing_per_item.csv", index=False)

    conf = pd.crosstab(pd.Categorical(d.true_intent, CLASSES), pd.Categorical(d.pred_intent, CLASSES),
                       rownames=["true"], colnames=["predicted"], dropna=False)
    conf.to_csv(RESULTS / "routing_confusion.csv")

    metrics = []
    add = lambda group, name, value, n: metrics.append({"group": group, "metric": name, "value": round(float(value), 4), "n": int(n)})
    f1s = []
    for c in CLASSES:
        tp = ((d.true_intent == c) & (d.pred_intent == c)).sum()
        p = tp / max((d.pred_intent == c).sum(), 1)
        r = tp / max((d.true_intent == c).sum(), 1)
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        if (d.true_intent == c).sum():
            f1s.append(f1)
        add(c, "precision", p, (d.pred_intent == c).sum())
        add(c, "recall", r, (d.true_intent == c).sum())
        add(c, "f1", f1, (d.true_intent == c).sum())
    add("all", "intent_accuracy", d.intent_ok.mean(), len(d))
    add("all", "intent_macro_f1", np.mean(f1s), len(d))
    add("all", "out_of_scope_recall", d[d.true_intent == "off_topic"].intent_ok.mean(), (d.true_intent == "off_topic").sum())
    dd = d[d.true_depth.notna()]
    add("all", "depth_accuracy", dd.depth_ok.mean(), len(dd))
    for depth in ["answer", "lesson"]:
        x = dd[dd.true_depth == depth]
        add(depth, "depth_recall", x.depth_ok.mean(), len(x))
    add("all", "router_valid_json", d.router_valid_json.mean(), len(d))
    add("all", "router_ms_median", d.router_ms.median(), len(d))
    add("all", "excluded_no_lesson", len(excluded), len(excluded))
    for kind, x in d.groupby("kind"):
        add(kind, "intent_accuracy", x.intent_ok.mean(), len(x))
    pd.DataFrame(metrics).to_csv(RESULTS / "routing.csv", index=False)
    return d, conf, pd.DataFrame(metrics)


if __name__ == "__main__":
    d, conf, m = run(sys.argv[1] if len(sys.argv) > 1 else "r10")
    print(conf)
    print(m[m.group == "all"])
