import json
import sys

import pandas as pd

from runlog import ROOT, load_items, route_of

RESULTS = ROOT / "results"


def run(main_run="r10", typo_run="r11"):
    original = {rec["item"]["id"]: route_of(rec) for rec in load_items(main_run)}
    rows = []
    for batch in sorted((ROOT / "runs" / typo_run / "items").glob("batch_*/turn.json")):
        for x in json.loads(batch.read_text(encoding="utf-8")):
            o = original.get(x["item_id"])
            r = x.get("route") or {}
            if not o:
                continue
            rows.append({"id": x["item_id"], "kind": x["kind"], "typo_question": x["question"],
                         "orig_intent": o["intent"], "typo_intent": r.get("intent"),
                         "orig_depth": o["depth"], "typo_depth": r.get("depth"),
                         "true_intent": x["route_intent"], "true_depth": x["route_depth"]})
    d = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    d.to_csv(RESULTS / "routing_typos_per_item.csv", index=False)
    s = [{"metric": "items", "value": len(d)},
         {"metric": "intent_changed", "value": (d.orig_intent != d.typo_intent).mean()},
         {"metric": "depth_changed", "value": (d.orig_depth != d.typo_depth).mean()},
         {"metric": "intent_accuracy_original", "value": (d.orig_intent == d.true_intent).mean()},
         {"metric": "intent_accuracy_typo", "value": (d.typo_intent == d.true_intent).mean()}]
    pd.DataFrame(s).round(4).to_csv(RESULTS / "routing_typos.csv", index=False)
    return d


if __name__ == "__main__":
    run(*(sys.argv[1:3] if len(sys.argv) > 2 else ["r10", "r11"]))
    print(pd.read_csv(RESULTS / "routing_typos.csv").to_string(index=False))
