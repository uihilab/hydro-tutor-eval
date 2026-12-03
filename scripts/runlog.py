import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
INTENTS = {"chat", "off_topic", "water_question", "followup"}

AGENTS = [
    ("You are the router", "router"),
    ("You are the Instructional Designer", "designer"),
    ("You are the Content Specialist", "content"),
    ("You pick pictures", "picture_pick"),
    ("You write prompts for an image model", "picture_prompt"),
    ("You are the Chart Agent", "chart"),
    ("You help check charts", "chart_check"),
    ("You are the Quiz Agent", "quiz"),
    ("You are the Supervisor", "review"),
    ("You are the Narrator", "narrator"),
    ("You answer questions about hydrology", "chart_data"),
]


def agent_of(call):
    system = call["messages"][0]["content"] if call["messages"] and call["messages"][0]["role"] == "system" else ""
    return next((name for prefix, name in AGENTS if system.startswith(prefix)), "other")


def load_items(run):
    out = []
    for folder in sorted((RUNS / run / "items").iterdir()):
        turn_file = folder / "turn.json"
        if not turn_file.exists():
            continue
        rec = json.loads(turn_file.read_text(encoding="utf-8"))
        calls_file = folder / "calls.json"
        rec["calls"] = json.loads(calls_file.read_text(encoding="utf-8")) if calls_file.exists() else []
        for c in rec["calls"]:
            c["agent"] = agent_of(c)
        rec["folder"] = folder
        out.append(rec)
    return out


def parse_json(text):
    import re
    if text is None:
        return None
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.I)
    cand = m.group(1) if m else text
    i, j = cand.find("{"), cand.rfind("}")
    if i == -1 or j < i:
        return None
    try:
        return json.loads(cand[i:j + 1])
    except json.JSONDecodeError:
        return None


def route_of(rec):
    calls = [c for c in rec["calls"] if c["agent"] == "router"]
    out = None
    for c in calls:
        out = parse_json(c.get("output")) or out
    intent = out.get("intent") if out and out.get("intent") in INTENTS else "water_question"
    if intent == "followup" and not rec.get("memory_given"):
        intent = "water_question"
    depth = "lesson" if out and out.get("depth") == "lesson" else "answer"
    return {"intent": intent, "depth": depth, "valid": out is not None and out.get("intent") in INTENTS,
            "router_ms": sum(c["ms"] for c in calls)}
