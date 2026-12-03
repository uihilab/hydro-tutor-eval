from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "figures" / "output"
OUT.mkdir(parents=True, exist_ok=True)
