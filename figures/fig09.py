import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from paths import OUT, RES
BLUE, GRAY, INK, GRID = "#156082", "#BFBFBF", "#000000", "#D9D9D9"
W, H, AX_BOTTOM, AX_TOP, RIGHT = 3.3, 2.1, 0.42, 0.03, 0.08
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "axes.edgecolor": "#7F7F7F", "axes.linewidth": 0.6, "xtick.major.size": 0, "ytick.major.size": 0,
})


def canvas(label_width):
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([label_width / W, AX_BOTTOM / H, (W - label_width - RIGHT) / W, (H - AX_BOTTOM - AX_TOP) / H])
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    return fig, ax


import pandas as pd

rng = np.random.default_rng(0)


def boot(v, n=2000):
    v = np.asarray(pd.Series(v).dropna())
    b = [rng.choice(v, len(v)).mean() for _ in range(n)]
    return v.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


ans = pd.read_csv(RES / "answer_quality_per_item.csv")
ans = ans[ans.outcome == "answered"]
les = pd.read_csv(RES / "lesson_quality_per_item.csv")
les = les[les.outcome == "answered"].copy()
les["kind"] = np.where(les.hydrollm_id.str.contains("book"), "book", "article")
allq = pd.concat([ans[["kind", "similarity", "similarity_floor"]], les[["kind", "similarity", "similarity_floor"]]])
GROUPS, own, diff = [], [], []
for kind, name in (("book", "textbook"), ("article", "article")):
    d = allq[allq.kind == kind]
    GROUPS.append(f"HydroLLM\n{name}\n(n = {len(d)})")
    own.append(boot(d.similarity))
    diff.append(boot(d.similarity_floor))
SERIES = [("Own reference answer", BLUE, own), ("Reference of a different question", GRAY, diff)]
for label, _, vals in SERIES:
    print(label, [tuple(round(x, 3) for x in v) for v in vals])
fig, ax = canvas(0.75)
y = np.array([1.0, 0.0])
hgt = 0.34
for k, (label, color, vals) in enumerate(SERIES):
    mu = np.array([v[0] for v in vals])
    err = [mu - [v[1] for v in vals], [v[2] for v in vals] - mu]
    yy = y + (0.5 - k) * hgt
    ax.barh(yy, mu, hgt, color=color, label=label, xerr=err, error_kw={"elinewidth": 0.7, "capsize": 2, "ecolor": INK})
    for y0, v, hi in zip(yy, mu, mu + np.array(err[1])):
        ax.text(hi + 0.015, y0, f"{v:.2f}", va="center", fontsize=7.5)
ax.set_yticks(y, GROUPS)
ax.set_xlim(0, 1.0)
ax.set_ylim(-1.15, 1.5)
ax.set_xlabel("Semantic similarity (cosine)")
ax.legend(loc="lower right", frameon=True, framealpha=1, edgecolor=GRAY, handlelength=1.2, fontsize=7)
fig.savefig(OUT / "fig09_left.png", dpi=300)
plt.close(fig)

fig, ax = canvas(0.95)
e5 = pd.read_csv(RES / "retrieval_effect.csv")
row = e5[(e5.metric == "grounded") & (e5.kind == "all")].iloc[0]
vals = [row.with_retrieval, row.closed_book]
y = np.array([1, 0])
ax.barh(y, vals, height=0.55, color=BLUE)
for yy, v in zip(y, vals):
    ax.text(v + 0.012, yy, f"{v:.1%}", va="center", fontsize=7.5)
ax.set_yticks(y, ["With retrieved\npassages", "Without retrieved\npassages"])
ax.set_xlim(0, 0.86)
ax.set_ylim(-0.6, 1.6)
ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8])
ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
ax.set_xlabel(f"Supported sentences (n = {int(row.n)} paired questions)")
fig.savefig(OUT / "fig09_right.png", dpi=300)
plt.close(fig)
print("wrote fig09_left.png, fig09_right.png")
