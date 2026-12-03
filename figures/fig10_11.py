import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

import json

import pandas as pd

from paths import OUT, RES

BLUE, GRAY, INK, GRID = "#156082", "#BFBFBF", "#000000", "#D9D9D9"
W, H = 3.3, 2.1
AX_BOTTOM, AX_TOP = 0.42, 0.03
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "axes.edgecolor": "#7F7F7F", "axes.linewidth": 0.6, "xtick.major.size": 0, "ytick.major.size": 0,
})


def chart(name, labels, values, label_width, xlabel, pct=False, err=None, colors=None, xmax=1.12):
    fig = plt.figure(figsize=(W, H))
    right = 0.08
    ax = fig.add_axes([label_width / W, AX_BOTTOM / H, (W - label_width - right) / W, (H - AX_BOTTOM - AX_TOP) / H])
    y = np.arange(len(values))[::-1]
    xerr = None if err is None else np.array(err)
    ax.barh(y, values, height=0.6, color=colors or BLUE, xerr=xerr,
            error_kw={"elinewidth": 0.7, "capsize": 2, "ecolor": INK})
    ends = np.array(values) + (xerr[1] if xerr is not None else 0)
    for yy, v, hi in zip(y, values, ends):
        ax.text(hi + 0.015, yy, f"{v:.1%}" if pct else f"{v:.2f}", va="center", fontsize=7.5)
    ax.set_yticks(y, labels)
    ax.set_xlim(0, xmax)
    ax.set_ylim(-0.6, len(values) - 0.4)
    ticks = [0, 0.25, 0.5, 0.75, 1.0] if pct else [0, 0.2, 0.4, 0.6, 0.8, 1.0]
    ax.set_xticks(ticks)
    if pct:
        ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    fig.savefig(OUT / f"{name}.png", dpi=300)
    plt.close(fig)
    print("wrote", name)


e8 = pd.read_csv(RES / "charts.csv").set_index("metric")["value"]
e11 = pd.read_csv(RES / "quizzes.csv").set_index("metric")["value"]
items = json.loads((RES / "quizzes_per_item.json").read_text(encoding="utf-8"))


def longest_by_30(q):
    L = [len(o) for o in q["options"]]
    right, others = L[q["answer"]], [l for i, l in enumerate(L) if i != q["answer"]]
    return right == max(L) and right > 1.3 * sum(others) / len(others)


e9 = pd.read_csv(RES / "pictures.csv")
val = lambda m: float(e9[(e9.group == "generated") & (e9.metric == m)].value.iloc[0])
vlm = pd.read_csv(RES / "pictures_vlm.csv")
vrow = lambda m: vlm[(vlm.group == "all") & (vlm.metric == m)].iloc[0]

chart("fig10_left", ["Rendered on\nfirst attempt", "Passed data check\non first attempt", "Delivered\nin response"],
      [e8["drew_first_try"], e8["data_ok_first_try"], e8["delivered_rate"]], 1.05,
      f"Share of {int(e8['charts_attempted'])} planned charts", pct=True, xmax=1.25)
chart("fig10_right", ["Structurally valid", "Answer supported\nby lesson text", "Correct option\nis longest",
                      "Correct option longest\nby more than 30%", "Chance (longest\nof four options)"],
      [e11["well_formed"], e11["answer_supported_over_0.5"], e11["correct_is_longest"],
       sum(map(longest_by_30, items)) / len(items), e11["chance_longest"]], 1.05,
      f"Share of {int(e11['items'])} quiz items", pct=True, xmax=1.25, colors=[BLUE, BLUE, BLUE, BLUE, GRAY])

chart("fig11_left", ["Exact label match", "Character similarity"], [val("label_exact"), val("label_ned_score")], 1.05,
      f"OCR score ({int(val('labels_requested'))} requested labels)")
ratings = [(vrow(m), label) for m, label in [("relevance", "Shows requested\ncontent"),
           ("labels_placed", "Labels present,\nlegible and placed"), ("helps_question", "Helps answer\nthe question"),
           ("garbled_text", "Contains\ngarbled text")]]
mu = np.array([r["mean"] for r, _ in ratings])
chart("fig11_right", [l for _, l in ratings], list(mu), 1.05, "Mean vision-model rating (yes = 1, partly = 0.5)",
      err=[mu - [r["ci_low"] for r, _ in ratings], [r["ci_high"] for r, _ in ratings] - mu], colors=[BLUE, BLUE, BLUE, GRAY])
