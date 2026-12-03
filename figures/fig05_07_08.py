import json
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from paths import OUT, RES

BLUE = "#156082"
LIGHT = "#8CB5C9"
GRAY = "#BFBFBF"
DARK = "#404040"
INK = "#000000"
GRID = "#D9D9D9"
W, H = 3.4, 2.5

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5,
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": "#7F7F7F", "axes.linewidth": 0.6,
    "xtick.color": INK, "ytick.color": INK, "xtick.major.size": 0, "ytick.major.size": 0,
    "xtick.major.pad": 4, "ytick.major.pad": 4,
    "legend.frameon": False, "patch.linewidth": 0, "figure.facecolor": "white", "axes.facecolor": "white",
})


def new(w=W, h=H):
    fig, ax = plt.subplots(figsize=(w, h))
    return fig, ax


def grid(ax, axis):
    ax.grid(axis=axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def hbars(ax, labels, values, fmt, color=BLUE, xmax=None, err=None, xlabel=None, ylabel=None):
    y = np.arange(len(values))[::-1]
    xerr = None if err is None else np.array(err)
    ax.barh(y, values, height=0.6, color=color, xerr=xerr, error_kw={"elinewidth": 0.7, "capsize": 2, "ecolor": INK})
    top = max(values) if xmax is None else xmax
    for yy, v, hi in zip(y, values, (np.array(values) + (xerr[1] if xerr is not None else 0))):
        ax.text(hi + top * 0.015, yy, fmt(v), va="center", fontsize=8.5)
    ax.set_yticks(y, labels)
    ax.set_xlim(0, xmax if xmax else max(values) * 1.25)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    grid(ax, "x")


def legend_above(ax, ncol):
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=ncol, handlelength=1.2, columnspacing=1.2)


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("wrote", name)


pct = lambda v: f"{v:.1%}"
dec2 = lambda v: f"{v:.2f}"
sec = lambda v: f"{v:.1f} s"

d = json.loads((RES / "image_speed.json").read_text(encoding="utf-8"))
web = d["qwen_int4_8step_webgpu"]
models = [("Ideogram 4, 20 steps\n(PyTorch, CUDA)", mean(d["ideogram4_nf4_20step_cuda"])),
          ("Qwen-Image 2.1, 40 steps\n(PyTorch, CUDA)", mean(d["qwen_nf4_40step_cuda"])),
          ("Qwen-Image 2.1, 8 steps\n(PyTorch, CUDA)", mean(d["qwen_nf4_8step_cuda"])),
          ("Qwen-Image 2.1, 8 steps\n(ONNX, WebGPU, browser)", mean(r["total_ms"] for r in web) / 1000)]
fig, ax = new(h=2.4)
hbars(ax, [m for m, _ in models], [s for _, s in models], sec, xmax=320, xlabel="Seconds per image")
save(fig, "fig05a_image_model_time")

stages = [("Text encoder\n(load and run)", ["text_encoder"]), ("Load denoising\ntransformer", ["transformer_load"]),
          ("Eight denoising\nsteps", ["prefix", "denoise"]), ("VAE decoder", ["vae"])]
fig, ax = new(h=2.4)
hbars(ax, [s for s, _ in stages], [mean(sum(r[k] for k in ks) for r in web) / 1000 for _, ks in stages], sec,
      xmax=55, xlabel="Seconds per image (mean of 5 images)")
save(fig, "fig05b_browser_image_stages")

conf = pd.read_csv(RES / "routing_confusion.csv", index_col=0)
order = ["water_question", "followup", "off_topic", "chat"]
names = ["Water question", "Follow-up", "Off-topic", "Chat"]
m = conf.reindex(index=order, columns=order).fillna(0).astype(int).values
share = m / m.sum(1, keepdims=True)
with plt.rc_context({"font.size": 11, "axes.labelsize": 12, "xtick.labelsize": 11, "ytick.labelsize": 11,
                     "axes.edgecolor": "#7F7F7F", "axes.linewidth": 1.0}):
    fig, ax = plt.subplots(figsize=(4.3, 3.9))
    ax.imshow(share, cmap=LinearSegmentedColormap.from_list("b", ["#FFFFFF", BLUE]), vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, m[i, j], ha="center", va="center", fontsize=12, color="white" if share[i, j] > 0.5 else "black")
    ax.set_xticks(range(4), names, rotation=30, ha="right")
    ax.set_yticks(range(4), names)
    ax.set_xlabel("Supervisor decision")
    ax.set_ylabel("True intent")
    ax.tick_params(length=0)
    fig.tight_layout()
    fig.savefig(OUT / "fig07_routing_confusion.png", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
print("wrote fig07_routing_confusion")

KINDS = {"heading": "Knowledge base: heading", "heading_question": "Knowledge base: phrased question",
         "body": "Knowledge base: body text", "book": "HydroLLM textbook", "article": "HydroLLM research article",
         "everyday": "Everyday request (CLINC150)", "out_of_scope": "Out-of-scope request (CLINC150)",
         "chat": "Conversation (CLINC150)", "science_not_water": "Other science (MMLU)",
         "water_words": "Water words, not hydrology", "lesson_request": "Lesson request",
         "followup_vague": "Vague follow-up", "followup_on_topic": "On-topic follow-up", "topic_switch": "Topic switch"}
per = pd.read_csv(RES / "routing_per_item.csv")
acc = per.groupby("kind").intent_ok.agg(["sum", "size"]).reindex([k for k in KINDS if k in set(per.kind)])
pd.DataFrame({"Message type": [KINDS[k] for k in acc.index], "n": acc["size"].astype(int),
              "Correct": acc["sum"].astype(int), "Accuracy (%)": (100 * acc["sum"] / acc["size"]).round(1)}
             ).to_csv(OUT / "table5_routing_by_type.csv", index=False)
print("wrote table5_routing_by_type.csv")

s = pd.read_csv(RES / "retrieval.csv")
VARIANTS = [("dense", "Dense", BLUE), ("hybrid", "RRF", LIGHT), ("bm25", "BM25", GRAY)]
METRICS = [("doc_hit@6_app", "Document\nHit@6"), ("chunk_hit@6_app", "Passage\nHit@6"),
           ("doc_mrr@10", "Document\nMRR@10"), ("chunk_mrr@10", "Passage\nMRR@10")]
fig, ax = new(w=3.4, h=3.0)
y = np.arange(len(METRICS))[::-1] * 1.0
hgt = 0.26
for k, (key, label, color) in enumerate(VARIANTS):
    dd = s[(s.group == "all") & (s.variant == key)].set_index("metric")
    mu = np.array([dd.loc[mm, "mean"] for mm, _ in METRICS])
    err = [mu - [dd.loc[mm, "ci_low"] for mm, _ in METRICS], [dd.loc[mm, "ci_high"] for mm, _ in METRICS] - mu]
    yy = y + (1 - k) * hgt
    ax.barh(yy, mu, hgt, color=color, label=label, xerr=err, error_kw={"elinewidth": 0.6, "capsize": 1.5, "ecolor": INK})
    for y0, v, hi in zip(yy, mu, mu + err[1]):
        ax.text(hi + 0.015, y0, f"{v:.2f}", va="center", fontsize=7.5)
ax.set_yticks(y, [l for _, l in METRICS])
ax.set_xlim(0, 1.12)
ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_xlabel("Score")
grid(ax, "x")
ax.legend(loc="lower right", ncol=1, handlelength=1.2, frameon=True, framealpha=1, edgecolor="#BFBFBF", fontsize=8)
save(fig, "fig08a_retrieval_methods")

curve = pd.read_csv(RES / "retrieval_k_curve.csv", index_col=0)
ks = sorted({int(i.split("@")[1]) for i in curve.index if i.startswith("doc_hit@")})
fig, ax = new(h=3.0)
for metric, label, color, mk, ls in [("doc_hit", "Document", BLUE, "o", "-"), ("chunk_hit", "Passage", "#7F7F7F", "s", "--")]:
    ax.plot(ks, [curve.loc[f"{metric}@{k}", "dense"] for k in ks], color=color, marker=mk, markersize=3.5, linewidth=1.3,
            linestyle=ls, label=label)
ax.set_xticks([1, 2, 4, 6, 8, 10, 15, 20])
ax.set_ylim(0, 1.05)
ax.set_xlabel("Retrieved passages (k)")
ax.set_ylabel("Hit@k")
grid(ax, "y")
ax.legend(loc="lower right", ncol=1, handlelength=2, frameon=True, framealpha=1, edgecolor="#BFBFBF", fontsize=8)
save(fig, "fig08b_retrieval_hit_at_k")

