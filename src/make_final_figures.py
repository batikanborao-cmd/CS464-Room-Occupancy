"""Figures for the final report and slides, from results/final_results.json."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import FIG_DIR, RES_DIR

R = json.loads((RES_DIR / "final_results.json").read_text(encoding="utf-8"))
M = ["LR", "RF", "XGB", "MLP"]
NAMES = {"LR": "Logistic Regression", "RF": "Random Forest", "XGB": "XGBoost", "MLP": "MLP"}
COL = {"LR": "#4C72B0", "RF": "#55A868", "XGB": "#C44E52", "MLP": "#8172B2"}
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG_DIR / name, dpi=200)
    plt.close(fig)


# 1. validation vs test macro-F1 of the tuned models (mean +- std over seeds)
fig, ax = plt.subplots(figsize=(7.5, 4))
x = np.arange(len(M))
for i, (split, hatch) in enumerate((("val", "//"), ("test", ""))):
    mean = [R["final"][f"{m}_tuned"][split]["mean"] for m in M]
    sd = [R["final"][f"{m}_tuned"][split]["std"] for m in M]
    b = ax.bar(x + (i - 0.5) * 0.38, mean, 0.38, yerr=sd, capsize=3, color=[COL[m] for m in M],
               alpha=0.55 if split == "val" else 1, hatch=hatch, edgecolor="white")
    for xi, v, e in zip(x + (i - 0.5) * 0.38, mean, sd):
        ax.text(xi, v + e + 0.02, f"{v:.3f}", ha="center", fontsize=9)
ax.set_xticks(x, [NAMES[m] for m in M])
ax.set_ylim(0, 1.1)
ax.set_ylabel("Macro-F1")
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc="grey", alpha=0.55, hatch="//"), plt.Rectangle((0, 0), 1, 1, fc="grey")],
          labels=["Validation (10 and 11 Jan, classes 0/2/3)", "Test (23 Dec, all classes)"], loc="lower right", fontsize=9)
ax.set_title("Tuned models: validation vs. test")
save(fig, "final_val_test.png")

# 2. noise robustness
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for ax, split, title in ((axes[0], "val", "Validation (classes 0/2/3)"), (axes[1], "test", "Test (all classes)")):
    for m in M:
        lv = sorted(R["noise"][m], key=float)
        ax.plot([float(l) for l in lv], [R["noise"][m][l][split] for l in lv], "o-", color=COL[m], label=NAMES[m])
    ax.set_title(title)
    ax.set_xlabel("Noise std (× training std of each feature)")
axes[0].set_ylabel("Macro-F1")
axes[1].legend(fontsize=9)
save(fig, "final_noise.png")

# 3. missing sensors on the test day
G = list(R["missing"]["LR"])
fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), sharey=True)
for ax, m in zip(axes, M):
    w = 0.27
    for i, (s, lab, c) in enumerate((("mean", "Mean imputation", "#999999"), ("knn", "kNN imputation", "#4C72B0"),
                                     ("retrain", "Retrained without sensor", "#55A868"))):
        ax.bar(np.arange(len(G)) + (i - 1) * w, [R["missing"][m][g][f"test_{s}"] for g in G], w, color=c, label=lab)
    ax.axhline(R["final"][f"{m}_tuned"]["test"]["mean"], color="black", lw=1, ls="--")
    ax.set_xticks(np.arange(len(G)), [g.replace("Temperature", "Temp") for g in G], rotation=30)
    ax.set_title(NAMES[m])
axes[0].set_ylabel("Test macro-F1")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h + [plt.Line2D([0], [0], color="black", ls="--")], l + ["No sensor missing"], loc="lower center", ncol=4,
           fontsize=10, frameon=False)
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig(FIG_DIR / "final_missing.png", dpi=200)
plt.close(fig)

# 4. confusion matrices on the test day
fig, axes = plt.subplots(1, 4, figsize=(13, 3.4))
for ax, m in zip(axes, M):
    cm = np.array(R["final"][f"{m}_tuned"]["test_confusion"])
    norm = cm / cm.sum(1, keepdims=True)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=9, color="white" if norm[i, j] > 0.6 else "black")
    ax.set_xticks(range(4)); ax.set_yticks(range(4))
    ax.set_xlabel("Predicted"); ax.set_title(NAMES[m])
axes[0].set_ylabel("True")
save(fig, "final_confusion_test.png")

# 5. validation confusion matrices
fig, axes = plt.subplots(1, 4, figsize=(13, 3.4))
for ax, m in zip(axes, M):
    cm = np.array(R["final"][f"{m}_tuned"]["val_confusion"])[[0, 2, 3]][:, [0, 1, 2, 3]]
    rs = cm.sum(1, keepdims=True)
    norm = cm / np.where(rs == 0, 1, rs)
    ax.imshow(norm, cmap="Oranges", vmin=0, vmax=1)
    for i in range(3):
        for j in range(4):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=9, color="white" if norm[i, j] > 0.6 else "black")
    ax.set_xticks(range(4)); ax.set_yticks(range(3), [0, 2, 3])
    ax.set_xlabel("Predicted"); ax.set_title(NAMES[m])
axes[0].set_ylabel("True")
save(fig, "final_confusion_val.png")

# 6. leave-one-day-out
days = ["2017/12/22", "2017/12/23", "2018/01/10"]
fig, ax = plt.subplots(figsize=(7.5, 3.8))
for i, m in enumerate(M):
    ax.bar(np.arange(3) + (i - 1.5) * 0.2, [R["lodo"][m][d] for d in days], 0.2, color=COL[m], label=NAMES[m])
ax.set_xticks(range(3), ["22 Dec 2017", "23 Dec 2017", "10 Jan 2018"])
ax.set_xlabel("Held-out day"); ax.set_ylabel("Macro-F1"); ax.set_ylim(0, 1.05)
ax.legend(fontsize=9, ncol=2)
ax.set_title("Leave-one-day-out (diagnostic)")
save(fig, "final_lodo.png")

# 7. ablation heatmap (validation)
rows = list(R["ablation_val"]["LR"])
mat = np.array([[R["ablation_val"][m][r] for m in M] for r in rows])
fig, ax = plt.subplots(figsize=(6.5, 5.2))
ax.imshow(mat, cmap="RdYlGn", vmin=0.3, vmax=0.9, aspect="auto")
for i in range(len(rows)):
    for j in range(len(M)):
        ax.text(j, i, f"{mat[i, j]:.3f}", ha="center", va="center", fontsize=9)
ax.set_xticks(range(len(M)), [NAMES[m] for m in M], rotation=15)
ax.set_yticks(range(len(rows)), rows)
ax.set_title("Sensor ablation: validation macro-F1")
save(fig, "final_ablation.png")

# 8. efficiency
fig, ax = plt.subplots(figsize=(6.5, 3.8))
for m in M:
    e = R["efficiency"][m]
    ax.scatter(e["inference_us_per_sample"], R["final"][f"{m}_tuned"]["val"]["mean"], s=80, color=COL[m], label=NAMES[m])
ax.set_xscale("log")
ax.set_xlabel("Inference time per sample (µs, log scale)")
ax.set_ylabel("Validation macro-F1")
ax.legend(fontsize=9)
save(fig, "final_efficiency.png")
print("figures written")
