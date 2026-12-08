"""Layer sweep: at which layer does the wrong-answer signal appear?

Usage:
    python scripts/plot_layers.py data/qwen2.5-3b-instruct_n14042_seed0

Reads results/<run name>/ (already computed by src/probe.py, no new experiment):
    probe_layers.csv  test AUROC + 95% CI for every stage x layer
    probe_best.csv    the layer chosen on VALIDATION for each stage

Draws one line per stage (AUROC with a CI band), a dashed line for the
model's own confidence, and a dot on the layer chosen on validation.
The dot is NOT the test maximum on purpose: choosing a layer by its test
score would be peeking at the test set.

Saves figures/layers.png
"""
import os, sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # save to file, no window needed
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# 1. Load the saved results
# Paths are relative to the repo root, so the script works from any folder.
# Same argument as the other scripts. Only the run name (the last part of the
# path) is used, so data/<run> and results/<run> both work.
# ---------------------------------------------------------------------------
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
run = os.path.basename(sys.argv[1].rstrip("/"))
folder = os.path.join(ROOT, "results", run)

layers = pd.read_csv(os.path.join(folder, "probe_layers.csv"))
best = pd.read_csv(os.path.join(folder, "probe_best.csv"))
confidence = layers.baseline_confidence.iloc[0]  # same value on every row

# ---------------------------------------------------------------------------
# 2. Plot: one line + CI band per stage
# ---------------------------------------------------------------------------
# Stage names: same wording as the bar charts (scripts/plot_bars.py), so the
# slides use one name for each stage.
STAGES = {
    1: ("Stage 1: question only", "#E69F00"),
    2: ("Stage 2: + options", "#0072B2"),
    3: ("Stage 3: + model's answer", "#009E73"),
}

fig, ax = plt.subplots(figsize=(9, 5.2))

for stage, (label, color) in STAGES.items():
    d = layers[layers.stage == stage].sort_values("layer")
    ax.plot(d.layer, d.auroc, color=color, lw=2, label=label)
    ax.fill_between(d.layer, d.ci_low, d.ci_high, color=color, alpha=0.18, lw=0)

    # Layer chosen on validation (read from probe_best.csv, not typed in)
    chosen = int(best.loc[best.stage == stage, "layer"].iloc[0])
    auc = d.loc[d.layer == chosen, "auroc"].iloc[0]
    ax.scatter(chosen, auc, s=70, color=color, edgecolor="white", linewidth=1.5, zorder=5)
    ax.annotate(f"L{chosen}", (chosen, auc), xytext=(0, 9), textcoords="offset points",
                ha="center", fontsize=9, fontweight="bold")  # text in black; the dot carries the color

# Model's own confidence: the baseline to beat
ax.axhline(confidence, color="#555555", ls="--", lw=1.3,
           label=f"Confidence baseline ({confidence:.3f})")
# Random guessing
ax.axhline(0.5, color="#BBBBBB", ls=":", lw=1)

# ---------------------------------------------------------------------------
# 3. Labels and save
# ---------------------------------------------------------------------------
ax.set_xlim(-0.5, layers.layer.max() + 1)  # room for the dot on the last layer
ax.set_xticks(range(0, layers.layer.max() + 1, 4))
ax.set_xlabel("Layer (0 = embedding)")
ax.set_ylabel("Test AUROC (wrong-answer detection)")
ax.set_title("Which layer knows the answer will be wrong?")
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", alpha=0.25)
ax.legend(loc="lower right", frameon=False, fontsize=9)
fig.text(0.01, 0.01, "Shaded: 95% bootstrap CI.  Dots: layer chosen on validation.",
         fontsize=8, color="#666666")

out = os.path.join(ROOT, "figures")
os.makedirs(out, exist_ok=True)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(os.path.join(out, "layers.png"), dpi=200)
print(f"saved {os.path.relpath(os.path.join(out, 'layers.png'), ROOT)}")

# Quick check of the expected pattern
for stage in STAGES:
    d = layers[layers.stage == stage]
    chosen = int(best.loc[best.stage == stage, "layer"].iloc[0])
    print(f"stage {stage}: layer0 AUROC {d.loc[d.layer == 0, 'auroc'].iloc[0]:.3f}  "
          f"chosen (val) L{chosen}  test max L{int(d.loc[d.auroc.idxmax(), 'layer'])}")
