"""Make the website's link preview image (what shows when the link is shared).

Usage:
    python scripts/make_site_preview.py data/qwen2.5-3b-instruct_n14042_seed0

Reads the frozen results (results/<run name>/probe_best.csv and
probe_layers.csv) and figures/layers.png, so the numbers are never typed in.

Saves docs/preview.png (1200 x 630 pixels, the usual size for link previews)
"""
import os, sys
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # save to file, no window needed
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

ROOT = Path(__file__).resolve().parent.parent
# Same argument as the other scripts. Only the run name (the last part of the
# path) is used, so data/<run> and results/<run> both work.
run = os.path.basename(sys.argv[1].rstrip("/"))
RES = ROOT / "results" / run

best = pd.read_csv(RES / "probe_best.csv")
probe = best.loc[best.stage == 3, "auroc"].iloc[0]
conf = pd.read_csv(RES / "probe_layers.csv").baseline_confidence.iloc[0]

TEXT, MUTED, ACCENT = "#1b1f24", "#5b6470", "#2b6cb0"  # same colors as docs/style.css

# 12 x 6.3 inches at 100 dpi = 1200 x 630 pixels
fig = plt.figure(figsize=(12, 6.3), dpi=100, facecolor="white")

# Left: the question and the result
fig.text(0.05, 0.86, "Can we tell when an AI's\nanswer is wrong by reading\nits hidden states?",
         fontsize=26, fontweight="bold", color=TEXT, va="top", linespacing=1.2)
# The two numbers, one per row, each with its label
fig.text(0.05, 0.44, f"{probe:.3f}", fontsize=34, fontweight="bold", color=ACCENT, va="center")
fig.text(0.20, 0.44, "a probe on the hidden states", fontsize=16, color=TEXT, va="center")
fig.text(0.05, 0.32, f"{conf:.3f}", fontsize=34, fontweight="bold", color=TEXT, va="center")
fig.text(0.20, 0.32, "the model's own confidence", fontsize=16, color=TEXT, va="center")
fig.text(0.05, 0.20, "AUROC on 2,809 MMLU test questions, Qwen2.5-3B-Instruct", fontsize=12.5, color=MUTED)
fig.text(0.05, 0.07, "abjohnkang.github.io/llm-error-probes  ·  A DAIS Club research project", fontsize=14, color=TEXT)

# Right: the layer sweep figure, as a thumbnail
ax = fig.add_axes([0.54, 0.14, 0.44, 0.72])
ax.imshow(mpimg.imread(ROOT / "figures" / "layers.png"))
ax.axis("off")

out = ROOT / "docs" / "preview.png"
fig.savefig(out, dpi=100, facecolor="white")
plt.close(fig)
print("saved", out.relative_to(ROOT))
