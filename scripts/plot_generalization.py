"""Heatmap for the slides: Experiment 4 (does the probe work on categories it never saw?).

Usage:
    python scripts/plot_generalization.py data/qwen2.5-3b-instruct_n14042_seed0

Reads results/<run name>/generalization.csv (made by src/generalization.py).
No model or hidden states needed.

Saves figures/generalization.png
"""
import os, sys
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parent.parent
# Same argument as the other scripts. Only the run name (the last part of the
# path) is used, so data/<run> and results/<run> both work.
run = os.path.basename(sys.argv[1].rstrip("/"))
RES = ROOT / "results" / run
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

df = pd.read_csv(RES / "generalization.csv")
# Category order comes from the CSV, so the plot uses the same order as the
# script (Humanities, Other, STEM, Social Sciences).
cats = list(df["tested_on"].unique())

# Rows of the picture, top to bottom: the 4 one-category probes (the grid),
# a gap, then two reference rows. Each entry: (trained_on value, row label, y).
rows = [(c, c, i) for i, c in enumerate(cats)]
rows += [("confidence", "Confidence\n(no probe)", 4.4),
         ("all categories", "Probe trained on\nall categories", 5.4)]

# Color = AUROC, one hue from light to dark. Only the lighter part of the blue
# scale is used, so black text stays readable on every cell.
cmap = LinearSegmentedColormap.from_list("light_blues", plt.cm.Blues([0.05, 0.6]))
norm = Normalize(vmin=df["auroc"].min(), vmax=df["auroc"].max())

fig, ax = plt.subplots(figsize=(11, 8))
for trained_on, _, y in rows:
    for x, tested_on in enumerate(cats):
        r = df[(df.trained_on == trained_on) & (df.tested_on == tested_on)].iloc[0]
        home = trained_on == tested_on
        ax.add_patch(Rectangle((x, y), 1, 1, facecolor=cmap(norm(r["auroc"])),
                               edgecolor="white", linewidth=2))
        if home:  # black outline, drawn on top so neighbors don't cover it
            ax.add_patch(Rectangle((x, y), 1, 1, fill=False, edgecolor="black",
                                   linewidth=2.5, zorder=3))
        ax.text(x + 0.5, y + 0.30, f"{r['auroc']:.3f}", ha="center", va="center",
                fontsize=13, fontweight="bold")
        ax.text(x + 0.5, y + 0.52, f"[{r['ci_low']:.3f}, {r['ci_high']:.3f}]",
                ha="center", va="center", fontsize=8.5)
        if home:
            note, clear = "home", False
        elif pd.notna(r["diff"]):
            short = "home" if r["compared_to"] == "home probe" else "conf"
            note = f"{r['diff']:+.3f} vs {short}"
            clear = r["diff_low"] > 0 or r["diff_high"] < 0  # whole CI on one side of 0
        else:
            note = None
        if note:
            ax.text(x + 0.5, y + 0.76, note, ha="center", va="center", fontsize=9,
                    color="black" if clear else "dimgray",
                    fontweight="bold" if clear else "normal")

ax.set_xlim(0, len(cats))
ax.set_ylim(6.4, 0)  # row 0 at the top
ax.xaxis.tick_top()
ax.xaxis.set_label_position("top")
ax.set_xticks([x + 0.5 for x in range(len(cats))])
ax.set_xticklabels(cats, fontsize=10)
ax.set_xlabel("Tested on (that category's test questions)", fontsize=10, labelpad=8)
ax.set_yticks([y + 0.5 for _, _, y in rows])
ax.set_yticklabels([label for _, label, _ in rows], fontsize=10)
# Corner label instead of a y-axis label: the confidence row is not trained.
ax.text(-0.04, -0.12, "Probe trained on\n(that category's\ntrain questions)",
        ha="right", va="bottom", fontsize=9, color="dimgray")
ax.tick_params(length=0)
ax.spines[:].set_visible(False)

cbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax,
                    fraction=0.04, pad=0.02)
cbar.set_label("AUROC (0.5 = random)")
cbar.outline.set_visible(False)

fig.suptitle("Does the probe work on categories it never saw?", fontsize=14, y=0.98)
fig.text(0.5, 0.025,
         "Each cell: AUROC, its 95% CI, and the difference from the home probe (black outline, same column)\n"
         "or, in the bottom row, from confidence. Bold = clear difference (CI excludes 0); gray = no clear difference.",
         ha="center", fontsize=9, color="dimgray")
plt.tight_layout(rect=(0, 0.06, 1, 0.96))
out = FIG / "generalization.png"
fig.savefig(out, dpi=200)
plt.close(fig)
print("saved", out)
