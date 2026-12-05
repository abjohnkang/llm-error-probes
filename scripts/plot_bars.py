"""Bar charts for the slides: Experiment 3 (how early) and Experiment 2 (probe vs shortcuts).

Usage:
    python scripts/plot_bars.py data/qwen2.5-3b-instruct_n14042_seed0

Reads results/<run name>/baselines.csv, probe_best.csv and shortcut_check.csv
(made by src/baselines.py, src/probe.py and src/shortcut_check.py). No model
or hidden states needed.

Saves figures/stages.png           "How early can we tell?"
      figures/probe_vs_shortcuts.png  "Does the probe add something new?"
"""
import os, sys
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent.parent
# Same argument as the other scripts. Only the run name (the last part of the
# path) is used, so data/<run> and results/<run> both work.
run = os.path.basename(sys.argv[1].rstrip("/"))
RES = ROOT / "results" / run
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
GRAY, BLUE = "#9aa0a6", "#2b6cb0"
# What the model had read when its hidden states were taken (see src/prompts.py).
STAGE_NAMES = {1: "question only", 2: "+ options", 3: "+ model's answer"}


def draw(labels, df, colors, title, out, notes=None, clear=None, subtitle=None):
    """notes: text above each bar (or None). clear[i] = True draws note i in
    bold dark text, False in plain gray."""
    err = [df["auroc"] - df["ci_low"], df["ci_high"] - df["auroc"]]
    fig, ax = plt.subplots(figsize=(12, 6))  # wide enough for flat labels
    x = range(len(labels))
    ax.bar(x, df["auroc"], yerr=err, capsize=5, color=colors)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=9.5)  # flat (not tilted): easier to read
    ax.set_ylim(0.5, df["ci_high"].max() + 0.05)
    ax.set_ylabel("AUROC (0.5 = random)")
    if subtitle:
        ax.set_title(title, pad=24)
        ax.text(0.5, 1.02, subtitle, transform=ax.transAxes, ha="center",
                fontsize=9, color="dimgray")
    else:
        ax.set_title(title)
    for i, (a, hi) in enumerate(zip(df["auroc"], df["ci_high"])):
        ax.text(i, hi + 0.004, f"{a:.3f}", ha="center", fontsize=9)
        if notes and notes[i]:
            ax.text(i, hi + 0.018, notes[i], ha="center", fontsize=8.5,
                    color="black" if clear[i] else "gray",
                    fontweight="bold" if clear[i] else "normal")
    # Same legend on both charts: what the two bar colors mean.
    ax.legend(handles=[Patch(color=GRAY, label="Without hidden states"),
                       Patch(color=BLUE, label="Uses the probe (hidden states)")],
              loc="upper left", frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print("saved", out)


# ---------- Chart A ----------
base = pd.read_csv(RES / "baselines.csv").set_index("baseline")
probe = pd.read_csv(RES / "probe_best.csv").set_index("stage")
cols = ["auroc", "ci_low", "ci_high"]
a = pd.concat([
    base.loc[["confidence", "subject", "text_only", "pick"], cols],
    probe.loc[[1, 2, 3], cols],
]).reset_index(drop=True)
labels_a = ["Confidence", "Subject only", "Text only\n(question + options)",
            "Chosen letter\nonly"] + [f"Stage {st} probe\n({STAGE_NAMES[st]})" for st in [1, 2, 3]]
draw(labels_a, a, [GRAY] * 4 + [BLUE] * 3,
     "How early can we tell?", FIG / "stages.png")

# ---------- Chart B ----------
s = pd.read_csv(RES / "shortcut_check.csv")
s["detector"] = s["detector"].str.strip()
labels_b, notes, clear = [], [], []
for _, r in s.iterrows():
    if r["detector"] == "conf":
        labels_b.append("Confidence"); notes.append(None); clear.append(False)
    elif pd.isna(r["stage"]):
        labels_b.append("Conf + Subject\n+ Text"); notes.append(None); clear.append(False)
    else:
        st = int(r["stage"])
        labels_b.append(f"Conf + Subject + Text\n+ Stage {st} probe\n({STAGE_NAMES[st]})")
        notes.append(f"{r['diff']:+.3f} [{r['diff_low']:+.3f}, {r['diff_high']:+.3f}]")
        clear.append(r["diff_low"] > 0)  # whole CI above 0 = a clear gain
colors_b = [BLUE if n else GRAY for n in notes]
draw(labels_b, s, colors_b, "Does the probe add something new?",
     FIG / "probe_vs_shortcuts.png", notes, clear,
     subtitle="Numbers above the blue bars: gain over Conf + Subject + Text, with 95% CI. "
              "Bold = clear gain (CI above 0); gray = no clear gain.")
