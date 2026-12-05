"""Experiment 4: does the probe work on subject categories it wasn't trained on?

Usage:
    python src/generalization.py data/qwen2.5-3b-instruct_n14042_seed0

MMLU's subjects fall into 4 categories: Humanities, Other, STEM and Social
Sciences. We train a probe on one category's questions and test it on every
category. If a probe trained on STEM still catches mistakes on Humanities
questions, it learned something general about the model being wrong, not a
trick for one kind of question.

Uses stage 3 (after the model's answer) at the layer probe.py chose on val.
"""
import os, sys, json
import numpy as np
import pandas as pd

from evaluate import auroc_ci

# One fixed order for the categories, used everywhere (script, CSV and plot).
CATEGORIES = ["Humanities", "Other", "STEM", "Social Sciences"]

# ---------------------------------------------------------------------------
# 1. Load the saved data (no model needed)
# ---------------------------------------------------------------------------
folder = sys.argv[1].rstrip("/")
meta = pd.read_csv(os.path.join(folder, "meta.csv"))
with open(os.path.join(folder, "splits.json")) as f:
    splits = json.load(f)
# splits.json holds question ids (qids), not row numbers, so match on meta.qid.
train = meta.qid.isin(splits["train"]).values  # True/False per row
test = meta.qid.isin(splits["test"]).values
y = meta.label.values                          # 1 = wrong, 0 = right
category = meta.category.values

# The model's own confidence (same score as probe.py): log(sum of the other
# 3 letters' probabilities). Higher = less confident -> more likely wrong.
probs = np.sort(meta[["pA", "pB", "pC", "pD"]].values, axis=1)
conf = np.log(probs[:, :3].sum(axis=1))

# ---------------------------------------------------------------------------
# 2. Describe each category
# Categories differ in size and in how often the model is wrong, so the
# numbers below are the context for everything that follows. Confidence is
# the bar the probe has to beat inside each category.
# ---------------------------------------------------------------------------
print(f"{'category':16s} {'train':>6s} {'errors':>7s} {'test':>6s} {'errors':>7s} {'wrong':>6s}   confidence AUROC (test)")
for c in CATEGORIES:
    tr = train & (category == c)
    te = test & (category == c)
    auc, lo, hi = auroc_ci(y[te], conf[te])
    print(f"{c:16s} {tr.sum():6d} {y[tr].sum():7d} {te.sum():6d} {y[te].sum():7d} {y[te].mean():6.0%}   "
          f"{auc:.3f}  [{lo:.3f}, {hi:.3f}]")
