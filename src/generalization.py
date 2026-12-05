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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from evaluate import auroc_ci, paired_diff_ci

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
conf_auc = {}  # test category -> (AUROC, CI low, CI high), saved in section 7
print(f"{'category':16s} {'train':>6s} {'errors':>7s} {'test':>6s} {'errors':>7s} {'wrong':>6s}   confidence AUROC (test)")
for c in CATEGORIES:
    tr = train & (category == c)
    te = test & (category == c)
    auc, lo, hi = auroc_ci(y[te], conf[te])
    conf_auc[c] = (auc, lo, hi)
    print(f"{c:16s} {tr.sum():6d} {y[tr].sum():7d} {te.sum():6d} {y[te].sum():7d} {y[te].mean():6.0%}   "
          f"{auc:.3f}  [{lo:.3f}, {hi:.3f}]")

# ---------------------------------------------------------------------------
# 3. The full probe (trained on ALL train questions), category by category
# Before testing on unseen categories, check the normal case: a probe that saw
# every category in training. Does it beat confidence inside each category?
# Paired bootstrap on the same test questions; a gain is clear only if its
# whole CI is above 0 (read the CI, not p: p here is one-sided).
# Stage 3, at the layer probe.py chose on val (read from probe_best.csv, so no
# layer number is typed in by hand). Same probe as probe.py (C=0.01).
# ---------------------------------------------------------------------------
run = os.path.basename(folder)
best = pd.read_csv(os.path.join("results", run, "probe_best.csv"))
layer = int(best.loc[best.stage == 3, "layer"].iloc[0])
X = np.load(os.path.join(folder, "stage3.npy"), mmap_mode="r")
X = np.asarray(X[:, layer], dtype=np.float32)  # one layer: (questions, 2048)
print(f"\nstage 3, layer {layer}")

def new_probe():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=2000))

full_probe = new_probe().fit(X[train], y[train])
full_scores = full_probe.predict_proba(X)[:, 1]  # one score per question

full = {}  # test category -> (AUROC, CI low, CI high, diff, CI low, CI high, p)
print(f"\n{'category':16s} full probe AUROC        probe - confidence")
for c in CATEGORIES:
    te = test & (category == c)
    auc, lo, hi = auroc_ci(y[te], full_scores[te])
    d, dlo, dhi, p = paired_diff_ci(y[te], full_scores[te], conf[te])
    full[c] = (auc, lo, hi, d, dlo, dhi, p)
    clear = "clear" if dlo > 0 else ""
    print(f"{c:16s} {auc:.3f}  [{lo:.3f}, {hi:.3f}]   {d:+.3f}  [{dlo:+.3f}, {dhi:+.3f}]  {clear}")

# ---------------------------------------------------------------------------
# 4. The main grid: train on ONE category, test on EVERY category
# Rows = the category the probe was trained on (all of its train questions).
# Columns = the category it is tested on (that category's test questions).
# The diagonal is "home": trained and tested on the same category. Off the
# diagonal, the probe never saw a single question from the test category.
# Read down a column to compare probes on the same test questions.
# Categories have different train sizes (2,112 to 3,294); section 5 checks
# whether size alone explains the differences.
# ---------------------------------------------------------------------------
scores = {}  # train category -> one score per question (used again later)
grid = {}    # (train category, test category) -> (AUROC, CI low, CI high)
for a in CATEGORIES:
    tr = train & (category == a)
    scores[a] = new_probe().fit(X[tr], y[tr]).predict_proba(X)[:, 1]
    for b in CATEGORIES:
        te = test & (category == b)
        grid[a, b] = auroc_ci(y[te], scores[a][te])

print("\ntrained on (rows) -> tested on (columns): AUROC [95% CI]")
print(f"{'':16s} " + " ".join(f"{b:>20s}" for b in CATEGORIES))
for a in CATEGORIES:
    cells = [f"{grid[a, b][0]:.3f} [{grid[a, b][1]:.3f}, {grid[a, b][2]:.3f}]" for b in CATEGORIES]
    print(f"{a:16s} " + " ".join(f"{cell:>20s}" for cell in cells))

# ---------------------------------------------------------------------------
# 5. Size check: is Humanities' row better just because it has more training
#    questions? (3,294, vs 2,112 for STEM, the smallest category)
# Train the Humanities probe on random cuts of its train questions, each the
# size of the smallest category, and compare with the full Humanities row.
# One cut alone is not enough: which questions land in the cut moves the
# AUROC a lot, so we draw 10 cuts (seeds 0-9) and look at the spread and mean.
# Only Humanities is cut: it is the largest category, so it is where size
# could matter most.
# ---------------------------------------------------------------------------
n_cut = min((train & (category == c)).sum() for c in CATEGORIES)
hum_train = np.flatnonzero(train & (category == "Humanities"))  # row numbers
cut_aucs = []  # one row of 4 test AUROCs per cut
for seed in range(10):
    rng = np.random.default_rng(seed)
    rows = rng.choice(hum_train, n_cut, replace=False)
    s = new_probe().fit(X[rows], y[rows]).predict_proba(X)[:, 1]
    # Plain AUROC, no CI: we only need the 10 values themselves.
    cut_aucs.append([roc_auc_score(y[test & (category == b)], s[test & (category == b)])
                     for b in CATEGORIES])
cut_aucs = np.array(cut_aucs)  # shape (10 cuts, 4 test categories)
full_row = np.array([grid["Humanities", b][0] for b in CATEGORIES])

print(f"\nHumanities probe trained on {n_cut} questions (10 random cuts) vs all {len(hum_train)}")
print(f"{'tested on':16s}  lowest cut  highest cut   mean of cuts   all {len(hum_train)}   mean - all")
for j, b in enumerate(CATEGORIES):
    col = cut_aucs[:, j]
    print(f"{b:16s}  {col.min():10.3f}  {col.max():11.3f}   {col.mean():12.3f}   {full_row[j]:8.3f}   {col.mean() - full_row[j]:+10.3f}")

# ---------------------------------------------------------------------------
# 6. Is each probe worse on a category it never saw than that category's own
#    probe?
# For each test category (column), compare every other probe with the home
# probe (the diagonal cell) on the SAME test questions, with a paired
# bootstrap. A difference is clear only if its whole CI is on one side of 0.
# Read the CI, not p: p from paired_diff_ci is one-sided ("did a fail to beat
# b?"), so it can't show a clear drop.
# 12 tests (4 columns x 3 other probes): even with no real differences, about
# 1 in 20 tests looks clear by luck, so a single clear result may be chance.
# ---------------------------------------------------------------------------
vs_home = {}  # (train category, test category) -> (diff, CI low, CI high, p)
print("\nprobe from another category - home probe, on the same test questions")
for b in CATEGORIES:
    te = test & (category == b)
    print(f"tested on {b} (home {grid[b, b][0]:.3f})")
    for a in CATEGORIES:
        if a == b:
            continue
        d, lo, hi, p = paired_diff_ci(y[te], scores[a][te], scores[b][te])
        vs_home[a, b] = (d, lo, hi, p)
        mark = "clear drop" if hi < 0 else "clear gain" if lo > 0 else ""
        print(f"  trained on {a:16s} {d:+.3f}  [{lo:+.3f}, {hi:+.3f}]  {mark}")

# ---------------------------------------------------------------------------
# 7. Save
# One row per (trained on, tested on) pair:
#   - "confidence": no training, the bar to beat in each test category
#   - "all categories": the full probe (section 3), compared to confidence
#   - each category's probe (section 4); off the diagonal, compared to the
#     home probe (section 6). The diagonal is the home probe, so it has no
#     comparison.
# The size check (section 5) is not saved: it is one sentence in the README.
# ---------------------------------------------------------------------------
def diff_cols(compared_to, d, lo, hi, p):
    return {"compared_to": compared_to, "diff": d, "diff_low": lo, "diff_high": hi, "p": p}

rows = []
for b in CATEGORIES:
    auc, lo, hi = conf_auc[b]
    rows.append({"trained_on": "confidence", "tested_on": b,
                 "auroc": auc, "ci_low": lo, "ci_high": hi})
for b in CATEGORIES:
    auc, lo, hi, *diff = full[b]
    rows.append({"trained_on": "all categories", "tested_on": b, "n_train": train.sum(),
                 "auroc": auc, "ci_low": lo, "ci_high": hi, **diff_cols("confidence", *diff)})
for a in CATEGORIES:
    for b in CATEGORIES:
        auc, lo, hi = grid[a, b]
        row = {"trained_on": a, "tested_on": b, "n_train": (train & (category == a)).sum(),
               "auroc": auc, "ci_low": lo, "ci_high": hi}
        if a != b:
            row.update(diff_cols("home probe", *vs_home[a, b]))
        rows.append(row)

out = os.path.join("results", run)
os.makedirs(out, exist_ok=True)
# Int64 keeps n_train a whole number, with empty cells for confidence.
df = pd.DataFrame(rows).astype({"n_train": "Int64"})
df = df[["trained_on", "tested_on", "n_train", "auroc", "ci_low", "ci_high",
         "compared_to", "diff", "diff_low", "diff_high", "p"]]
df.to_csv(os.path.join(out, "generalization.csv"), index=False)
print(f"\nsaved {out}/generalization.csv")
