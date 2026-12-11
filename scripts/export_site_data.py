"""Export the data the website needs (docs/), from the frozen results.

Usage:
    python scripts/export_site_data.py data/qwen2.5-3b-instruct_n14042_seed0

No new experiment: this trains the same stage 3 probe as src/probe.py (same
layer, same settings, same train split) and scores the 2,809 test questions.
A self-check stops the script if its AUROCs don't match the frozen results.

Saves docs/data/questions.json   every test question with the model's answer,
                                 its confidence rank and the probe's rank,
                                 plus the example groups for the website
      docs/figures/*.png         copies of the 4 figures (GitHub Pages only
                                 serves docs/, so the site needs its own copies)
"""
import os, sys, json, shutil
# Offline: use the MMLU copy already downloaded during setup (README, "Setup").
# On a fresh machine, run that one-time download first, or this script stops.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from data import load_mmlu

STAGE = 3          # after the model's answer: the stage the website shows
N_EXAMPLES = 3     # questions per example group
FIGURES = ["layers.png", "probe_vs_shortcuts.png", "stages.png", "generalization.png"]

# ---------------------------------------------------------------------------
# 1. Load the saved data (no model needed)
# ---------------------------------------------------------------------------
folder = Path(sys.argv[1].rstrip("/"))
run = folder.name
meta = pd.read_csv(folder / "meta.csv")
with open(folder / "splits.json") as f:
    splits = json.load(f)
# splits.json holds question ids (qids), not row numbers, so match on meta.qid.
train = meta.qid.isin(splits["train"]).values
test = meta.qid.isin(splits["test"]).values
y = meta.label.values  # 1 = wrong, 0 = right

# Confidence: the same score as probe.py. About a third of top probabilities
# are saved as exactly 1.0, so we use log(sum of the other 3 letters'
# probabilities), computed precisely. Higher = less confident.
probs = np.sort(meta[["pA", "pB", "pC", "pD"]].values, axis=1)
conf = np.log(probs[:, :3].sum(axis=1))

# ---------------------------------------------------------------------------
# 2. The stage 3 probe, exactly as in probe.py
# Layer chosen on val, read from probe_best.csv (not typed in by hand).
# ---------------------------------------------------------------------------
best = pd.read_csv(ROOT / "results" / run / "probe_best.csv")
layer = int(best.loc[best.stage == STAGE, "layer"].iloc[0])
X = np.load(folder / f"stage{STAGE}.npy", mmap_mode="r")
X = np.asarray(X[:, layer], dtype=np.float32)
probe = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=2000))
probe.fit(X[train], y[train])
score = probe.predict_proba(X[test])[:, 1]  # how likely each test answer is wrong

# ---------------------------------------------------------------------------
# 3. Self-check: the website must show the frozen numbers
# Same data, same settings, so the AUROCs should match the frozen CSVs to
# floating-point precision. A small tolerance avoids failing on rounding.
# ---------------------------------------------------------------------------
probe_auc = roc_auc_score(y[test], score)
conf_auc = roc_auc_score(y[test], conf[test])
frozen_probe = best.loc[best.stage == STAGE, "auroc"].iloc[0]
frozen_conf = pd.read_csv(ROOT / "results" / run / "probe_layers.csv").baseline_confidence.iloc[0]
print(f"stage {STAGE}, layer {layer}: probe AUROC {probe_auc:.4f} (frozen {frozen_probe:.4f}), "
      f"confidence AUROC {conf_auc:.4f} (frozen {frozen_conf:.4f})")
if not (np.isclose(probe_auc, frozen_probe, atol=1e-6) and np.isclose(conf_auc, frozen_conf, atol=1e-6)):
    sys.exit("STOP: these AUROCs don't match the frozen results. Nothing was saved.")

# ---------------------------------------------------------------------------
# 4. Ranks: put the probe and confidence on the same scale
# For each test question: the share of the OTHER test questions that look
# less suspicious (0 = least suspicious, 1 = most suspicious).
#   probe_rank: by the probe's score (higher score = more suspicious)
#   conf_rank:  by confidence (less confident = more suspicious)
# Ties share the average rank.
# ---------------------------------------------------------------------------
n = test.sum()
def rank01(values):
    return (rankdata(values, method="average") - 1) / (n - 1)

probe_rank = rank01(score)
conf_rank = rank01(conf[test])

# ---------------------------------------------------------------------------
# 5. Example groups: where the probe and confidence disagree most
# One yardstick for all 4 groups: gap = probe_rank - conf_rank.
#   wrong answers, probe more suspicious      (largest gap)
#   wrong answers, confidence more suspicious (smallest gap)
#   right answers, probe more suspicious      (largest gap: probe false alarms)
#   right answers, confidence more suspicious (smallest gap: confidence false alarms)
# These are the most extreme disagreements, not typical questions.
# Ties are broken by qid, so the groups are always the same.
# ---------------------------------------------------------------------------
qids = meta.qid.values[test]
wrong = y[test] == 1
gap = probe_rank - conf_rank

def pick(mask, largest):
    idx = np.flatnonzero(mask)
    order = np.lexsort((qids[idx], -gap[idx] if largest else gap[idx]))
    return [int(q) for q in qids[idx[order[:N_EXAMPLES]]]]

groups = {
    "wrong_probe_more_suspicious": pick(wrong, largest=True),
    "wrong_confidence_more_suspicious": pick(wrong, largest=False),
    "right_probe_more_suspicious": pick(~wrong, largest=True),
    "right_confidence_more_suspicious": pick(~wrong, largest=False),
}

# ---------------------------------------------------------------------------
# 6. Save docs/data/questions.json
# meta.csv has no question text, so look it up in MMLU by qid (the same
# dataset and row numbers extract.py used).
# ---------------------------------------------------------------------------
ds = load_mmlu()
rows = meta[test]
questions = []
for i, r in enumerate(rows.itertuples()):
    ex = ds[int(r.qid)]
    assert ex["answer"] == r.gold, f"answer key mismatch for qid {r.qid}"
    questions.append({
        "qid": int(r.qid),
        "subject": r.subject,
        "category": r.category,
        "question": ex["question"],
        "choices": list(ex["choices"]),
        "answer": int(r.gold),   # 0-3 = A-D
        "pick": int(r.pick),     # the model's answer
        "correct": bool(r.label == 0),
        "probe_rank": round(float(probe_rank[i]), 4),
        "conf_rank": round(float(conf_rank[i]), 4),
    })

site = {
    "model": "Qwen/Qwen2.5-3B-Instruct",
    "run": run,
    "stage": STAGE,
    "layer": layer,
    "n_test": int(n),
    "probe_auroc": round(float(probe_auc), 4),
    "confidence_auroc": round(float(conf_auc), 4),
    "groups": groups,
    "questions": questions,
}
out = ROOT / "docs" / "data"
out.mkdir(parents=True, exist_ok=True)
with open(out / "questions.json", "w") as f:
    json.dump(site, f, ensure_ascii=False, separators=(",", ":"))
print(f"saved docs/data/questions.json  ({len(questions)} questions, "
      f"{(out / 'questions.json').stat().st_size / 1e6:.1f} MB)")

# ---------------------------------------------------------------------------
# 7. Copy the figures
# ---------------------------------------------------------------------------
fig_out = ROOT / "docs" / "figures"
fig_out.mkdir(parents=True, exist_ok=True)
for name in FIGURES:
    shutil.copy(ROOT / "figures" / name, fig_out / name)
print(f"copied {len(FIGURES)} figures to docs/figures/")
