# llm-error-probes

**Can we tell when an AI's answer is wrong by reading its hidden states?**

We give Qwen2.5-3B-Instruct all 14,042 multiple-choice questions from MMLU, record its hidden states at every layer, and train small classifiers (probes) to predict when its answer is wrong. The model itself is never trained or changed. A DAIS Club research project.

**Website:** [abjohnkang.github.io/llm-error-probes](https://abjohnkang.github.io/llm-error-probes/): the findings in plain words, and every test question to explore.

[How it works](#how-it-works) · [Results](#results) · [Limitations](#limitations) · [Run it yourself](#run-it-yourself)

## TL;DR

- **The hidden states hold more than the model's confidence shows.** A linear probe on the hidden states right after the model's answer flags wrong answers with AUROC 0.774 [0.757, 0.791], against 0.748 for the model's own confidence: +0.026 [+0.010, +0.042].
- **It is not just a shortcut.** On top of confidence, the question's subject and the wording of the question and its options (TF-IDF), the probe still adds +0.029 [+0.020, +0.037].
- **The signal appears once the model has read the options (stage 2).** With the question alone (stage 1), it adds nothing beyond subject and wording.
- **It mostly transfers between subject categories, except Humanities.** Humanities is the only category where the probe clearly beats confidence (+0.066 [+0.036, +0.095]), and the one category that probes trained on other categories don't transfer to. The comparison with confidence was not planned in advance, so treat it as a lead.

![Test AUROC of the probe at every layer, one line per stage, with the confidence baseline as a dashed line](figures/layers.png)

*Where the signal appears: test AUROC of a probe at every layer of the model, for each of the three stages. The dashed line is the model's own confidence; the dots are the layers chosen on the validation set. Brackets in this README are 95% confidence intervals on the 2,809 test questions.*

## How it works

```mermaid
flowchart LR
    Q["MMLU question<br/>(14,042 questions, 57 subjects)"] --> M["Qwen2.5-3B-Instruct<br/>(frozen, never trained)"]
    M --> C["Model's own confidence<br/>(its A/B/C/D probabilities)"]
    M --> H["Hidden states<br/>3 stages × 37 layers"]
    M -->|"its pick vs. the answer key"| L["Label: right or wrong"]
    H --> P["Probe<br/>(logistic regression)"]
    L -->|"train split"| P
    P --> S["Probe's score:<br/>how likely the answer is wrong"]
    C --> E{"Which flags wrong answers better?<br/>AUROC on test questions"}
    S --> E
```

We run the model once per question and save its hidden states (2,048 numbers per layer, at all 37 layers: the embeddings plus 36 transformer layers) at three moments. Each is read at the **last token** of the prompt. Here is the real prompt for one question (it is wrapped in Qwen's chat format), which the model got wrong:

```text
<|im_start|>system
You are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>
<|im_start|>user
Answer the following multiple choice question. Reply with only the letter (A, B, C, or D).

Question: Which of the following is an example of a detritivore?
A. Cactus
B. Algae
C. Bat
D. Fungus<|im_end|>
<|im_start|>assistant
```

- **Stage 1, question only:** the same chat format, but the user message is only `Question: Which of the following is an example of a detritivore?`, with no instruction and no options. Read at the end, after `assistant`.
- **Stage 2, + options:** the prompt above, read at its last token (the line break after `assistant`). This is the same pass where we read the model's A/B/C/D probabilities, so stage 2 and the model's confidence come from the same moment.
- **Stage 3, + model's answer:** the prompt above with the model's chosen letter pre-filled as the start of its reply, read at that letter. Here the model chose `A` (Cactus); the right answer is `D` (Fungus).

The setup in short:

- **The model:** Qwen2.5-3B-Instruct answers 62.8% of the 14,042 MMLU questions correctly, so 5,224 answers (37.2%) are wrong. Its answer is the letter with the highest probability.
- **The probe:** logistic regression on one layer's hidden states (standardized; C = 0.01, fixed in advance from the pilot). It outputs how likely the answer is to be wrong.
- **The baseline to beat:** the model's own confidence: the log of the probability it leaves for the other three letters. Higher means less confident.
- **The split:** 70% train (9,829 questions), 10% validation (1,404) and 20% test (2,809), balanced by right/wrong and by subject category. The layer for each stage is chosen on validation, and the test split is used only for the reported numbers.
- **The score:** AUROC, the chance that a randomly chosen wrong answer gets a higher score than a randomly chosen right one (0.5 = coin flip, 1.0 = perfect). Brackets are 95% bootstrap confidence intervals (1,000 resamples). Comparisons between two scores are paired: both are resampled on the same test questions.

## Results

All numbers are AUROC on the 2,809 test questions, with 95% confidence intervals in brackets. A difference is called clear only when its whole interval is on one side of zero. Every number comes from the CSVs in [`results/qwen2.5-3b-instruct_n14042_seed0/`](results/qwen2.5-3b-instruct_n14042_seed0/).

### Experiment 1: where in the model is the signal?

We trained a separate probe on every layer at every stage. The figure at the top of this page shows the result.

- **After the answer (stage 3),** the signal jumps between layers 21 and 22 (0.706 → 0.761) and stays around 0.76–0.78 up to the last layer.
- **With the options (stage 2),** it rises more slowly, from layer 21 to layer 29 (0.699 → 0.770).
- **With the question only (stage 1),** it stays between 0.65 and 0.69 at every layer after the embeddings, below the model's own confidence (0.748).

At the layer chosen on validation (the dots in the figure), compared with confidence on the same test questions:

| Stage | Layer | Probe AUROC | Probe − confidence |
|---|---|---|---|
| 1: question only | 24 | 0.673 [0.652, 0.693] | −0.075 [−0.097, −0.054] |
| 2: + options | 36 | 0.768 [0.751, 0.785] | +0.020 [+0.006, +0.034] |
| 3: + model's answer | 30 | 0.774 [0.757, 0.791] | +0.026 [+0.010, +0.042] |
| Confidence alone | | 0.748 [0.732, 0.766] | |

<details>
<summary>Details</summary>

- The lines show the test AUROC at every layer, so their highest points are not the reported numbers: picking the layer by its test score would be peeking at the test set. The reported layer is the one with the best validation AUROC. The test peaks are a little higher (stage 1: layer 26, 0.687; stage 2: layer 32, 0.772; stage 3: layer 35, 0.778).
- At layer 0 (the embeddings), stages 1 and 2 score exactly 0.500. That layer only sees the last token, which is the same chat-format token for every question, so the probe cannot tell questions apart. Stage 3's last token is the chosen letter, so at layer 0 the probe can only learn which letter was picked: 0.564, the same as the "chosen letter only" baseline.
- Data: `probe_layers.csv` (every stage and layer) and `probe_best.csv` (the chosen layers). Figure: `scripts/plot_layers.py`.

</details>

### Experiment 2: does the probe add something new?

The probe beats confidence, but it might only have learned shortcuts that need no look inside the model: which subject the question is from, or what the question and its options say. So we first combined confidence with a subject score and a text score (TF-IDF on the question and its four options), then checked whether adding the probe on top still helps.

![AUROC of confidence, confidence + subject + text, and the same plus each stage's probe, with the gain from the probe above each blue bar](figures/probe_vs_shortcuts.png)

| Detector | AUROC | Gain over the row it builds on |
|---|---|---|
| Confidence | 0.748 [0.732, 0.766] | |
| Confidence + subject + text | 0.756 [0.739, 0.773] | +0.007 [+0.002, +0.013] over confidence |
| … + stage 1 probe | 0.757 [0.741, 0.775] | +0.002 [−0.002, +0.005] |
| … + stage 2 probe | 0.774 [0.758, 0.791] | +0.018 [+0.010, +0.026] |
| … + stage 3 probe | 0.784 [0.768, 0.801] | +0.029 [+0.020, +0.037] |

- **From stage 2 on, the hidden states hold information about mistakes** that confidence, subject and wording do not. The stage 3 probe adds +0.029, more than all three of those shortcuts add to confidence together (+0.007).
- **With the question only (stage 1), the probe adds nothing detectable.** What it knows at that point, subject and wording already cover.

<details>
<summary>Details</summary>

- **How the scores are combined:** a logistic regression on the train split, with the inputs standardized. Subject and text enter as log-odds, so every input is on a log scale like confidence. The probe rows use the layer chosen on validation for each stage.
- **Avoiding a leak:** each train question's subject, text and probe scores come from a model that never saw that question (5-fold cross-validation). This matters: scored on its own train questions, the text model reaches 0.925 AUROC because it memorized them, against 0.673 when cross-validated. A combiner trained on the memorized scores trusts the text far too much, and in our test it ended up below confidence alone.
- Data: `shortcut_check.csv`, made by `src/shortcut_check.py`. Figure: `scripts/plot_bars.py`.

</details>

### Experiment 3: how early can we tell?

Each stage's probe (at its chosen layer) next to simple scores that need no look inside the model: confidence, the question's subject, the text of the question and its options, and which letter the model chose.

![AUROC of confidence, subject only, text only, chosen letter only, and the probe at each of the three stages](figures/stages.png)

- **With the question only (stage 1),** the probe (0.673 [0.652, 0.693]) is about as good as knowing the subject (0.666 [0.647, 0.686]) or reading the text (0.656 [0.635, 0.675]). Before the model has seen the options, its hidden states say little beyond what kind of question it is.
- **Once the model has read the options (stage 2),** the probe passes confidence (0.768, +0.020 [+0.006, +0.034]). Stage 2 is also the moment the model answers: its confidence is read from the same pass.
- **After the answer (stage 3),** the probe reaches 0.774.

<details>
<summary>Details</summary>

Every simple score we tried, on the test questions:

| Score | AUROC |
|---|---|
| Confidence (log of the probability left for the other three letters) | 0.748 [0.732, 0.766] |
| Margin (top probability minus the second) | 0.748 [0.731, 0.765] |
| Entropy of the A/B/C/D probabilities | 0.749 [0.732, 0.766] |
| Subject (57 subjects) | 0.666 [0.647, 0.686] |
| Text only (TF-IDF on the question and its options) | 0.656 [0.635, 0.675] |
| Question length | 0.611 [0.589, 0.632] |
| Category (4 groups of subjects) | 0.583 [0.562, 0.604] |
| Chosen letter only | 0.564 [0.544, 0.585] |

Margin and entropy are as good as confidence, but not better, so confidence is the baseline used everywhere. Data: `baselines.csv`, made by `src/baselines.py`. Figure: `scripts/plot_bars.py`.

</details>

### Experiment 4: does the probe work on categories it never saw?

MMLU's subjects fall into 4 categories: Humanities, Other, STEM and Social Sciences. We trained one probe per category, on that category's train questions only (stage 3, layer 30), and tested each on every category. If a probe trained on STEM still catches mistakes on Humanities questions, it learned something general about the model being wrong.

![Grid of AUROC for probes trained on one category and tested on each category, plus rows for confidence and for the probe trained on all categories](figures/generalization.png)

- **Mostly, yes.** On Other, STEM and Social Sciences, no probe from another category is clearly worse than that category's own probe: 8 of these 9 comparisons show no clear difference, and the ninth is a clear gain. One comes close to a clear drop: the Other probe on STEM (−0.039 [−0.084, +0.002]).
- **Humanities is the exception.** There, every probe from another category is clearly worse than the Humanities probe (0.780): Other −0.041 [−0.071, −0.014], STEM −0.068 [−0.097, −0.040], Social Sciences −0.088 [−0.122, −0.056].
- **Humanities is also the only category where the probe clearly beats confidence** (+0.066 [+0.036, +0.095], probe trained on all categories). In the other three, the difference is between −0.010 and +0.014 and not clear. We did not plan this comparison in advance, so treat it as a lead, not a finding.
- **One cell is probably chance.** The Other probe does better on Social Sciences than Social Sciences' own probe (+0.047 [+0.010, +0.084]). With 12 comparisons, about one can look clear by luck.

<details>
<summary>Details</summary>

- **Sizes:** train 3,294 / 2,270 / 2,112 / 2,153 questions and test 941 / 648 / 604 / 616 (Humanities / Other / STEM / Social Sciences). With about 600–950 test questions per category, the intervals are about ±0.04, so small differences can't be seen.
- **The categories differ:** the model is wrong on 45% of Humanities questions but only 28% of Social Sciences ones, and confidence is weaker in Humanities and STEM (0.711, 0.715) than in Other and Social Sciences (0.773, 0.770).
- **Train size check:** Humanities has the most train questions. Cut to 2,112 (the smallest category's size) with 10 different random cuts, its probe drops by only 0.005–0.011 on average, so size does not explain the Humanities results. A single random cut is unreliable, though: one cell moved from 0.655 to 0.706 depending on the cut. So each category is trained on all of its train questions.
- Each comparison is paired: two probes scored on the same test questions. Data: `generalization.csv`, made by `src/generalization.py` (read the `diff_low` and `diff_high` columns; its `p` column is one-sided). Figure: `scripts/plot_generalization.py`.

</details>

## What this project checks, and prior work

Reading a model's hidden states to tell whether it is right is not a new idea. Azaria & Mitchell (2023) trained a classifier on hidden states to tell true statements from false ones. Orgad et al. (2024) found that this kind of information is concentrated at the exact answer tokens, and that error detectors transfer poorly between datasets: much of what does transfer can be matched by the output logits alone. Kadavath et al. (2022) found that models can be trained to predict whether they know the answer to a question before proposing one.

This project checks three things in one setting (Qwen2.5-3B-Instruct on all of MMLU):

- **When the signal appears:** three moments compared on the same questions, from the question alone to after the answer (Experiments 1 and 3). Stage 3 is read at the answer letter, the kind of position Orgad et al. found most informative.
- **Whether it is more than the model's confidence and simple shortcuts,** using a combiner that never learns from scores the models made on their own training questions (Experiment 2).
- **Whether it transfers between subject categories within one dataset** (Experiment 4). This is a smaller step than Orgad et al.'s transfer between datasets.

References:

- Azaria, A., & Mitchell, T. (2023). [The Internal State of an LLM Knows When It's Lying](https://arxiv.org/abs/2304.13734). Findings of EMNLP 2023.
- Hendrycks, D., et al. (2021). [Measuring Massive Multitask Language Understanding](https://arxiv.org/abs/2009.03300). ICLR 2021. (MMLU)
- Kadavath, S., et al. (2022). [Language Models (Mostly) Know What They Know](https://arxiv.org/abs/2207.05221). arXiv:2207.05221.
- Orgad, H., et al. (2024). [LLMs Know More Than They Show: On the Intrinsic Representation of LLM Hallucinations](https://arxiv.org/abs/2410.02707). arXiv:2410.02707.

## Limitations

- **One model and one dataset.** Qwen2.5-3B-Instruct on 4-option multiple choice (MMLU). Larger models, or questions with open-ended answers, may behave differently.
- **One extraction run:** one prompt (version v1) and one random seed (0). Different wording could change the model's answers and what the probe finds.
- **One split.** The confidence intervals cover which test questions happen to be drawn, not what would change with a different train/validation/test split.
- **A linear probe only** (logistic regression, with C fixed in advance from the pilot). A nonlinear probe might find more.
- **The text baseline is TF-IDF,** a simple word-count model, not sentence embeddings. A stronger text model might explain part of the probe's gain in Experiment 2.
- **The gains are modest:** +0.026 over confidence and +0.029 beyond confidence, subject and text. They show the information is there; they don't make a practical error detector yet.
- **Experiment 4 is small and partly exploratory:** about 600–950 test questions per category (intervals of about ±0.04), 12 comparisons (about one can look clear by chance), and the Humanities comparison with confidence was not planned in advance.

## Run it yourself

### Requirements

- Python 3.14 and the exact package versions in [`requirements.txt`](requirements.txt).
- **Tested on** an Apple M3 Mac with 16 GB of RAM, running the model on the Mac's GPU (MPS).
- **Other computers:** `src/extract.py` and `scripts/one_question.py` also run on an NVIDIA GPU (CUDA) or on the CPU, but we have not tested that, and the CPU is much slower. `scripts/pilot.py` uses the Mac GPU or the CPU. Steps 2 and 3 below need no GPU at all.
- **Disk:** about 6 GB for the model, plus about 6 GB for the saved hidden states (`data/`).

### Setup

```bash
mkdir -p ~/src && cd ~/src
git clone https://github.com/abjohnkang/llm-error-probes.git
cd llm-error-probes
python3.14 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

One-time download of the model (~6 GB) and the MMLU questions:

```bash
HF_HUB_OFFLINE=0 python scripts/one_question.py
```

After this, the scripts run offline using the downloaded files.

Each time you open a new terminal, activate the environment again:

```bash
cd ~/src/llm-error-probes
source .venv/bin/activate
```

### Try it

Ask the model one question and see its A/B/C/D probabilities:

```bash
python scripts/one_question.py         # random question
python scripts/one_question.py 1234    # a specific question
```

Run the pilot: the whole pipeline on a few questions, in one script (grade the model, extract hidden states, and train a probe for each layer):

```bash
python scripts/pilot.py Qwen/Qwen2.5-3B-Instruct 50     # ~1.5 min, quick test
python scripts/pilot.py Qwen/Qwen2.5-3B-Instruct 400    # ~25 min, more reliable
```

### Reproduce the results

All results come from one run over all 14,042 MMLU questions. Times are on our M3.

| Step | Script | Writes | Time |
|---|---|---|---|
| 1. Extract | `src/extract.py --n 14042` | `data/qwen2.5-3b-instruct_n14042_seed0/`: the model's answers (`meta.csv`) and hidden states (`stage1.npy` to `stage3.npy`) | about 7 hours |
| | `src/make_splits.py` | `splits.json` in the same folder | seconds |
| 2. Experiments | `src/probe.py` | `probe_layers.csv`, `probe_best.csv` | about 4 min |
| | `src/baselines.py` | `baselines.csv` | about 10 s |
| | `src/shortcut_check.py` | `shortcut_check.csv` | about 35 s |
| | `src/generalization.py` | `generalization.csv` | about 40 s |
| 3. Figures | `scripts/plot_layers.py`, `plot_bars.py`, `plot_generalization.py` | the 4 PNGs in `figures/` | seconds |

Step 2 writes to `results/qwen2.5-3b-instruct_n14042_seed0/`. All the commands, in order:

```bash
# Step 1: run the model (slow, once)
python src/extract.py --n 14042
RUN=data/qwen2.5-3b-instruct_n14042_seed0
python src/make_splits.py $RUN

# Step 2: experiments (read data/, no model needed)
python src/probe.py $RUN               # run first: the others use the layers it chose (probe_best.csv)
python src/baselines.py $RUN
python src/shortcut_check.py $RUN
python src/generalization.py $RUN

# Step 3: figures (read only results/)
python scripts/plot_layers.py $RUN
python scripts/plot_bars.py $RUN
python scripts/plot_generalization.py $RUN
```

- **`data/` is not in git:** about 6 GB, too large. The team shares the extracted folder instead of each person running step 1.
- **The figures need only `results/`,** which is in git, so anyone can redraw them without `data/`.
- **Steps 2 and 3 are deterministic** (fixed seeds): rerunning them gives the same CSVs, byte for byte.

## Repo layout

- `src/`: the pipeline
  - `data.py`: loads MMLU and maps its 57 subjects to the 4 categories
  - `prompts.py`: the fixed prompts for the 3 stages
  - `extract.py`: runs the model on every question and saves its answers and hidden states (step 1)
  - `make_splits.py`: the fixed train/validation/test split
  - `evaluate.py`: AUROC with bootstrap confidence intervals, and paired comparisons
  - `probe.py`: a probe on every stage and layer (Experiments 1 and 3)
  - `baselines.py`: the simple scores (Experiment 3)
  - `shortcut_check.py`: does the probe add something new? (Experiment 2)
  - `generalization.py`: transfer between categories (Experiment 4)
- `scripts/`: the figures (`plot_layers.py`, `plot_bars.py`, `plot_generalization.py`) and two demos (`one_question.py`, `pilot.py`)
- `results/qwen2.5-3b-instruct_n14042_seed0/`: every number in this README, as CSVs
- `figures/`: the 4 figures
- `data/`: the extracted hidden states (not in git)
- [`DAIS_PROJECT_OVERVIEW.md`](DAIS_PROJECT_OVERVIEW.md): the plan we started from
- `requirements.txt`: exact package versions

## Contributing

Team members: see [CONTRIBUTING.md](CONTRIBUTING.md) for how we make changes (branches and pull requests).

## License

MIT. See [LICENSE](LICENSE).
