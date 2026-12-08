# llm-error-probes

Do AI models know when they're wrong? We give Qwen2.5-3B-Instruct multiple-choice questions from MMLU, record its hidden states at every layer, and train small classifiers (probes) to predict when its answer will be wrong. The model itself is never trained or changed.

DAIS Club research project. Full plan: [DAIS_PROJECT_OVERVIEW.md](DAIS_PROJECT_OVERVIEW.md)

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

We trained a separate probe on every layer at every stage.

![Test AUROC of the probe at every layer, one line per stage, with the confidence baseline as a dashed line](figures/layers.png)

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

## Run it yourself

### Requirements

- macOS on Apple Silicon (M1 or later). The scripts run the model on the Mac GPU (MPS).
- 16 GB RAM
- Python 3.14
- About 7 GB of free disk space for the model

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

Run the pilot: grade the model, extract hidden states, and train a probe for each layer:

```bash
python scripts/pilot.py Qwen/Qwen2.5-3B-Instruct 50     # ~1.5 min, quick test
python scripts/pilot.py Qwen/Qwen2.5-3B-Instruct 400    # ~25 min, more reliable
```

AUROC: 0.5 = coin flip, 1.0 = perfect. The baseline to beat is the model's own confidence.

## Repo layout

- `scripts/`: `one_question.py` (demo) and `pilot.py` (proof of concept for the full pipeline)
- `requirements.txt`: exact package versions

## Contributing

Team members: see [CONTRIBUTING.md](CONTRIBUTING.md) for how we make changes (branches and pull requests).

## License

MIT. See [LICENSE](LICENSE).
