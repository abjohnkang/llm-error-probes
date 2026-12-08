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
