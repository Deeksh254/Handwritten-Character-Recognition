# BiGRU vs BiLSTM in a CRNN for Offline Handwriting Recognition

A controlled, reproducible study of recurrent layers in a CNN + bidirectional RNN + CTC
handwriting recognizer, trained and tested on line images from the IAM database.

**Status:** work in progress. The training, evaluation and aggregation pipeline runs end
to end. The final experiment grid, latency measurements, statistical tests and figures
are not finished yet. See [Roadmap](#roadmap) for what is done and what is not.

## Research question

Does a bidirectional GRU match a bidirectional LSTM at the same parameter budget, and
does any advantage depend on model capacity?

The study compares four architectures under identical data, preprocessing, optimizer and
training schedule:

| Variant | Command flags | What it tests |
|---|---|---|
| CNN + linear + CTC | `--rnn none` | How far convolutional features alone go |
| BiGRU on raw pixel columns | `--rnn gru --no-cnn` | How far sequence modelling alone goes |
| CNN + BiGRU + CTC | `--rnn gru` | The hybrid with GRU |
| CNN + BiLSTM + CTC | `--rnn lstm` | The hybrid with LSTM |

The main experiment is an iso-parameter sweep: GRU and LSTM models are matched to the
same total parameter counts (targets of about 0.5M, 1M, 2M and 4M), then compared on
character error rate (CER), word error rate (WER), parameter count and inference latency.

## Dataset

`Teklia/IAM-line` on the Hugging Face Hub, downloaded automatically with the `datasets`
library.

| Split | Lines |
|---|---:|
| Train | 6,482 |
| Validation | 976 |
| Test | 2,915 |

Each row has an `image` (line image) and `text` (transcription). Images are stored at a
fixed height of 128 px and are resized to `--img-height` (default 32) with the aspect
ratio kept. Targets are read from the raw transcript, so any character that is not in
the training vocabulary is skipped by the loader.

The vocabulary is built from training transcripts only (79 characters; CTC blank is
index 0). The dataset has no writer IDs, so per-writer analysis needs extra metadata
from the original IAM database. Check the dataset card and the IAM terms of use before
relying on the splits as writer-independent or redistributing anything.

## Model

```
line image (1 x H x W)
   -> CNN: 4 conv blocks (64, 128, 256, 256 channels), batch norm in the last two,
           pooling down to one feature vector per 4 image columns
   -> bidirectional GRU or LSTM (2 layers, dropout 0.2 by default)
   -> linear layer to (vocabulary + CTC blank)
   -> CTC loss; greedy decoding at test time
```

The CNN has 960,768 parameters at the default width. `--rnn none` removes the recurrent
layers. `--no-cnn` feeds raw pixel columns to the RNN. The checkpoint with the lowest
validation CER is saved as `best.pt`, and the test set is evaluated only on that
checkpoint.

## Parameter budgets

`research/parameter_matcher.py` searches hidden sizes so that GRU and LSTM models land
on the same total parameter count and writes the result to `configs/matched_budgets.json`:

| Budget | BiGRU hidden / params | BiLSTM hidden / params |
|---|---:|---:|
| 0.5M | 8 / 976,144 | 8 / 980,816 |
| 1M | 18 / 999,584 | 14 / 998,480 |
| 2M | 175 / 1,996,848 | 149 / 2,005,040 |
| 4M | 322 / 4,003,104 | 275 / 3,996,848 |

Known limitation: with the default CNN (about 0.96M parameters), the "0.5M" and "1M"
budgets leave only about 15k to 39k parameters for the recurrent layers and classifier,
so those two budgets are not meaningful iso-parameter comparisons of the RNN. The
matcher also starts at hidden size 8 for every budget and does not fail when a target is
out of reach, so the 0.5M entries stay at hidden size 8. A configurable CNN width and a
matcher that fails loudly are on the roadmap.

## Repository layout

```
.
├── research/                     # the experiments
│   ├── train.py                  # one training run
│   ├── run_experiments.py        # grid over budgets, models and seeds
│   ├── evaluate.py               # test-set evaluation of a checkpoint
│   ├── aggregate_results.py      # mean/std over seeds and a paired t-test
│   └── parameter_matcher.py      # finds matched hidden sizes
├── hcr/
│   ├── crnn.py                   # CNN + BiGRU/BiLSTM + CTC model and greedy decoder
│   ├── datasets/iam_dataset.py   # IAM-line loader and padding collate function
│   ├── metrics.py                # CER and WER (jiwer) and NumPy report helpers
│   └── utils.py                  # seeding and device selection
├── configs/matched_budgets.json  # hidden size per budget and model
├── legacy/                       # earlier scripts kept for reference (not part of the study)
├── requirements.txt
├── LICENSE
└── README.md
```

Other files from the earlier app and CLI work (`app.py`, `smoke_test.py`, the old paper
and several modules in `hcr/`) are still in the repository but are not part of this
study.

## Setup

Requires Python 3.10 or newer and a CUDA GPU for reasonable training time (an NVIDIA T4
takes about 17 seconds per epoch for the 1M-parameter model).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Kaggle or Colab

Enable a GPU and internet access, then:

```python
import os, subprocess, sys
subprocess.run(["git", "clone",
    "https://github.com/Deeksh254/Handwritten-Character-Recognition.git"], check=True)
os.chdir("Handwritten-Character-Recognition")
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "jiwer", "datasets", "opencv-python", "scipy"], check=True)
```

Run the repository commands from the repository root. Kaggle and Colab sessions are
wiped when they end, so copy `runs/` to persistent storage. For long jobs on Kaggle, use
Save Version with Save & Run All so the run continues after you close the tab.

## Usage

All commands run from the repository root.

Quick smoke test (a few minutes on a GPU):

```bash
python -m research.train --rnn gru --hidden 18 --epochs 1 --batch-size 32 \
    --max-train 128 --max-val 64 --out-dir runs/smoke
```

One training run:

```bash
python -m research.train --rnn lstm --hidden 149 --seed 42 --epochs 30 \
    --batch-size 32 --lr 0.001 --out-dir runs/iam_grid/2M_lstm_s42
```

Main options: `--rnn {gru,lstm,none}`, `--hidden`, `--num-layers`, `--dropout`,
`--no-cnn`, `--epochs`, `--batch-size`, `--lr`, `--seed`, `--img-height`, `--max-train`,
`--max-val`, `--out-dir`.

Matched budgets:

```bash
python -m research.parameter_matcher        # writes configs/matched_budgets.json
```

Experiment grid (GRU and LSTM, five seeds, skips finished runs):

```bash
python -m research.run_experiments --budgets 1M 2M 4M --models gru lstm \
    --epochs 30 --batch-size 32
python -m research.run_experiments --dry-run       # print commands only
```

Default seeds are `42 123 2024 7 99` and the default output root is `runs/iam_grid`. A
run is skipped when its `history.json` already exists.

Evaluate a checkpoint on the test set:

```bash
python -m research.evaluate --checkpoint runs/iam_grid/2M_lstm_s42/best.pt
```

Aggregate over seeds:

```bash
python -m research.aggregate_results --runs-dir runs/iam_grid --out runs/summary.json
```

### Files written for each run

| File | Content |
|---|---|
| `config.json` | All arguments, parameter count, vocabulary size |
| `vocab.json` | Character vocabulary |
| `best.pt` | Checkpoint with the lowest validation CER |
| `history.json` | Per-epoch training loss, validation CER and WER, time |
| `test_metrics.json` | Test CER and WER, number of samples (after `research.evaluate`) |
| `test_predictions.json` | Reference and predicted text for every test line (after `research.evaluate`) |

New runs are ignored by Git (`/runs/` and `*.pt` are in `.gitignore`). Copy the small
result files you want to keep (configs, histories, metrics) into a tracked `results/`
folder.

## Experimental protocol

- Fixed across all runs: data splits, vocabulary, preprocessing, AdamW optimizer,
  learning rate 1e-3, batch size 32, gradient clipping at 5.0, 30 epochs.
- Seeds: 42, 123, 2024, 7, 99.
- Model selection uses validation CER only. The test set is evaluated once per run on
  the selected checkpoint.
- Metrics: CER and WER with `jiwer` (greedy CTC decoding, no language model).
- Reported statistics: mean and standard deviation over seeds for CER and WER.
  `research.aggregate_results` also runs a paired t-test on test CER over matching seed
  scores when at least two seeds are present. A paired bootstrap over test lines and
  multiple-comparison correction are not implemented yet (see [Roadmap](#roadmap)).

## Preliminary observation

A single complete 1M-budget BiGRU run (seed 42) reached 16.57% validation CER and 21.44%
test CER (56.58% WER). This used the small-RNN configuration described under Known
limitations, so it is a pipeline check, not a result. It will be replaced once the full
grid has run.

## Roadmap

- [x] IAM-line loader with variable-width padding for CTC
- [x] Configurable CRNN (`--rnn none|gru|lstm`, `--no-cnn`)
- [x] Training, evaluation and aggregation scripts
- [x] Resume-safe experiment runner (skips finished runs)
- [ ] Configurable CNN width so that 0.5M and 1M budgets are meaningful
- [ ] Parameter matcher that searches hidden size and layers and fails loudly when a target is unreachable
- [ ] Learning-rate schedule and data augmentation, then freeze the recipe
- [ ] Per-epoch history logging and a completion marker for every run
- [ ] Ablation runner for the four architectures
- [ ] Latency measurement (CPU, batch size 1, warm-up, median and 95th percentile)
- [ ] Paired bootstrap and multiple-comparison correction
- [ ] Figures: CER vs parameters, CER vs latency, Pareto frontier, error analysis
- [ ] Second dataset
- [ ] Optional: distillation from a BiLSTM teacher to a BiGRU student

## Known limitations

- The default CNN dominates the parameter count at small budgets (see above).
- Training currently uses a constant learning rate and no augmentation, and the
  validation curve is noisy from epoch to epoch.
- `zero_infinity=True` in the CTC loss hides samples whose downsampled width is shorter
  than the transcript. These are not yet counted or logged.
- Evaluation does not yet check that a run finished training.
- The loader drops target characters that are not in the training vocabulary, and there
  is no text normalization step.
- No writer IDs are available in the Hugging Face copy of the dataset.
- Results come from one dataset (IAM) and greedy decoding only.

## References

- B. Shi, X. Bai, C. Yao, "An end-to-end trainable neural network for image-based sequence recognition and its application to scene text recognition," IEEE TPAMI, 2017.
- A. Graves, S. Fernandez, F. Gomez, J. Schmidhuber, "Connectionist temporal classification: Labelling unsegmented sequence data with recurrent neural networks," ICML, 2006.
- K. Cho et al., "Learning phrase representations using RNN encoder-decoder for statistical machine translation," EMNLP, 2014.
- U.-V. Marti, H. Bunke, "The IAM-database: An English sentence database for offline handwriting recognition," IJDAR, 2002.

## License

MIT. See `LICENSE`. The IAM database and the Hugging Face dataset have their own terms
of use.
