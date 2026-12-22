# Handwritten Character Recognition — line-level research pipeline

Compare compact CTC line recognisers under **matched parameter budgets** on
handwritten text lines: CNN + linear, CNN + BiGRU, CNN + BiLSTM and a raw-pixel BiGRU
baseline, plus a BiLSTM → BiGRU distillation sweep.

Everything here is research code. The old Gradio app, CharCNN/HOG/TrOCR baselines and
the earlier paper are archived in `legacy/` (see `legacy/README.md`).

## Datasets

| Dataset | Source / license | Image height | Writer IDs | Splits |
|---|---|---|---|---|
| IAM line level | `Teklia/IAM-line` on Hugging Face; MIT on the HF mirror; 10,373 English lines | 128 px → resized to 64 | **None** in the HF copy (`image`, `text` only) | Published IAM train/validation/test split |
| NorHand v1 line level | `Teklia/NorHand-v1-line` on Hugging Face; MIT on the HF mirror; Norwegian Bokmål | 128 px → 64 | **None** in the HF copy | Published train/validation/test split, used as **document-level** splits |

- **Writer IDs:** the Hugging Face copies have no writer metadata, so per-writer
  analysis is dropped. Statistical tests run over test **lines**. The pipeline still
  groups by writer if a manifest carries `writer_id`. Writer independence of the
  NorHand splits is not claimed; IAM splits are the published ones, used as-is.
- **Cache:** the first run downloads the dataset and writes the splits, vocabulary and
  normalization rules once to `data/manifests/iam_line.json` (or
  `data/manifests/norhand_v1_line.json`). Later runs reuse that file.
- **Text normalization** (same function for train and test, stored in the manifest and
  checked on load): Unicode NFKC → curly quotes and dashes to ASCII, special spaces to
  a space → keep only `CHARSET` = space, ASCII letters, digits and
  `.,;:!?'"-()/&` → collapse whitespace and strip. Letter case is preserved.
  Vocabulary: 76 characters, CTC blank at index 0 (77 outputs).
- **Images:** grayscale, ink = 1 and paper = 0, height 64 px, aspect ratio kept, width
  capped at 2048 and right-padded to a multiple of 4 (`T = W / 4`). Optional
  augmentation (`--augment`): stroke change (dilate/erode), small affine transform
  (rotation ±2°, shear ±0.12, scale 0.92–1.08, shift) and Gaussian noise.

## Experiment grid

The **headline ablations** run for every parameter budget: CNN + linear (`--rnn none`),
CNN + BiGRU, CNN + BiLSTM and BiGRU on raw pixels (`--no-cnn`). Headline configs use
**5 seeds** (0–4); the **wider sweep** uses the 4 nearest rival grid points per
GRU/LSTM match with **1 seed** (0). That is 80 headline + 32 sweep = **112 planned runs
per dataset**.

Matched budgets (`research/matched_budgets.json`, vocab size 76, tolerance 3 %). The
matcher searches hidden 16–512 (step 8), layers 1–3 and CNN width 0.25–1.5 for each
budget and family, and raises `ParameterMatchError` if the closest match is more than
3 % away:

| Budget | CNN + BiGRU | CNN + BiLSTM | raw-pixel BiGRU |
|---|---|---|---|
| 0.5M | w0.5 h144 l1, 499,757 | w0.5 h120 l1, 499,325 | h248 l1, 505,501 |
| 1M | w1.0 h16 l3, 999,213 | w0.75 h96 l2, 1,001,165 | h192 l2, 992,717 |
| 2M | w0.25 h208 l3, 1,997,037 | w0.5 h400 l1, 1,998,445 | h280 l2, 2,039,037 |
| 4M | w0.5 h288 l3, 4,000,397 | w1.25 h240 l2, 4,002,797 | h304 l3, 4,056,045 |

Notes: the full-width CNN alone is 960,768 parameters, so `--cnn-width` is required to
reach the smaller budgets. `CNN + linear` keeps the budget's CNN width with `--rnn none`.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Commands

Run all commands from the repo root.

```bash
# 1. Regenerate the matched budgets (optional; the JSON is committed)
python -m research.parameter_matcher

# 2. Run the headline ablations (5 seeds) + the wider sweep (1 seed)
python -m research.run_experiments --dataset iam --epochs 30 --augment
python -m research.run_experiments --dataset norhand --epochs 30 --augment
python -m research.run_experiments --dataset iam --dry-run    # only print commands

# 3. One training run (matched budget, or explicit flags)
python -m research.train --dataset iam --budget 1m --rnn gru --seed 0 --augment \
  --epochs 30 --scheduler cosine --weight-decay 1e-4
python -m research.train --dataset iam --budget 0.5m --no-cnn --seed 0

# 4. Evaluate a finished run on the test split / measure latency
python -m research.evaluate --run runs/research/iam-1m-gru-s0
python -m research.latency --run runs/research/iam-1m-gru-s0 --also-cuda

# 5. Aggregate results and run statistics
python -m research.aggregate_results summary --runs-root runs/research
python -m research.aggregate_results tests   --runs-root runs/research
python -m research.aggregate_results compare --a runs/a --b runs/b

# 6. Figures and tables
python -m research.make_figures --runs-root runs/research --out figures

# 7. Distillation: frozen BiLSTM teacher -> BiGRU student with the same CNN
python -m research.distill --teacher runs/research/iam-1m-lstm-s0 --epochs 20 \
  --alphas 0 0.3 0.5 0.7 --taus 1 2 4

# Tests and lint
pytest
ruff check research hcr/crnn.py hcr/datasets tests
```

### What each script does

- `research/parameter_matcher.py` — grid search over CNN width, hidden size and layers
  for GRU, LSTM and raw pixels; stores the CNN/RNN/FC parameter split and the nearest
  rivals (used by the sweep).
- `hcr/crnn.py` — one configurable `CRNN` (CNN width multiplier, `rnn none|gru|lstm`,
  hidden, layers, depthwise CNN fallback) and `PixelCRNN` (raw pixels). Existing
  checkpoints load with `load_crnn`.
- `hcr/datasets/` — IAM and NorHand line loaders returning the same fields, cached
  manifests, normalization, augmentation and batch padding.
- `research/train.py` — cosine/OneCycle scheduler, weight decay flag, augmentation flag,
  seeds for Python/NumPy/PyTorch/CUDA plus deterministic cuDNN flags. Counts samples
  whose frames are shorter than the CTC requirement (`masked_train_samples`). Writes
  `history.json` every epoch and `done.json` at the end.
- `research/run_experiments.py` — runs the grid; skips a run only if `done.json`
  exists; appends every finished run once to `results.csv`.
- `research/evaluate.py` — refuses runs without `done.json`; writes per-line CER and
  exact match plus parameter count and vocabulary.
- `research/latency.py` — CPU batch-1 timing: 20 warm-up lines, 200 timed lines, median
  and 95th percentile; optional CUDA row.
- `research/aggregate_results.py` — mean ± std per config; paired bootstrap over test
  lines (95 % CI, p-value), Wilcoxon signed-rank over writers if present else lines,
  Holm correction across budgets; `compare` builds a comparison table for two result
  folders.
- `research/make_figures.py` — CER vs parameters and CER vs latency with Pareto
  frontiers, Pareto table, training curves, character-confusion table and qualitative
  success/failure examples.
- `research/distill.py` — `(1−α)·CTC + α·τ²·KL(teacher ‖ student)` on per-frame logits
  with a shared CNN; sweeps α and τ on validation CER and reports gap closure against
  the scratch student (α = 0) and the teacher.

**Reproducibility:** CPU runs are deterministic for a fixed seed. PyTorch's CUDA CTC
loss is not deterministic, so GPU runs are reproducible only "within seed noise", not
to three decimals.

## Where the results go

```
research/matched_budgets.json        generated budgets (committed)
runs/research/
├── results.csv                      append-only; one row per finished run
└── <run-name>/                      e.g. iam-1m-gru-s0
    ├── best.pt                      best validation-CER checkpoint (model + config)
    ├── history.json                 written after every epoch
    ├── done.json                    written at the end: seed, config, parameter split,
    │                                best val CER, training time, peak GPU memory, masked count
    ├── test_predictions.jsonl       after evaluate: per-line reference/hypothesis/CER/exact
    ├── test_summary.json            after evaluate: CER, exact match, params, vocabulary
    └── latency.json                 after latency: CPU (and optional GPU) timings
results/
├── summary.csv                      after aggregate_results summary
└── statistics.csv / statistics.json after aggregate_results tests
figures/                             after make_figures
├── cer_vs_params.png, cer_vs_latency.png
├── pareto_table.csv / pareto_table.md
├── training_curves.png
├── character_confusions.csv / .md / character_confusion.png
└── qualitative_examples.md
runs/research/distill/               after distill: per (alpha, tau) run folders,
                                     distill_results.csv, distill_summary.json
data/manifests/                      cached split/vocabulary JSON (ignored by Git)
```

Runs without `done.json` (crashed or half-finished) are ignored by evaluation,
aggregation and figures.

**Status:** all code paths are tested on tiny offline fixtures
(`tests/test_research_pipeline.py`, 18 tests). The IAM/NorHand training sweeps and the
distillation sweep have not been run yet; the commands above produce the result files
when executed with the datasets and GPU time.

## Legacy

`legacy/` holds the archived Gradio app, smoke checks, the earlier paper and the
CharCNN/HOG/TrOCR baselines. See `legacy/README.md`. The old checkpoint
`runs/crnn/best.pt` and the old benchmark files are untracked (they stay on disk under
`runs/`, which is ignored by Git).

## License

MIT. See `LICENSE`.
