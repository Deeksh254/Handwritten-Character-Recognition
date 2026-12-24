# Handwritten Character Recognition — line-level research pipeline

Compare compact CTC line recognisers under **matched parameter budgets** on
handwritten text lines: CNN + linear, CNN + BiGRU, CNN + BiLSTM and a raw-pixel BiGRU
baseline, plus a BiLSTM → BiGRU distillation sweep and error/risk–coverage analysis.

This repository is research-only: no API, web app or backend. Scope, research
question and non-goals are in [`docs/SCOPE.md`](docs/SCOPE.md).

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
  `.,;:!?'"()-/&` → collapse whitespace and strip. Letter case is preserved.
  Vocabulary: 76 characters, CTC blank at index 0 (77 outputs).
- **Images:** grayscale, ink = 1 and paper = 0, height 64 px, aspect ratio kept, width
  capped at 2048 and right-padded to a multiple of 4 (`T = W / 4`). Optional
  augmentation (`--augment`): stroke change (dilate/erode), small affine transform
  (rotation ±2°, shear ±0.12, scale 0.92–1.08, shift) and Gaussian noise.

## Experiment grid

The default plan is **140 runs per dataset**:

| Subset | Runs | Seeds | What |
|---|---|---|---|
| `headline` | 80 | 5 (0–4) | 4 budgets × (CNN + linear, CNN + BiGRU, CNN + BiLSTM, raw-pixel BiGRU) |
| `sweep` | 32 | 1 (0) | 4 budgets × 2 RNN families × 4 nearest hidden-size rivals per matched budget |
| `capacity` | 28 | 1 (0) | Fixed CNN width 1.0: hidden {64, 128, 256, 384} × layers {1, 2, 3} for GRU and LSTM (24 runs), plus CNN widths {0.5, 1.0, 1.5} at hidden 128, layers 2 for both families (width 1.0 is already a grid point, so 4 extra runs) |

The matched budgets (`research/matched_budgets.json`, vocab size 76, tolerance 3 %)
follow fixed rules: **GRU and LSTM share one CNN width and layer count; only the
hidden size differs; the RNN must hold at least 40 % of all parameters.** The matcher
searches CNN width 0.25–1.5, layers 1–3 and hidden 16–512 (step 4) and raises
`ParameterMatchError` if no shared `(cnn_width, layers)` puts both families within
3 % of the target. The raw-pixel BiGRU baseline is matched separately.

| Budget | CNN + BiGRU | CNN + BiLSTM | raw-pixel BiGRU |
|---|---|---|---|
| 0.5M | w0.5 h144 l1, 499,757 (RNN 47.4 %) | w0.5 h120 l1, 499,325 (RNN 48.1 %) | h248 l1, 505,501 |
| 1M | w0.75 h188 l1, 1,000,789 (RNN 43.1 %) | w0.75 h156 l1, 1,001,765 (RNN 43.6 %) | h364 l1, 995,253 |
| 2M | w0.25 h208 l3, 1,997,037 | w0.25 h180 l3, 2,003,477 | h212 l3, 2,009,413 |
| 4M | w1.25 h220 l3, 3,997,557 | w1.25 h188 l3, 3,999,077 | h396 l2, 3,986,213 |

Notes: the full-width CNN alone is 960,768 parameters, so `--cnn-width` is required to
reach the smaller budgets. `CNN + linear` keeps the budget's CNN width with `--rnn none`.
Regenerate the file with `python -m research.parameter_matcher`.

**Capacity trend caveat.** Within one budget the GRU-vs-LSTM comparison is clean,
because both families share the same CNN width and layer count. Between budgets the
CNN changes too (for example width 0.25 with 3 layers at 2M, width 1.25 with 3 layers
at 4M). Do not read a capacity trend across the matched-budget series. For the
question "does the advantage depend on capacity", use only the fixed-CNN capacity
sweep (width 1.0 hidden x layers grid, plus the width-only points), and state this in
the paper.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Kaggle / Colab

On Kaggle, torch, numpy, pandas, matplotlib and pytest are already installed. Install
only the packages that are missing instead of `pip install -r requirements.txt`
(which can replace the preinstalled GPU torch build):

```python
import importlib.util, subprocess, sys
for package, module in [
    ("jiwer", "jiwer"),
    ("datasets", "datasets"),
    ("opencv-python-headless", "cv2"),
    ("scipy", "scipy"),
]:
    if importlib.util.find_spec(module) is None:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", package])
```

## Run order

Run all commands from the repo root. Full training needs the datasets and a GPU; the
pipeline works on CPU for smoke checks. For the capacity sweep use
`--no-headline --no-sweep --capacity-seeds 0`.

```bash
# 0. Smoke test (offline tiny fixtures)
pytest -q

# 1. Reproducibility check (same tiny CPU config twice, same seed, CER to 3 decimals)
pytest -q -k reproducible

# 2. Four baselines, one seed (linear, GRU, LSTM, raw-pixel GRU at every budget)
python -m research.run_experiments --dataset iam --headline-seeds 0 \
  --no-sweep --no-capacity --epochs 30 --augment

# 3. Headline grid on IAM (5 seeds) + the wider sweep
python -m research.run_experiments --dataset iam --epochs 30 --augment \
  --no-capacity

# 4. Capacity sweep (24 hidden x layers runs + 4 CNN-width runs, one seed)
python -m research.run_experiments --dataset iam --epochs 30 --augment \
  --no-headline --no-sweep --capacity-seeds 0 \
  --capacity-cnn-width 0.5 1.0 1.5

# 5. NorHand (same grid + capacity)
python -m research.run_experiments --dataset norhand --epochs 30 --augment

# 6. Analysis: summary (CER, WER), statistics, figures
python -m research.aggregate_results summary --runs-root runs/research
python -m research.aggregate_results tests   --runs-root runs/research
python -m research.make_figures --runs-root runs/research --out figures

# 7. Distillation: frozen BiLSTM teacher -> BiGRU student with the same CNN
python -m research.distill --teacher runs/research/iam-1m-lstm-s0 --epochs 20 \
  --alphas 0 0.3 0.5 0.7 --taus 1 2 4
# after choosing the best (alpha, tau), rerun it over seeds (include alpha=0 per seed):
python -m research.distill --teacher runs/research/iam-1m-lstm-s0 --epochs 20 \
  --alphas 0 0.5 --taus 2 --seeds 0 1 2 3 4

# Dry-run to print all planned commands; single run / evaluate / latency
python -m research.run_experiments --dataset iam --dry-run
python -m research.train --dataset iam --budget 1m --rnn gru --seed 0 --augment
python -m research.evaluate --run runs/research/iam-1m-gru-s0
python -m research.latency --run runs/research/iam-1m-gru-s0 --also-cuda
```

### What each script does

- `research/parameter_matcher.py` — picks one shared `(cnn_width, layers)` for GRU and
  LSTM per budget and tunes only hidden (within 3 %, RNN share ≥ 40 %); stores the
  CNN/RNN/FC parameter split and the nearest hidden-size rivals (used by the sweep).
  Raw-pixel BiGRU is matched separately.
- `hcr/crnn.py` — one configurable `CRNN` (CNN width multiplier, `rnn none|gru|lstm`,
  hidden, layers, depthwise CNN fallback) and `PixelCRNN` (raw pixels). Existing
  checkpoints load with `load_crnn`.
- `hcr/datasets/` — IAM and NorHand line loaders returning the same fields, cached
  manifests, normalization, augmentation and batch padding.
- `research/train.py` — cosine/OneCycle scheduler, weight decay flag, augmentation flag,
  seeds for Python/NumPy/PyTorch/CUDA plus deterministic cuDNN flags. Counts samples
  whose frames are shorter than the CTC requirement (`masked_train_samples`). Writes
  `history.json` every epoch and `done.json` at the end.
- `research/run_experiments.py` — runs the headline, sweep and capacity plans; skips a
  run only if `done.json` exists; appends every finished run once to `results.csv`.
- `research/evaluate.py` — refuses runs without `done.json`; writes per-line CER,
  exact match and mean CTC confidence (`confidence` = mean max softmax probability over
  valid frames) to `test_predictions.jsonl`, and CER, **WER** (`hcr.metrics.compute_wer`,
  jiwer), exact match, parameter count and vocabulary to `test_metrics.json`. Old runs
  with `test_summary.json` are still read.
- `research/latency.py` — CPU batch-1 timing: 20 warm-up lines, 200 timed lines, median
  and 95th percentile; optional CUDA row.
- `research/aggregate_results.py` — mean ± std per config (CER, WER, exact match,
  latency); paired bootstrap over test lines (95 % CI, p-value), Wilcoxon signed-rank
  over writers if present else lines, Holm correction across budgets; `compare` builds a
  comparison table for two result folders. The `summary` command overwrites
  `results/summary.csv` on every run, so reruns do not create duplicate rows. Capacity
  runs are labelled `capacity`.
- `research/make_figures.py` — CER vs parameters and CER vs latency with Pareto
  frontiers (all finished configs, including the capacity and CNN-width points), Pareto
  table, training curves, character confusions, qualitative examples, **error breakdown**
  (substitution / insertion / deletion rates), **CER by line length**, and
  **risk–coverage** (CER on accepted lines vs review rate = 1 − coverage, accepting
  lines from the highest mean CTC confidence down).
- `research/distill.py` — `(1−α)·CTC + α·τ²·KL(teacher ‖ student)` on per-frame logits
  with a shared CNN width. **The student CNN is initialized from scratch (random init);
  it does not copy the teacher CNN weights** (`student_cnn_init = "scratch"`).
  Sweeps α and τ on validation CER and reports gap closure against the scratch student
  (α = 0) **of the same seed** and the teacher. `--seeds` reruns the chosen (α, τ) over
  several seeds (one α = 0 run per seed is included); `--seed` still works when
  `--seeds` is not given. Rows are merged into an existing `distill_results.csv`.

**Reproducibility:** CPU runs are deterministic for a fixed seed. The test
`test_cpu_training_is_reproducible_for_same_seed` trains the same tiny CPU config twice
with the same seed and compares CER and WER to three decimals. PyTorch's CUDA CTC loss
has no deterministic kernel, so **GPU runs agree only within seed noise** (not to three
decimals); the Phase 1 gate waits until the CPU reproducibility test passes.

## Where the results go

```
research/matched_budgets.json        generated budgets (committed)
runs/research/
├── results.csv                      append-only; one row per finished run (CER + WER)
└── <run-name>/                      e.g. iam-1m-gru-s0, iam-capacity-gru-h64-l1-s0
    ├── best.pt                      best validation-CER checkpoint (model + config)
    ├── history.json                 written after every epoch
    ├── done.json                    written at the end: seed, config, parameter split,
    │                                best val CER, training time, peak GPU memory, masked count
    ├── test_predictions.jsonl       after evaluate: per-line reference/hypothesis/CER/
    │                                exact match/confidence
    ├── test_metrics.json            after evaluate: CER, WER, exact match, mean confidence,
    │                                params, vocabulary
    └── latency.json                 after latency: CPU (and optional GPU) timings
results/                             generated outputs; NOT ignored, commit the final files
├── summary.csv                      after aggregate_results summary (overwritten each run, includes test WER)
└── statistics.csv / statistics.json after aggregate_results tests
figures/                             generated outputs; NOT ignored, commit the final files
├── cer_vs_params.png, cer_vs_latency.png
├── pareto_table.csv / pareto_table.md
├── training_curves.png
├── character_confusions.csv / .md / character_confusion.png
├── error_breakdown.csv / .md / error_breakdown.png
├── cer_by_line_length.csv / cer_by_line_length.png
├── risk_coverage.csv / risk_coverage.png
└── qualitative_examples.md
runs/research/distill/               after distill: per (seed, alpha, tau) run folders,
                                     distill_results.csv, distill_summary.json
data/manifests/                      cached split/vocabulary JSON; NOT ignored (the rest of data/ is)
```

Runs without `done.json` (crashed or half-finished) are ignored by evaluation,
aggregation and figures. The cached `data/manifests/*.json` files hold text only (no
images), so they are small and meant to be committed as the fixed split definition;
check their size before committing. The `results/` and `figures/` folders are not
ignored either, so the final summary tables, statistics and figures can be committed.

**Status:** all code paths are tested on tiny offline fixtures
(`tests/test_research_pipeline.py`: 19 passed, 1 skipped when `runs/crnn/best.pt` is
absent). The full IAM/NorHand training sweeps, capacity sweep and distillation sweep
have not been run in this repository yet; the commands above produce the result files
when executed with the datasets and GPU time.

## License

MIT. See `LICENSE`.
