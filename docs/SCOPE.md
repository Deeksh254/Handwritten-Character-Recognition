# Scope

## Research question

At the same parameter budget, does a CNN + BiGRU recogniser match or beat a
CNN + BiLSTM recogniser on handwritten text lines — and does the answer depend on
budget, dataset, or distillation from a BiLSTM teacher? The comparison must be
fair: both RNN families share one CNN width and layer count, differ only in hidden
size, and keep the RNN at 40 % or more of the model parameters.

## Contributions

1. **Matched-budget protocol.** `research/parameter_matcher.py` picks one shared
   `(cnn_width, layers)` per budget for GRU and LSTM and tunes only the hidden
   size, within 3 % of the target total parameters and with RNN parameters at
   40 % or more of the total. Budgets: 0.5M, 1M, 2M, 4M (vocab 76 + blank = 77
   outputs). A raw-pixel BiGRU baseline is matched separately.
2. **Headline comparison on two datasets.** CNN + linear, CNN + BiGRU, CNN + BiLSTM
   and raw-pixel BiGRU on IAM line level and NorHand v1 line level; 5 seeds for
   headline configs and 1 seed for the nearest rival grid points (wider sweep).
   Paired bootstrap over test lines (95 % CI, p-value), Wilcoxon signed-rank over
   lines, Holm correction across budgets. CER and WER are reported, plus CPU
   latency and Pareto fronts (CER vs parameters, CER vs latency).
3. **Capacity sweep.** Fixed CNN width 1.0: hidden {64, 128, 256, 384} × layers
   {1, 2, 3} for GRU and LSTM (24 runs), plus CNN widths {0.5, 1.0, 1.5} at
   hidden 128, layers 2 (width 1.0 is the grid point; 2 extra widths × 2 families
   = 4 runs). One seed; feeds the Pareto plots. **This fixed-CNN sweep is the evidence
   for the capacity question.** Within one matched budget, GRU and LSTM share the CNN
   width and layer count, so that comparison is clean. Across matched budgets the CNN
   width and layers differ (for example width 0.25, 3 layers at 2M; width 1.25,
   3 layers at 4M), so a trend across budgets mixes RNN size with CNN changes; the
   paper must say this and must not use it as a capacity trend.
4. **Error analysis.** Substitution / insertion / deletion rates, CER by
   reference length, and risk–coverage curves (CER on accepted lines vs review
   rate, accepting lines from the highest mean CTC confidence).
5. **Distillation.** Frozen BiLSTM teacher → BiGRU student with the same CNN
   width. The student CNN is initialized **from scratch** (random init); the
   student never copies the teacher CNN weights. Alpha and tau are swept on
   validation CER; the best pair is rerun over several seeds (`--seeds`).
   Gap closure is computed against the scratch student (alpha = 0) of the same
   seed.
6. **Reproducibility.** CPU training is deterministic for a fixed seed; a test
   trains the same tiny CPU config twice and compares CER to three decimals. GPU
   runs (CUDA CTC has no deterministic kernel) agree only within seed noise.

## Non-goals

- No API, web app, backend or deployment code. This repository is research-only.
- No transformer or pretrained recognisers (TrOCR and similar), and no comparison
  against the old CharCNN / HOG / SVM baselines.
- No new datasets. IAM line level (`Teklia/IAM-line`) and NorHand v1 line level
  (`Teklia/NorHand-v1-line`) only.
- No writer-level claims: the Hugging Face copies have no writer IDs, so tests use
  test lines. NorHand splits are document-level, not writer-independent.
- No broad hyperparameter search beyond the capacity sweep; no language model or
  post-processing.
- No capacity claim from the matched-budget series across budgets: CNN width and
  layers change between budgets. Only the fixed-CNN capacity sweep supports
  capacity-dependence claims, and the paper must state this limitation.

## Venue

Target venue: ICDAR (International Conference on Document Analysis and
Recognition) short paper, with DAS (Document Analysis Systems) workshop as a
fallback. Results and tables are produced only by the commands in `README.md`.
