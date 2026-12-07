# Handwritten Character Recognition

Recognise handwritten digits and letters using image processing + deep learning.

- **Datasets:** MNIST (digits) and EMNIST (digits, letters, balanced, byclass, bymerge), downloaded automatically by torchvision
- **App model:** One CRNN (CNN + bidirectional GRU + CTC) handles single characters, words/lines, and paragraph line crops
- **Character baseline:** SE-ResNet CharCNN remains available for isolated-character CLI prediction and comparison
- **Text baseline:** TrOCR `base-handwritten` remains available for CLI line recognition and comparison
- **Comparison baseline:** HOG (Histogram of Oriented Gradients) features with a multiclass linear SVM trained on the same MNIST/EMNIST splits
- **API service:** FastAPI (`api/`) exposes recognition, async jobs, feedback and Prometheus metrics with API keys and rate limiting
- **Web app:** Gradio UI (`app.py`) for local experimentation; the production client in `web/` is served by the API at `/`
- **Evaluation:** CER/WER evaluation and a manifest-driven TrOCR fine-tuning workflow for labeled line images

## Project structure

```
handwritten-char-recognition/
├── app.py              # Gradio demo (local experimentation)
├── api/                # FastAPI service
│   ├── main.py         # routes, middleware and app factory
│   ├── inference.py    # lazy CRNN engine + image decoding
│   ├── security.py     # API keys and sliding-window rate limiting
│   ├── worker.py       # Postgres-backed async job worker
│   ├── db.py           # async SQLAlchemy engine and sessions
│   ├── models.py       # api_keys, feedback and jobs tables
│   ├── schemas.py      # request/response models and mode validation
│   ├── metrics.py      # Prometheus counters and histograms
│   └── config.py       # HCR_* settings
├── web/                # Web client served by the API
├── tests/              # API tests (in-memory SQLite, fake recogniser)
├── Dockerfile          # CPU-only API image
├── docker-compose.yml  # API + Postgres
├── requirements-api.txt   # API-only dependencies (no PyTorch)
├── requirements-test.txt  # API tests (pytest + httpx)
├── pyproject.toml      # ruff and pytest configuration
├── smoke_test.py       # CNN, CRNN, HOG, and preprocessing smoke checks
├── hcr/
│   ├── data.py         # MNIST/EMNIST loading, orientation fix, train/val/test split
│   ├── model.py        # CharCNN (SE-ResNet)
│   ├── train.py        # training loop (AdamW + OneCycleLR + augmentation)
│   ├── evaluate.py     # accuracy, classification report, confusion matrix
│   ├── train_hog_svm.py # HOG feature extraction and linear SVM benchmark
│   ├── metrics.py      # NumPy classification report (no scikit-learn)
│   ├── preprocess.py   # OpenCV thresholding + character segmentation
│   ├── predict.py      # CharCNN single-character and TrOCR text CLI
│   ├── htr.py          # TrOCR line crops, page deskew, and line detection
│   ├── train_htr.py    # fine-tune TrOCR on labeled line images
│   ├── evaluate_htr.py # real-image CER/WER evaluation
│   ├── crnn.py         # CNN + selectable BiLSTM/BiGRU + CTC model
│   ├── compare_crnn.py # seeded synthetic BiLSTM/BiGRU comparison and real-word examples
│   └── utils.py
├── samples/runs/       # example training histories and reports
├── requirements.txt
└── README.md
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Backend service (FastAPI)

The production-facing service lives in `api/` and serves a self-contained web client
from `web/`. It uses the same CRNN checkpoint as the Gradio demo, with Postgres for
feedback, issued API keys and async jobs.

```bash
pip install -r requirements.txt          # includes the API and ML stack
uvicorn api.main:app --reload            # http://127.0.0.1:8000
```

Without a trained checkpoint the service still boots, reports `model_ready: false` on
`/health`, and returns `503` from recognition until
`runs/crnn/best.pt` exists. For API-only work (docs, tests) use
`pip install -r requirements-api.txt`: PyTorch is imported lazily on first inference
(OpenCV is included to validate uploads).

**How it fits together**

```
browser (web/)
   │  POST /v1/predict, /v1/jobs, /v1/feedback
   ▼
FastAPI (api/main.py)
   ├─ api key ──▶ rate limiter (sliding window)
   ├─ CRNNEngine (api/inference.py) ──▶ PyTorch checkpoint (lazy loaded)
   ├─ /v1/jobs ──▶ Postgres queue ──▶ background worker (api/worker.py)
   ├─ /v1/feedback ──▶ Postgres
   └─ /metrics ──▶ Prometheus exposition
```

- `api/main.py` builds the app, adds middleware and mounts the static client.
- `api/inference.py` wraps the checkpoint; torch is only imported on first inference.
- `api/security.py` resolves keys (environment or database) and enforces per-identity limits.
- `api/worker.py` consumes jobs; `api/db.py` owns the async engine and sessions.

**Request examples**

```bash
# Synchronous recognition
curl -X POST http://127.0.0.1:8000/v1/predict \
  -H "X-API-Key: local-dev-key" \
  -F "file=@samples/word.png" -F "mode=word" -F "dilate=1"

# Queue a page and poll for the result
curl -X POST http://127.0.0.1:8000/v1/jobs \
  -H "X-API-Key: local-dev-key" \
  -F "file=@samples/sentence.png" -F "mode=paragraph"
curl http://127.0.0.1:8000/v1/jobs/<job-id> -H "X-API-Key: local-dev-key"

# Public feedback
curl -X POST http://127.0.0.1:8000/v1/feedback \
  -H "Content-Type: application/json" \
  -d '{"rating": 5, "message": "Read my notes correctly", "page": "web"}'
```

A prediction returns `text`, per-line `confidence`, `warnings`, an optional
`annotated_image` data URL, `processing_ms` and the `request_id`.

**Endpoints**

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | Web client (upload/draw, confidence, annotated result, feedback) |
| GET | `/docs` | OpenAPI / Swagger UI |
| GET | `/health` | Liveness, database and model status |
| GET | `/metrics` | Prometheus exposition |
| GET | `/v1/models` | Recogniser metadata |
| POST | `/v1/predict` | Synchronous recognition (multipart image + mode) |
| POST | `/v1/jobs` | Queue recognition, returns `202` with a job id |
| GET | `/v1/jobs/{id}` | Job status and result |
| POST | `/v1/feedback` | Public feedback (1-5 rating + comment), rate limited per IP |
| GET | `/v1/feedback` | Feedback stats and recent entries (key required) |
| POST/GET/DELETE | `/v1/admin/keys` | Issue, list and revoke API keys (admin key required) |

Modes are `single`, `word`, and `paragraph`; `Word / Line` and `Paragraph / Page` are
accepted as aliases. Uploads are validated by content type (415), size (413 above
`HCR_MAX_UPLOAD_BYTES`), and decodability (422). Recognition failures return `503`
when the checkpoint is missing and `500` otherwise, and every response carries an
`X-Request-ID`.

**Configuration**

| Variable | Default | Purpose |
|---|---|---|
| `HCR_ENVIRONMENT` | `development` | `production` always requires an API key |
| `HCR_DATABASE_URL` | local SQLite `data/hcr.db` | Postgres in deployment (`postgresql+asyncpg://…`) |
| `HCR_CRNN_CHECKPOINT` | `runs/crnn/best.pt` | Recogniser checkpoint |
| `HCR_API_KEYS` | empty | `label:key` pairs allowed to call the API |
| `HCR_ADMIN_KEY` | empty | Unlocks `/v1/admin/keys` |
| `HCR_RATE_LIMIT_REQUESTS` | `60` | Requests per key per window |
| `HCR_ANONYMOUS_RATE_LIMIT_REQUESTS` | `30` | Requests per anonymous IP per window |
| `HCR_RATE_LIMIT_WINDOW_SECONDS` | `60` | Sliding-window length |
| `HCR_MAX_UPLOAD_BYTES` | `8388608` | Upload cap (8 MB) |
| `HCR_MAX_IMAGE_SIDE` | `2000` | Images are downscaled above this side |
| `HCR_CORS_ORIGINS` | `*` | Allowed browser origins, comma separated |
| `HCR_JOB_POLL_INTERVAL_SECONDS` | `0.5` | Worker poll interval |
| `HCR_DATABASE_ECHO` | `false` | Log SQL statements |

`DATABASE_URL` is also read, so managed Postgres providers work without renaming it.
See `.env.example` for a copy-paste template.

**API keys and rate limiting**

Set `HCR_API_KEYS="label:key,label:key"` (or issue keys with
`POST /v1/admin/keys` using `HCR_ADMIN_KEY`). Only SHA-256 digests are stored. When
`HCR_ENVIRONMENT=production`, a key is mandatory; locally, requests fall back to a
rate-limited anonymous tier so the web client works out of the box. Limits are
sliding windows per identity (`HCR_RATE_LIMIT_REQUESTS` per
`HCR_RATE_LIMIT_WINDOW_SECONDS`) and responses include `X-RateLimit-*` headers plus
`Retry-After` on `429`. The limiter is in-process: run one worker per instance, or
move it to Redis before scaling horizontally.

**Async jobs**

`POST /v1/jobs` stores the upload in Postgres and returns immediately; a background
worker claims queued rows (`FOR UPDATE SKIP LOCKED` on Postgres), runs recognition in a
thread pool, and writes the result back. Poll `GET /v1/jobs/{id}`; jobs are scoped to
the key (or anonymous IP) that created them.

**Metrics**

`/metrics` exposes request counts and latency by route, prediction outcomes and
confidence histograms, job transitions and queue depth, feedback counts by rating, and
rate-limit rejections — ready for Prometheus/Grafana.

**Docker and deployment**

```bash
docker compose up --build        # API on :8000, Postgres on :5432
```

The image installs CPU-only PyTorch and needs a checkpoint: mount a trained
`runs/crnn/best.pt` into `/app/runs` (compose already does this read-only). Run one
uvicorn worker per container. `.github/workflows/ci.yml` lints, runs the API tests,
builds the image on every PR, and on `main`/tags publishes
`ghcr.io/<owner>/<repo>` and calls `DEPLOY_HOOK_URL` when that secret is configured
(any platform that accepts a POST webhook) — deploy the published image wherever you
host containers and point `HCR_DATABASE_URL` at a managed Postgres.

Compose falls back to `web:change-me-in-env` and `change-me-admin-key` only when
`HCR_API_KEYS` / `HCR_ADMIN_KEY` are unset. Treat those as local placeholders: set real
values (or provide them from your platform's secret store) before exposing the service.

To run against Postgres without Docker:

```bash
export HCR_DATABASE_URL="postgresql+asyncpg://hcr:hcr@localhost:5432/hcr"
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

The `api_keys`, `feedback` and `jobs` tables are created at startup. There are no
schema migrations yet; add Alembic before changing columns on a live deployment.

**Tests**

```bash
pip install -r requirements-test.txt
pytest
```

The suite uses in-memory SQLite and a fake recogniser, so it runs without PyTorch or a
trained checkpoint.

## Usage

Run all commands from the repo root.

**1. Train**

```bash
python -m hcr.train --dataset mnist --epochs 10        # digits only (10 classes)
python -m hcr.train --dataset balanced --epochs 15     # digits + letters (47 classes)
python -m hcr.train --dataset letters --epochs 15      # letters A-Z (26 classes)
python -m hcr.train --dataset byclass --epochs 15      # 62 classes (case-sensitive)
```

Outputs go to `runs/<dataset>/`: `best.pt`, `history.json`, `training_curves.png`,
`classification_report.txt`, `confusion_matrix.png`.

**2. Evaluate a checkpoint**

```bash
python -m hcr.evaluate --checkpoint runs/balanced/best.pt
```

**Train the unified app CRNN**

```bash
python -m hcr.crnn --dataset balanced --rnn gru --epochs 10 --train-size 5000 --val-size 1000 --out-dir runs/crnn
```

The app loads `runs/crnn/best.pt` by default; set `HCR_CRNN_CHECKPOINT` to use another
CRNN checkpoint. The current checkpoint uses a bidirectional GRU and was trained for
10 epochs on 5,000 synthetic words per epoch. It reached 39.9% exact-match on 1,000
validation words. On a fixed 512-word synthetic test set it scored 17.78% CER, 58.59%
WER, and 41.41% exact match. These results are synthetic: the sequences are stitched
from EMNIST characters, not natural word-level handwriting.

**Compare HOG + linear SVM against CharCNN**

```bash
python -m hcr.train_hog_svm --dataset byclass --out-dir runs/benchmarks/hog_svm_byclass
```

HOG summarizes local stroke directions into a fixed-length vector for each character;
the SVM then separates the 62 character classes using a linear decision boundary. This
baseline uses 324-dimensional HOG descriptors (9 orientations, 7x7 pixel cells, 2x2-cell
blocks) and an incremental multiclass linear SVM with hinge loss. It trains on the same
torchvision EMNIST ByClass training split as CharCNN, evaluates on the official test
split, and saves a joblib model, classification report, confusion matrix, and JSON metrics
in the specified output directory. With the current five-epoch settings, measured test
accuracy is 78.83% for HOG + SVM versus 87.33% for the existing CharCNN checkpoint, both
on the same 116,323 test images. This is a standalone benchmark; the Gradio app uses the
unified CRNN instead. These are isolated-character EMNIST results, not
real-photo accuracy.

**3. Recognize an isolated character** with the CharCNN CLI baseline (dark ink on light paper; add `--invert` otherwise)

```bash
python -m hcr.predict --checkpoint samples/runs/byclass/best.pt --image samples/letter.png --mode single --charset uppercase
```

Supported single-character alphabets are `any`, `digits`, `uppercase`, and `alphanumeric`.
The current classifiers have no punctuation classes, so use TrOCR for punctuation-bearing
text such as email addresses.

**4. Recognize words, lines, or paragraphs** with the separate pretrained TrOCR CLI baseline. The first use
downloads the model and processor from Hugging Face; model weights are about 1.33 GB.

```bash
python -m hcr.predict --image samples/word.png --mode word --save-vis out_word.png
python -m hcr.predict --image samples/sentence.png --mode paragraph --save-vis out_page.png
```

Text modes detect line crops and pass intact grayscale lines to TrOCR; they do not split
natural handwriting into character contours. Beam alternatives are ranked sequences,
not confidence estimates. `--checkpoint` is needed only for `--mode single`.

**Compare synthetic BiLSTM-CTC and BiGRU-CTC**

```bash
python -m hcr.compare_crnn --dataset balanced --train-size 1024 --validation-size 256 --test-size 512 --epochs 3 --seed 42
```

The runner creates deterministic synthetic words once and trains both recurrent types
with the same seed, data order, and epoch count. It reports synthetic-test CER, WER, and
exact match, then compares predictions on `samples/word.png` (`Dee`) and
`samples/mixed.png` (`B8Cd7`) against contour+CNN and TrOCR. Results from the 3-epoch
CPU run:

Each synthetic sample is one space-free random character string, so synthetic WER is
effectively a whole-string exact-match error rate; it is not natural-language sentence WER.

| Model | Synthetic test CER | Synthetic test WER | Exact match |
|---|---:|---:|---:|
| BiLSTM-CTC | 100.00% | 100.00% | 0.00% |
| BiGRU-CTC | 97.31% | 100.00% | 0.00% |

Real-image outputs (two examples only; qualitative, not a representative accuracy set):

| Image (reference) | BiLSTM-CTC | BiGRU-CTC | Contour + CNN | TrOCR |
|---|---|---|---|---|
| `word.png` (`Dee`) | (empty) | (empty) | `Dee` | `De e` |
| `mixed.png` (`B8Cd7`) | (empty) | (empty) | `B8Cd7` | `B8cd7` |

At this small training budget neither CRNN learned useful word decoding; treat this as
an architecture smoke comparison, not a competitive accuracy claim. Outputs, separate
CRNN checkpoints, and row-level real predictions go to `runs/benchmarks/crnn_comparison/`.

**5. Web app**

```bash
uvicorn api.main:app --port 8000   # FastAPI + redesigned client: http://127.0.0.1:8000
python app.py                      # optional Gradio demo: http://127.0.0.1:7860
python app.py --share              # Gradio + temporary public link
```

All app modes use the same CRNN checkpoint: single-character input is treated as a
one-character sequence, and text input is detected as lines before CTC decoding. The
CharCNN and TrOCR paths remain available only through their separate CLI/benchmark tools.

**6. Evaluate real handwriting**

```bash
python -m hcr.evaluate_htr --manifest samples/evaluation/manifest.csv
```

Create a labeled CSV using `samples/evaluation/manifest.template.csv` as its header:
`image,reference_text,source,stratum,split,error_stage`. Image paths are relative to the
CSV. Include at least 50 real examples from each stratum: `clean_scan`, `phone_photo`,
`low_light`, `cursive`, `paragraph`, and `hard_case` (300 examples total). Evaluation rows
must use `split=eval`. Attribute observed errors to `capture`, `line_detection`,
`recognition`, `ordering`, or `post_correction`. Reports include CER, WER, exact match,
and per-stratum/per-stage results. Do not use training examples for evaluation.

To temperature-calibrate isolated-character scores, prepare a separate CSV with
`image,label,split`, at least 30 held-out crops with `split=temperature` and another 30
with `split=threshold`. The sets are kept separate: one fits the temperature and the
other selects the review threshold. Do not reuse training or text-evaluation images.
Then run:

```bash
python -m hcr.calibrate_char --checkpoint samples/runs/byclass/best.pt --manifest data/calibration/characters.csv
```

This writes a checkpoint sidecar that CharCNN CLI prediction loads automatically; the
CRNN-only web app does not use this calibration. Its threshold targets 90% accuracy among
accepted calibration examples; this is not a guarantee of future accuracy. Without a
sidecar, top-three values are reported as uncalibrated raw scores. Use the header in
`samples/evaluation/char_calibration.template.csv`.

**7. Fine-tune on IAM or consented app samples**

Prepare line images and a CSV containing `image,reference_text,split`, with rows assigned
to `train` or `val`; paths are relative to the CSV. IAM access and data preparation are
not bundled. Then run:

```bash
python -m hcr.train_htr --manifest data/iam/lines.csv --epochs 3 --batch-size 1
```

Training applies mild rotation, perspective, brightness/contrast, and blur augmentation,
selects the best checkpoint by validation CER, and records validation CER/WER. This is
the optional TrOCR CLI fine-tuning path; it does not change the CRNN-only app. To select a
fine-tuned TrOCR model in the CLI, set `HCR_TROCR_MODEL` before running prediction. To
select a different CRNN checkpoint in the app, set `HCR_CRNN_CHECKPOINT`. In PowerShell:

```powershell
$env:HCR_TROCR_MODEL = "runs/htr/fine-tuned"
$env:HCR_CRNN_CHECKPOINT = "runs/crnn/best.pt"
python -m hcr.predict --image samples/word.png --mode word
python app.py --port 7863
```

## Typical results

Approximate ranges you can expect after 10 to 15 epochs (exact numbers vary by seed and hardware):

| Dataset | Classes | Test accuracy |
|---|---|---|
| MNIST | 10 | ~99.5% |
| EMNIST digits | 10 | ~99.7% |
| EMNIST letters | 26 | ~94 to 95% |
| EMNIST balanced | 47 | ~89 to 91% |
| EMNIST byclass | 62 | ~86 to 88% |

Letters like `O`/`0`, `I`/`l`/`1`, and `S`/`5` are inherently ambiguous in EMNIST, so the
confusion matrix will show errors there. That is expected.

## Ideas to extend

- Try a Vision Transformer and compare against the SE-ResNet CharCNN
- Add an optional domain lexicon after line-level decoding for constrained fields
- Expand the consented real-image evaluation set and fine-tune TrOCR on its error cases

## License

MIT. See `LICENSE`.
