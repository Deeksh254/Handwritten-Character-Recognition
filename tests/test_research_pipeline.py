"""Tests for the research pipeline: model, matcher, datasets, train/eval, stats, figures."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("scipy")
pytest.importorskip("matplotlib")
pytest.importorskip("PIL")
import torch  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
from torch.utils.data import DataLoader

from hcr.crnn import CRNN, PixelCRNN, cnn_channels, load_crnn, parameter_split
from hcr.datasets.common import (
    CHARSET,
    NORMALIZATION_RULES,
    LineDataset,
    ListImageSource,
    Vocabulary,
    collate_lines,
    normalise_text,
    prepare_line_image,
)
from research import aggregate_results, distill, make_figures
from research.common import (
    cer,
    corpus_cer,
    ctc_min_frames,
    exact_match,
    greedy_decode_frames,
    set_deterministic,
)
from research.evaluate import RunNotFinished, evaluate_run, require_done
from research.latency import benchmark_run, measure_latency
from research.parameter_matcher import (
    DEFAULT_HIDDENS,
    MIN_RNN_SHARE,
    ParameterMatchError,
    build_budgets,
    count_model,
    load_budgets,
    rnn_share,
    search_budget,
    search_shared_budget,
)
from research.run_experiments import build_plan, record_run
from research.train import build_dataset, run_training

REPO = Path(__file__).resolve().parents[1]
VOCAB = Vocabulary(CHARSET)


# ──────────────────────────────────────────────────────────────────────────────
# Fixtures
# ──────────────────────────────────────────────────────────────────────────────

def _make_line_image(text: str, index: int, path: Path, width: int = 160, height: int = 64) -> Path:
    image = Image.new("L", (width, height), color=255)
    draw = ImageDraw.Draw(image)
    x = 8 + (index % 5) * 4
    for char in text[:12]:
        offset = ord(char) % 23
        draw.rectangle([x, 12 + offset, x + 5, 12 + offset + (ord(char) % 17) + 8], fill=0)
        x += 11
    image.save(path)
    return path


def _write_manifest(tmp_path: Path, writer_ids: bool = False) -> Path:
    images_dir = tmp_path / "images"
    images_dir.mkdir(exist_ok=True)
    splits = {
        "train": ["ab", "cd", "ef", "gh", "ij", "kl"],
        "validation": ["mn", "op"],
        "test": ["ab", "cd", "ef"],
    }
    manifest_splits = {}
    for split, texts in splits.items():
        records = []
        for index, text in enumerate(texts):
            image_path = _make_line_image(text, index, images_dir / f"{split}_{index}.png")
            records.append({
                "id": f"{split}-{index}", "text": text, "source_index": index,
                "writer_id": f"w{index % 2}" if writer_ids else None,
                "image_path": str(image_path),
            })
        manifest_splits[split] = records
    manifest = {
        "dataset": "iam", "source": "Teklia/IAM-line", "writer_ids": writer_ids,
        "normalisation": list(NORMALIZATION_RULES), "vocab": VOCAB.to_dict(),
        "splits": manifest_splits,
    }
    path = tmp_path / "iam_manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


def _tiny_config(manifest_path: Path, *, hidden=8, layers=1, cnn_width=0.25, seed=0, run_name="tiny") -> dict:
    return {
        "dataset": "iam", "manifest": str(manifest_path), "frontend": "cnn", "rnn_type": "gru",
        "hidden": hidden, "layers": layers, "cnn_width": cnn_width, "cnn_arch": "standard",
        "input_height": 32, "height": 32, "budget": "tiny", "epochs": 2, "seed": seed,
        "run_name": run_name, "writer_ids": False,
    }


def _train_tiny(tmp_path: Path, manifest_path: Path, *, seed=0, epochs=2, name="tiny") -> tuple[Path, dict]:
    dataset = "iam"
    train_ds, manifest = build_dataset(dataset, "train", manifest_path=manifest_path, height=32,
                                       seed=seed)
    val_ds, _ = build_dataset(dataset, "validation", manifest_path=manifest_path, height=32, seed=seed)
    vocab = Vocabulary(manifest["vocab"]["chars"])
    config = _tiny_config(manifest_path, seed=seed, run_name=name)
    config["epochs"] = epochs
    set_deterministic(seed)
    model = CRNN(len(vocab), hidden=config["hidden"], rnn_type=config["rnn_type"],
                 num_layers=config["layers"], cnn_width=config["cnn_width"])
    train_loader = DataLoader(train_ds, batch_size=2, shuffle=False, collate_fn=collate_lines)
    val_loader = DataLoader(val_ds, batch_size=2, shuffle=False, collate_fn=collate_lines)
    out_dir = tmp_path / "runs" / name
    done = run_training(model, train_loader, val_loader, vocab=vocab, config=config, out_dir=out_dir,
                        device=torch.device("cpu"), epochs=epochs, lr=1e-3, scheduler_name="cosine",
                        warmup_epochs=0, verbose=False)
    return out_dir, done


# ──────────────────────────────────────────────────────────────────────────────
# Model
# ──────────────────────────────────────────────────────────────────────────────

def test_cnn_width_scales_parameters_and_forward_supports_64px():
    small = CRNN(76, hidden=64, rnn_type="gru", num_layers=1, cnn_width=0.5)
    full = CRNN(76, hidden=64, rnn_type="gru", num_layers=1, cnn_width=1.0)
    small_split, full_split = parameter_split(small), parameter_split(full)
    assert cnn_channels(0.5) == (32, 64, 128, 128)
    assert small_split["cnn"] < full_split["cnn"] / 2
    assert small_split["rnn"] < full_split["rnn"]  # RNN input size follows the CNN width
    assert small_split["fc"] == full_split["fc"]  # FC input is 2 x hidden for both
    assert small_split["total"] == sum(small_split[key] for key in ("cnn", "rnn", "fc"))
    for height in (28, 64):
        logits = small(torch.zeros(2, 1, height, 96))
        assert logits.shape == (2, 24, 77)  # T = W / 4, classes + blank


def test_rnn_none_and_pixel_frontends():
    linear = CRNN(76, rnn_type="none", cnn_width=0.5)
    split = parameter_split(linear)
    assert split["rnn"] == 0 and split["fc"] > 0 and linear.rnn is None
    assert linear(torch.zeros(1, 1, 64, 80)).shape == (1, 20, 77)
    assert linear.config()["rnn_type"] == "none"

    pixel = PixelCRNN(76, hidden=32, rnn_type="gru", num_layers=1, input_height=64)
    assert pixel(torch.zeros(1, 1, 64, 100)).shape == (1, 100, 77)  # one frame per pixel column
    assert parameter_split(pixel)["cnn"] == 0

    depthwise = CRNN(76, rnn_type="none", cnn_width=0.5, cnn_arch="depthwise")
    assert 0 < parameter_split(depthwise)["cnn"] < split["cnn"]


def test_old_checkpoint_still_loads_and_predicts():
    checkpoint = REPO / "runs" / "crnn" / "best.pt"
    if not checkpoint.exists():
        pytest.skip("legacy checkpoint runs/crnn/best.pt not available")
    model, classes, config = load_crnn(checkpoint, "cpu")
    assert len(classes) == 47 and config["rnn_type"] == "gru"
    assert config["cnn_width"] == 1.0 and config["num_layers"] == 2
    model.eval()
    with torch.no_grad():
        assert model(torch.zeros(1, 1, 28, 192)).shape == (1, 48, 48)


# ──────────────────────────────────────────────────────────────────────────────
# Parameter matcher
# ──────────────────────────────────────────────────────────────────────────────

def test_count_model_matches_reported_examples():
    # Rounded table from the change list, CNN width 0.5, vocab 76 classes (no blank);
    # the reference table was computed with 80 classes, so compare rounded millions.
    table = {
        ("gru", 64, 3): 0.47, ("lstm", 64, 3): 0.55,
        ("gru", 128, 3): 1.05, ("lstm", 128, 3): 1.32,
        ("gru", 256, 2): 2.06, ("lstm", 256, 2): 2.65,
        ("gru", 384, 2): 4.15, ("lstm", 384, 2): 5.43,
    }
    for (rnn_type, hidden, layers), expected_m in table.items():
        split = count_model(76, rnn_type=rnn_type, hidden=hidden, layers=layers, cnn_width=0.5)
        assert abs(split["total"] / 1_000_000 - expected_m) < 0.011, (rnn_type, hidden, layers, split)
        assert split["total"] == split["cnn"] + split["rnn"] + split["fc"]
        assert split["cnn"] == 240_768


def test_search_budget_respects_tolerance_and_raises():
    best, candidates = search_budget(1_000_000, 76, "lstm", hiddens=tuple(range(16, 257, 8)),
                                     layers=(1, 2), cnn_widths=(0.5, 0.75, 1.0))
    assert best["relative_error"] <= 0.03 and best["params"] == candidates[0]["params"]
    assert {"hidden", "layers", "cnn_width", "split"} <= set(best)
    assert rnn_share(best["split"]) >= MIN_RNN_SHARE - 1e-9
    assert all(rnn_share(candidate["split"]) >= MIN_RNN_SHARE - 1e-9 for candidate in candidates)
    with pytest.raises(ParameterMatchError):
        search_budget(50_000_000, 76, "gru", hiddens=(16, 24), layers=(1,), cnn_widths=(0.25,))
    # Tiny hidden sizes fail the RNN-share rule even if the total is close to the target.
    with pytest.raises(ParameterMatchError):
        search_budget(80_000, 76, "gru", hiddens=(16, 24), layers=(1,), cnn_widths=(0.25,))
    # Raw-pixel search works without any CNN width.
    raw, _ = search_budget(500_000, 76, "gru", frontend="pixel", hiddens=(240, 248), layers=(1,))
    assert raw["frontend"] == "pixel" and raw["cnn_width"] == 0.0 and raw["split"]["cnn"] == 0


def test_shared_budget_gives_gru_and_lstm_one_cnn_width_and_layer_count():
    shared = search_shared_budget(1_000_000, 76, hiddens=DEFAULT_HIDDENS)
    gru, lstm = shared["matches"]["gru"], shared["matches"]["lstm"]
    assert gru["cnn_width"] == lstm["cnn_width"] == shared["cnn_width"]
    assert gru["layers"] == lstm["layers"] == shared["layers"]
    assert gru["relative_error"] <= 0.03 and lstm["relative_error"] <= 0.03
    for match in (gru, lstm):
        assert rnn_share(match["split"]) >= MIN_RNN_SHARE - 1e-9
        assert len(match["candidates"]) >= 2
        for candidate in match["candidates"]:
            assert (candidate["cnn_width"], candidate["layers"]) == (shared["cnn_width"], shared["layers"])
            assert rnn_share(candidate["split"]) >= MIN_RNN_SHARE - 1e-9
    # Only the hidden size differs between the two families' candidates.
    assert {candidate["hidden"] for candidate in gru["candidates"]} != (
        {candidate["hidden"] for candidate in lstm["candidates"]})
    with pytest.raises(ParameterMatchError):
        search_shared_budget(50_000_000, 76, hiddens=(16, 24), layers=(1,), cnn_widths=(0.25,))


def test_matched_budgets_file_is_complete():
    document = load_budgets(REPO / "research" / "matched_budgets.json")
    assert [budget["name"] for budget in document["budgets"]] == ["0.5m", "1m", "2m", "4m"]
    assert document["vocab_size"] == len(CHARSET)
    assert document["min_rnn_share"] == pytest.approx(MIN_RNN_SHARE)
    for budget in document["budgets"]:
        gru, lstm = budget["matches"]["gru"], budget["matches"]["lstm"]
        assert (gru["cnn_width"], gru["layers"]) == (lstm["cnn_width"], lstm["layers"])
        assert budget["shared_cnn"] == {"cnn_width": gru["cnn_width"], "layers": gru["layers"]}
        for family in ("gru", "lstm", "raw_gru"):
            match = budget["matches"][family]
            assert match["relative_error"] <= document["tolerance"] + 1e-9
            assert set(match["split"]) == {"cnn", "rnn", "fc", "total"}
            assert match["params"] == count_model(
                document["vocab_size"], rnn_type=match["rnn_type"], hidden=match["hidden"],
                layers=match["layers"], cnn_width=match["cnn_width"], frontend=match["frontend"],
            )["total"]
            assert rnn_share(match["split"]) >= MIN_RNN_SHARE - 1e-9
            assert len(match["candidates"]) >= 2
            if family in ("gru", "lstm"):
                for candidate in match["candidates"]:
                    assert (candidate["cnn_width"], candidate["layers"]) == (
                        gru["cnn_width"], gru["layers"])
                    assert rnn_share(candidate["split"]) >= MIN_RNN_SHARE - 1e-9
    with pytest.raises(ParameterMatchError):
        build_budgets(targets_m=(500.0,), num_classes=76, hiddens=(16,), layers=(1,), cnn_widths=(0.25,))


# ──────────────────────────────────────────────────────────────────────────────
# Data
# ──────────────────────────────────────────────────────────────────────────────

def test_normalisation_rules_vocab_and_ctc_helpers():
    assert normalise_text("  Hello,\tWORLD!!  ") == "Hello, WORLD!!"
    assert normalise_text("\u201csmart\u201d \u2013 quotes") == '"smart" - quotes'
    assert normalise_text("caf\u00e9 na\u00efve") == "caf nave"  # non-charset letters are dropped
    assert normalise_text("  ") == ""
    assert VOCAB.encode("a b") == [VOCAB.chars.index("a") + 1, 1, VOCAB.chars.index("b") + 1]
    assert VOCAB.decode([1, 2, 1]) == " A "
    assert Vocabulary.from_dict(VOCAB.to_dict()).chars == CHARSET
    with pytest.raises(ValueError):
        Vocabulary.from_dict({**VOCAB.to_dict(), "rules": ["different"]})
    assert ctc_min_frames([1, 2, 3]) == 3
    assert ctc_min_frames([1, 1, 2, 2, 2]) == 8  # repeats need a blank between them


def test_prepare_line_image_shape_height_and_augmentation():
    arr = np.full((128, 301), 255, np.uint8)
    arr[20:100, 10:250] = 0
    tensor = prepare_line_image(arr, height=64)
    assert tensor.shape[0] == 1 and tensor.shape[1] == 64
    assert tensor.shape[2] % 4 == 0 and tensor.min() >= 0 and tensor.max() <= 1
    assert tensor.mean() > 0.05  # ink is bright
    augmented_a = prepare_line_image(arr, height=64, augment=True, rng=np.random.default_rng(7))
    augmented_b = prepare_line_image(arr, height=64, augment=True, rng=np.random.default_rng(7))
    assert torch.allclose(augmented_a, augmented_b)
    tall = prepare_line_image(np.full((300, 400), 200, np.uint8), height=64, max_width=128)
    assert tall.shape[2] <= 128 + 3


def test_manifest_cache_dataset_and_collate(tmp_path):
    manifest_path = _write_manifest(tmp_path)
    train_ds, manifest = build_dataset("iam", "train", manifest_path=manifest_path, height=32)
    assert len(train_ds) == 6 and manifest["normalisation"] == list(NORMALIZATION_RULES)
    # Cached manifest is reused (file unchanged, same records).
    cached, _ = build_dataset("iam", "train", manifest_path=manifest_path, height=32)
    assert [r["id"] for r in cached.records] == [r["id"] for r in train_ds.records]
    batch = collate_lines([train_ds[0], train_ds[1]])
    assert batch["images"].shape[0] == 2 and batch["images"].shape[1] == 1
    assert batch["images"].shape[2] == 32 and batch["images"].shape[3] % 4 == 0
    assert batch["texts"] == ["ab", "cd"] and batch["target_lengths"].tolist() == [2, 2]
    assert len(batch["targets"]) == 4 and all(writer == "" for writer in batch["writer_ids"])

    images = [Image.open(record["image_path"]) for record in manifest["splits"]["test"]]
    dataset = LineDataset(manifest["splits"]["test"], ListImageSource(images), VOCAB, height=32)
    item = dataset[0]
    assert set(item) == {"image", "target", "text", "line_id", "writer_id"}
    with pytest.raises(KeyError):
        build_dataset("iam", "missing", manifest_path=manifest_path)
    with pytest.raises(ValueError):
        manifest_path.write_text(json.dumps({**manifest, "normalisation": ["old"]}), encoding="utf-8")
        build_dataset("iam", "train", manifest_path=manifest_path)


# ──────────────────────────────────────────────────────────────────────────────
# Training and evaluation
# ──────────────────────────────────────────────────────────────────────────────

def test_training_writes_history_done_and_checkpoint(tmp_path):
    manifest_path = _write_manifest(tmp_path)
    out_dir, done = _train_tiny(tmp_path, manifest_path, seed=3, epochs=2, name="tiny-a")
    history = json.loads((out_dir / "history.json").read_text(encoding="utf-8"))["history"]
    assert [row["epoch"] for row in history] == [1, 2]
    assert all({"train_loss", "val_cer", "masked_train_samples", "lr"} <= set(row) for row in history)
    assert done["status"] == "done" and done["seed"] == 3 and done["epochs"] == 2
    assert {"config", "parameter_split", "params_total", "best_val_cer", "training_seconds",
            "peak_gpu_memory_mb"} <= set(done)
    assert done["params_total"] == parameter_split(
        CRNN(len(VOCAB), hidden=8, rnn_type="gru", num_layers=1, cnn_width=0.25))["total"]
    assert (out_dir / "best.pt").exists() and 0.0 <= done["best_val_cer"]
    assert done["masked_train_samples_total"] >= 0
    require_done(out_dir)
    assert torch.isfinite(torch.tensor(done["best_val_cer"]))


def test_masked_sample_counting():
    from research.train import _count_masked

    batch = {"targets": torch.tensor([1, 2, 1, 2, 3, 4, 5, 6])}
    # Sample 0: 2 frames for 2 distinct tokens is fine; sample 1: 3 frames for 4 tokens is too short.
    assert _count_masked(batch, [2, 3], [2, 4]) == 1


def test_evaluate_refuses_unfinished_and_writes_per_line_outputs(tmp_path):
    manifest_path = _write_manifest(tmp_path)
    run_dir, _done = _train_tiny(tmp_path, manifest_path, seed=0, epochs=1, name="eval-run")
    unfinished = tmp_path / "unfinished"
    unfinished.mkdir()
    (unfinished / "best.pt").write_bytes(b"not a real checkpoint")
    with pytest.raises(RunNotFinished):
        evaluate_run(unfinished)
    with pytest.raises(RunNotFinished):
        require_done(unfinished)

    summary = evaluate_run(run_dir)
    rows = [json.loads(line) for line in (run_dir / "test_predictions.jsonl").read_text().splitlines()]
    assert len(rows) == 3 and summary["lines"] == 3
    assert {"line_id", "reference", "hypothesis", "cer", "exact_match", "confidence"} <= set(rows[0])
    assert all(0.0 <= row["confidence"] <= 1.0 for row in rows)
    assert {"cer", "wer", "exact_match", "mean_confidence", "params", "parameter_split",
            "vocab_size", "vocab"} <= set(summary)
    assert summary["vocab_size"] == len(CHARSET)
    assert summary["cer"] == pytest.approx(np.mean([row["cer"] for row in rows]))
    assert (run_dir / "test_metrics.json").exists()
    assert not (run_dir / "test_summary.json").exists()
    assert json.loads((run_dir / "test_metrics.json").read_text())["wer"] == pytest.approx(summary["wer"])


def test_metric_helpers():
    assert cer("abc", "abc") == 0.0
    assert cer("abc", "axc") == pytest.approx(1 / 3)
    assert corpus_cer(["ab", "cd"], ["ab", "cx"]) == pytest.approx(1 / 4)
    assert exact_match(["a", "b"], ["a", "c"]) == 0.5
    decoded = greedy_decode_frames(torch.tensor([[[0.1, 9.0, 0.1], [0.1, 9.0, 0.1], [0.1, 0.1, 9.0]]]),
                                   ["a", "b"], [2])
    assert decoded == ["a"]


# ──────────────────────────────────────────────────────────────────────────────
# Runner, aggregation, latency, figures
# ──────────────────────────────────────────────────────────────────────────────

def test_experiment_plan_has_headline_ablations_and_seed_counts():
    plan = build_plan(datasets=["iam"], budgets_path=REPO / "research" / "matched_budgets.json",
                      runs_root=Path("runs/research"), headline_seeds=[0, 1, 2, 3, 4],
                      sweep_seeds=[0])
    headline = [entry for entry in plan if entry["subset"] == "headline"]
    sweep = [entry for entry in plan if entry["subset"] == "sweep"]
    capacity = [entry for entry in plan if entry["subset"] == "capacity"]
    assert len(headline) == 4 * 4 * 5  # 4 budgets x (linear, gru, lstm, raw) x 5 seeds
    assert len(sweep) == 4 * 2 * (5 - 1)  # 4 budgets x 2 RNN types x 4 rival candidates
    assert len(capacity) == 2 * 12 + 2 * 2  # 24 hidden x layers + 4 extra CNN widths
    families = {entry["family"] for entry in headline}
    assert families == {"linear", "gru", "lstm", "raw"}
    raw_entry = next(entry for entry in headline if entry["family"] == "raw")
    assert "--no-cnn" in raw_entry["extra"] and raw_entry["rnn_key"] == "raw_gru"
    assert all("--seed" in entry["extra"] for entry in plan)

    capacity_grid = [entry for entry in capacity if "-w" not in entry["name"]]
    capacity_widths = [entry for entry in capacity if "-w" in entry["name"]]
    assert len(capacity_grid) == 24 and len(capacity_widths) == 4
    assert {entry["family"] for entry in capacity} == {"gru", "lstm"}
    assert {entry["dataset"] for entry in capacity} == {"iam"}
    assert all("--budget" not in entry["extra"] for entry in capacity)
    assert all("capacity" in entry["name"] for entry in capacity)
    hidden_flags = {entry["extra"][entry["extra"].index("--hidden") + 1] for entry in capacity_grid}
    layer_flags = {entry["extra"][entry["extra"].index("--layers") + 1] for entry in capacity_grid}
    assert hidden_flags == {"64", "128", "256", "384"}
    assert layer_flags == {"1", "2", "3"}
    assert {entry["extra"][entry["extra"].index("--cnn-width") + 1] for entry in capacity_grid} == {"1.000"}
    width_flags = {entry["extra"][entry["extra"].index("--cnn-width") + 1] for entry in capacity_widths}
    assert width_flags == {"0.500", "1.500"}
    no_capacity = build_plan(datasets=["iam"], budgets_path=REPO / "research" / "matched_budgets.json",
                             runs_root=Path("runs/research"), headline_seeds=[0, 1, 2, 3, 4],
                             sweep_seeds=[0], capacity=False)
    assert len(no_capacity) == 80 + 32


def test_record_run_appends_once_and_aggregation_statistics(tmp_path):
    manifest_path = _write_manifest(tmp_path)
    results_csv = tmp_path / "runs" / "results.csv"
    run_a, _ = _train_tiny(tmp_path, manifest_path, seed=0, epochs=1, name="agg-a")
    run_b, _ = _train_tiny(tmp_path, manifest_path, seed=1, epochs=1, name="agg-b")
    record_run(run_a, results_csv, subset="headline")
    record_run(run_a, results_csv, subset="headline")  # second call must not duplicate the row
    record_run(run_b, results_csv, subset="headline")
    lines = results_csv.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 3  # header + two rows
    assert "test_cer" in lines[0] and "test_wer" in lines[0] and "cnn_params" in lines[0]

    runs = [aggregate_results.load_run(run_a), aggregate_results.load_run(run_b)]
    summary_rows = aggregate_results.summarise_runs(runs)
    assert len(summary_rows) == 1 and summary_rows[0]["seeds"] == 2
    assert summary_rows[0]["test_cer_mean"] == pytest.approx(
        np.mean([run["summary"]["cer"] for run in runs]))
    assert summary_rows[0]["test_wer_mean"] == pytest.approx(
        np.mean([run["summary"]["wer"] for run in runs]))
    assert "test WER" in aggregate_results.format_summary(summary_rows)

    # The summary command overwrites its CSV, so reruns do not add duplicate rows.
    summary_csv = tmp_path / "results" / "summary.csv"
    aggregate_results.main(["summary", "--runs-root", str(tmp_path / "runs"), "--out", str(summary_csv)])
    first_summary = summary_csv.read_text(encoding="utf-8")
    aggregate_results.main(["summary", "--runs-root", str(tmp_path / "runs"), "--out", str(summary_csv)])
    second_summary = summary_csv.read_text(encoding="utf-8")
    assert second_summary == first_summary
    assert len(second_summary.strip().splitlines()) == 2  # header + one config row

    rows = aggregate_results.compare_sets([run_a], [run_b], n_boot=200)
    assert len(rows) == 1
    row = rows[0]
    assert row["ci_low"] <= row["diff_observed"] <= row["ci_high"]
    assert 0.0 <= row["p_bootstrap"] <= 1.0 and 0.0 <= row["p_wilcoxon"] <= 1.0
    assert row["p_wilcoxon_holm"] == row["p_wilcoxon"]
    assert row["unit"] == "lines" and row["n_lines"] == 3
    assert "|" in aggregate_results.format_table(rows)

    # Old runs that still use test_summary.json stay readable.
    original_cer = runs[0]["summary"]["cer"]
    (run_a / "test_metrics.json").rename(run_a / "test_summary.json")
    assert aggregate_results.load_run(run_a)["summary"]["cer"] == pytest.approx(original_cer)


def test_holm_and_bootstrap_helpers():
    adjusted = aggregate_results.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adjusted["a"] == pytest.approx(0.03)
    assert adjusted["c"] == pytest.approx(0.06)
    assert adjusted["b"] == pytest.approx(0.06)
    assert aggregate_results.wilcoxon_p([0.1, 0.2], [0.1, 0.2]) == 1.0

    # A clear improvement gives a significant bootstrap p-value and a positive difference.
    rng = np.random.default_rng(0)
    a = rng.uniform(0.4, 0.6, 200)
    b = a - 0.3
    result = aggregate_results.paired_bootstrap(a, b, n_boot=500, seed=0)
    assert result["observed_diff"] == pytest.approx(0.3)
    assert result["ci_low"] > 0 and result["ci_high"] > 0
    assert result["p_value"] <= 0.01


def test_latency_and_figures_on_finished_runs(tmp_path):
    manifest_path = _write_manifest(tmp_path)
    run_a, _ = _train_tiny(tmp_path, manifest_path, seed=0, epochs=1, name="fig-a")
    run_b, _ = _train_tiny(tmp_path, manifest_path, seed=1, epochs=1, name="fig-b")
    evaluate_run(run_a)
    evaluate_run(run_b)
    payload = benchmark_run(run_a, warmup=1, lines=2)
    row = payload["results"][0]
    assert row["device"] == "cpu" and row["lines"] == 2 and row["median_ms"] > 0 and row["p95_ms"] >= row["median_ms"]
    assert (run_a / "latency.json").exists()

    runs = [aggregate_results.load_run(run_a), aggregate_results.load_run(run_b)]
    model, classes, _ = load_crnn(run_a / "best.pt", "cpu")
    dataset = LineDataset(json.loads(manifest_path.read_text())["splits"]["test"],
                          ListImageSource([Image.open(record["image_path"]) for record in
                                           json.loads(manifest_path.read_text())["splits"]["test"]]),
                          Vocabulary("".join(classes)), height=32)
    measured = measure_latency(model, dataset, torch.device("cpu"), warmup=1, lines=2)
    assert measured["lines"] == 2 and measured["median_ms"] > 0

    figures_out = tmp_path / "figures"
    make_figures.main(["--runs-root", str(tmp_path / "runs"), "--out", str(figures_out)])
    for name in ("cer_vs_params.png", "cer_vs_latency.png", "pareto_table.csv", "pareto_table.md",
                 "training_curves.png", "character_confusions.csv", "character_confusion.png",
                 "qualitative_examples.md", "error_breakdown.csv", "error_breakdown.md",
                 "error_breakdown.png", "cer_by_line_length.csv", "cer_by_line_length.png",
                 "risk_coverage.csv", "risk_coverage.png"):
        assert (figures_out / name).exists(), name
    breakdown = (figures_out / "error_breakdown.csv").read_text(encoding="utf-8")
    assert "sub_rate" in breakdown.splitlines()[0] and "del_rate" in breakdown.splitlines()[0]
    coverage = (figures_out / "risk_coverage.csv").read_text(encoding="utf-8").strip().splitlines()
    assert len(coverage) > 1
    assert make_figures.alignment_counts("abc", "axc") == (1, 0, 0)
    assert make_figures.alignment_counts("abc", "abxc") == (0, 1, 0)
    assert make_figures.alignment_counts("abc", "ac") == (0, 0, 1)
    assert sum(make_figures.alignment_counts("ab", "cde")) == cer("ab", "cde") * len("ab")
    pareto = make_figures.pareto_frontier(
        [{"x": 1, "y": 0.5}, {"x": 2, "y": 0.4}, {"x": 3, "y": 0.6}], "x", "y")
    assert [item["x"] for item in pareto] == [1, 2]
    assert items_have_one_config(runs)


def items_have_one_config(runs):
    return len(make_figures.aggregate_configs(runs)) == 1


# ──────────────────────────────────────────────────────────────────────────────
# Distillation loss
# ──────────────────────────────────────────────────────────────────────────────

def test_cpu_training_is_reproducible_for_same_seed(tmp_path):
    manifest_path = _write_manifest(tmp_path)
    dir_a, done_a = _train_tiny(tmp_path, manifest_path, seed=11, epochs=2, name="repro-a")
    dir_b, done_b = _train_tiny(tmp_path, manifest_path, seed=11, epochs=2, name="repro-b")
    assert round(done_a["best_val_cer"], 3) == round(done_b["best_val_cer"], 3)
    history_a = json.loads((dir_a / "history.json").read_text(encoding="utf-8"))["history"]
    history_b = json.loads((dir_b / "history.json").read_text(encoding="utf-8"))["history"]
    assert [row["val_cer"] for row in history_a] == [row["val_cer"] for row in history_b]
    assert [row["train_loss"] for row in history_a] == [row["train_loss"] for row in history_b]
    summary_a, summary_b = evaluate_run(dir_a), evaluate_run(dir_b)
    assert round(summary_a["cer"], 3) == round(summary_b["cer"], 3)
    assert round(summary_a["wer"], 3) == round(summary_b["wer"], 3)


def test_distill_seed_loop_and_same_seed_gap_closure():
    args = distill.parse_args(["--teacher", "runs/teacher", "--seeds", "0", "1",
                               "--alphas", "0", "0.5", "--taus", "2"])
    assert args.seeds == [0, 1]
    default_args = distill.parse_args(["--teacher", "runs/teacher", "--seed", "3"])
    assert default_args.seeds is None and default_args.seed == 3
    rows = [
        {"alpha": 0.0, "tau": 1.0, "seed": 0, "best_val_cer": 0.40},
        {"alpha": 0.5, "tau": 2.0, "seed": 0, "best_val_cer": 0.30},
        {"alpha": 0.0, "tau": 1.0, "seed": 1, "best_val_cer": 0.50},
        {"alpha": 0.5, "tau": 2.0, "seed": 1, "best_val_cer": 0.26},
    ]
    distill.compute_gap_closures(rows, teacher_cer=0.20)
    assert rows[1]["gap_closure"] == pytest.approx(0.5)   # (0.40 - 0.30) / (0.40 - 0.20)
    assert rows[3]["gap_closure"] == pytest.approx(0.8)   # (0.50 - 0.26) / (0.50 - 0.20)
    assert rows[0]["gap_closure"] == pytest.approx(0.0)
    assert distill.STUDENT_CNN_INIT == "scratch"


def test_distillation_loss_and_gap_closure():
    torch.manual_seed(0)
    ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True)
    targets = torch.tensor([1, 2, 1, 3, 4, 5])
    target_lengths = torch.tensor([3, 3])
    input_lengths = torch.tensor([8, 8])
    student = torch.randn(2, 10, 6, requires_grad=True)
    teacher = torch.randn(2, 10, 6)

    ctc_only = ctc(student.log_softmax(2).permute(1, 0, 2), targets, input_lengths, target_lengths)
    loss_zero, parts = distill.distillation_loss(student, teacher, targets, input_lengths,
                                                 target_lengths, alpha=0.0, tau=2.0, ctc=ctc)
    assert torch.allclose(loss_zero, ctc_only, atol=1e-6)
    assert parts["kl"] > 0

    # Student == teacher: the KL term is zero and alpha=1 gives zero loss.
    loss_one, parts_one = distill.distillation_loss(teacher.clone().requires_grad_(True), teacher,
                                                    targets, input_lengths, target_lengths,
                                                    alpha=1.0, tau=1.0, ctc=ctc)
    assert torch.allclose(loss_one, torch.zeros_like(loss_one), atol=1e-6)
    assert parts_one["kl"] < 1e-6

    loss_mid, _ = distill.distillation_loss(student, teacher, targets, input_lengths,
                                            target_lengths, alpha=0.5, tau=2.0, ctc=ctc)
    assert abs(float(loss_mid.detach()) - (0.5 * float(ctc_only.detach()) + 0.5 * 4.0 * parts["kl"])) < 1e-3
    loss_mid.backward()
    assert student.grad is not None and torch.isfinite(student.grad).all()

    with pytest.raises(ValueError):
        distill.distillation_loss(student, teacher[:, :5], targets, input_lengths,
                                  target_lengths, alpha=0.5, tau=1.0, ctc=ctc)
    assert distill.gap_closure(0.40, 0.30, 0.20) == pytest.approx(0.5)
    assert distill.gap_closure(0.40, 0.30, 0.40) is None
