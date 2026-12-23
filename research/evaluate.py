"""Evaluate a finished research run on a test split.

A run is only evaluated when its ``done.json`` exists (a run without it may have
crashed half-way). The script writes per-line predictions (reference,
hypothesis, CER, exact match, mean CTC confidence) to ``test_predictions.jsonl``
and the metrics to ``test_metrics.json``, including CER, WER, exact match,
parameter counts and the vocabulary.

Usage:
    python -m research.evaluate --run runs/research/iam_1m_gru_s0
    python -m research.evaluate --run runs/research/iam_1m_gru_s0 runs/research/iam_1m_lstm_s0
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from hcr.crnn import load_crnn, parameter_split
from hcr.metrics import compute_wer
from hcr.datasets.common import (
    LineDataset,
    Vocabulary,
    collate_lines,
    load_manifest,
    manifest_vocab,
)
from research.common import (
    cer,
    corpus_cer,
    ctc_min_frames,
    exact_match,
    get_device,
    greedy_decode_frames,
    write_json,
)


class RunNotFinished(RuntimeError):
    """Raised when a run directory has no done.json."""


def metrics_path(run_dir: str | Path, split: str = "test") -> Path:
    """Path of the metrics file, falling back to the old ``<split>_summary.json`` name."""
    run_dir = Path(run_dir)
    legacy = run_dir / f"{split}_summary.json"
    current = run_dir / f"{split}_metrics.json"
    if not current.exists() and legacy.exists():
        return legacy
    return current


def require_done(run_dir: str | Path) -> dict:
    """Return done.json for a finished run, or raise RunNotFinished."""
    done_path = Path(run_dir) / "done.json"
    if not done_path.exists():
        raise RunNotFinished(
            f"{run_dir} has no done.json; the run is unfinished or crashed and is not evaluated"
        )
    done = json.loads(done_path.read_text(encoding="utf-8"))
    if done.get("status") != "done":
        raise RunNotFinished(f"{done_path} has status {done.get('status')!r}, not 'done'")
    return done


@torch.inference_mode()
def evaluate_model_on_loader(model, loader, device, vocab: Vocabulary) -> dict:
    """Decode every batch and return per-line rows plus corpus metrics."""
    model.eval()
    rows: list[dict] = []
    masked = 0
    for batch in loader:
        images = batch["images"].to(device)
        logits = model(images)
        input_lengths = [
            max(1, int(width) // getattr(model, "time_reduction", 4))
            for width in batch["widths"].tolist()
        ]
        predictions = greedy_decode_frames(logits, vocab.chars, input_lengths)
        # Mean of the maximum softmax probability over each line's valid frames (CTC confidence).
        frame_confidence = torch.softmax(logits, dim=-1).max(dim=-1).values.cpu()
        target_lengths = batch["target_lengths"].tolist()
        offset = 0
        for index, prediction in enumerate(predictions):
            length = int(target_lengths[index])
            ids = batch["targets"][offset:offset + length].tolist()
            offset += length
            if input_lengths[index] < ctc_min_frames(ids):
                masked += 1
            frames = max(1, min(int(input_lengths[index]), frame_confidence.shape[1]))
            confidence = float(frame_confidence[index, :frames].mean())
            reference = batch["texts"][index]
            rows.append({
                "line_id": batch["line_ids"][index],
                "writer_id": batch["writer_ids"][index] or None,
                "reference": reference,
                "hypothesis": prediction,
                "cer": cer(reference, prediction),
                "exact_match": reference == prediction,
                "confidence": confidence,
            })
    references = [row["reference"] for row in rows]
    hypotheses = [row["hypothesis"] for row in rows]
    return {
        "rows": rows,
        "lines": len(rows),
        "cer": corpus_cer(references, hypotheses),
        "wer": compute_wer(hypotheses, references),
        "mean_line_cer": sum(row["cer"] for row in rows) / len(rows) if rows else 0.0,
        "exact_match": exact_match(references, hypotheses),
        "mean_confidence": (sum(row["confidence"] for row in rows) / len(rows)) if rows else 0.0,
        "masked_samples": masked,
    }


def _build_split_dataset(done: dict, split: str, manifest_path, cache_dir, max_lines, source=None):
    config = done["config"]
    dataset_name = config["dataset"]
    manifest_file = Path(manifest_path) if manifest_path else Path(config["manifest"])
    manifest = load_manifest(manifest_file)
    if manifest.get("dataset") != dataset_name:
        raise ValueError(f"{manifest_file} is a {manifest.get('dataset')!r} manifest, "
                         f"but the run used {dataset_name!r}")
    records = manifest["splits"][split]
    if max_lines:
        records = records[:max_lines]
    if source is None and not all("image_path" in record for record in records):
        from hcr.datasets.common import HuggingFaceLineSource

        source = HuggingFaceLineSource(manifest["source"], split, cache_dir=cache_dir)
    return LineDataset(records, source, manifest_vocab(manifest), height=config.get("height", 64),
                       augment=False, seed=config.get("seed", 0)), manifest_vocab(manifest)


def evaluate_run(run_dir: str | Path, *, split: str = "test", manifest_path=None,
                 cache_dir: str | None = None, max_lines: int | None = None,
                 batch_size: int = 16, device_name: str | None = None,
                 source=None) -> dict:
    """Evaluate one finished run and write test_predictions.jsonl + test_metrics.json."""
    run_dir = Path(run_dir)
    done = require_done(run_dir)
    config = done["config"]
    device = get_device(device_name)
    model, classes, _model_config = load_crnn(run_dir / "best.pt", device)
    model.to(device).eval()
    vocab = Vocabulary("".join(classes))
    dataset, _ = _build_split_dataset(done, split, manifest_path, cache_dir, max_lines, source=source)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_lines,
                        num_workers=0)
    result = evaluate_model_on_loader(model, loader, device, vocab)

    predictions_path = run_dir / f"{split}_predictions.jsonl"
    with predictions_path.open("w", encoding="utf-8") as stream:
        for row in result["rows"]:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {
        "run": run_dir.name,
        "dataset": config["dataset"],
        "split": split,
        "budget": config.get("budget"),
        "rnn_type": config.get("rnn_type"),
        "frontend": config.get("frontend", "cnn"),
        "cnn_width": config.get("cnn_width"),
        "hidden": config.get("hidden"),
        "layers": config.get("layers"),
        "seed": config.get("seed"),
        "lines": result["lines"],
        "cer": result["cer"],
        "wer": result["wer"],
        "mean_line_cer": result["mean_line_cer"],
        "exact_match": result["exact_match"],
        "mean_confidence": result["mean_confidence"],
        "masked_samples": result["masked_samples"],
        "best_val_cer": done.get("best_val_cer"),
        "params": done.get("params_total"),
        "parameter_split": done.get("parameter_split") or parameter_split(model),
        "vocab_size": len(vocab),
        "vocab": vocab.to_dict(),
    }
    write_json(run_dir / f"{split}_metrics.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, nargs="+", required=True, help="finished run directories")
    parser.add_argument("--split", default="test", choices=["train", "validation", "test"])
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--max-lines", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    for run_dir in args.run:
        try:
            summary = evaluate_run(run_dir, split=args.split, manifest_path=args.manifest,
                                   cache_dir=args.cache_dir, max_lines=args.max_lines,
                                   batch_size=args.batch_size, device_name=args.device)
        except RunNotFinished as error:
            raise SystemExit(f"error: {error}") from error
        print(f"{summary['run']}: CER {summary['cer']:.4f} | WER {summary['wer']:.4f} | "
              f"exact match {summary['exact_match']:.4f} | "
              f"{summary['lines']} lines | {summary['params']:,} params | vocab {summary['vocab_size']}")


if __name__ == "__main__":
    main()
