"""Single-line inference latency (batch size 1) on CPU, with an optional GPU row.

Protocol: 20 warm-up lines, then 200 timed lines; one forward pass per line
(recognition latency excludes image decoding and greedy decoding). Reports the
median and 95th percentile in milliseconds and writes ``latency.json`` in each
run folder (and rows to ``--out`` CSV when given).

Usage:
    python -m research.latency --run runs/research/iam-1m-gru-s0
    python -m research.latency --run runs/research/iam-1m-gru-s0 --also-cuda
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from hcr.crnn import load_crnn
from hcr.datasets.common import Vocabulary
from research.common import append_csv, get_device, write_json
from research.evaluate import RunNotFinished, _build_split_dataset, require_done

LATENCY_FIELDS = [
    "run", "dataset", "budget", "rnn_type", "frontend", "cnn_width", "hidden", "layers", "seed",
    "device", "warmup", "lines", "median_ms", "p95_ms", "params",
]


def measure_latency(model, dataset, device: torch.device, *, warmup: int = 20,
                    lines: int = 200) -> dict:
    """Time one forward pass per line after ``warmup`` untimed lines."""
    model.eval()
    indices = list(range(min(len(dataset), warmup + lines)))
    warmup_indices, timed_indices = indices[:warmup], indices[warmup:]
    with torch.inference_mode():
        for index in warmup_indices:
            image = dataset[index]["image"].unsqueeze(0).to(device)
            model(image)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        timings = []
        for index in timed_indices:
            image = dataset[index]["image"].unsqueeze(0).to(device)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            started = time.perf_counter()
            model(image)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            timings.append((time.perf_counter() - started) * 1000.0)
    if not timings:
        raise ValueError("no lines to time")
    values = np.asarray(timings, dtype=np.float64)
    return {
        "warmup": len(warmup_indices),
        "lines": len(timings),
        "median_ms": float(np.median(values)),
        "p95_ms": float(np.percentile(values, 95)),
        "timings_ms": timings,
    }


def benchmark_run(run_dir: str | Path, *, device_name: str | None = None, also_cuda: bool = False,
                  warmup: int = 20, lines: int = 200, manifest_path=None,
                  cache_dir: str | None = None) -> dict:
    run_dir = Path(run_dir)
    done = require_done(run_dir)
    config = done["config"]
    vocabulary = None
    dataset, vocabulary = _build_split_dataset(done, "test", manifest_path, cache_dir, None)
    devices = [device_name or "cpu"]
    if also_cuda and "cuda" not in devices:
        devices.append("cuda")
    model, classes, _config = load_crnn(run_dir / "best.pt", "cpu")
    vocabulary = vocabulary or Vocabulary("".join(classes))
    results = []
    for name in devices:
        device = get_device(name)
        if device.type == "cuda" and not torch.cuda.is_available():
            print("CUDA requested but not available; skipping the GPU row")
            continue
        model.to(device)
        measured = measure_latency(model, dataset, device, warmup=warmup, lines=lines)
        model.to("cpu")
        frontend = config.get("frontend", "cnn")
        row = {
            "run": run_dir.name, "dataset": config["dataset"], "budget": config.get("budget"),
            "rnn_type": "raw_gru" if frontend == "pixel" else config.get("rnn_type"),
            "frontend": frontend, "cnn_width": config.get("cnn_width"),
            "hidden": config.get("hidden"), "layers": config.get("layers"),
            "seed": config.get("seed"), "device": device.type,
            "warmup": measured["warmup"], "lines": measured["lines"],
            "median_ms": round(measured["median_ms"], 3), "p95_ms": round(measured["p95_ms"], 3),
            "params": done.get("params_total"),
        }
        results.append(row)
    payload = {"run": run_dir.name, "results": results}
    write_json(run_dir / "latency.json", payload)
    return payload


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, nargs="+", required=True)
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--lines", type=int, default=200)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--also-cuda", action="store_true", help="add a GPU row when CUDA is available")
    parser.add_argument("--out", type=Path, default=None, help="optional CSV to append rows to")
    args = parser.parse_args(argv)

    for run_dir in args.run:
        try:
            payload = benchmark_run(run_dir, device_name=args.device, also_cuda=args.also_cuda,
                                    warmup=args.warmup, lines=args.lines,
                                    manifest_path=args.manifest, cache_dir=args.cache_dir)
        except RunNotFinished as error:
            raise SystemExit(f"error: {error}") from error
        for row in payload["results"]:
            print(f"{row['run']} [{row['device']}] median {row['median_ms']:.2f} ms | "
                  f"p95 {row['p95_ms']:.2f} ms ({row['lines']} lines, {row['warmup']} warm-up)")
            if args.out:
                append_csv(args.out, row, LATENCY_FIELDS)


if __name__ == "__main__":
    main()
