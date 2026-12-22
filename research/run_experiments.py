"""Run the headline ablations and the wider sweep; append every finished run to results.csv.

Headline configs (5 seeds by default): for every parameter budget, CNN + linear,
CNN + BiGRU, CNN + BiLSTM and BiGRU on raw pixels (``--no-cnn``). The wider sweep
uses the runner's nearest rival grid points (``candidates`` in the matched-budget
file) with 1 seed.

* A run is skipped only if ``done.json`` already exists in its folder.
* Each finished run is evaluated on the test split (if needed) and appended once
  to one ``results.csv``; the file is never overwritten.

Usage:
    python -m research.run_experiments --dataset iam --epochs 30 --augment
    python -m research.run_experiments --dataset iam --dry-run
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path

from research.common import append_csv, read_json
from research.evaluate import RunNotFinished, evaluate_run, require_done
from research.parameter_matcher import load_budgets

RESULT_FIELDS = [
    "run_name", "subset", "dataset", "budget", "rnn_type", "frontend", "cnn_width", "hidden",
    "layers", "seed", "params", "cnn_params", "rnn_params", "fc_params", "best_val_cer",
    "best_epoch", "test_cer", "test_exact_match", "test_lines", "training_seconds",
    "peak_gpu_memory_mb", "out_dir", "completed_at",
]
HEADLINE_FAMILIES = (("none", "linear"), ("gru", "gru"), ("lstm", "lstm"), ("raw_gru", "raw"))


def _headline_flags(rnn_key: str) -> list[str]:
    if rnn_key == "raw_gru":
        return ["--no-cnn"]
    return ["--rnn", rnn_key]


def build_plan(*, datasets, budgets_path, runs_root: Path, headline_seeds, sweep_seeds,
               headline: bool = True, sweep: bool = True) -> list[dict]:
    """Return the list of planned runs (name, family, seed, extra CLI flags)."""
    document = load_budgets(budgets_path)
    plan: list[dict] = []
    for dataset in datasets:
        for budget in document["budgets"]:
            budget_name = budget["name"]
            if headline:
                for rnn_key, label in HEADLINE_FAMILIES:
                    for seed in headline_seeds:
                        name = f"{dataset}-{budget_name}-{label}-s{seed}"
                        plan.append({
                            "name": name, "subset": "headline", "dataset": dataset,
                            "budget": budget_name, "family": label, "rnn_key": rnn_key,
                            "seed": seed, "out_dir": runs_root / name,
                            "extra": ["--budget", budget_name, "--seed", str(seed),
                                      "--run-name", name, *_headline_flags(rnn_key)],
                        })
            if sweep:
                for rnn_key in ("gru", "lstm"):
                    for rank, candidate in enumerate(budget["matches"][rnn_key]["candidates"][1:], 1):
                        for seed in sweep_seeds:
                            name = (f"{dataset}-{budget_name}-{rnn_key}-alt{rank}-"
                                    f"w{candidate['cnn_width']:.2f}-h{candidate['hidden']}-"
                                    f"l{candidate['layers']}-s{seed}")
                            plan.append({
                                "name": name, "subset": "sweep", "dataset": dataset,
                                "budget": budget_name, "family": rnn_key, "rnn_key": rnn_key,
                                "seed": seed, "out_dir": runs_root / name,
                                "extra": [
                                    "--budget", budget_name, "--rnn", rnn_key,
                                    "--hidden", str(candidate["hidden"]),
                                    "--layers", str(candidate["layers"]),
                                    "--cnn-width", f"{candidate['cnn_width']:.3f}",
                                    "--seed", str(seed), "--run-name", name,
                                ],
                            })
    return plan


def _existing_run_names(results_csv: Path) -> set[str]:
    if not results_csv.exists() or results_csv.stat().st_size == 0:
        return set()
    with results_csv.open(newline="", encoding="utf-8") as stream:
        return {row["run_name"] for row in csv.DictReader(stream) if row.get("run_name")}


def record_run(out_dir: str | Path, results_csv: str | Path, *, subset: str | None = None,
               manifest: str | None = None, cache_dir: str | None = None,
               max_test_lines: int | None = None, split: str = "test",
               source=None) -> dict:
    """Evaluate a finished run (if needed) and append its row to results.csv once."""
    out_dir = Path(out_dir)
    results_csv = Path(results_csv)
    done = require_done(out_dir)
    config = done["config"]
    summary_path = out_dir / f"{split}_summary.json"
    if summary_path.exists():
        summary = read_json(summary_path)
    else:
        summary = evaluate_run(out_dir, split=split, manifest_path=manifest, cache_dir=cache_dir,
                               max_lines=max_test_lines, source=source)

    result_name = config.get("run_name") or out_dir.name
    if result_name in _existing_run_names(results_csv):
        return summary

    split_counts = done.get("parameter_split") or {}
    frontend = config.get("frontend", "cnn")
    rnn_type = "raw_gru" if frontend == "pixel" else config.get("rnn_type")
    row = {
        "run_name": result_name,
        "subset": subset or ("sweep" if "-alt" in result_name else "headline"),
        "dataset": config["dataset"],
        "budget": config.get("budget"),
        "rnn_type": rnn_type,
        "frontend": frontend,
        "cnn_width": config.get("cnn_width"),
        "hidden": config.get("hidden"),
        "layers": config.get("layers"),
        "seed": config.get("seed"),
        "params": done.get("params_total"),
        "cnn_params": split_counts.get("cnn"),
        "rnn_params": split_counts.get("rnn"),
        "fc_params": split_counts.get("fc"),
        "best_val_cer": done.get("best_val_cer"),
        "best_epoch": done.get("best_epoch"),
        "test_cer": summary.get("cer"),
        "test_exact_match": summary.get("exact_match"),
        "test_lines": summary.get("lines"),
        "training_seconds": done.get("training_seconds"),
        "peak_gpu_memory_mb": done.get("peak_gpu_memory_mb"),
        "out_dir": str(out_dir),
        "completed_at": done.get("completed_at"),
    }
    append_csv(results_csv, row, RESULT_FIELDS)
    return summary


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", nargs="+", default=["iam"], choices=["iam", "norhand"])
    parser.add_argument("--budgets", type=Path, default=Path("research/matched_budgets.json"))
    parser.add_argument("--runs-root", type=Path, default=Path("runs/research"))
    parser.add_argument("--results-csv", type=Path, default=None,
                        help="default: <runs-root>/results.csv")
    parser.add_argument("--headline-seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--sweep-seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--no-headline", action="store_true")
    parser.add_argument("--no-sweep", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="print commands without running")
    # Training passthrough
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--scheduler", choices=["cosine", "onecycle", "none"], default="cosine")
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--max-train", type=int, default=None)
    parser.add_argument("--max-val", type=int, default=None)
    parser.add_argument("--max-test-lines", type=int, default=None)
    args = parser.parse_args(argv)

    runs_root = args.runs_root
    results_csv = args.results_csv or runs_root / "results.csv"
    plan = build_plan(
        datasets=args.dataset, budgets_path=args.budgets, runs_root=runs_root,
        headline_seeds=args.headline_seeds, sweep_seeds=args.sweep_seeds,
        headline=not args.no_headline, sweep=not args.no_sweep,
    )
    passthrough: list[str] = []
    for flag, value in (
        ("--manifest", args.manifest), ("--cache-dir", args.cache_dir), ("--epochs", args.epochs),
        ("--batch-size", args.batch_size), ("--lr", args.lr),
        ("--weight-decay", args.weight_decay), ("--scheduler", args.scheduler),
        ("--num-workers", args.num_workers), ("--device", args.device),
        ("--max-train", args.max_train), ("--max-val", args.max_val),
    ):
        if value is not None:
            passthrough += [flag, str(value)]
    if args.augment:
        passthrough.append("--augment")

    print(f"{len(plan)} planned runs ({sum(p['subset'] == 'headline' for p in plan)} headline, "
          f"{sum(p['subset'] == 'sweep' for p in plan)} sweep)")
    failures: list[str] = []
    for entry in plan:
        out_dir: Path = entry["out_dir"]
        command = [sys.executable, "-m", "research.train", "--dataset", entry["dataset"],
                   "--budgets", str(args.budgets), "--out-dir", str(out_dir),
                   *entry["extra"], *passthrough]
        if args.dry_run:
            print(" ".join(command))
            continue
        if not (out_dir / "done.json").exists():
            print(f"\n=== {entry['name']} ===")
            completed = subprocess.run(command)
            if completed.returncode != 0 or not (out_dir / "done.json").exists():
                print(f"FAILED: {entry['name']} (exit {completed.returncode})")
                failures.append(entry["name"])
                continue
        else:
            print(f"skip training {entry['name']}: done.json exists")
        try:
            summary = record_run(out_dir, results_csv, subset=entry["subset"],
                                 manifest=args.manifest, cache_dir=args.cache_dir,
                                 max_test_lines=args.max_test_lines)
            print(f"recorded {entry['name']}: test CER {summary['cer']:.4f}")
        except RunNotFinished as error:
            print(f"FAILED evaluation: {error}")
            failures.append(entry["name"])

    if not args.dry_run:
        print(f"\nDone. results: {results_csv}. Failed runs: {len(failures)}")
        if failures:
            print("Failed:", ", ".join(failures))


if __name__ == "__main__":
    main()
