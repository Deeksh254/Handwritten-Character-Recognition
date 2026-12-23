"""Aggregate finished research runs and run paired statistical tests.

Only runs with ``done.json`` are included. Model comparisons use:

* a paired bootstrap over test lines (95% confidence interval and two-sided
  p-value for the CER difference) instead of a t-test over seeds;
* a Wilcoxon signed-rank test over writers when writer IDs exist in the
  predictions, otherwise over lines;
* Holm correction for multiple comparisons across budgets.

Commands:
    python -m research.aggregate_results summary --runs-root runs/research
    python -m research.aggregate_results tests --runs-root runs/research
    python -m research.aggregate_results compare --a runs/research --b runs/other
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

from research.common import append_csv, read_json, write_json
from research.evaluate import RunNotFinished, metrics_path, require_done

N_BOOTSTRAP = 2000
PAIRS = (
    ("gru", "lstm"), ("gru", "none"), ("lstm", "none"),
    ("gru", "raw_gru"), ("lstm", "raw_gru"),
)
SUMMARY_FIELDS = [
    "dataset", "budget", "family", "frontend", "cnn_width", "hidden", "layers", "seeds", "params",
    "val_cer_mean", "val_cer_std", "test_cer_mean", "test_cer_std", "test_wer_mean", "test_wer_std",
    "test_exact_mean", "test_exact_std", "latency_median_ms",
]
COMPARISON_FIELDS = [
    "dataset", "budget", "pair", "model_a", "model_b", "a_runs", "b_runs", "a_cer_mean", "a_cer_std",
    "b_cer_mean", "b_cer_std", "diff_observed", "ci_low", "ci_high", "p_bootstrap",
    "p_bootstrap_holm", "p_wilcoxon", "p_wilcoxon_holm", "unit", "n_units", "n_lines",
]


# ──────────────────────────────────────────────────────────────────────────────
# Load finished runs
# ──────────────────────────────────────────────────────────────────────────────

def collect_finished_runs(root: str | Path) -> list[Path]:
    """All run folders with done.json under ``root`` (or ``root`` itself)."""
    root = Path(root)
    if not root.exists():
        return []
    if (root / "done.json").exists():
        return [root]
    return sorted(path.parent for path in root.rglob("done.json"))


def read_predictions(run_dir: str | Path) -> list[dict]:
    path = Path(run_dir) / "test_predictions.jsonl"
    if not path.exists():
        return []
    return [read_json_line(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def read_json_line(line: str) -> dict:
    import json

    return json.loads(line)


def load_run(run_dir: str | Path) -> dict:
    """Load done.json, test summary, per-line predictions and latency for a finished run."""
    run_dir = Path(run_dir)
    done = require_done(run_dir)
    summary_path = metrics_path(run_dir, "test")
    latency_path = run_dir / "latency.json"
    return {
        "dir": run_dir,
        "done": done,
        "summary": read_json(summary_path) if summary_path.exists() else None,
        "predictions": read_predictions(run_dir),
        "latency": read_json(latency_path) if latency_path.exists() else None,
    }


def run_family(run: dict) -> str:
    config = run["done"]["config"]
    return "raw_gru" if config.get("frontend", "cnn") == "pixel" else config.get("rnn_type")


def _num(value):
    try:
        return round(float(value), 3)
    except (TypeError, ValueError):
        return value


def budget_label(config: dict) -> str:
    """Budget name; runs without a matched budget are labelled by purpose."""
    if config.get("budget"):
        return config["budget"]
    run_name = config.get("run_name") or ""
    if "capacity" in run_name:
        return "capacity"
    return "custom"


def config_key(run: dict) -> tuple:
    config = run["done"]["config"]
    return (
        config["dataset"],
        budget_label(config),
        run_family(run),
        _num(config.get("cnn_width")),
        config.get("hidden"),
        config.get("layers"),
    )


def model_label(key: tuple) -> str:
    dataset, budget, family, width, hidden, layers = key
    return f"{budget} {family} w{width} h{hidden} l{layers}"


# ──────────────────────────────────────────────────────────────────────────────
# Statistics
# ──────────────────────────────────────────────────────────────────────────────

def holm(p_values: dict) -> dict:
    """Holm-Bonferroni adjusted p-values, preserving keys."""
    items = sorted(p_values.items(), key=lambda item: (float(item[1]), item[0]))
    total = len(items)
    adjusted: dict = {}
    running = 0.0
    for rank, (key, p_value) in enumerate(items):
        value = min(1.0, float(p_value) * (total - rank))
        running = max(running, value)
        adjusted[key] = running
    return adjusted


def paired_bootstrap(a, b, *, n_boot: int = N_BOOTSTRAP, seed: int = 0, alpha: float = 0.05) -> dict:
    """Paired bootstrap over lines for the mean CER difference ``a - b``."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    differences = a - b
    count = len(differences)
    if count == 0:
        raise ValueError("paired_bootstrap needs at least one line")
    observed = float(differences.mean())
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, count, size=(int(n_boot), count))
    boot = differences[indices].mean(axis=1)
    low = float(np.percentile(boot, 100.0 * alpha / 2.0))
    high = float(np.percentile(boot, 100.0 * (1.0 - alpha / 2.0)))
    p_value = min(1.0, 2.0 * min(float((boot <= 0).mean()), float((boot >= 0).mean())))
    return {
        "observed_diff": observed, "ci_low": low, "ci_high": high, "p_value": p_value,
        "n_boot": int(n_boot), "n_lines": count,
    }


def wilcoxon_p(a, b) -> float:
    """Two-sided Wilcoxon signed-rank p-value; 1.0 when all paired differences are zero."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if len(a) == 0 or not np.any(a - b != 0):
        return 1.0
    try:
        _stat, p_value = wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
    except ValueError:
        return 1.0
    return float(min(1.0, p_value))


def _group_means(keys: list, values: np.ndarray) -> np.ndarray:
    groups: dict = {}
    for key, value in zip(keys, values, strict=True):
        groups.setdefault(key, []).append(float(value))
    return np.asarray([np.mean(groups[key]) for key in sorted(groups, key=str)], dtype=float)


def _stats(values) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return float("nan"), float("nan")
    mean = float(values.mean())
    std = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    return mean, std


def _line_maps(runs: list[dict]) -> list[dict]:
    maps = []
    for run in runs:
        rows = run["predictions"]
        if not rows:
            raise ValueError(f"{run['dir']} has no test_predictions.jsonl; run research.evaluate first")
        maps.append({row["line_id"]: row for row in rows})
    return maps


def paired_line_scores(runs_a: list[dict], runs_b: list[dict]):
    """Align test lines across all runs and average each line's CER over seeds."""
    maps_a, maps_b = _line_maps(runs_a), _line_maps(runs_b)
    shared = set.intersection(*(set(mapping) for mapping in maps_a + maps_b))
    if not shared:
        raise ValueError("the two result sets share no test line IDs")
    line_ids = sorted(shared)
    a = np.asarray([np.mean([mapping[line_id]["cer"] for mapping in maps_a]) for line_id in line_ids])
    b = np.asarray([np.mean([mapping[line_id]["cer"] for mapping in maps_b]) for line_id in line_ids])
    writers = [maps_a[0][line_id].get("writer_id") for line_id in line_ids]
    return line_ids, a, b, writers


def compare_runs(runs_a: list[dict], runs_b: list[dict], *, n_boot: int = N_BOOTSTRAP,
                 seed: int = 0, alpha: float = 0.05) -> dict:
    """Compare two groups of runs (same config, paired test lines)."""
    if not runs_a or not runs_b:
        raise ValueError("both sides need at least one finished run with predictions")
    line_ids, a, b, writers = paired_line_scores(runs_a, runs_b)
    boot = paired_bootstrap(a, b, n_boot=n_boot, seed=seed, alpha=alpha)
    if writers and all(writer is not None for writer in writers):
        a_writers = _group_means(writers, a)
        b_writers = _group_means(writers, b)
        p_wilcoxon = wilcoxon_p(a_writers, b_writers)
        unit, units = "writers", len(a_writers)
    else:
        p_wilcoxon = wilcoxon_p(a, b)
        unit, units = "lines", len(a)

    a_cer_mean, a_cer_std = _stats([r["summary"]["cer"] for r in runs_a if r["summary"]])
    b_cer_mean, b_cer_std = _stats([r["summary"]["cer"] for r in runs_b if r["summary"]])
    key_a, key_b = config_key(runs_a[0]), config_key(runs_b[0])
    config = runs_a[0]["done"]["config"]
    return {
        "dataset": config["dataset"],
        "budget": budget_label(config),
        "pair": "",
        "model_a": model_label(key_a),
        "model_b": model_label(key_b),
        "a_runs": len(runs_a),
        "b_runs": len(runs_b),
        "a_cer_mean": a_cer_mean,
        "a_cer_std": a_cer_std,
        "b_cer_mean": b_cer_mean,
        "b_cer_std": b_cer_std,
        "diff_observed": boot["observed_diff"],
        "ci_low": boot["ci_low"],
        "ci_high": boot["ci_high"],
        "p_bootstrap": boot["p_value"],
        "p_bootstrap_holm": boot["p_value"],
        "p_wilcoxon": p_wilcoxon,
        "p_wilcoxon_holm": p_wilcoxon,
        "unit": unit,
        "n_units": units,
        "n_lines": len(line_ids),
    }


def _usable(runs: list[dict]) -> list[dict]:
    return [run for run in runs if run["summary"] and run["predictions"]]


def group_runs_by_config(runs: list[dict]) -> dict:
    groups: dict = {}
    for run in runs:
        groups.setdefault(config_key(run), []).append(run)
    return groups


def primary_group(runs: list[dict]) -> list[dict]:
    """Config group with the most seeds; ties go to the lowest mean test CER."""
    groups = group_runs_by_config([run for run in runs if run["summary"] and run["predictions"]])
    if not groups:
        return []
    return max(
        groups.values(),
        key=lambda group: (
            len(group),
            -float(np.mean([run["summary"]["cer"] for run in group])),
        ),
    )


def compare_sets(run_dirs_a, run_dirs_b, *, n_boot: int = N_BOOTSTRAP, seed: int = 0) -> list[dict]:
    """Compare two result folders config by config and Holm-adjust across configs."""
    runs_a = _usable([load_run(path) for path in run_dirs_a])
    runs_b = _usable([load_run(path) for path in run_dirs_b])
    groups_a, groups_b = group_runs_by_config(runs_a), group_runs_by_config(runs_b)
    shared_keys = sorted(set(groups_a) & set(groups_b), key=str)
    rows = [compare_runs(groups_a[key], groups_b[key], n_boot=n_boot, seed=seed) for key in shared_keys]
    _apply_holm(rows)
    return rows


def pairwise_budget_tests(runs: list[dict], *, pairs=PAIRS, n_boot: int = N_BOOTSTRAP,
                          seed: int = 0) -> list[dict]:
    """Run the headline model-family pairs per budget; Holm within each pair across budgets."""
    usable = _usable(runs)
    rows: list[dict] = []
    for dataset in sorted({run["done"]["config"]["dataset"] for run in usable}):
        dataset_runs = [run for run in usable if run["done"]["config"]["dataset"] == dataset]
        for family_a, family_b in pairs:
            pair_rows: list[dict] = []
            for budget in sorted({budget_label(run["done"]["config"]) for run in dataset_runs}):
                pool_a = [r for r in dataset_runs
                          if budget_label(r["done"]["config"]) == budget
                          and run_family(r) == family_a]
                pool_b = [r for r in dataset_runs
                          if budget_label(r["done"]["config"]) == budget
                          and run_family(r) == family_b]
                runs_a, runs_b = primary_group(pool_a), primary_group(pool_b)
                if not runs_a or not runs_b:
                    continue
                row = compare_runs(runs_a, runs_b, n_boot=n_boot, seed=seed)
                row["pair"] = f"{family_a} vs {family_b}"
                pair_rows.append(row)
            _apply_holm(pair_rows)
            rows.extend(pair_rows)
    return rows


def _apply_holm(rows: list[dict]) -> None:
    if not rows:
        return
    boot = holm({index: row["p_bootstrap"] for index, row in enumerate(rows)})
    wilcox = holm({index: row["p_wilcoxon"] for index, row in enumerate(rows)})
    for index, row in enumerate(rows):
        row["p_bootstrap_holm"] = boot[index]
        row["p_wilcoxon_holm"] = wilcox[index]


def summarise_runs(runs: list[dict]) -> list[dict]:
    """Mean and std across seeds for every finished config (needs test_metrics for CER/WER)."""
    rows = []
    for key, group in sorted(group_runs_by_config(_usable(runs)).items(), key=lambda item: str(item[0])):
        dataset, budget, family, width, hidden, layers = key
        config = group[0]["done"]["config"]
        test_cers = [run["summary"]["cer"] for run in group]
        test_wers = [run["summary"]["wer"] for run in group if run["summary"].get("wer") is not None]
        exacts = [run["summary"]["exact_match"] for run in group]
        val_cers = [run["done"].get("best_val_cer") for run in group if run["done"].get("best_val_cer") is not None]
        latencies = []
        for run in group:
            if run["latency"]:
                cpu_rows = [row for row in run["latency"].get("results", []) if row.get("device") == "cpu"]
                if cpu_rows:
                    latencies.append(float(cpu_rows[0]["median_ms"]))
        test_mean, test_std = _stats(test_cers)
        wer_mean, wer_std = _stats(test_wers)
        exact_mean, exact_std = _stats(exacts)
        val_mean, val_std = _stats(val_cers)
        rows.append({
            "dataset": dataset, "budget": budget, "family": family,
            "frontend": config.get("frontend", "cnn"), "cnn_width": width, "hidden": hidden,
            "layers": layers, "seeds": len(group), "params": group[0]["done"].get("params_total"),
            "val_cer_mean": val_mean, "val_cer_std": val_std,
            "test_cer_mean": test_mean, "test_cer_std": test_std,
            "test_wer_mean": wer_mean, "test_wer_std": wer_std,
            "test_exact_mean": exact_mean, "test_exact_std": exact_std,
            "latency_median_ms": float(np.mean(latencies)) if latencies else None,
        })
    return rows


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def format_table(rows: list[dict]) -> str:
    """Compact markdown comparison table."""
    header = ("| dataset | budget | comparison / model A vs B | A CER | B CER | diff [95% CI] | "
              "p boot | p Wilcoxon | p Holm | unit |")
    separator = "|---|---|---|---|---|---|---|---|---|---|"
    lines = [header, separator]
    for row in rows:
        model = (f"{row.get('pair')}: {row['model_a']} vs {row['model_b']}"
                 if row.get("pair") else f"{row['model_a']} vs {row['model_b']}")
        lines.append(
            f"| {row['dataset']} | {row['budget']} | {model} | "
            f"{row['a_cer_mean']:.4f} ± {row['a_cer_std']:.4f} | "
            f"{row['b_cer_mean']:.4f} ± {row['b_cer_std']:.4f} | "
            f"{row['diff_observed']:+.4f} [{row['ci_low']:+.4f}, {row['ci_high']:+.4f}] | "
            f"{row['p_bootstrap']:.3g} | {row['p_wilcoxon']:.3g} | {row['p_wilcoxon_holm']:.3g} | "
            f"{row['unit']} ({row['n_units']}) |"
        )
    return "\n".join(lines)


def _expand_paths(paths) -> list[Path]:
    result: list[Path] = []
    for path in paths:
        path = Path(path)
        if (path / "done.json").exists():
            result.append(path)
        elif path.is_dir():
            result.extend(collect_finished_runs(path))
        else:
            raise SystemExit(f"error: {path} is not a run directory or a folder with finished runs")
    return result


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    subparsers = parser.add_subparsers(dest="command", required=True)

    summary = subparsers.add_parser("summary", help="mean ± std per finished config")
    summary.add_argument("--runs-root", type=Path, default=Path("runs/research"))
    summary.add_argument("--out", type=Path, default=Path("results/summary.csv"))

    tests = subparsers.add_parser("tests", help="paired bootstrap + Wilcoxon across budgets")
    tests.add_argument("--runs-root", type=Path, default=Path("runs/research"))
    tests.add_argument("--out", type=Path, default=Path("results/statistics.csv"))
    tests.add_argument("--json-out", type=Path, default=Path("results/statistics.json"))
    tests.add_argument("--n-boot", type=int, default=N_BOOTSTRAP)
    tests.add_argument("--seed", type=int, default=0)

    compare = subparsers.add_parser("compare", help="compare two sets of finished runs")
    compare.add_argument("--a", type=Path, nargs="+", required=True, help="folder(s) or run(s)")
    compare.add_argument("--b", type=Path, nargs="+", required=True, help="folder(s) or run(s)")
    compare.add_argument("--out", type=Path, default=None, help="optional CSV path")
    compare.add_argument("--n-boot", type=int, default=N_BOOTSTRAP)
    compare.add_argument("--seed", type=int, default=0)

    args = parser.parse_args(argv)
    try:
        if args.command == "summary":
            runs = [load_run(path) for path in collect_finished_runs(args.runs_root)]
            rows = summarise_runs(runs)
            for row in rows:
                append_csv(args.out, row, SUMMARY_FIELDS)
            print(format_summary(rows))
            print(f"\n{len(rows)} configs from {len(runs)} finished runs -> {args.out}")
        elif args.command == "tests":
            runs = [load_run(path) for path in collect_finished_runs(args.runs_root)]
            rows = pairwise_budget_tests(runs, n_boot=args.n_boot, seed=args.seed)
            if rows:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                from research.common import append_csv as _append  # noqa: F401

                _write_csv(args.out, rows, COMPARISON_FIELDS)
                write_json(args.json_out, {"rows": rows})
            print(format_table(rows) if rows else "No comparable finished runs found.")
            if rows:
                print(f"\n{len(rows)} comparisons -> {args.out}, {args.json_out}")
        elif args.command == "compare":
            rows = compare_sets(_expand_paths(args.a), _expand_paths(args.b),
                                n_boot=args.n_boot, seed=args.seed)
            if not rows:
                print("No matching configs with finished runs and predictions on both sides.")
                return
            if args.out:
                _write_csv(args.out, rows, COMPARISON_FIELDS)
            print(format_table(rows))
    except RunNotFinished as error:  # pragma: no cover - defensive
        raise SystemExit(f"error: {error}") from error


def format_summary(rows: list[dict]) -> str:
    header = ("| dataset | budget | model | seeds | params | val CER | test CER | test WER | "
              "exact match | latency (ms) |")
    lines = [header, "|---|---|---|---|---|---|---|---|---|---|"]
    for row in rows:
        latency = f"{row['latency_median_ms']:.2f}" if row["latency_median_ms"] is not None else "—"
        lines.append(
            f"| {row['dataset']} | {row['budget']} | {row['family']} w{row['cnn_width']} "
            f"h{row['hidden']} l{row['layers']} | {row['seeds']} | {row['params']:,} | "
            f"{row['val_cer_mean']:.4f} ± {row['val_cer_std']:.4f} | "
            f"{row['test_cer_mean']:.4f} ± {row['test_cer_std']:.4f} | "
            f"{row.get('test_wer_mean', float('nan')):.4f} ± {row.get('test_wer_std', float('nan')):.4f} | "
            f"{row['test_exact_mean']:.4f} ± {row['test_exact_std']:.4f} | {latency} |"
        )
    return "\n".join(lines)


def _write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
