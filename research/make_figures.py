"""Figures and tables for the research pipeline.

Outputs (in ``--out``, default ``figures/``):

* ``cer_vs_params.png`` and ``cer_vs_latency.png`` with the Pareto frontier drawn;
* ``pareto_table.csv`` and ``pareto_table.md`` listing Pareto-optimal configs;
* ``training_curves.png`` (validation CER per epoch, best run per budget/family);
* ``character_confusions.csv`` and ``character_confusion.png`` (top confusions);
* ``qualitative_examples.md`` (success and failure line predictions);
* ``error_breakdown.csv``, ``error_breakdown.md`` and ``error_breakdown.png``
  (substitution, insertion and deletion rates per config);
* ``cer_by_line_length.csv`` and ``cer_by_line_length.png`` (CER per reference
  length bucket);
* ``risk_coverage.csv`` and ``risk_coverage.png`` (CER on accepted lines vs review
  rate = 1 - coverage, using the mean CTC confidence of each line; lines with high
  confidence are accepted first).

Usage:
    python -m research.make_figures --runs-root runs/research --out figures
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from research.aggregate_results import (  # noqa: E402
    budget_label,
    collect_finished_runs,
    config_key,
    load_run,
    run_family,
)
from research.common import levenshtein, read_json  # noqa: E402

# ──────────────────────────────────────────────────────────────────────────────
# Aggregation helpers
# ──────────────────────────────────────────────────────────────────────────────

def aggregate_configs(runs: list[dict]) -> list[dict]:
    """Group finished runs by model config and average test CER / latency across seeds."""
    groups: dict = {}
    for run in runs:
        if not run["summary"]:
            continue
        key = config_key(run)
        entry = groups.setdefault(key, {"runs": [], "config": run["done"]["config"],
                                        "family": run_family(run),
                                        "params": run["done"].get("params_total")})
        entry["runs"].append(run)
    items = []
    for key, group in sorted(groups.items(), key=lambda item: str(item[0])):
        cers = [run["summary"]["cer"] for run in group["runs"]]
        latencies = []
        for run in group["runs"]:
            latency = run["latency"]
            if latency:
                cpu_rows = [row for row in latency.get("results", []) if row.get("device") == "cpu"]
                if cpu_rows:
                    latencies.append(float(cpu_rows[0]["median_ms"]))
        config = group["config"]
        budget = budget_label(config)
        items.append({
            "key": key,
            "label": f"{budget} {group['family']} w{config.get('cnn_width')} "
                     f"h{config.get('hidden')} l{config.get('layers')}",
            "short_label": f"{budget} {group['family']}",
            "family": group["family"],
            "budget": budget,
            "params": group["params"],
            "cer_mean": float(np.mean(cers)),
            "cer_std": float(np.std(cers, ddof=1)) if len(cers) > 1 else 0.0,
            "seeds": len(cers),
            "latency_ms": float(np.mean(latencies)) if latencies else None,
        })
    return items


def pareto_frontier(items: list[dict], x_key: str, y_key: str = "cer_mean") -> list[dict]:
    """Minimal (x, y) configurations: no other item has both x <= and y <= (one strict)."""
    candidates = sorted((item for item in items if item.get(x_key) is not None),
                        key=lambda item: (item[x_key], item[y_key]))
    frontier, best_y = [], float("inf")
    for item in candidates:
        if item[y_key] < best_y - 1e-12:
            frontier.append(item)
            best_y = item[y_key]
    return frontier


def _save_scatter(items: list[dict], frontier: list[dict], x_key: str, xlabel: str, title: str,
                  path: Path, log_x: bool) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    if not items:
        ax.text(0.5, 0.5, "no data", ha="center", va="center")
    else:
        xs = [item[x_key] for item in items]
        ys = [item["cer_mean"] for item in items]
        errors = [item["cer_std"] for item in items]
        ax.errorbar(xs, ys, yerr=errors, fmt="o", markersize=5, capsize=2, color="#2563eb",
                    ecolor="#93c5fd", label="config (mean ± std over seeds)", zorder=3)
        if log_x:
            ax.set_xscale("log")
        frontier_sorted = sorted(frontier, key=lambda item: item[x_key])
        if frontier_sorted:
            ax.plot([item[x_key] for item in frontier_sorted],
                    [item["cer_mean"] for item in frontier_sorted],
                    drawstyle="steps-post", color="#dc2626", linewidth=1.5, label="Pareto frontier",
                    zorder=2)
            ax.scatter([item[x_key] for item in frontier_sorted],
                       [item["cer_mean"] for item in frontier_sorted], marker="*", s=140,
                       color="#dc2626", zorder=4)
            for item in frontier_sorted:
                ax.annotate(item["short_label"], (item[x_key], item["cer_mean"]),
                            textcoords="offset points", xytext=(4, 6), fontsize=7, color="#b91c1c")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Test CER (lower is better)")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="upper right", fontsize=8)
    ax.set_title(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_pareto_table(items: list[dict], out_dir: Path) -> None:
    frontier_params = pareto_frontier(items, "params")
    frontier_latency = pareto_frontier(items, "latency_ms")
    params_keys = {item["key"] for item in frontier_params}
    latency_keys = {item["key"] for item in frontier_latency}
    import csv

    rows = []
    for item in items:
        rows.append({
            "config": item["label"], "dataset": item["key"][0], "budget": item["budget"],
            "family": item["family"], "params": item["params"],
            "latency_ms": round(item["latency_ms"], 3) if item["latency_ms"] is not None else "",
            "cer_mean": round(item["cer_mean"], 4), "cer_std": round(item["cer_std"], 4),
            "seeds": item["seeds"],
            "on_params_frontier": item["key"] in params_keys,
            "on_latency_frontier": item["key"] in latency_keys,
        })
    out_dir.mkdir(parents=True, exist_ok=True)
    fields = ["config", "dataset", "budget", "family", "params", "latency_ms", "cer_mean", "cer_std",
              "seeds", "on_params_frontier", "on_latency_frontier"]
    with (out_dir / "pareto_table.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    lines = ["| config | params | latency (ms) | test CER | Pareto (params) | Pareto (latency) |",
             "|---|---|---|---|---|---|"]
    for row in rows:
        lines.append(
            f"| {row['config']} | {row['params']:,} | {row['latency_ms'] or '—'} | "
            f"{row['cer_mean']:.4f} ± {row['cer_std']:.4f} | "
            f"{'yes' if row['on_params_frontier'] else 'no'} | "
            f"{'yes' if row['on_latency_frontier'] else 'no'} |"
        )
    (out_dir / "pareto_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_training_curves(runs: list[dict], path: Path) -> None:
    """Validation CER per epoch for the best run of each (dataset, budget, family)."""
    best: dict = {}
    for run in runs:
        history_path = run["dir"] / "history.json"
        if not history_path.exists():
            continue
        config = run["done"]["config"]
        key = (config["dataset"], budget_label(config), run_family(run))
        score = run["done"].get("best_val_cer", float("inf"))
        if key not in best or score < best[key][0]:
            best[key] = (score, run["dir"], history_path)
    fig, ax = plt.subplots(figsize=(8, 5))
    if not best:
        ax.text(0.5, 0.5, "no history.json found", ha="center", va="center")
    else:
        for key in sorted(best, key=str):
            _score, _run_dir, history_path = best[key]
            history = read_json(history_path).get("history", [])
            if not history:
                continue
            ax.plot([row["epoch"] for row in history], [row["val_cer"] for row in history],
                    marker="o", markersize=3, label=f"{key[0]} {key[1]} {key[2]}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Validation CER")
        ax.set_title("Training curves (best run per budget and model family)")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=7)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ──────────────────────────────────────────────────────────────────────────────
# Character confusions and qualitative examples
# ──────────────────────────────────────────────────────────────────────────────

def align_pairs(reference: str, hypothesis: str) -> list[tuple[str, str]]:
    """Character substitutions from a Levenshtein alignment (deletions/insertions skipped)."""
    rows, cols = len(reference), len(hypothesis)
    dp = [[0] * (cols + 1) for _ in range(rows + 1)]
    for i in range(rows + 1):
        dp[i][0] = i
    for j in range(cols + 1):
        dp[0][j] = j
    for i in range(1, rows + 1):
        for j in range(1, cols + 1):
            cost = 0 if reference[i - 1] == hypothesis[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j - 1] + cost, dp[i - 1][j] + 1, dp[i][j - 1] + 1)
    pairs: list[tuple[str, str]] = []
    i, j = rows, cols
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (reference[i - 1] != hypothesis[j - 1]):
            if reference[i - 1] != hypothesis[j - 1]:
                pairs.append((reference[i - 1], hypothesis[j - 1]))
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            i -= 1
        else:
            j -= 1
    return pairs


def primary_runs(runs: list[dict]) -> list[dict]:
    """Lowest-CER run for each (dataset, budget, family)."""
    best: dict = {}
    for run in runs:
        if not run["summary"] or not run["predictions"]:
            continue
        config = run["done"]["config"]
        key = (config["dataset"], budget_label(config), run_family(run))
        if key not in best or run["summary"]["cer"] < best[key]["summary"]["cer"]:
            best[key] = run
    return [best[key] for key in sorted(best, key=str)]


def write_confusions(runs: list[dict], out_dir: Path) -> list[tuple[str, str, int]]:
    counts: Counter = Counter()
    for run in primary_runs(runs):
        for row in run["predictions"]:
            counts.update(align_pairs(row["reference"], row["hypothesis"]))
    top = [(ref, hyp, count) for (ref, hyp), count in counts.most_common(50)]
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = ["| reference | predicted | count |", "|---|---|---|"]
    lines += [f"| `{ref}` | `{hyp}` | {count} |" for ref, hyp, count in top]
    (out_dir / "character_confusions.csv").write_text(
        "reference,hypothesis,count\n"
        + "".join(f'"{ref}","{hyp}",{count}\n' for ref, hyp, count in top),
        encoding="utf-8",
    )
    (out_dir / "character_confusions.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    chars = [ch for ch, _ in counts.most_common(12)]
    if chars:
        matrix = np.zeros((len(chars), len(chars)))
        index = {ch: i for i, ch in enumerate(chars)}
        for (ref, hyp), count in counts.items():
            if ref in index and hyp in index:
                matrix[index[ref], index[hyp]] += count
        fig, ax = plt.subplots(figsize=(6, 5))
        image = ax.imshow(matrix, cmap="Reds")
        ax.set_xticks(range(len(chars)), labels=[repr(ch) for ch in chars], rotation=45, ha="right")
        ax.set_yticks(range(len(chars)), labels=[repr(ch) for ch in chars])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Reference")
        ax.set_title("Top character confusions")
        fig.colorbar(image, ax=ax, fraction=0.046)
        fig.tight_layout()
        fig.savefig(out_dir / "character_confusion.png", dpi=150)
        plt.close(fig)
    return top


def _config_label(run: dict) -> tuple[str, str, str, str]:
    """(label, dataset, budget, family) for one finished run."""
    config = run["done"]["config"]
    dataset, family = config["dataset"], run_family(run)
    budget = budget_label(config)
    label = (f"{budget} {family} w{config.get('cnn_width')} "
             f"h{config.get('hidden')} l{config.get('layers')}")
    return label, dataset, budget, family


def alignment_counts(reference: str, hypothesis: str) -> tuple[int, int, int]:
    """Levenshtein alignment counts: (substitutions, insertions, deletions)."""
    rows, cols = len(reference), len(hypothesis)
    dp = [[0] * (cols + 1) for _ in range(rows + 1)]
    for i in range(rows + 1):
        dp[i][0] = i
    for j in range(cols + 1):
        dp[0][j] = j
    for i in range(1, rows + 1):
        for j in range(1, cols + 1):
            cost = 0 if reference[i - 1] == hypothesis[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j - 1] + cost, dp[i - 1][j] + 1, dp[i][j - 1] + 1)
    substitutions = insertions = deletions = 0
    i, j = rows, cols
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (reference[i - 1] != hypothesis[j - 1]):
            if reference[i - 1] != hypothesis[j - 1]:
                substitutions += 1
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            deletions += 1
            i -= 1
        else:
            insertions += 1
            j -= 1
    return substitutions, insertions, deletions


def write_error_breakdown(runs: list[dict], out_dir: Path) -> None:
    """Write substitution, insertion and deletion rates per primary config."""
    rows: list[dict] = []
    for run in primary_runs(runs):
        label, dataset, budget, family = _config_label(run)
        substitutions = insertions = deletions = ref_chars = lines = 0
        for row in run["predictions"]:
            sub, ins, dele = alignment_counts(row["reference"], row["hypothesis"])
            substitutions += sub
            insertions += ins
            deletions += dele
            ref_chars += len(row["reference"])
            lines += 1
        denom = max(1, ref_chars)
        rows.append({
            "config": label, "dataset": dataset, "budget": budget, "family": family,
            "lines": lines, "ref_chars": ref_chars,
            "substitutions": substitutions, "insertions": insertions, "deletions": deletions,
            "sub_rate": substitutions / denom, "ins_rate": insertions / denom,
            "del_rate": deletions / denom,
            "cer": (substitutions + insertions + deletions) / denom if ref_chars else 0.0,
        })
    fields = ["config", "dataset", "budget", "family", "lines", "ref_chars", "substitutions",
              "insertions", "deletions", "sub_rate", "ins_rate", "del_rate", "cer"]
    out_dir.mkdir(parents=True, exist_ok=True)
    import csv

    with (out_dir / "error_breakdown.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    lines_md = ["| config | substitutions | insertions | deletions | CER |",
                "|---|---|---|---|---|"]
    for row in rows:
        lines_md.append(
            f"| {row['config']} | {row['sub_rate']:.4f} ({row['substitutions']}) | "
            f"{row['ins_rate']:.4f} ({row['insertions']}) | "
            f"{row['del_rate']:.4f} ({row['deletions']}) | {row['cer']:.4f} |"
        )
    (out_dir / "error_breakdown.md").write_text("\n".join(lines_md) + "\n", encoding="utf-8")

    fig, ax = plt.subplots(figsize=(max(6.0, 1.4 * len(rows) + 2), 4.5))
    if not rows:
        ax.text(0.5, 0.5, "no data", ha="center", va="center")
    else:
        xs = np.arange(len(rows))
        sub = np.array([row["sub_rate"] for row in rows])
        ins = np.array([row["ins_rate"] for row in rows])
        dele = np.array([row["del_rate"] for row in rows])
        ax.bar(xs, sub, label="substitution", color="#2563eb")
        ax.bar(xs, ins, bottom=sub, label="insertion", color="#f59e0b")
        ax.bar(xs, dele, bottom=sub + ins, label="deletion", color="#dc2626")
        ax.set_xticks(xs, labels=[f"{row['budget']}\n{row['family']}" for row in rows], fontsize=7)
        ax.set_ylabel("Error rate per reference character")
        ax.legend(fontsize=8)
    ax.set_title("Error breakdown (substitutions, insertions, deletions)")
    fig.tight_layout()
    fig.savefig(out_dir / "error_breakdown.png", dpi=150)
    plt.close(fig)


LINE_LENGTH_BUCKETS = (
    (0, 10, "0-10"), (11, 20, "11-20"), (21, 30, "21-30"), (31, 40, "31-40"),
    (41, 60, "41-60"), (61, 80, "61-80"), (81, None, "81+"),
)


def line_length_bucket(length: int) -> str:
    for low, high, label in LINE_LENGTH_BUCKETS:
        if length >= low and (high is None or length <= high):
            return label
    return LINE_LENGTH_BUCKETS[-1][2]


def write_cer_by_line_length(runs: list[dict], out_dir: Path) -> None:
    """Write corpus CER per reference-length bucket for every primary config."""
    bucket_order = [label for _low, _high, label in LINE_LENGTH_BUCKETS]
    rows: list[dict] = []
    for run in primary_runs(runs):
        label, dataset, budget, family = _config_label(run)
        stats = {bucket: [0, 0, 0] for bucket in bucket_order}  # edits, chars, lines
        for row in run["predictions"]:
            bucket = line_length_bucket(len(row["reference"]))
            stats[bucket][0] += levenshtein(row["reference"], row["hypothesis"])
            stats[bucket][1] += len(row["reference"])
            stats[bucket][2] += 1
        for bucket in bucket_order:
            edits, chars, lines = stats[bucket]
            if lines == 0:
                continue
            rows.append({
                "config": label, "dataset": dataset, "budget": budget, "family": family,
                "bucket": bucket, "lines": lines, "ref_chars": chars,
                "cer": edits / chars if chars else 0.0,
            })
    fields = ["config", "dataset", "budget", "family", "bucket", "lines", "ref_chars", "cer"]
    out_dir.mkdir(parents=True, exist_ok=True)
    import csv

    with (out_dir / "cer_by_line_length.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    families = sorted({row["family"] for row in rows})
    if not families:
        ax.text(0.5, 0.5, "no data", ha="center", va="center")
    else:
        for family in families:
            ys = []
            for bucket in bucket_order:
                values = [row["cer"] for row in rows if row["family"] == family and row["bucket"] == bucket]
                ys.append(float(np.mean(values)) if values else np.nan)
            ax.plot(range(len(bucket_order)), ys, marker="o", markersize=4, label=family)
        ax.set_xticks(range(len(bucket_order)), labels=bucket_order)
        ax.set_xlabel("Reference length (characters)")
        ax.set_ylabel("Test CER (mean over primary configs)")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8)
    ax.set_title("CER by line length")
    fig.tight_layout()
    fig.savefig(out_dir / "cer_by_line_length.png", dpi=150)
    plt.close(fig)


RISK_COVERAGE_LEVELS = tuple(round(0.1 * k, 1) for k in range(1, 11))


def write_risk_coverage(runs: list[dict], out_dir: Path) -> None:
    """Risk-coverage: CER on accepted lines vs review rate, sorted by CTC confidence.

    Lines are accepted from the highest mean CTC confidence down. ``coverage`` is the
    accepted fraction; ``review_rate = 1 - coverage`` is the fraction a human checks.
    """
    rows: list[dict] = []
    curve_runs: dict[tuple, tuple[float, list[dict]]] = {}
    for run in primary_runs(runs):
        scored = [row for row in run["predictions"] if row.get("confidence") is not None]
        if not scored:
            continue
        label, dataset, budget, family = _config_label(run)
        ordered = sorted(scored, key=lambda row: -float(row["confidence"]))
        total = len(ordered)
        run_rows: list[dict] = []
        for level in RISK_COVERAGE_LEVELS:
            accepted = max(1, min(total, int(np.ceil(level * total))))
            selection = ordered[:accepted]
            edits = sum(levenshtein(row["reference"], row["hypothesis"]) for row in selection)
            chars = sum(len(row["reference"]) for row in selection)
            entry = {
                "config": label, "dataset": dataset, "budget": budget, "family": family,
                "coverage": accepted / total, "accepted_lines": accepted, "lines": total,
                "cer": edits / chars if chars else 0.0,
            }
            rows.append(entry)
            run_rows.append(entry)
        full_cer = (run["summary"] or {}).get("cer", run_rows[-1]["cer"])
        key = (dataset, family)
        if key not in curve_runs or full_cer < curve_runs[key][0]:
            curve_runs[key] = (full_cer, run_rows)
    fields = ["config", "dataset", "budget", "family", "coverage", "accepted_lines", "lines", "cer"]
    out_dir.mkdir(parents=True, exist_ok=True)
    import csv

    with (out_dir / "risk_coverage.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    if not curve_runs:
        ax.text(0.5, 0.5, "no confidence values in predictions", ha="center", va="center")
    else:
        for key in sorted(curve_runs, key=str):
            curve = sorted(curve_runs[key][1], key=lambda entry: 1.0 - entry["coverage"])
            ax.plot([1.0 - entry["coverage"] for entry in curve], [entry["cer"] for entry in curve],
                    marker="o", markersize=4, label=f"{key[0]} {key[1]}")
        ax.set_xlabel("Review rate (1 - coverage)")
        ax.set_ylabel("Test CER on accepted lines")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8)
    ax.set_title("Risk-coverage (accept by CTC confidence)")
    fig.tight_layout()
    fig.savefig(out_dir / "risk_coverage.png", dpi=150)
    plt.close(fig)


def write_qualitative_examples(runs: list[dict], out_dir: Path, count: int = 5) -> None:
    usable = [run for run in runs if run["summary"] and run["predictions"]]
    if not usable:
        return
    best = min(usable, key=lambda run: run["summary"]["cer"])
    rows = sorted(best["predictions"], key=lambda row: row["cer"])
    successes = [row for row in rows if row["exact_match"]][:count]
    failures = [row for row in rows if not row["exact_match"]]
    failures = sorted(sorted(failures, key=lambda row: -row["cer"])[:count], key=lambda row: -row["cer"])
    lines = [f"# Qualitative examples — {best['dir'].name}", ""]
    for title, selection in (("Successes (exact match)", successes), ("Failures (highest CER)", failures)):
        lines += [f"## {title}", "", "| line | reference | hypothesis | CER |", "|---|---|---|---|"]
        for row in selection:
            ref = row["reference"].replace("|", "\\|")
            hyp = row["hypothesis"].replace("|", "\\|")
            lines.append(f"| {row['line_id']} | {ref} | {hyp} | {row['cer']:.3f} |")
        lines.append("")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "qualitative_examples.md").write_text("\n".join(lines), encoding="utf-8")


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs-root", type=Path, default=Path("runs/research"))
    parser.add_argument("--out", type=Path, default=Path("figures"))
    parser.add_argument("--examples", type=int, default=5)
    args = parser.parse_args(argv)

    runs = [load_run(path) for path in collect_finished_runs(args.runs_root)]
    args.out.mkdir(parents=True, exist_ok=True)
    if not runs:
        print(f"No finished runs under {args.runs_root}; nothing to plot.")
        return
    items = aggregate_configs(runs)
    if not items:
        print("Finished runs exist but none has test_metrics.json; run research.evaluate first.")
        return

    params_frontier = pareto_frontier(items, "params")
    _save_scatter(items, params_frontier, "params", "Parameters", "Test CER vs parameters",
                  args.out / "cer_vs_params.png", log_x=True)
    latency_items = [item for item in items if item["latency_ms"] is not None]
    if latency_items:
        latency_frontier = pareto_frontier(latency_items, "latency_ms")
        _save_scatter(latency_items, latency_frontier, "latency_ms", "Median latency per line (ms, CPU)",
                      "Test CER vs latency", args.out / "cer_vs_latency.png", log_x=False)
    else:
        print("No latency.json found; skipped cer_vs_latency.png (run research.latency first)")
    write_pareto_table(items, args.out)
    plot_training_curves(runs, args.out / "training_curves.png")
    write_confusions(runs, args.out)
    write_error_breakdown(runs, args.out)
    write_cer_by_line_length(runs, args.out)
    write_risk_coverage(runs, args.out)
    write_qualitative_examples(runs, args.out, count=args.examples)
    print(f"Wrote figures and tables to {args.out} from {len(runs)} finished runs "
          f"({len(items)} configs)")


if __name__ == "__main__":
    main()
