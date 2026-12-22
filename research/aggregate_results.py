"""Aggregate test_metrics.json across seeds and run paired t-tests (BiGRU vs BiLSTM)."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs-dir", default="runs/iam_grid")
    p.add_argument("--out", default="runs/summary.json")
    args = p.parse_args()

    grouped = defaultdict(dict)  # (budget, model) -> {seed: metrics}
    for cfg_file in Path(args.runs_dir).glob("*/config.json"):
        run_dir = cfg_file.parent
        metrics_file = run_dir / "test_metrics.json"
        if not metrics_file.exists():
            continue
        cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        m = json.loads(metrics_file.read_text(encoding="utf-8"))
        # Infer budget prefix from folder name (e.g. 2M_gru_s42)
        budget = run_dir.name.split("_")[0]
        grouped[(budget, cfg["rnn"])][cfg["seed"]] = m

    budgets = sorted({b for b, _ in grouped.keys()}, key=lambda s: float(s.replace("M", "")))
    summary = {}

    print(f"{'Budget':<8} {'Model':<6} {'N':>3} {'CER (mean±std)':>18} {'WER (mean±std)':>18}")
    print("-" * 58)
    for b in budgets:
        summary[b] = {}
        for model in ["gru", "lstm"]:
            seeds = grouped.get((b, model), {})
            if not seeds:
                continue
            cers = [v["test_cer"] for v in seeds.values()]
            wers = [v["test_wer"] for v in seeds.values()]
            summary[b][model] = {
                "n": len(cers),
                "cer_mean": float(np.mean(cers)), "cer_std": float(np.std(cers, ddof=1)) if len(cers) > 1 else 0.0,
                "wer_mean": float(np.mean(wers)), "wer_std": float(np.std(wers, ddof=1)) if len(wers) > 1 else 0.0,
            }
            s = summary[b][model]
            print(f"{b:<8} {model:<6} {s['n']:>3} {s['cer_mean']:>8.4f} ± {s['cer_std']:<7.4f} {s['wer_mean']:>8.4f} ± {s['wer_std']:<7.4f}")

        # Paired t-test on matching seeds
        gru_s, lstm_s = grouped.get((b, "gru"), {}), grouped.get((b, "lstm"), {})
        common = sorted(set(gru_s) & set(lstm_s))
        if len(common) >= 2:
            t_cer, p_cer = stats.ttest_rel([gru_s[k]["test_cer"] for k in common], [lstm_s[k]["test_cer"] for k in common])
            summary[b]["paired_cer_ttest"] = {"n": len(common), "t": float(t_cer), "p": float(p_cer)}
            print(f"   -> Paired CER t-test (n={len(common)}): t={t_cer:.3f}, p={p_cer:.4f}")

    Path(args.out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved summary to {args.out}")


if __name__ == "__main__":
    main()
