"""Run matched BiGRU vs BiLSTM experiments (and ablations) from matched_budgets.json."""
import argparse
import json
import subprocess
import sys
from pathlib import Path


def run_cmd(cmd: list[str], dry_run: bool = False):
    print(">>", " ".join(cmd))
    if not dry_run:
        subprocess.run(cmd, check=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/matched_budgets.json")
    p.add_argument("--budgets", nargs="+", default=["1M", "2M", "4M"],
                   help="Budgets to run from matched_budgets.json")
    p.add_argument("--models", nargs="+", default=["gru", "lstm"])
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2024, 7, 99])
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--out-root", default="runs/iam_grid")
    p.add_argument("--dry-run", action="store_true", help="Print commands without running")
    args = p.parse_args()

    budgets = json.loads(Path(args.config).read_text(encoding="utf-8"))
    out_root = Path(args.out_root)

    for b in args.budgets:
        if b not in budgets:
            print(f"Skipping unknown budget: {b}")
            continue
        for model in args.models:
            hidden = budgets[b][model]["hidden"]
            for seed in args.seeds:
                run_dir = out_root / f"{b}_{model}_s{seed}"
                if (run_dir / "history.json").exists():
                    print(f"[SKIP] Already done: {run_dir}")
                    continue
                cmd = [
                    sys.executable, "-m", "research.train",
                    "--rnn", model,
                    "--hidden", str(hidden),
                    "--seed", str(seed),
                    "--epochs", str(args.epochs),
                    "--batch-size", str(args.batch_size),
                    "--lr", str(args.lr),
                    "--out-dir", str(run_dir),
                ]
                run_cmd(cmd, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
