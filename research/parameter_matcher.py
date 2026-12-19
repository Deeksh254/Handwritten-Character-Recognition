"""Find matched hidden sizes for BiGRU and BiLSTM under equal parameter budgets."""
import json
from pathlib import Path
from hcr.crnn import CRNN


def count_params(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def find_best_hidden(
    target_params: int,
    rnn_type: str,
    num_classes: int = 80,
    num_layers: int = 2,
    use_cnn: bool = True,
    input_height: int = 32,
    min_h: int = 8,
    max_h: int = 1024,
) -> tuple[int, int]:
    best_h, best_p = min_h, 0
    for h in range(min_h, max_h + 1):
        m = CRNN(
            num_classes=num_classes,
            hidden=h,
            rnn_type=rnn_type,
            num_layers=num_layers,
            use_cnn=use_cnn,
            input_height=input_height,
        )
        p = count_params(m)
        if abs(p - target_params) < abs(best_p - target_params):
            best_h, best_p = h, p
    return best_h, best_p


def main():
    budgets = {
        "0.5M": 500_000,
        "1M": 1_000_000,
        "2M": 2_000_000,
        "4M": 4_000_000,
    }
    num_classes = 80  # Placeholder; update once IAM vocabulary is built
    results = {}

    print(f"{'Budget':<8} {'Model':<8} {'Hidden':<8} {'Params':>12}")
    print("-" * 40)
    for label, target in budgets.items():
        results[label] = {}
        for rnn_type in ["gru", "lstm"]:
            h, p = find_best_hidden(target, rnn_type, num_classes=num_classes)
            results[label][rnn_type] = {"hidden": h, "params": p}
            print(f"{label:<8} {rnn_type:<8} {h:<8} {p:>12,}")

    out_path = Path("configs/matched_budgets.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
