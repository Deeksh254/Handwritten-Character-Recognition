"""Match a parameter budget with (cnn_width, hidden, layers) for each RNN type.

The matcher searches the grid of CNN width x hidden size x number of layers for
GRU, LSTM and the raw-pixel BiGRU baseline (no CNN). For every target budget and
model family it keeps the closest match and raises an error when the closest
match is more than ``--tolerance`` (default 3 %) away from the target.

Usage:
    python -m research.parameter_matcher
    python -m research.parameter_matcher --targets 0.5 1 2 4 --out research/matched_budgets.json
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from hcr.crnn import CRNN, PixelCRNN, parameter_split
from hcr.datasets.common import CHARSET
from research.common import read_json, write_json

DEFAULT_OUT = Path("research/matched_budgets.json")
DEFAULT_TARGETS_M = (0.5, 1.0, 2.0, 4.0)
DEFAULT_CNN_WIDTHS = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5)
DEFAULT_HIDDENS = tuple(range(16, 513, 8))
DEFAULT_LAYERS = (1, 2, 3)
DEFAULT_TOLERANCE = 0.03
CANDIDATES_PER_BUDGET = 5
SEARCHED_RNN_TYPES = ("gru", "lstm")


class ParameterMatchError(RuntimeError):
    """No grid point lies within tolerance of the requested parameter budget."""


def count_model(num_classes: int, *, rnn_type: str, hidden: int, layers: int,
                cnn_width: float = 1.0, frontend: str = "cnn") -> dict:
    """Return the CNN / RNN / FC parameter split for one model configuration."""
    with torch.device("meta"):
        if frontend == "pixel":
            model = PixelCRNN(num_classes, hidden=hidden, rnn_type=rnn_type, num_layers=layers)
        else:
            model = CRNN(num_classes, hidden=hidden, rnn_type=rnn_type, num_layers=layers,
                         cnn_width=cnn_width)
    return parameter_split(model)


def _entry(rnn_type: str, frontend: str, cnn_width: float, hidden: int, layers: int,
           split: dict, target_params: int) -> dict:
    params = split["total"]
    return {
        "rnn_type": rnn_type,
        "frontend": frontend,
        "cnn_width": cnn_width,
        "hidden": hidden,
        "layers": layers,
        "params": params,
        "relative_error": abs(params - target_params) / target_params,
        "split": split,
    }


def search_budget(target_params: int, num_classes: int, rnn_type: str, *,
                  frontend: str = "cnn", cnn_widths=DEFAULT_CNN_WIDTHS,
                  hiddens=DEFAULT_HIDDENS, layers=DEFAULT_LAYERS,
                  tolerance: float = DEFAULT_TOLERANCE,
                  keep: int = CANDIDATES_PER_BUDGET) -> tuple[dict, list[dict]]:
    """Find the closest configuration to ``target_params`` and its nearest rivals."""
    widths = [0.0] if frontend == "pixel" else list(cnn_widths)
    candidates: list[dict] = []
    for cnn_width in widths:
        for hidden in hiddens:
            for n_layers in layers:
                split = count_model(num_classes, rnn_type=rnn_type, hidden=hidden, layers=n_layers,
                                    cnn_width=cnn_width, frontend=frontend)
                candidates.append(_entry(rnn_type, frontend, cnn_width, hidden, n_layers,
                                         split, target_params))
    candidates.sort(key=lambda c: (c["relative_error"], c["params"], c["hidden"], c["layers"], c["cnn_width"]))
    best = candidates[0]
    if best["relative_error"] > tolerance:
        raise ParameterMatchError(
            f"No configuration within {tolerance:.1%} of {target_params:,} parameters for "
            f"{rnn_type} ({frontend}); closest is {best['params']:,} "
            f"({best['relative_error']:.2%} off) at hidden={best['hidden']}, "
            f"layers={best['layers']}, cnn_width={best['cnn_width']}"
        )
    return best, candidates[:keep]


def build_budgets(*, targets_m=DEFAULT_TARGETS_M, num_classes: int = len(CHARSET),
                  cnn_widths=DEFAULT_CNN_WIDTHS, hiddens=DEFAULT_HIDDENS,
                  layers=DEFAULT_LAYERS, tolerance: float = DEFAULT_TOLERANCE) -> dict:
    """Build the complete matched-budget document (GRU, LSTM and raw-pixel BiGRU)."""
    budgets = []
    for target_m in targets_m:
        target_params = int(round(float(target_m) * 1_000_000))
        matches: dict[str, dict] = {}
        for rnn_type in SEARCHED_RNN_TYPES:
            best, candidates = search_budget(target_params, num_classes, rnn_type, cnn_widths=cnn_widths,
                                             hiddens=hiddens, layers=layers, tolerance=tolerance)
            matches[rnn_type] = {**best, "candidates": candidates}
        best_raw, candidates_raw = search_budget(
            target_params, num_classes, "gru", frontend="pixel", hiddens=hiddens, layers=layers,
            cnn_widths=(), tolerance=tolerance,
        )
        matches["raw_gru"] = {**best_raw, "candidates": candidates_raw}
        budgets.append({
            "name": f"{float(target_m):g}m",
            "target_m": float(target_m),
            "target_params": target_params,
            "matches": matches,
        })
    return {
        "generated_by": "research/parameter_matcher.py",
        "vocab_size": num_classes,
        "tolerance": tolerance,
        "grid": {"cnn_width": list(cnn_widths), "hidden": list(hiddens), "layers": list(layers)},
        "budgets": budgets,
    }


def load_budgets(path: str | Path = DEFAULT_OUT) -> dict:
    data = read_json(path)
    if "budgets" not in data or not data["budgets"]:
        raise ValueError(f"{path} has no budgets; regenerate it with python -m research.parameter_matcher")
    for budget in data["budgets"]:
        for key in ("gru", "lstm"):
            match = budget["matches"].get(key)
            if match is None or "layers" not in match or "cnn_width" not in match:
                raise ValueError(
                    f"{path} is an old matched-budget file (missing layers/cnn_width for {key}); "
                    "regenerate it with python -m research.parameter_matcher"
                )
    return data


def _summary_rows(document: dict) -> list[str]:
    lines = ["budget  rnn      frontend  width  hidden  layers  params      error"]
    for budget in document["budgets"]:
        for name, match in budget["matches"].items():
            lines.append(
                f"{budget['name']:<7} {name:<8} {match['frontend']:<9} {match['cnn_width']:<6.2f} "
                f"{match['hidden']:<7} {match['layers']:<7} {match['params']:<11,} "
                f"{match['relative_error']:.2%}"
            )
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--targets", type=float, nargs="+", default=list(DEFAULT_TARGETS_M),
                        help="parameter budgets in millions")
    parser.add_argument("--tolerance", type=float, default=DEFAULT_TOLERANCE,
                        help="maximum relative error allowed (default 3%%)")
    parser.add_argument("--vocab-size", type=int, default=len(CHARSET),
                        help="number of CTC classes, excluding the blank")
    parser.add_argument("--cnn-widths", type=float, nargs="+", default=list(DEFAULT_CNN_WIDTHS))
    parser.add_argument("--hiddens", type=int, nargs="+", default=list(DEFAULT_HIDDENS))
    parser.add_argument("--layers", type=int, nargs="+", default=list(DEFAULT_LAYERS))
    args = parser.parse_args()

    try:
        document = build_budgets(targets_m=args.targets, num_classes=args.vocab_size,
                                 cnn_widths=args.cnn_widths, hiddens=args.hiddens,
                                 layers=args.layers, tolerance=args.tolerance)
    except ParameterMatchError as error:
        raise SystemExit(f"error: {error}") from error

    write_json(args.out, document)
    print("\n".join(_summary_rows(document)))
    print(f"Wrote {args.out} (vocab size {args.vocab_size}, tolerance {args.tolerance:.1%})")


if __name__ == "__main__":
    main()
