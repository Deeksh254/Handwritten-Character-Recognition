"""Match parameter budgets for GRU and LSTM with one shared CNN width and layer count.

For every target budget, GRU and LSTM use the **same** ``(cnn_width, layers)``
pair; only the hidden size differs, so the two RNN families are compared at the
same convolutional frontend and depth. The matcher searches:

* shared CNN width x shared layer count (GRU and LSTM must both land within
  ``--tolerance``, default 3 %, of the target);
* for each shared pair, the hidden size of each family (hidden step 4);
* a constraint that the RNN holds at least ``MIN_RNN_SHARE`` (40 %) of the total
  parameters.

The raw-pixel BiGRU baseline (no CNN) is matched separately. For every family the
closest match and its nearest hidden-size rivals at the same shared CNN width and
layer count are stored (the wider sweep uses the rivals).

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
DEFAULT_HIDDENS = tuple(range(16, 513, 4))
DEFAULT_LAYERS = (1, 2, 3)
DEFAULT_TOLERANCE = 0.03
MIN_RNN_SHARE = 0.40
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


def rnn_share(split: dict) -> float:
    """Fraction of all parameters that sit in the RNN."""
    total = split.get("total", 0)
    return float(split.get("rnn", 0)) / total if total else 0.0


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
        "rnn_share": rnn_share(split),
        "split": split,
    }


def _sort_key(candidate: dict):
    return (candidate["relative_error"], candidate["params"], candidate["hidden"],
            candidate["layers"], candidate["cnn_width"])


def search_budget(target_params: int, num_classes: int, rnn_type: str, *,
                  frontend: str = "cnn", cnn_widths=DEFAULT_CNN_WIDTHS,
                  hiddens=DEFAULT_HIDDENS, layers=DEFAULT_LAYERS,
                  tolerance: float = DEFAULT_TOLERANCE,
                  keep: int = CANDIDATES_PER_BUDGET,
                  min_rnn_share: float = MIN_RNN_SHARE) -> tuple[dict, list[dict]]:
    """Find the closest configuration to ``target_params`` for one family.

    Only configurations whose RNN share is at least ``min_rnn_share`` are
    considered. Used for the raw-pixel baseline and single-family searches.
    """
    widths = [0.0] if frontend == "pixel" else list(cnn_widths)
    candidates: list[dict] = []
    for cnn_width in widths:
        for hidden in hiddens:
            for n_layers in layers:
                split = count_model(num_classes, rnn_type=rnn_type, hidden=hidden, layers=n_layers,
                                    cnn_width=cnn_width, frontend=frontend)
                if rnn_share(split) < min_rnn_share:
                    continue
                candidates.append(_entry(rnn_type, frontend, cnn_width, hidden, n_layers,
                                         split, target_params))
    if not candidates:
        raise ParameterMatchError(
            f"No configuration for {rnn_type} ({frontend}) keeps the RNN at or above "
            f"{min_rnn_share:.0%} of its parameters on the searched grid"
        )
    candidates.sort(key=_sort_key)
    best = candidates[0]
    if best["relative_error"] > tolerance:
        raise ParameterMatchError(
            f"No configuration within {tolerance:.1%} of {target_params:,} parameters for "
            f"{rnn_type} ({frontend}); closest is {best['params']:,} "
            f"({best['relative_error']:.2%} off) at hidden={best['hidden']}, "
            f"layers={best['layers']}, cnn_width={best['cnn_width']}"
        )
    return best, candidates[:keep]


def search_shared_budget(target_params: int, num_classes: int, *,
                         cnn_widths=DEFAULT_CNN_WIDTHS, hiddens=DEFAULT_HIDDENS,
                         layers=DEFAULT_LAYERS, tolerance: float = DEFAULT_TOLERANCE,
                         keep: int = CANDIDATES_PER_BUDGET,
                         min_rnn_share: float = MIN_RNN_SHARE) -> dict:
    """Pick one ``(cnn_width, layers)`` shared by GRU and LSTM; tune hidden only.

    Both families must have a hidden size within ``tolerance`` and an RNN share
    of at least ``min_rnn_share`` at the shared CNN width and layer count. Among
    the feasible shared pairs, the one with the smallest worst relative error is
    kept. Each family gets its nearest hidden-size rivals at that shared pair as
    ``candidates``.
    """
    evaluated: dict[tuple[float, int, str], list[dict]] = {}
    for cnn_width in cnn_widths:
        for n_layers in layers:
            for rnn_type in SEARCHED_RNN_TYPES:
                entries: list[dict] = []
                for hidden in hiddens:
                    split = count_model(num_classes, rnn_type=rnn_type, hidden=hidden,
                                        layers=n_layers, cnn_width=cnn_width)
                    if rnn_share(split) < min_rnn_share:
                        continue
                    entries.append(_entry(rnn_type, "cnn", cnn_width, hidden, n_layers,
                                          split, target_params))
                entries.sort(key=_sort_key)
                evaluated[(float(cnn_width), int(n_layers), rnn_type)] = entries

    feasible: list[tuple] = []
    closest: tuple | None = None
    for cnn_width in cnn_widths:
        for n_layers in layers:
            gru_entries = evaluated[(float(cnn_width), int(n_layers), "gru")]
            lstm_entries = evaluated[(float(cnn_width), int(n_layers), "lstm")]
            if not gru_entries or not lstm_entries:
                continue
            worst = max(gru_entries[0]["relative_error"], lstm_entries[0]["relative_error"])
            mean = gru_entries[0]["relative_error"] + lstm_entries[0]["relative_error"]
            option = (worst, mean, float(cnn_width), int(n_layers))
            if closest is None or option < closest:
                closest = option
            if worst <= tolerance:
                feasible.append(option)

    if not feasible:
        if closest is None:
            raise ParameterMatchError(
                f"No hidden size keeps the RNN at or above {min_rnn_share:.0%} of the "
                f"parameters for both GRU and LSTM at {target_params:,} parameters"
            )
        worst, _mean, cnn_width, n_layers = closest
        raise ParameterMatchError(
            f"No shared (cnn_width, layers) puts both GRU and LSTM within {tolerance:.1%} "
            f"of {target_params:,} parameters; closest is cnn_width={cnn_width:g}, "
            f"layers={n_layers} with worst error {worst:.2%}"
        )

    feasible.sort()
    worst, _mean, cnn_width, n_layers = feasible[0]
    matches: dict[str, dict] = {}
    for rnn_type in SEARCHED_RNN_TYPES:
        entries = evaluated[(cnn_width, n_layers, rnn_type)]
        matches[rnn_type] = {**entries[0], "candidates": entries[:keep]}
    return {
        "cnn_width": cnn_width,
        "layers": n_layers,
        "max_relative_error": worst,
        "matches": matches,
    }


def build_budgets(*, targets_m=DEFAULT_TARGETS_M, num_classes: int = len(CHARSET),
                  cnn_widths=DEFAULT_CNN_WIDTHS, hiddens=DEFAULT_HIDDENS,
                  layers=DEFAULT_LAYERS, tolerance: float = DEFAULT_TOLERANCE,
                  min_rnn_share: float = MIN_RNN_SHARE) -> dict:
    """Build the complete matched-budget document (GRU, LSTM and raw-pixel BiGRU)."""
    budgets = []
    for target_m in targets_m:
        target_params = int(round(float(target_m) * 1_000_000))
        shared = search_shared_budget(
            target_params, num_classes, cnn_widths=cnn_widths, hiddens=hiddens,
            layers=layers, tolerance=tolerance, min_rnn_share=min_rnn_share,
        )
        matches: dict[str, dict] = dict(shared["matches"])
        best_raw, candidates_raw = search_budget(
            target_params, num_classes, "gru", frontend="pixel", hiddens=hiddens, layers=layers,
            cnn_widths=(), tolerance=tolerance, min_rnn_share=min_rnn_share,
        )
        matches["raw_gru"] = {**best_raw, "candidates": candidates_raw}
        budgets.append({
            "name": f"{float(target_m):g}m",
            "target_m": float(target_m),
            "target_params": target_params,
            "shared_cnn": {"cnn_width": shared["cnn_width"], "layers": shared["layers"]},
            "matches": matches,
        })
    return {
        "generated_by": "research/parameter_matcher.py",
        "vocab_size": num_classes,
        "tolerance": tolerance,
        "min_rnn_share": min_rnn_share,
        "rules": (
            "GRU and LSTM share one (cnn_width, layers); only hidden differs. "
            "RNN parameters are at least min_rnn_share of the total. "
            "Raw-pixel BiGRU is matched separately."
        ),
        "grid": {"cnn_width": list(cnn_widths), "hidden": list(hiddens), "layers": list(layers)},
        "budgets": budgets,
    }


def load_budgets(path: str | Path = DEFAULT_OUT) -> dict:
    data = read_json(path)
    if "budgets" not in data or not data["budgets"]:
        raise ValueError(f"{path} has no budgets; regenerate it with python -m research.parameter_matcher")
    min_share = float(data.get("min_rnn_share", MIN_RNN_SHARE))
    for budget in data["budgets"]:
        for key in ("gru", "lstm"):
            match = budget["matches"].get(key)
            if match is None or "layers" not in match or "cnn_width" not in match:
                raise ValueError(
                    f"{path} is an old matched-budget file (missing layers/cnn_width for {key}); "
                    "regenerate it with python -m research.parameter_matcher"
                )
        gru, lstm = budget["matches"]["gru"], budget["matches"]["lstm"]
        if (gru["cnn_width"], gru["layers"]) != (lstm["cnn_width"], lstm["layers"]):
            raise ValueError(
                f"{path}: budget {budget.get('name')!r} does not share cnn_width/layers between "
                "GRU and LSTM; regenerate it with python -m research.parameter_matcher"
            )
        for name, match in budget["matches"].items():
            if rnn_share(match["split"]) < min_share - 1e-9:
                raise ValueError(
                    f"{path}: budget {budget.get('name')!r} {name} has RNN share "
                    f"{rnn_share(match['split']):.2%} < {min_share:.0%}; "
                    "regenerate it with python -m research.parameter_matcher"
                )
            if name in SEARCHED_RNN_TYPES:
                if (match["cnn_width"], match["layers"]) != (gru["cnn_width"], gru["layers"]):
                    raise ValueError(
                        f"{path}: budget {budget.get('name')!r} {name} does not use the shared "
                        "cnn_width/layers; regenerate it with python -m research.parameter_matcher"
                    )
                for candidate in match.get("candidates", []):
                    if (candidate["cnn_width"], candidate["layers"]) != (gru["cnn_width"], gru["layers"]):
                        raise ValueError(
                            f"{path}: budget {budget.get('name')!r} {name} has a candidate with a "
                            "different cnn_width/layers; regenerate it with "
                            "python -m research.parameter_matcher"
                        )
    return data


def _summary_rows(document: dict) -> list[str]:
    lines = ["budget  rnn      frontend  width  hidden  layers  params      rnn%   error"]
    for budget in document["budgets"]:
        for name, match in budget["matches"].items():
            lines.append(
                f"{budget['name']:<7} {name:<8} {match['frontend']:<9} {match['cnn_width']:<6.2f} "
                f"{match['hidden']:<7} {match['layers']:<7} {match['params']:<11,} "
                f"{rnn_share(match['split']):<6.1%} {match['relative_error']:.2%}"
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
    parser.add_argument("--min-rnn-share", type=float, default=MIN_RNN_SHARE,
                        help="minimum fraction of parameters in the RNN (default 0.40)")
    args = parser.parse_args()

    try:
        document = build_budgets(targets_m=args.targets, num_classes=args.vocab_size,
                                 cnn_widths=args.cnn_widths, hiddens=args.hiddens,
                                 layers=args.layers, tolerance=args.tolerance,
                                 min_rnn_share=args.min_rnn_share)
    except ParameterMatchError as error:
        raise SystemExit(f"error: {error}") from error

    write_json(args.out, document)
    print("\n".join(_summary_rows(document)))
    print(f"Wrote {args.out} (vocab size {args.vocab_size}, tolerance {args.tolerance:.1%}, "
          f"min RNN share {args.min_rnn_share:.0%})")


if __name__ == "__main__":
    main()
