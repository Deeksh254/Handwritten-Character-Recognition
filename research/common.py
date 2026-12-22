"""Shared helpers for the research pipeline (seeds, JSON, CTC decoding, metrics)."""
from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

# ──────────────────────────────────────────────────────────────────────────────
# Reproducibility
# ──────────────────────────────────────────────────────────────────────────────

def set_deterministic(seed: int = 42, deterministic: bool = True) -> None:
    """Seed Python, NumPy, PyTorch and CUDA, and set deterministic backend flags.

    CPU runs with deterministic algorithms are reproducible. On CUDA, PyTorch's
    CTC loss has no deterministic kernel, so GPU runs are only reproducible
    "within seed noise"; the flags below do not change that.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:  # older torch builds
            pass


def get_device(name: str | None = None) -> torch.device:
    if name:
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def peak_gpu_memory_mb() -> float:
    if torch.cuda.is_available():
        return round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
    return 0.0


# ──────────────────────────────────────────────────────────────────────────────
# JSON / CSV helpers
# ──────────────────────────────────────────────────────────────────────────────

def write_json(path: str | Path, obj) -> Path:
    """Write JSON atomically (write a temp file, then replace)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8")
    tmp.replace(path)
    return path


def read_json(path: str | Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def append_csv(path: str | Path, row: dict, fieldnames: Sequence[str]) -> None:
    """Append one row to a CSV, writing the header only if the file is new or empty."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fieldnames), extrasaction="ignore")
        if new_file:
            writer.writeheader()
        writer.writerow({key: row.get(key) for key in fieldnames})


# ──────────────────────────────────────────────────────────────────────────────
# Text metrics and CTC decoding
# ──────────────────────────────────────────────────────────────────────────────

def levenshtein(reference: str, hypothesis: str) -> int:
    """Character edit distance (insertions, deletions, substitutions)."""
    if reference == hypothesis:
        return 0
    if not reference:
        return len(hypothesis)
    if not hypothesis:
        return len(reference)
    previous = list(range(len(hypothesis) + 1))
    for i, ref_char in enumerate(reference, 1):
        current = [i]
        for j, hyp_char in enumerate(hypothesis, 1):
            current.append(min(
                previous[j] + 1,
                current[j - 1] + 1,
                previous[j - 1] + (ref_char != hyp_char),
            ))
        previous = current
    return previous[-1]


def cer(reference: str, hypothesis: str) -> float:
    """Per-line character error rate. Empty references score 0 for an empty hypothesis, else 1."""
    if not reference:
        return 0.0 if not hypothesis else 1.0
    return levenshtein(reference, hypothesis) / len(reference)


def corpus_cer(references: Sequence[str], hypotheses: Sequence[str]) -> float:
    """Corpus-level CER: total edits divided by total reference characters."""
    edits = sum(levenshtein(ref, hyp) for ref, hyp in zip(references, hypotheses, strict=True))
    total = sum(len(ref) for ref in references)
    return edits / total if total else 0.0


def exact_match(references: Sequence[str], hypotheses: Sequence[str]) -> float:
    if not references:
        return 0.0
    return float(np.mean([ref == hyp for ref, hyp in zip(references, hypotheses, strict=True)]))


def greedy_decode_frames(logits: torch.Tensor, classes: Sequence[str],
                         lengths: Sequence[int] | None = None) -> list[str]:
    """Collapse repeats and drop blanks; ``lengths`` limits each sample to its true frames."""
    decoded: list[str] = []
    for index, sequence in enumerate(logits.argmax(2).cpu().numpy()):
        limit = int(lengths[index]) if lengths is not None else len(sequence)
        chars: list[str] = []
        previous = 0
        for token in sequence[:limit]:
            token = int(token)
            if token != previous and token != 0:
                chars.append(classes[token - 1])
            previous = token
        decoded.append("".join(chars))
    return decoded


def ctc_min_frames(target: Sequence[int]) -> int:
    """Minimum CTC input frames for a label sequence: length + adjacent repeats."""
    length = len(target)
    repeats = sum(1 for a, b in zip(target, target[1:], strict=False) if a == b)
    return length + repeats
