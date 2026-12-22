"""Shared line-dataset utilities: normalization, vocabulary, manifest cache and Dataset.

Text normalization
------------------
Both train and test text go through exactly one function, :func:`normalise_text`:

1. Unicode NFKC (folds compatibility forms, including typographic quotes).
2. Map curly quotes and dashes to ASCII, non-breaking/thin spaces to a normal space.
3. Keep only characters in :data:`CHARSET` (space, ASCII letters, digits and
   ``.,;:!?'"-()/&``). Anything else is dropped.
4. Collapse runs of whitespace to one space and strip the ends.
5. Letter case is preserved (IAM is case-sensitive: "M Ps" vs "m Ps").

The same rules are saved with the manifest and checked on load, so a manifest
built by an older version is rejected instead of silently mixing rules.
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset

PUNCTUATION = ".,;:!?'\"-()/&"
CHARSET = " ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789" + PUNCTUATION
_ALLOWED = frozenset(CHARSET)

NORMALIZATION_RULES = (
    "Unicode NFKC",
    "map curly quotes/dashes to ASCII, map special spaces to space",
    "keep only characters in CHARSET (space, ASCII letters, digits, punctuation . , ; : ! ? ' \" - ( ) / &)",
    "drop every other character",
    "collapse whitespace runs to one space and strip",
    "preserve letter case",
)

_SPECIAL = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'",
    "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u2032": "'", "\u2033": '"',
    "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-",
    "\u2212": "-", "\u00ad": "", "\t": " ", "\n": " ", "\r": " ",
    "\u00a0": " ", "\u2009": " ", "\u202f": " ",
})
_SPACE_RE = re.compile(r"\s+")


def normalise_text(text: str) -> str:
    """Apply the documented normalization rules to one transcription."""
    text = unicodedata.normalize("NFKC", text or "").translate(_SPECIAL)
    text = "".join(ch for ch in text if ch in _ALLOWED)
    return _SPACE_RE.sub(" ", text).strip()


def vocabulary_checksum(chars: str = CHARSET) -> str:
    import hashlib

    return hashlib.sha256(chars.encode("utf-8")).hexdigest()[:16]


class Vocabulary:
    """CTC labels: index 0 is the blank, character ``i`` is index ``i + 1``."""

    def __init__(self, chars: str = CHARSET):
        if len(set(chars)) != len(chars):
            raise ValueError("Vocabulary contains duplicate characters")
        self.chars = chars

    def __len__(self) -> int:
        return len(self.chars)

    def __contains__(self, ch: str) -> bool:
        return ch in self.chars

    def encode(self, text: str) -> list[int]:
        return [self.chars.index(ch) + 1 for ch in text if ch in self.chars]

    def decode(self, ids: Sequence[int]) -> str:
        return "".join(self.chars[int(i) - 1] for i in ids if 1 <= int(i) <= len(self.chars))

    def to_dict(self) -> dict:
        return {"chars": self.chars, "size": len(self.chars),
                "rules": list(NORMALIZATION_RULES), "checksum": vocabulary_checksum(self.chars)}

    @classmethod
    def from_dict(cls, data: dict) -> "Vocabulary":
        vocab = cls(data["chars"])
        if data.get("rules") and list(data["rules"]) != list(NORMALIZATION_RULES):
            raise ValueError("Manifest was built with different normalization rules; rebuild it")
        return vocab


# ──────────────────────────────────────────────────────────────────────────────
# Image source and line preparation
# ──────────────────────────────────────────────────────────────────────────────

class ListImageSource:
    """In-memory image source (tests, local fixtures)."""

    def __init__(self, images: Sequence[Any]):
        self.images = list(images)

    def __len__(self) -> int:
        return len(self.images)

    def get(self, index: int):
        return self.images[int(index)]


class HuggingFaceLineSource:
    """Lazily loads one split of a Hugging Face line dataset and returns PIL images."""

    def __init__(self, dataset_name: str, split: str, cache_dir: str | None = None, token: str | None = None):
        self.dataset_name, self.split = dataset_name, split
        self.cache_dir, self.token = cache_dir, token
        self._dataset = None

    def _load(self):
        if self._dataset is None:
            from datasets import load_dataset

            self._dataset = load_dataset(self.dataset_name, split=self.split,
                                         cache_dir=self.cache_dir, token=self.token)
        return self._dataset

    def __len__(self) -> int:
        return len(self._load())

    def get(self, index: int):
        return self._load()[int(index)]["image"]


def _to_gray_array(image) -> np.ndarray:
    """PIL image or ndarray -> single-channel uint8 array (paper light, ink dark)."""
    if hasattr(image, "convert"):
        image = image.convert("RGB")
        array = np.asarray(image)
    else:
        array = np.asarray(image)
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    if array.ndim == 2:
        return array
    if array.shape[2] == 4:
        array = array[:, :, :3]
    if array.shape[2] == 1:
        return array[:, :, 0]
    return cv2.cvtColor(array, cv2.COLOR_RGB2GRAY)


def prepare_line_image(image, height: int = 64, max_width: int = 2048, augment: bool = False,
                       rng: np.random.Generator | None = None) -> torch.Tensor:
    """Convert a line image to a (1, height, W) float tensor with ink = 1, paper = 0.

    The aspect ratio is kept, the height is fixed, the width is capped at
    ``max_width`` and padded on the right to a multiple of 4 (CTC time step = W / 4).
    With ``augment=True`` a small random affine transform, Gaussian noise and a
    stroke-width change (dilate/erode) are applied before the resize.
    """
    gray = _to_gray_array(image)
    if gray.size == 0:
        raise ValueError("Empty line image")
    ink = 1.0 - gray.astype(np.float32) / 255.0
    h, w = ink.shape
    new_w = max(1, int(round(w * height / h)))
    if new_w > max_width:
        new_w = max_width
    ink = cv2.resize(ink, (new_w, height), interpolation=cv2.INTER_AREA)

    if augment:
        rng = rng or np.random.default_rng()
        # Stroke variation: randomly thicken or thin the ink.
        if rng.random() < 0.5:
            kernel = np.ones((2, 2), np.uint8)
            if rng.random() < 0.5:
                ink = cv2.dilate(ink, kernel)
            else:
                ink = cv2.erode(ink, kernel)
        # Small affine transform: rotation, shear, scale and translation.
        angle = float(rng.uniform(-2.0, 2.0))
        shear = float(rng.uniform(-0.12, 0.12))
        scale = float(rng.uniform(0.92, 1.08))
        tx = float(rng.uniform(-0.02, 0.02) * new_w)
        ty = float(rng.uniform(-0.03, 0.03) * height)
        matrix = cv2.getRotationMatrix2D((new_w / 2.0, height / 2.0), angle, scale)
        matrix[0, 1] += shear
        matrix[0, 2] += tx
        matrix[1, 2] += ty
        ink = cv2.warpAffine(ink, matrix, (new_w, height), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        # Sensor/paper noise.
        sigma = float(rng.uniform(0.0, 0.03))
        if sigma > 0:
            ink = ink + rng.normal(0.0, sigma, ink.shape).astype(np.float32)

    ink = np.clip(ink, 0.0, 1.0)
    pad_w = ((ink.shape[1] + 3) // 4) * 4
    if pad_w > ink.shape[1]:
        ink = np.pad(ink, ((0, 0), (0, pad_w - ink.shape[1])), mode="constant")
    return torch.from_numpy(ink).float().unsqueeze(0)


# ──────────────────────────────────────────────────────────────────────────────
# Dataset and collate
# ──────────────────────────────────────────────────────────────────────────────

class LineDataset(Dataset):
    """Line images + transcripts backed by a manifest split and an image source."""

    def __init__(self, records: Sequence[dict], source, vocab: Vocabulary, height: int = 64,
                 augment: bool = False, seed: int = 0, max_width: int = 2048):
        # Records with an ``image_path`` load the image from disk; the rest use ``source``.
        self.records = list(records)
        self.source = source
        self.vocab = vocab
        self.height = height
        self.augment = augment
        self.seed = seed
        self.max_width = max_width

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        image_path = record.get("image_path")
        if image_path:
            from PIL import Image

            with Image.open(image_path) as handle:
                image = handle.convert("L").copy()
        else:
            image = self.source.get(record["source_index"])
        if self.augment:
            rng = np.random.default_rng(
                self.seed + int(torch.randint(0, 2**62, (1,)).item()) + index
            )
        else:
            rng = None
        tensor = prepare_line_image(image, self.height, self.max_width,
                                    augment=self.augment, rng=rng)
        return {
            "image": tensor,
            "target": torch.tensor(self.vocab.encode(record["text"]), dtype=torch.long),
            "text": record["text"],
            "line_id": record["id"],
            "writer_id": record.get("writer_id") or "",
        }


def collate_lines(batch: Sequence[dict]) -> dict:
    """Right-pad a batch to the widest line and keep each sample's true width."""
    max_w = max(item["image"].shape[-1] for item in batch)
    images = torch.stack([
        nn.functional.pad(item["image"], (0, max_w - item["image"].shape[-1]))
        for item in batch
    ])
    widths = torch.tensor([item["image"].shape[-1] for item in batch], dtype=torch.long)
    targets = torch.cat([item["target"] for item in batch]) if batch else torch.zeros(0, dtype=torch.long)
    target_lengths = torch.tensor([len(item["target"]) for item in batch], dtype=torch.long)
    return {
        "images": images,
        "widths": widths,
        "targets": targets,
        "target_lengths": target_lengths,
        "texts": [item["text"] for item in batch],
        "line_ids": [item["line_id"] for item in batch],
        "writer_ids": [item["writer_id"] for item in batch],
    }


# ──────────────────────────────────────────────────────────────────────────────
# Manifest persistence
# ──────────────────────────────────────────────────────────────────────────────

def save_manifest(path: str | Path, manifest: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)
    return path


def load_manifest(path: str | Path) -> dict:
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    if list(manifest.get("normalisation", [])) != list(NORMALIZATION_RULES):
        raise ValueError(f"Manifest {path} uses different normalization rules; rebuild it")
    return manifest


def manifest_vocab(manifest: dict) -> Vocabulary:
    return Vocabulary.from_dict(manifest["vocab"])


def build_hf_line_manifest(dataset_name: str, splits: Sequence[str], *, dataset_label: str,
                           cache_dir: str | None = None, token: str | None = None,
                           writer_ids: bool = False, notes: str = "",
                           split_strategy: str = "published splits") -> dict:
    """Read a Hugging Face line dataset once and return a manifest dict.

    Rows with an empty transcription after normalization are skipped, but their
    row index is kept in ``source_index`` so images can still be fetched.
    """
    from datasets import load_dataset

    ds = load_dataset(dataset_name, cache_dir=cache_dir, token=token)
    result_splits: dict[str, list[dict]] = {}
    for split in splits:
        if split not in ds:
            raise ValueError(f"{dataset_name} has no split {split!r}; available: {list(ds)}")
        rows = ds[split]
        has_writer = writer_ids and "writer_id" in rows.column_names
        records = []
        for index, text in enumerate(rows["text"]):
            normalized = normalise_text(text)
            if not normalized:
                continue
            record = {
                "id": f"{dataset_label}-{split}-{index:05d}",
                "text": normalized,
                "source_index": index,
                "writer_id": str(rows["writer_id"][index]) if has_writer else None,
                "document_id": (str(rows["document_id"][index])
                                if "document_id" in rows.column_names else None),
            }
            records.append(record)
        result_splits[split] = records
    vocab = Vocabulary(CHARSET)
    return {
        "dataset": dataset_label,
        "source": dataset_name,
        "license_note": "See the dataset card on Hugging Face.",
        "writer_ids": bool(writer_ids),
        "writer_note": ("writer IDs provided by the source" if writer_ids
                        else "source has no writer IDs; per-writer analysis is dropped"),
        "split_strategy": split_strategy,
        "notes": notes,
        "normalisation": list(NORMALIZATION_RULES),
        "vocab": vocab.to_dict(),
        "splits": result_splits,
    }
