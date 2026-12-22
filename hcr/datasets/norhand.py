"""NorHand v1 line-level dataset loader (second handwriting dataset).

Source: ``Teklia/NorHand-v1-line`` on Hugging Face (MIT-licensed mirror of the
NorHand v1 line task), Norwegian Bokmål, 19th/early 20th century letters and
diaries, line images resized to 128 px height.

The dataset card lists only ``image`` and ``text``: there are no writer IDs, so
per-writer analysis is dropped. We use the published train/validation/test
splits, which are document-level splits; writer independence cannot be verified
from this copy and must not be claimed.
"""
from __future__ import annotations

from pathlib import Path

from .common import (
    HuggingFaceLineSource,
    LineDataset,
    build_hf_line_manifest,
    load_manifest,
    manifest_vocab,
    save_manifest,
)

NORHAND_SOURCE = "Teklia/NorHand-v1-line"
NORHAND_SPLITS = ("train", "validation", "test")
DEFAULT_NORHAND_MANIFEST = Path("data/manifests/norhand_v1_line.json")
NORHAND_NOTES = (
    "Teklia/NorHand-v1-line (MIT-licensed Hugging Face mirror of NorHand v1 line level; "
    "Norwegian Bokmål; images resized to 128 px height). Only image and text columns "
    "exist, so there are no writer IDs: document-level splits as published are used and "
    "writer independence is not claimed."
)
NORHAND_SPLIT_STRATEGY = "published document-level train/validation/test split (Teklia copy)"


def build_norhand_manifest(*, cache_dir: str | None = None, token: str | None = None,
                           dataset_name: str = NORHAND_SOURCE,
                           save_to: str | Path | None = DEFAULT_NORHAND_MANIFEST) -> dict:
    """Download the HF dataset once, normalise the text and build the manifest."""
    manifest = build_hf_line_manifest(
        dataset_name, NORHAND_SPLITS, dataset_label="norhand", cache_dir=cache_dir, token=token,
        writer_ids=False, notes=NORHAND_NOTES, split_strategy=NORHAND_SPLIT_STRATEGY,
    )
    if save_to is not None:
        save_manifest(save_to, manifest)
    return manifest


def load_norhand_manifest(*, manifest_path: str | Path = DEFAULT_NORHAND_MANIFEST,
                          cache_dir: str | None = None, token: str | None = None,
                          dataset_name: str = NORHAND_SOURCE, rebuild: bool = False) -> dict:
    """Return the cached manifest, building and saving it on first use."""
    path = Path(manifest_path)
    if path.exists() and not rebuild:
        manifest = load_manifest(path)
        if manifest.get("source") != dataset_name:
            raise ValueError(
                f"{path} was built from {manifest.get('source')!r}, not {dataset_name!r}; "
                "pass rebuild=True or use another manifest path"
            )
        return manifest
    return build_norhand_manifest(cache_dir=cache_dir, token=token, dataset_name=dataset_name,
                                  save_to=path)


class NorHandLineDataset(LineDataset):
    """Line dataset over the NorHand manifest split (same fields as the IAM loader)."""

    @classmethod
    def from_manifest(cls, split: str, manifest: dict, source=None, *,
                      cache_dir: str | None = None, token: str | None = None,
                      height: int = 64, augment: bool = False, seed: int = 0,
                      max_width: int = 2048) -> "NorHandLineDataset":
        if split not in manifest["splits"]:
            raise KeyError(f"Split {split!r} not in manifest; available: {list(manifest['splits'])}")
        if source is None:
            source = HuggingFaceLineSource(manifest["source"], split, cache_dir=cache_dir, token=token)
        return cls(manifest["splits"][split], source, manifest_vocab(manifest),
                   height=height, augment=augment, seed=seed, max_width=max_width)


def load_norhand_dataset(split: str, *, manifest_path: str | Path = DEFAULT_NORHAND_MANIFEST,
                         cache_dir: str | None = None, token: str | None = None,
                         height: int = 64, augment: bool = False, seed: int = 0,
                         max_width: int = 2048, source=None, rebuild: bool = False) -> NorHandLineDataset:
    """Build (once) and reuse the NorHand manifest, then return a dataset for ``split``."""
    manifest = load_norhand_manifest(manifest_path=manifest_path, cache_dir=cache_dir,
                                     token=token, rebuild=rebuild)
    return NorHandLineDataset.from_manifest(
        split, manifest, source=source, cache_dir=cache_dir, token=token, height=height,
        augment=augment, seed=seed, max_width=max_width,
    )
