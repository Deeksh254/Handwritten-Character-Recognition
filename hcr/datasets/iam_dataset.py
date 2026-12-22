"""IAM line-level dataset loader (Teklia/IAM-line Hugging Face copy).

The Hugging Face copy has only ``image`` and ``text`` columns (no line IDs and
no writer IDs). Per-writer analysis is therefore dropped for IAM; the splits
are the published IAM train/validation/test split shipped with that copy.
The manifest (splits + vocabulary + normalization rules) is written once to
``data/manifests/iam_line.json`` and reused by every run.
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

IAM_SOURCE = "Teklia/IAM-line"
IAM_SPLITS = ("train", "validation", "test")
DEFAULT_IAM_MANIFEST = Path("data/manifests/iam_line.json")
IAM_NOTES = (
    "Teklia/IAM-line (MIT-licensed Hugging Face mirror of the IAM line task; "
    "images resized to 128 px height). The copy has only image and text columns, "
    "so no writer or line IDs are available: per-writer analysis is dropped and "
    "splits follow the published IAM train/validation/test sets."
)
IAM_SPLIT_STRATEGY = "published IAM writer-independent train/validation/test split (Teklia copy)"


def build_iam_manifest(*, cache_dir: str | None = None, token: str | None = None,
                       dataset_name: str = IAM_SOURCE,
                       save_to: str | Path | None = DEFAULT_IAM_MANIFEST) -> dict:
    """Download the HF dataset once, normalise the text and build the manifest."""
    manifest = build_hf_line_manifest(
        dataset_name, IAM_SPLITS, dataset_label="iam", cache_dir=cache_dir, token=token,
        writer_ids=False, notes=IAM_NOTES, split_strategy=IAM_SPLIT_STRATEGY,
    )
    if save_to is not None:
        save_manifest(save_to, manifest)
    return manifest


def load_iam_manifest(*, manifest_path: str | Path = DEFAULT_IAM_MANIFEST,
                      cache_dir: str | None = None, token: str | None = None,
                      dataset_name: str = IAM_SOURCE, rebuild: bool = False) -> dict:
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
    return build_iam_manifest(cache_dir=cache_dir, token=token, dataset_name=dataset_name, save_to=path)


class IAMLineDataset(LineDataset):
    """Line dataset over the IAM manifest split (same fields as every line loader)."""

    @classmethod
    def from_manifest(cls, split: str, manifest: dict, source=None, *,
                      cache_dir: str | None = None, token: str | None = None,
                      height: int = 64, augment: bool = False, seed: int = 0,
                      max_width: int = 2048) -> "IAMLineDataset":
        if split not in manifest["splits"]:
            raise KeyError(f"Split {split!r} not in manifest; available: {list(manifest['splits'])}")
        if source is None:
            source = HuggingFaceLineSource(manifest["source"], split, cache_dir=cache_dir, token=token)
        return cls(manifest["splits"][split], source, manifest_vocab(manifest),
                   height=height, augment=augment, seed=seed, max_width=max_width)


def load_iam_dataset(split: str, *, manifest_path: str | Path = DEFAULT_IAM_MANIFEST,
                     cache_dir: str | None = None, token: str | None = None,
                     height: int = 64, augment: bool = False, seed: int = 0,
                     max_width: int = 2048, source=None, rebuild: bool = False) -> IAMLineDataset:
    """Build (once) and reuse the IAM manifest, then return a dataset for ``split``."""
    manifest = load_iam_manifest(manifest_path=manifest_path, cache_dir=cache_dir, token=token,
                                 rebuild=rebuild)
    return IAMLineDataset.from_manifest(split, manifest, source=source, cache_dir=cache_dir,
                                        token=token, height=height, augment=augment,
                                        seed=seed, max_width=max_width)
