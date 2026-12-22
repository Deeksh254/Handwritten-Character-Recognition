"""Text-line datasets (IAM, NorHand) with shared normalization and caching."""
from .common import (
    CHARSET,
    NORMALIZATION_RULES,
    LineDataset,
    ListImageSource,
    Vocabulary,
    collate_lines,
    normalise_text,
    prepare_line_image,
)
from .iam_dataset import IAMLineDataset, build_iam_manifest, load_iam_dataset
from .norhand import NorHandLineDataset, build_norhand_manifest, load_norhand_dataset

__all__ = [
    "CHARSET",
    "NORMALIZATION_RULES",
    "LineDataset",
    "ListImageSource",
    "Vocabulary",
    "collate_lines",
    "normalise_text",
    "prepare_line_image",
    "IAMLineDataset",
    "build_iam_manifest",
    "load_iam_dataset",
    "NorHandLineDataset",
    "build_norhand_manifest",
    "load_norhand_dataset",
]
