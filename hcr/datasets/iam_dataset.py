"""IAM-Line dataset loader (Teklia/IAM-line) with variable-width padding for CTC."""
import json
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from PIL import Image
from torch.utils.data import Dataset


def build_vocab(texts: list[str]) -> list[str]:
    """Return sorted unique characters from training transcripts only."""
    return sorted(set("".join(texts)))


def save_vocab(chars: list[str], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(chars, ensure_ascii=False, indent=2), encoding="utf-8")


def load_vocab(path: str | Path) -> list[str]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


class IAMLineDataset(Dataset):
    """Wraps a Hugging Face Teklia/IAM-line split for CRNN + CTC training."""

    def __init__(
        self,
        split: str = "train",
        chars: list[str] | None = None,
        img_height: int = 32,
        cache_dir: str | None = "data/iam",
    ):
        self.ds = load_dataset("Teklia/IAM-line", split=split, cache_dir=cache_dir)
        self.img_height = img_height

        if chars is None:
            if split != "train":
                raise ValueError("Pass training vocab `chars` for validation/test splits.")
            self.chars = build_vocab([row["text"] for row in self.ds])
        else:
            self.chars = chars

        self.char_to_idx = {c: i + 1 for i, c in enumerate(self.chars)}  # 0 = CTC blank

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, idx: int):
        row = self.ds[idx]
        img: Image.Image = row["image"].convert("L")
        text: str = row["text"]

        # Resize to fixed height, preserve aspect ratio
        w, h = img.size
        new_w = max(4, round(w * self.img_height / h))
        img = img.resize((new_w, self.img_height), Image.BILINEAR)

        # Normalize to [0, 1] and invert so ink is high (matches EMNIST/existing CRNN)
        arr = 1.0 - (np.asarray(img, dtype=np.float32) / 255.0)
        tensor = torch.from_numpy(arr).unsqueeze(0)  # (1, H, W)

        target = torch.tensor(
            [self.char_to_idx[c] for c in text if c in self.char_to_idx],
            dtype=torch.long,
        )
        return tensor, target, text


def iam_collate(batch, downsample_factor: int = 4):
    """Pad variable-width line images to max width in the batch."""
    imgs, targets, texts = zip(*batch)
    max_w = max(im.shape[2] for im in imgs)
    # Round up to a multiple of downsample_factor so CNN pooling aligns cleanly
    max_w = ((max_w + downsample_factor - 1) // downsample_factor) * downsample_factor

    h = imgs[0].shape[1]
    padded = torch.zeros(len(imgs), 1, h, max_w, dtype=torch.float32)
    input_lengths = []
    for i, im in enumerate(imgs):
        w = im.shape[2]
        padded[i, :, :, :w] = im
        input_lengths.append(w // downsample_factor)

    flat_targets = torch.cat(targets)
    target_lengths = torch.tensor([len(t) for t in targets], dtype=torch.long)
    input_lengths = torch.tensor(input_lengths, dtype=torch.long)
    return padded, flat_targets, input_lengths, target_lengths, list(texts)
