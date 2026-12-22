"""Configurable CRNN (CNN + optional bidirectional RNN + CTC) for text lines.

Options used by the matched-budget research pipeline:

* ``cnn_width`` scales all four CNN channel widths (0.5 halves them; rounded to
  a multiple of 8). The full-width CNN alone is 960,768 parameters.
* ``hidden`` / ``num_layers`` set the recurrent stack; ``rnn_type="none"``
  gives the CNN + linear baseline.
* ``frontend="pixel"`` (:class:`PixelCRNN`) is the raw-pixel BiGRU baseline:
  each image column is one frame and no CNN is used.

The spatial height is collapsed with an adaptive max pool that keeps the time
axis (``T = W / 4`` for the CNN, ``T = W`` for raw pixels), so 32 px and 64 px
tall lines both work. Checkpoints saved by ``research.train`` store the model
config; :func:`load_crnn` rebuilds the model and restores the weights.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

RNN_TYPES = ("gru", "lstm", "none")
CNN_ARCHS = ("standard", "depthwise")


# ──────────────────────────────────────────────────────────────────────────────
# CNN backbone
# ──────────────────────────────────────────────────────────────────────────────

def _scaled(width: float, base: int) -> int:
    """Scale a channel count by ``width`` and round to a multiple of 8 (min 8)."""
    return max(8, int(round(base * width / 8.0)) * 8)


def cnn_channels(cnn_width: float = 1.0) -> tuple[int, int, int, int]:
    """Channel widths of the four convolutional blocks."""
    if cnn_width <= 0:
        raise ValueError("cnn_width must be positive")
    c1, c2, c3, c4 = (_scaled(cnn_width, base) for base in (64, 128, 256, 256))
    return c1, c2, c3, c4


class _DepthwiseSeparableConv(nn.Module):
    """Depthwise 3x3 + pointwise 1x1 convolution (lightweight fallback front end)."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, 3, padding=1, groups=in_channels)
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(True)

    def forward(self, x):
        return self.act(self.bn(self.pointwise(self.depthwise(x))))


def build_cnn(cnn_width: float = 1.0, cnn_arch: str = "standard") -> nn.Sequential:
    """Build the convolutional front end.

    The adaptive pool collapses height but keeps every time step, so the same
    module accepts lines of any height divisible by 8 (32 px, 64 px, ...).
    """
    if cnn_arch not in CNN_ARCHS:
        raise ValueError(f"Unsupported CNN architecture: {cnn_arch}")
    c1, c2, c3, c4 = cnn_channels(cnn_width)
    if cnn_arch == "standard":
        return nn.Sequential(
            nn.Conv2d(1, c1, 3, padding=1), nn.ReLU(True), nn.MaxPool2d(2, 2),
            nn.Conv2d(c1, c2, 3, padding=1), nn.ReLU(True), nn.MaxPool2d(2, 2),
            nn.Conv2d(c2, c3, 3, padding=1), nn.BatchNorm2d(c3), nn.ReLU(True),
            nn.MaxPool2d((2, 1)),
            nn.Conv2d(c3, c4, 3, padding=1), nn.BatchNorm2d(c4), nn.ReLU(True),
            nn.AdaptiveMaxPool2d((1, None)),  # collapse height, keep time T = W/4
        )
    return nn.Sequential(
        nn.Conv2d(1, c1, 3, padding=1), nn.ReLU(True), nn.MaxPool2d(2, 2),
        _DepthwiseSeparableConv(c1, c2), nn.MaxPool2d(2, 2),
        _DepthwiseSeparableConv(c2, c3), nn.MaxPool2d((2, 1)),
        _DepthwiseSeparableConv(c3, c4), nn.AdaptiveMaxPool2d((1, None)),
    )


def _build_rnn(input_size: int, hidden: int, num_layers: int, rnn_type: str, dropout: float):
    if rnn_type == "none":
        return None
    recurrent_layer = nn.GRU if rnn_type == "gru" else nn.LSTM
    return recurrent_layer(
        input_size, hidden, num_layers=num_layers, bidirectional=True,
        batch_first=True, dropout=dropout if num_layers > 1 else 0.0,
    )


# ──────────────────────────────────────────────────────────────────────────────
# Models
# ──────────────────────────────────────────────────────────────────────────────

class CRNN(nn.Module):
    """CNN front end + optional bidirectional RNN + CTC head."""

    frontend = "cnn"
    time_reduction = 4

    def __init__(self, num_classes: int, hidden: int = 128, rnn_type: str = "gru",
                 num_layers: int = 2, cnn_width: float = 1.0, cnn_arch: str = "standard",
                 input_height: int = 32, dropout: float = 0.2):
        super().__init__()
        rnn_type = (rnn_type or "none").lower()
        if rnn_type not in RNN_TYPES:
            raise ValueError(f"Unsupported recurrent layer: {rnn_type}")
        if cnn_arch not in CNN_ARCHS:
            raise ValueError(f"Unsupported CNN architecture: {cnn_arch}")
        if num_layers < 1 or hidden < 1:
            raise ValueError("hidden and num_layers must be positive")
        self.rnn_type = rnn_type
        self.hidden = hidden
        self.num_layers = num_layers
        self.cnn_width = cnn_width
        self.cnn_arch = cnn_arch
        self.input_height = input_height
        self.cnn = build_cnn(cnn_width, cnn_arch)
        cnn_out = cnn_channels(cnn_width)[-1]
        self.rnn = _build_rnn(cnn_out, hidden, num_layers, rnn_type, dropout)
        feature_dim = hidden * 2 if self.rnn is not None else cnn_out
        self.fc = nn.Linear(feature_dim, num_classes + 1)  # +1 for CTC blank at index 0

    def forward(self, x):                       # x: (B, 1, H, W)
        f = self.cnn(x)
        if f.dim() == 4:
            f = f.squeeze(2)                    # (B, C, T), T = W/4
        f = f.permute(0, 2, 1)                  # (B, T, C)
        if self.rnn is not None:
            f, _ = self.rnn(f)
        return self.fc(f)                       # (B, T, num_classes + 1) logits

    def config(self) -> dict:
        return {
            "frontend": self.frontend, "hidden": self.hidden, "rnn_type": self.rnn_type,
            "num_layers": self.num_layers, "cnn_width": self.cnn_width,
            "cnn_arch": self.cnn_arch, "input_height": self.input_height,
        }


class PixelCRNN(nn.Module):
    """Raw-pixel BiGRU baseline: each image column is one frame, no CNN."""

    frontend = "pixel"
    cnn_arch = "none"
    time_reduction = 1

    def __init__(self, num_classes: int, hidden: int = 128, rnn_type: str = "gru",
                 num_layers: int = 2, input_height: int = 64, dropout: float = 0.2, **_ignored):
        super().__init__()
        rnn_type = (rnn_type or "none").lower()
        if rnn_type not in RNN_TYPES:
            raise ValueError(f"Unsupported recurrent layer: {rnn_type}")
        self.rnn_type = rnn_type
        self.hidden = hidden
        self.num_layers = num_layers
        self.cnn_width = 0.0
        self.input_height = input_height
        self.cnn = None
        self.rnn = _build_rnn(input_height, hidden, num_layers, rnn_type, dropout)
        feature_dim = hidden * 2 if self.rnn is not None else input_height
        self.fc = nn.Linear(feature_dim, num_classes + 1)

    def forward(self, x):                       # x: (B, 1, H, W)
        frames = x.squeeze(1).permute(0, 2, 1)  # (B, W, H)
        if self.rnn is not None:
            frames, _ = self.rnn(frames)
        return self.fc(frames)

    def config(self) -> dict:
        return {
            "frontend": "pixel", "hidden": self.hidden, "rnn_type": self.rnn_type,
            "num_layers": self.num_layers, "cnn_width": 0.0, "cnn_arch": "none",
            "input_height": self.input_height,
        }


def build_model(num_classes: int, config: dict) -> nn.Module:
    """Construct the right model class from a config dict (``CRNN.config()`` format)."""
    config = dict(config or {})
    frontend = config.pop("frontend", "cnn")
    cls = PixelCRNN if frontend == "pixel" else CRNN
    return cls(num_classes, **{k: v for k, v in config.items() if k != "dropout"})


def parameter_split(model: nn.Module) -> dict:
    """Parameter counts for the CNN, RNN and FC parts (plus the total)."""
    def count(module):
        if module is None:
            return 0
        return sum(p.numel() for p in module.parameters() if p.requires_grad)

    cnn = count(getattr(model, "cnn", None))
    rnn = count(getattr(model, "rnn", None))
    fc = count(model.fc)
    return {"cnn": cnn, "rnn": rnn, "fc": fc, "total": cnn + rnn + fc}


def load_crnn(checkpoint, map_location="cpu"):
    """Load a checkpoint saved by ``research.train`` (or an older CRNN checkpoint).

    Returns ``(model, classes, config)``. Missing config keys fall back to the
    legacy defaults so older checkpoints keep working.
    """
    if isinstance(checkpoint, (str, Path)):
        ckpt = torch.load(checkpoint, map_location=map_location, weights_only=False)
    else:
        ckpt = checkpoint
    classes = list(ckpt["classes"] if "classes" in ckpt else ckpt["chars"])
    config = {
        "frontend": ckpt.get("frontend", "cnn"),
        "hidden": ckpt.get("hidden", 128),
        "rnn_type": ckpt.get("rnn_type", "lstm"),
        "num_layers": ckpt.get("num_layers", 2),
        "cnn_width": ckpt.get("cnn_width", 1.0),
        "cnn_arch": ckpt.get("cnn_arch", "standard"),
    }
    if config["frontend"] == "pixel":
        config.setdefault("input_height", ckpt.get("input_height", 64))
    model = build_model(len(classes), config)
    model.load_state_dict(ckpt["model_state"])
    return model, classes, config


def greedy_decode(logits: torch.Tensor, classes):
    """Collapse repeats and drop blanks."""
    results = []
    for seq in logits.argmax(2).cpu().numpy():
        chars, previous = [], 0
        for token in seq:
            token = int(token)
            if token != previous and token != 0:
                chars.append(classes[token - 1])
            previous = token
        results.append("".join(chars))
    return results
