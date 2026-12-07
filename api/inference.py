"""Inference wrapper around the trained CRNN checkpoint.

Heavy imports (torch, OpenCV) happen lazily so the API, its tests and its docs load
without the ML stack installed.
"""
from __future__ import annotations

import base64
import threading
import time
from pathlib import Path

from .schemas import normalise_mode


class InvalidImage(ValueError):
    """Raised when uploaded bytes cannot be decoded as an image."""


class ModelUnavailable(RuntimeError):
    """Raised when the CRNN checkpoint has not been trained yet."""


def decode_image(data: bytes, max_side: int = 2000) -> "object":
    import cv2
    import numpy as np

    if not data:
        raise InvalidImage("Empty upload.")
    buffer = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image is None:
        raise InvalidImage("Could not decode the image. Upload a PNG, JPEG or WebP file.")
    height, width = image.shape[:2]
    if max(height, width) > max_side:
        scale = max_side / max(height, width)
        image = cv2.resize(
            image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA
        )
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _to_gray(image) -> "object":
    import cv2
    import numpy as np

    array = np.asarray(image)
    if array.ndim == 2:
        return array
    if array.shape[2] == 4:
        alpha = array[:, :, 3:4] / 255.0
        array = (array[:, :, :3] * alpha + 255 * (1 - alpha)).astype(np.uint8)
    return cv2.cvtColor(array, cv2.COLOR_RGB2GRAY)


def _png_data_url(bgr) -> str:
    import cv2

    ok, buffer = cv2.imencode(".png", bgr)
    if not ok:
        return ""
    return "data:image/png;base64," + base64.b64encode(buffer.tobytes()).decode("ascii")


def _decode_with_confidence(logits, classes) -> tuple[str, float]:
    """Greedy CTC decode plus the mean probability of the emitted tokens."""
    import numpy as np

    probabilities = logits.softmax(2)[0].cpu().numpy()
    best = probabilities.argmax(axis=1)
    chars: list[str] = []
    scores: list[float] = []
    previous = 0
    for timestep, index in enumerate(best):
        if index != previous and index != 0:
            chars.append(classes[index - 1])
            scores.append(float(probabilities[timestep, index]))
        previous = index
    text = "".join(chars)
    confidence = float(np.mean(scores)) if scores else 0.0
    return text, round(min(1.0, max(0.0, confidence)), 4)


class CRNNEngine:
    """Thread-safe, lazily loaded CRNN recogniser."""

    name = "crnn"

    def __init__(self, checkpoint: Path | str, device: str | None = None) -> None:
        self.checkpoint = Path(checkpoint)
        self._device_name = device
        self._model = None
        self._classes: list[str] | None = None
        self._device = None
        self._lock = threading.Lock()

    @property
    def ready(self) -> bool:
        return self.checkpoint.exists()

    def _load(self) -> None:
        if self._model is not None:
            return
        if not self.ready:
            raise ModelUnavailable(
                f"CRNN checkpoint not found at {self.checkpoint}. "
                "Train it with: python -m hcr.crnn --dataset balanced --rnn gru --out-dir runs/crnn"
            )
        import torch

        from hcr.crnn import CRNN
        from hcr.utils import get_device

        with self._lock:
            if self._model is not None:
                return
            device = torch.device(self._device_name) if self._device_name else get_device()
            checkpoint = torch.load(self.checkpoint, map_location=device, weights_only=False)
            classes = checkpoint["classes"]
            model = CRNN(len(classes), rnn_type=checkpoint.get("rnn_type", "lstm")).to(device)
            model.load_state_dict(checkpoint["model_state"])
            model.eval()
            self._model, self._classes, self._device = model, classes, device

    def describe(self) -> dict:
        info = {"name": self.name, "ready": self.ready, "checkpoint": str(self.checkpoint)}
        if self._model is not None:
            info["rnn_type"] = self._model.rnn_type.upper()
            info["classes"] = len(self._classes or [])
        return info

    def recognize(self, image, mode: str = "single", invert: bool = False, dilate: int = 1) -> dict:
        started = time.perf_counter()
        resolved = normalise_mode(mode)
        self._load()
        gray = _to_gray(image)

        if resolved.value == "single":
            text, confidence, lines, annotated, warnings = self._single(gray, invert, dilate)
        else:
            text, confidence, lines, annotated, warnings = self._text(gray, invert, dilate)

        return {
            "text": text,
            "mode": resolved.value,
            "confidence": confidence,
            "lines": lines,
            "warnings": warnings,
            "annotated_image": annotated,
            "processing_ms": int((time.perf_counter() - started) * 1000),
        }

    # -- pipelines ---------------------------------------------------------
    def _single(self, gray, invert: bool, dilate: int):
        import cv2

        from hcr.crnn import line_image_to_tensor
        from hcr.htr import image_quality_warnings
        from hcr.preprocess import single_box, to_binary

        binary = to_binary(gray, invert=invert, dilate=dilate)
        boxes = single_box(binary)
        if not boxes:
            raise InvalidImage("No character detected. Draw or upload a clearer sample.")

        x, y, width, height = boxes[0]
        crop = gray[y:y + height, x:x + width]
        tensor = line_image_to_tensor(crop, dilate=dilate, invert=invert).to(self._device)
        with __import__("torch").inference_mode():
            logits = self._model(tensor)
        text, confidence = _decode_with_confidence(logits, self._classes)

        annotated = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        cv2.rectangle(annotated, (x, y), (x + width, y + height), (34, 211, 238), 2)
        cv2.putText(
            annotated, text or "?", (x, max(18, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (167, 139, 250), 2, cv2.LINE_AA,
        )
        warnings = image_quality_warnings(gray)
        if not text:
            warnings.append("The model emitted only CTC blanks; a clearer sample may help.")
        lines = [{"text": text, "confidence": confidence, "box": [x, y, width, height]}]
        return text, confidence, lines, _png_data_url(annotated), warnings

    def _text(self, gray, invert: bool, dilate: int):
        import cv2

        from hcr.crnn import line_image_to_tensor
        from hcr.htr import detect_text_lines, image_quality_warnings

        page, boxes = detect_text_lines(gray, invert=invert)
        if not boxes:
            raise InvalidImage("No text lines detected. Try a tighter crop or a clearer image.")

        annotated = cv2.cvtColor(page, cv2.COLOR_GRAY2BGR)
        lines: list[dict] = []
        texts: list[str] = []
        scores: list[float] = []
        warnings = image_quality_warnings(gray)

        with __import__("torch").inference_mode():
            for index, (x, y, width, height) in enumerate(boxes, 1):
                crop = page[y:y + height, x:x + width]
                tensor = line_image_to_tensor(crop, dilate=dilate, invert=invert).to(self._device)
                text, confidence = _decode_with_confidence(self._model(tensor), self._classes)
                texts.append(text)
                scores.append(confidence)
                lines.append({"text": text, "confidence": confidence, "box": [x, y, width, height]})
                cv2.rectangle(annotated, (x, y), (x + width, y + height), (34, 211, 238), 2)
                cv2.putText(
                    annotated, f"L{index}", (x, max(16, y - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (167, 139, 250), 2, cv2.LINE_AA,
                )
                if not text:
                    warnings.append(f"Line {index}: the model emitted only blanks.")

        confidence = round(sum(scores) / len(scores), 4) if scores else 0.0
        return "\n".join(texts), confidence, lines, _png_data_url(annotated), warnings


def load_engine(settings) -> CRNNEngine:
    return CRNNEngine(settings.checkpoint_path)
