"""Request and response models, including recognition-mode validation."""
from __future__ import annotations

from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field, field_validator

MODE_ALIASES: dict[str, "RecognitionMode"] = {}


class RecognitionMode(str, Enum):
    SINGLE = "single"
    WORD = "word"
    PARAGRAPH = "paragraph"


MODE_ALIASES = {
    "single": RecognitionMode.SINGLE,
    "single character": RecognitionMode.SINGLE,
    "character": RecognitionMode.SINGLE,
    "char": RecognitionMode.SINGLE,
    "word": RecognitionMode.WORD,
    "word / line": RecognitionMode.WORD,
    "line": RecognitionMode.WORD,
    "paragraph": RecognitionMode.PARAGRAPH,
    "paragraph / page": RecognitionMode.PARAGRAPH,
    "page": RecognitionMode.PARAGRAPH,
}


def normalise_mode(value: str) -> RecognitionMode:
    key = " ".join(str(value).strip().lower().replace("_", " ").split())
    try:
        return MODE_ALIASES[key]
    except KeyError:
        allowed = ", ".join(mode.value for mode in RecognitionMode)
        raise ValueError(f"Unsupported mode {value!r}; use one of: {allowed}") from None


class LineResult(BaseModel):
    text: str
    confidence: float = Field(ge=0, le=1)
    box: list[int] | None = None


class Prediction(BaseModel):
    text: str
    mode: RecognitionMode
    confidence: float = Field(ge=0, le=1)
    lines: list[LineResult] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    annotated_image: str | None = Field(
        default=None, description="Data URL of the annotated PNG, when available."
    )
    processing_ms: int
    request_id: str


class ModelInfo(BaseModel):
    name: str
    ready: bool
    checkpoint: str
    rnn_type: str | None = None
    classes: int | None = None


class HealthResponse(BaseModel):
    status: str
    version: str
    environment: str
    database: str
    model_ready: bool


class FeedbackIn(BaseModel):
    rating: int = Field(ge=1, le=5, description="1 = poor, 5 = excellent")
    message: str | None = Field(default=None, max_length=2000)
    page: str | None = Field(default=None, max_length=120)
    prediction: str | None = Field(default=None, max_length=4000)
    contact: str | None = Field(default=None, max_length=200)

    @field_validator("message", "page", "prediction", "contact")
    @classmethod
    def strip_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        return value or None


class FeedbackOut(BaseModel):
    id: str
    rating: int
    message: str | None
    page: str | None
    created_at: datetime


class FeedbackStats(BaseModel):
    total: int
    average_rating: float
    distribution: dict[str, int]


class FeedbackList(BaseModel):
    stats: FeedbackStats
    items: list[FeedbackOut]


class JobAccepted(BaseModel):
    id: str
    status: str
    poll_url: str


class JobOut(BaseModel):
    id: str
    status: str
    mode: RecognitionMode
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    error: str | None = None
    result: Prediction | None = None


class ApiKeyCreate(BaseModel):
    label: str = Field(min_length=1, max_length=80)
    rate_limit: int | None = Field(default=None, ge=1, le=100000)

    @field_validator("label")
    @classmethod
    def clean_label(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("label must not be empty")
        return value


class ApiKeyCreated(BaseModel):
    id: str
    label: str
    key: str = Field(description="Shown once; store it securely.")
    rate_limit: int


class ApiKeyOut(BaseModel):
    id: str
    label: str
    key_prefix: str
    rate_limit: int
    active: bool
    created_at: datetime
    last_used_at: datetime | None = None
