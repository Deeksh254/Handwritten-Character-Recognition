"""FastAPI application for handwritten character recognition.

Routes
------
GET  /                      redesigned web client
GET  /health                liveness + database + model status
GET  /metrics               Prometheus exposition
GET  /v1/models             recogniser metadata
POST /v1/predict            synchronous recognition (PNG/JPEG upload)
POST /v1/jobs               queue recognition, returns 202 + job id
GET  /v1/jobs/{id}          job status and result
POST /v1/feedback           capture a rating and comment
GET  /v1/feedback           feedback stats + recent entries (key required)
POST /v1/admin/keys         issue an API key (admin key required)
GET  /v1/admin/keys         list issued keys (admin key required)
DELETE /v1/admin/keys/{id}  revoke a key (admin key required)

Run locally with ``uvicorn api.main:app --reload``.
"""
from __future__ import annotations

import logging
import secrets
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from sqlalchemy import func, select, text
from starlette.concurrency import run_in_threadpool

from .config import ROOT, Settings
from .db import Database
from .inference import CRNNEngine, InvalidImage, ModelUnavailable, decode_image
from .metrics import (
    FEEDBACK,
    HTTP_DURATION,
    HTTP_REQUESTS,
    JOBS,
    JOBS_QUEUED,
    PREDICTION_CONFIDENCE,
    PREDICTIONS,
    RATE_LIMITED,
)
from .models import ApiKey, Feedback, Job, as_utc
from .schemas import (
    ApiKeyCreate,
    ApiKeyCreated,
    ApiKeyOut,
    FeedbackIn,
    FeedbackList,
    FeedbackOut,
    FeedbackStats,
    HealthResponse,
    JobAccepted,
    JobOut,
    LineResult,
    ModelInfo,
    Prediction,
    RecognitionMode,
    normalise_mode,
)
from .security import (
    Identity,
    RateLimiter,
    hash_key,
    open_identity,
    parse_env_keys,
    require_identity,
)
from .worker import JobWorker

logger = logging.getLogger("hcr.api")

WEB_ROOT = ROOT / "web"
ALLOWED_CONTENT_TYPES = {
    "image/png",
    "image/jpeg",
    "image/jpg",
    "image/webp",
    "image/bmp",
    "image/gif",
    "application/octet-stream",
}
ALLOWED_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}


# ── dependencies ────────────────────────────────────────────────────────────
def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_database(request: Request) -> Database:
    return request.app.state.db


def get_engine(request: Request):
    return request.app.state.engine


async def require_admin(identity: Identity = Depends(require_identity)) -> Identity:
    if identity.kind != "admin":
        raise HTTPException(status_code=403, detail="Admin key required.")
    return identity


# ── helpers ─────────────────────────────────────────────────────────────────
def _validate_mode(mode: str) -> RecognitionMode:
    try:
        return normalise_mode(mode)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


async def _read_upload(file: UploadFile, settings: Settings) -> bytes:
    content_type = (file.content_type or "").lower()
    suffix = Path(file.filename or "").suffix.lower()
    if content_type not in ALLOWED_CONTENT_TYPES and suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(
            status_code=415,
            detail="Unsupported file type. Upload a PNG, JPEG, WebP, BMP or GIF image.",
        )
    chunks: list[bytes] = []
    total = 0
    while chunk := await file.read(256 * 1024):
        total += len(chunk)
        if total > settings.max_upload_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Image is larger than {settings.max_upload_bytes // (1024 * 1024)} MB.",
            )
        chunks.append(chunk)
    if not total:
        raise HTTPException(status_code=422, detail="The uploaded image is empty.")
    return b"".join(chunks)


async def _decode(payload: bytes, settings: Settings):
    try:
        return await run_in_threadpool(decode_image, payload, settings.max_image_side)
    except InvalidImage as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _route_path(request: Request) -> str:
    route = request.scope.get("route")
    return getattr(route, "path", request.url.path)


def _prediction_from_job(job: Job) -> Prediction | None:
    if not job.result:
        return None
    result = dict(job.result)
    result.setdefault("request_id", job.id)
    result["lines"] = [LineResult(**line) for line in result.get("lines", [])]
    return Prediction(**result)


async def _refresh_queue_gauge(db: Database) -> None:
    async with db.session() as session:
        queued = await session.scalar(select(func.count(Job.id)).where(Job.status == "queued"))
    JOBS_QUEUED.set(queued or 0)


# ── app factory ─────────────────────────────────────────────────────────────
def create_app(settings: Settings | None = None, engine=None) -> FastAPI:
    settings = settings or Settings()
    db = Database(settings.database_uri, echo=settings.database_echo)
    engine = engine or CRNNEngine(settings.checkpoint_path)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await db.create_all()
        worker = JobWorker(db, engine, interval=settings.job_poll_interval_seconds)
        await worker.start()
        app.state.worker = worker
        try:
            yield
        finally:
            await worker.stop()
            await db.dispose()

    app = FastAPI(
        title=settings.app_name,
        version=settings.version,
        description="Recognition API for the Handwritten Character Recognition project.",
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )

    app.state.settings = settings
    app.state.db = db
    app.state.engine = engine
    app.state.limiter = RateLimiter()
    app.state.env_keys = parse_env_keys(settings.api_keys)
    app.state.rate_limited_total = RATE_LIMITED

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def observe(request: Request, call_next):
        request_id = uuid.uuid4().hex[:16]
        request.state.request_id = request_id
        started = time.perf_counter()
        response = await call_next(request)
        duration = time.perf_counter() - started
        path = _route_path(request)
        HTTP_REQUESTS.labels(method=request.method, path=path, status=str(response.status_code)).inc()
        HTTP_DURATION.labels(method=request.method, path=path).observe(duration)
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Process-Time"] = f"{duration * 1000:.1f}ms"
        return response

    # ── ops ────────────────────────────────────────────────────────────────
    @app.get("/health", response_model=HealthResponse, tags=["ops"])
    async def health() -> HealthResponse:
        database = "ok"
        try:
            async with db.session() as session:
                await session.execute(text("SELECT 1"))
        except Exception:
            logger.exception("Database health check failed")
            database = "unavailable"
        return HealthResponse(
            status="ok" if database == "ok" else "degraded",
            version=settings.version,
            environment=settings.environment,
            database=database,
            model_ready=bool(getattr(engine, "ready", False)),
        )

    @app.get("/metrics", tags=["ops"], include_in_schema=False)
    async def metrics() -> Response:
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/v1/models", response_model=ModelInfo, tags=["recognition"])
    async def model_info(model=Depends(get_engine)) -> ModelInfo:
        described = model.describe() if hasattr(model, "describe") else {"name": "crnn", "ready": True}
        return ModelInfo(
            name=described.get("name", "crnn"),
            ready=bool(described.get("ready", False)),
            checkpoint=str(described.get("checkpoint", "")),
            rnn_type=described.get("rnn_type"),
            classes=described.get("classes"),
        )

    # ── recognition ────────────────────────────────────────────────────────
    @app.post("/v1/predict", response_model=Prediction, tags=["recognition"])
    async def predict(
        request: Request,
        file: UploadFile = File(..., description="Image with handwriting"),
        mode: str = Form("single", description="single | word | paragraph"),
        invert: bool = Form(False, description="Light ink on a dark background"),
        dilate: int = Form(1, ge=0, le=3, description="Stroke thickening (0-3)"),
        identity: Identity = Depends(require_identity),
        model=Depends(get_engine),
    ) -> Prediction:
        resolved = _validate_mode(mode)
        payload = await _read_upload(file, settings)
        image = await _decode(payload, settings)
        try:
            result = await run_in_threadpool(model.recognize, image, resolved.value, invert, dilate)
        except ModelUnavailable as exc:
            PREDICTIONS.labels(mode=resolved.value, status="unavailable").inc()
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except InvalidImage as exc:
            PREDICTIONS.labels(mode=resolved.value, status="invalid").inc()
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            PREDICTIONS.labels(mode=resolved.value, status="error").inc()
            logger.exception("Prediction failed for %s", identity.label)
            raise HTTPException(status_code=500, detail="Recognition failed.") from exc

        PREDICTIONS.labels(mode=resolved.value, status="ok").inc()
        PREDICTION_CONFIDENCE.labels(mode=resolved.value).observe(float(result["confidence"]))
        result.setdefault("lines", [])
        result["lines"] = [LineResult(**line) for line in result["lines"]]
        return Prediction(**result, request_id=request.state.request_id)

    # ── async jobs ─────────────────────────────────────────────────────────
    @app.post("/v1/jobs", response_model=JobAccepted, status_code=202, tags=["jobs"])
    async def create_job(
        request: Request,
        file: UploadFile = File(...),
        mode: str = Form("single"),
        invert: bool = Form(False),
        dilate: int = Form(1, ge=0, le=3),
        identity: Identity = Depends(require_identity),
    ) -> JobAccepted:
        resolved = _validate_mode(mode)
        payload = await _read_upload(file, settings)
        async with db.session() as session:
            job = Job(
                mode=resolved.value,
                invert=invert,
                dilate=dilate,
                payload=payload,
                owner=identity.subject,
            )
            session.add(job)
            await session.commit()
            job_id = job.id
        JOBS.labels(status="queued").inc()
        await _refresh_queue_gauge(db)
        return JobAccepted(id=job_id, status="queued", poll_url=f"/v1/jobs/{job_id}")

    @app.get("/v1/jobs/{job_id}", response_model=JobOut, tags=["jobs"])
    async def get_job(
        job_id: str,
        identity: Identity = Depends(require_identity),
    ) -> JobOut:
        async with db.session() as session:
            job = await session.get(Job, job_id)
        if job is None or (job.owner != identity.subject and identity.kind != "admin"):
            raise HTTPException(status_code=404, detail="Job not found.")
        return JobOut(
            id=job.id,
            status=job.status,
            mode=RecognitionMode(job.mode),
            created_at=as_utc(job.created_at),
            started_at=as_utc(job.started_at),
            finished_at=as_utc(job.finished_at),
            error=job.error,
            result=_prediction_from_job(job),
        )

    # ── feedback ───────────────────────────────────────────────────────────
    @app.post("/v1/feedback", response_model=FeedbackOut, status_code=201, tags=["feedback"])
    async def create_feedback(
        payload: FeedbackIn,
        request: Request,
        identity: Identity = Depends(open_identity),
    ) -> FeedbackOut:
        async with db.session() as session:
            record = Feedback(
                rating=payload.rating,
                message=payload.message,
                page=payload.page,
                prediction=payload.prediction,
                contact=payload.contact,
                owner=identity.subject,
                request_id=request.state.request_id,
            )
            session.add(record)
            await session.commit()
            record_id, created_at = record.id, as_utc(record.created_at)
        FEEDBACK.labels(rating=str(payload.rating)).inc()
        return FeedbackOut(
            id=record_id,
            rating=payload.rating,
            message=payload.message,
            page=payload.page,
            created_at=created_at,
        )

    @app.get("/v1/feedback", response_model=FeedbackList, tags=["feedback"])
    async def list_feedback(
        limit: int = 20,
        identity: Identity = Depends(require_identity),
    ) -> FeedbackList:
        limit = max(1, min(limit, 100))
        async with db.session() as session:
            total = await session.scalar(select(func.count(Feedback.id))) or 0
            average = await session.scalar(select(func.avg(Feedback.rating))) or 0.0
            rows = await session.scalars(
                select(Feedback).order_by(Feedback.created_at.desc()).limit(limit)
            )
            records = list(rows)
        distribution = {str(star): 0 for star in range(1, 6)}
        async with db.session() as session:
            grouped = await session.execute(
                select(Feedback.rating, func.count(Feedback.id)).group_by(Feedback.rating)
            )
            for rating, count in grouped.all():
                distribution[str(rating)] = count
        return FeedbackList(
            stats=FeedbackStats(
                total=total, average_rating=round(float(average), 2), distribution=distribution
            ),
            items=[
                FeedbackOut(
                    id=row.id,
                    rating=row.rating,
                    message=row.message,
                    page=row.page,
                    created_at=as_utc(row.created_at),
                )
                for row in records
            ],
        )

    # ── API keys ───────────────────────────────────────────────────────────
    @app.post(
        "/v1/admin/keys",
        response_model=ApiKeyCreated,
        status_code=201,
        tags=["admin"],
    )
    async def issue_key(
        payload: ApiKeyCreate,
        admin: Identity = Depends(require_admin),
    ) -> ApiKeyCreated:
        raw_key = "hcr_" + secrets.token_urlsafe(32)
        async with db.session() as session:
            existing = await session.scalar(select(ApiKey).where(ApiKey.label == payload.label))
            if existing is not None:
                raise HTTPException(status_code=409, detail="A key with that label already exists.")
            row = ApiKey(
                label=payload.label,
                key_hash=hash_key(raw_key),
                key_prefix=raw_key[:10],
                rate_limit=payload.rate_limit or settings.rate_limit_requests,
            )
            session.add(row)
            await session.commit()
            key_id, rate_limit = row.id, row.rate_limit
        return ApiKeyCreated(id=key_id, label=payload.label, key=raw_key, rate_limit=rate_limit)

    @app.get("/v1/admin/keys", response_model=list[ApiKeyOut], tags=["admin"])
    async def list_keys(admin: Identity = Depends(require_admin)) -> list[ApiKeyOut]:
        async with db.session() as session:
            rows = await session.scalars(select(ApiKey).order_by(ApiKey.created_at.desc()))
            keys = list(rows)
        return [
            ApiKeyOut(
                id=row.id,
                label=row.label,
                key_prefix=row.key_prefix,
                rate_limit=row.rate_limit,
                active=row.active,
                created_at=as_utc(row.created_at),
                last_used_at=as_utc(row.last_used_at),
            )
            for row in keys
        ]

    @app.delete("/v1/admin/keys/{key_id}", response_model=ApiKeyOut, tags=["admin"])
    async def revoke_key(key_id: str, admin: Identity = Depends(require_admin)) -> ApiKeyOut:
        async with db.session() as session:
            row = await session.get(ApiKey, key_id)
            if row is None:
                raise HTTPException(status_code=404, detail="Key not found.")
            row.active = False
            await session.commit()
            record = row
        return ApiKeyOut(
            id=record.id,
            label=record.label,
            key_prefix=record.key_prefix,
            rate_limit=record.rate_limit,
            active=record.active,
            created_at=as_utc(record.created_at),
            last_used_at=as_utc(record.last_used_at),
        )

    # ── web client ─────────────────────────────────────────────────────────
    if WEB_ROOT.is_dir():
        static_dir = WEB_ROOT / "static"
        if static_dir.is_dir():
            app.mount("/static", StaticFiles(directory=static_dir), name="static")

        @app.get("/", include_in_schema=False)
        async def index() -> FileResponse:
            return FileResponse(WEB_ROOT / "index.html", headers={"Cache-Control": "no-cache"})

        @app.get("/favicon.svg", include_in_schema=False)
        async def favicon() -> FileResponse:
            return FileResponse(static_dir / "favicon.svg")

    return app


app = create_app()


if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)
