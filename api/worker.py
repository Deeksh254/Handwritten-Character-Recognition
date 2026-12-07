"""Minimal Postgres-backed job worker.

Jobs are claimed from the ``jobs`` table by a single background asyncio task, run in a
thread pool (the CRNN is CPU-bound), and written back with their status and result.
Keeping the queue in Postgres means jobs survive restarts and work with any number of
API replicas; ``SELECT ... FOR UPDATE SKIP LOCKED`` is used on Postgres, while SQLite
falls back to a plain claim (development and tests only).
"""
from __future__ import annotations

import asyncio
import logging

from sqlalchemy import select
from starlette.concurrency import run_in_threadpool

from .metrics import JOBS, JOBS_QUEUED
from .models import Job, utcnow

logger = logging.getLogger("hcr.worker")


class JobWorker:
    def __init__(self, db, engine, interval: float = 0.5) -> None:
        self.db = db
        self.engine = engine
        self.interval = interval
        self._task: asyncio.Task | None = None
        self._stopping = False

    async def start(self) -> None:
        self._stopping = False
        self._task = asyncio.create_task(self._run(), name="hcr-job-worker")

    async def stop(self) -> None:
        self._stopping = True
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    async def _run(self) -> None:
        while not self._stopping:
            try:
                processed = await self.process_once()
            except asyncio.CancelledError:
                raise
            except Exception:  # keep the worker alive; the job is marked failed inside
                logger.exception("Job worker iteration failed")
                processed = False
            if not processed:
                await asyncio.sleep(self.interval)

    async def process_once(self) -> bool:
        async with self.db.session() as session:
            statement = select(Job).where(Job.status == "queued").order_by(Job.created_at).limit(1)
            if self.db.engine.dialect.name == "postgresql":
                statement = statement.with_for_update(skip_locked=True)
            job = await session.scalar(statement)
            if job is None:
                return False
            job.status = "running"
            job.started_at = utcnow()
            job_id, payload = job.id, job.payload
            mode, invert, dilate = job.mode, job.invert, job.dilate
            await session.commit()
        JOBS.labels(status="started").inc()

        result: dict | None = None
        error: str | None = None
        try:
            from .inference import decode_image

            image = await run_in_threadpool(decode_image, payload or b"")
            result = await run_in_threadpool(self.engine.recognize, image, mode, invert, dilate)
            status = "succeeded"
        except Exception as exc:  # surface a short message, log the traceback
            status = "failed"
            error = str(exc)[:500]
            logger.exception("Job %s failed", job_id)

        async with self.db.session() as session:
            job = await session.get(Job, job_id)
            if job is not None:
                job.status = status
                job.result = result
                job.error = error
                job.confidence = float(result["confidence"]) if result else None
                job.finished_at = utcnow()
                job.payload = None  # drop the uploaded bytes once processed
                await session.commit()
        JOBS.labels(status=status).inc()
        await self._refresh_queue_gauge()
        return True

    async def _refresh_queue_gauge(self) -> None:
        from sqlalchemy import func

        async with self.db.session() as session:
            queued = await session.scalar(select(func.count(Job.id)).where(Job.status == "queued"))
        JOBS_QUEUED.set(queued or 0)
