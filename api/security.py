"""API-key authentication and in-process rate limiting.

API keys can come from two places:

* ``HCR_API_KEYS`` — comma separated ``label:key`` pairs (or bare keys) read at startup.
* The ``api_keys`` table — keys issued through ``POST /v1/admin/keys``.

Only SHA-256 digests are stored or compared, never the raw key. Rate limits use a
sliding window in memory: one window per identity per process. A multi-replica
deployment needs a shared store (Redis) for global limits; see README.
"""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Deque

from fastapi import HTTPException, Request, Response
from sqlalchemy import select

from .models import ApiKey, utcnow


@dataclass(frozen=True)
class Identity:
    subject: str
    label: str
    kind: str  # "admin" | "api_key" | "anonymous"
    rate_limit: int


def hash_key(raw: str) -> str:
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def parse_env_keys(raw: str) -> dict[str, str]:
    """label -> digest, using the same parsing rules as Settings.api_key_map."""
    digests: dict[str, str] = {}
    for index, entry in enumerate(raw.split(",")):
        entry = entry.strip()
        if not entry:
            continue
        if ":" in entry:
            label, key = (part.strip() for part in entry.split(":", 1))
        else:
            label, key = f"env-{index + 1}", entry
        if key:
            digests[label or f"env-{index + 1}"] = hash_key(key)
    return digests


class RateLimiter:
    """Sliding-window counter: at most ``limit`` hits per ``window`` seconds."""

    def __init__(self) -> None:
        self._hits: dict[str, Deque[float]] = defaultdict(deque)
        self._lock = asyncio.Lock()
        self._last_sweep = time.monotonic()

    async def hit(self, key: str, limit: int, window: int) -> tuple[bool, int, int]:
        """Return (allowed, remaining, retry_after_seconds)."""
        now = time.monotonic()
        async with self._lock:
            self._sweep(now, window)
            bucket = self._hits[key]
            while bucket and now - bucket[0] >= window:
                bucket.popleft()
            if len(bucket) >= limit:
                retry_after = max(1, int(window - (now - bucket[0])) + 1)
                return False, 0, retry_after
            bucket.append(now)
            return True, max(0, limit - len(bucket)), 0

    def _sweep(self, now: float, window: int) -> None:
        if now - self._last_sweep < 60:
            return
        stale = [key for key, bucket in self._hits.items() if not bucket or now - bucket[-1] > window]
        for key in stale:
            del self._hits[key]
        self._last_sweep = now


def _extract_key(request: Request) -> str | None:
    header = request.headers.get("x-api-key")
    if header:
        return header.strip()
    authorization = request.headers.get("authorization", "")
    if authorization.lower().startswith("bearer "):
        return authorization[7:].strip()
    return None


def client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


async def _resolve(request: Request, raw: str | None, settings, db) -> Identity | None:
    if raw:
        digest = hash_key(raw)
        if settings.admin_key and hmac.compare_digest(digest, hash_key(settings.admin_key)):
            return Identity("admin", "admin", "admin", settings.rate_limit_requests * 10)

        for label, env_digest in request.app.state.env_keys.items():
            if hmac.compare_digest(digest, env_digest):
                return Identity(f"key:{label}", label, "api_key", settings.rate_limit_requests)

        async with db.session() as session:
            row = await session.scalar(
                select(ApiKey).where(ApiKey.key_hash == digest, ApiKey.active.is_(True))
            )
            if row is None:
                return None
            row.last_used_at = utcnow()
            await session.commit()
            return Identity(f"key:{row.id}", row.label, "api_key", row.rate_limit)

    if settings.auth_required:
        return None
    ip = client_ip(request)
    return Identity(f"anon:{ip}", "anonymous", "anonymous", settings.anonymous_rate_limit_requests)


async def _enforce(request: Request, response: Response, identity: Identity) -> Identity:
    settings = request.app.state.settings
    allowed, remaining, retry_after = await request.app.state.limiter.hit(
        identity.subject, identity.rate_limit, settings.rate_limit_window_seconds
    )
    response.headers["X-RateLimit-Limit"] = str(identity.rate_limit)
    response.headers["X-RateLimit-Remaining"] = str(remaining)
    if not allowed:
        request.app.state.rate_limited_total.labels(tier=identity.kind).inc()
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded. Retry later or use a key with a higher limit.",
            headers={
                "Retry-After": str(retry_after),
                "X-RateLimit-Limit": str(identity.rate_limit),
                "X-RateLimit-Remaining": "0",
            },
        )
    return identity


async def require_identity(request: Request, response: Response) -> Identity:
    """A valid key is always required when auth is configured (always in production)."""
    settings = request.app.state.settings
    identity = await _resolve(request, _extract_key(request), settings, request.app.state.db)
    if identity is None:
        raise HTTPException(
            status_code=401,
            detail="Invalid API key." if _extract_key(request) else "Missing API key.",
            headers={"WWW-Authenticate": 'ApiKey realm="hcr"'},
        )
    return await _enforce(request, response, identity)


async def optional_identity(request: Request, response: Response) -> Identity:
    """Use a key when supplied; otherwise fall back to the (rate-limited) anonymous tier."""
    settings = request.app.state.settings
    identity = await _resolve(request, _extract_key(request), settings, request.app.state.db)
    if identity is None:
        ip = client_ip(request)
        identity = Identity(
            f"anon:{ip}", "anonymous", "anonymous", settings.anonymous_rate_limit_requests
        )
    return await _enforce(request, response, identity)


async def open_identity(request: Request, response: Response) -> Identity:
    """Feedback stays open even when auth is required, but is still rate limited."""
    settings = request.app.state.settings
    identity = await _resolve(request, _extract_key(request), settings, request.app.state.db)
    if identity is None:
        ip = client_ip(request)
        identity = Identity(
            f"anon:{ip}", "anonymous", "anonymous", settings.anonymous_rate_limit_requests
        )
    return await _enforce(request, response, identity)
