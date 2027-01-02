"""Request IDs, and one trace per pipeline request."""

import logging
import re
import time
import uuid

from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from researchiq.core import observability
from researchiq.core.config import settings

logger = logging.getLogger(__name__)

TRACED_AREAS = ("rag", "search", "chat", "llm")
SAFE_REQUEST_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")
UUID = re.compile(r"[0-9a-fA-F]{8}(-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")


def _is_traced(method: str, path: str) -> bool:
    if method != "POST":
        return False
    prefix = settings.api_v1_prefix
    if path.endswith(("/chunk", "/embed")):
        return path.startswith(f"{prefix}/documents/")
    # Creating an empty chat session is not a pipeline run.
    if path == f"{prefix}/chat/sessions":
        return False
    return any(path.startswith(f"{prefix}/{area}/") for area in TRACED_AREAS)


class ObservabilityMiddleware:
    """Plain ASGI, so context variables reach the route and its services."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        supplied = Headers(scope=scope).get("x-request-id", "")
        request_id = (
            supplied if SAFE_REQUEST_ID.fullmatch(supplied) else uuid.uuid4().hex
        )
        status = 500
        trace_id: str | None = None

        async def send_with_ids(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                headers = MutableHeaders(scope=message)
                headers["X-Request-ID"] = request_id
                if trace_id:
                    headers["X-Trace-ID"] = trace_id
            await send(message)

        if not _is_traced(scope["method"], scope["path"]):
            await self.app(scope, receive, send_with_ids)
            return

        # IDs are replaced so that traces group by route.
        name = f"{scope['method']} {UUID.sub('{id}', scope['path'])}"
        token = observability.request_state.set({})
        started = time.perf_counter()
        try:
            with observability.observe(name, request_id=request_id) as span:
                trace_id = span.trace_id
                try:
                    await self.app(scope, receive, send_with_ids)
                finally:
                    latency = round((time.perf_counter() - started) * 1000, 1)
                    failure = observability.request_state.get() or {}
                    span.update(
                        status_code=status,
                        latency_ms=latency,
                        failed_stage=failure.get("failed_stage"),
                        error_type=failure.get("error_type"),
                    )
                    if status >= 400:
                        level = "ERROR" if status >= 500 else "WARNING"
                        span.set_level(level, f"HTTP {status}")
                    logger.info(
                        "request_id=%s route=%s status=%d latency_ms=%s",
                        request_id,
                        name,
                        status,
                        latency,
                    )
        finally:
            observability.request_state.reset(token)
