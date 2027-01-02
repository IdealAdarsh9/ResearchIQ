"""Optional Langfuse tracing that records metadata only.

Rules this module enforces:
* Tracing never changes behaviour: every SDK failure is logged and ignored.
* No inputs, outputs or exception messages are recorded, only numbers, short
  codes, model names and exception type names.
"""

import logging
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from langfuse import Langfuse
from langfuse.span_filter import is_langfuse_span
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.sampling import TraceIdRatioBased

from researchiq.core.config import settings

logger = logging.getLogger(__name__)

# Set per request so that the first failing stage can be reported on its trace.
request_state: ContextVar[dict | None] = ContextVar("request_state", default=None)
_current: ContextVar["Span | None"] = ContextVar("current_span", default=None)

_client: Langfuse | None = None
_initialised = False
_lock = threading.Lock()


def build_client(**overrides: Any) -> Langfuse:
    options: dict[str, Any] = {
        "public_key": settings.langfuse_public_key,
        "secret_key": settings.langfuse_secret_key.get_secret_value(),
        "base_url": settings.langfuse_base_url,
        "timeout": settings.langfuse_timeout_seconds,
        "environment": settings.environment,
        # A private provider: other libraries' spans are never exported.
        "tracer_provider": TracerProvider(
            sampler=TraceIdRatioBased(settings.langfuse_sample_rate)
        ),
        "should_export_span": is_langfuse_span,
    }
    return Langfuse(**(options | overrides))


def get_client() -> Langfuse | None:
    """The shared client, or None when tracing is off or cannot start."""
    global _client, _initialised
    if _initialised:
        return _client
    with _lock:
        if _initialised:
            return _client
        key = settings.langfuse_secret_key
        if not settings.langfuse_enabled:
            _client = None
        elif not (settings.langfuse_public_key and key and key.get_secret_value()):
            logger.warning("Langfuse is enabled but its keys are missing")
        else:
            try:
                _client = build_client()
            except Exception as error:  # noqa: BLE001
                logger.warning("Langfuse unavailable: %s", type(error).__name__)
        _initialised = True
    return _client


def reset(client: Langfuse | None = None, *, initialised: bool = False) -> None:
    """Replace the shared client. Used by tests and shutdown."""
    global _client, _initialised
    _client, _initialised = client, initialised


def shutdown(timeout: float = 5.0) -> None:
    """Flush buffered spans without letting an unreachable server block exit."""
    client = _client
    reset(initialised=True)
    if client is None:
        return

    def close() -> None:
        try:
            client.shutdown()
        except Exception as error:  # noqa: BLE001
            logger.warning("Langfuse shutdown failed: %s", type(error).__name__)

    worker = threading.Thread(target=close, daemon=True)
    worker.start()
    worker.join(timeout)


class Span:
    """A safe handle; every method is a no-op when tracing is off."""

    def __init__(self, observation: Any = None) -> None:
        self._observation = observation

    def update(self, *, usage: dict[str, int] | None = None, **metadata: Any) -> None:
        if self._observation is None:
            return
        changes: dict[str, Any] = {}
        if metadata:
            changes["metadata"] = {k: v for k, v in metadata.items() if v is not None}
        if usage:
            changes["usage_details"] = usage
        self._send(changes)

    def set_level(self, level: str, status: str) -> None:
        if self._observation is not None:
            self._send({"level": level, "status_message": status})

    def _send(self, changes: dict[str, Any]) -> None:
        try:
            self._observation.update(**changes)
        except Exception as error:  # noqa: BLE001
            logger.debug("Langfuse update failed: %s", type(error).__name__)

    @property
    def trace_id(self) -> str | None:
        return getattr(self._observation, "trace_id", None)


def current_span() -> Span:
    return _current.get() or Span()


@contextmanager
def observe(
    name: str, *, as_type: str = "span", model: str | None = None, **metadata: Any
) -> Iterator[Span]:
    """Trace one stage. The application's exceptions pass through unchanged."""
    client = get_client()
    if client is None:
        yield Span()
        return
    try:
        options: dict[str, Any] = {"name": name, "as_type": as_type}
        if model:
            options["model"] = model
        manager = client.start_as_current_observation(**options)
        span = Span(manager.__enter__())
    except Exception as error:  # noqa: BLE001
        logger.warning("Langfuse span failed: %s", type(error).__name__)
        yield Span()
        return

    token = _current.set(span)
    span.update(**metadata)
    try:
        yield span
    except BaseException as error:
        # The type name only: messages can contain SQL parameters or text.
        span.set_level("ERROR", type(error).__name__)
        state = request_state.get()
        if state is not None:
            state.setdefault("failed_stage", name)
            state.setdefault("error_type", type(error).__name__)
        raise
    finally:
        _current.reset(token)
        try:
            # No exception details are handed to the SDK.
            manager.__exit__(None, None, None)
        except Exception as error:  # noqa: BLE001
            logger.warning("Langfuse span close failed: %s", type(error).__name__)
