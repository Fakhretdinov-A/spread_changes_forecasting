from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

try:
    import structlog
except Exception:  # pragma: no cover - fallback branch for lightweight envs
    structlog = None  # type: ignore[assignment]


def setup_logging(log_file: Path | None = None, level: str = "INFO") -> None:
    level_value = getattr(logging, level.upper(), logging.INFO)
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))

    logging.basicConfig(level=level_value, handlers=handlers, format="%(message)s", force=True)

    if structlog is None:
        return

    shared_processors = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.TimeStamper(fmt="iso", utc=False),
        structlog.stdlib.add_log_level,
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
    ]

    renderer = structlog.dev.ConsoleRenderer(colors=False)

    structlog.configure(
        processors=[*shared_processors, structlog.stdlib.ProcessorFormatter.wrap_for_formatter],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )

    formatter = structlog.stdlib.ProcessorFormatter(
        foreign_pre_chain=shared_processors,
        processor=renderer,
    )

    for handler in logging.getLogger().handlers:
        handler.setFormatter(formatter)


class _FallbackLogger:
    def __init__(self, name: str | None = None):
        self.logger = logging.getLogger(name)

    def info(self, event: str, **kwargs: Any) -> None:
        message = f"{event} | {kwargs}" if kwargs else event
        self.logger.info(message)

    def warning(self, event: str, **kwargs: Any) -> None:
        message = f"{event} | {kwargs}" if kwargs else event
        self.logger.warning(message)

    def error(self, event: str, **kwargs: Any) -> None:
        message = f"{event} | {kwargs}" if kwargs else event
        self.logger.error(message)


def get_logger(name: str | None = None) -> Any:
    if structlog is None:
        return _FallbackLogger(name)
    return structlog.get_logger(name)
