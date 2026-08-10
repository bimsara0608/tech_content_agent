"""
Structured logging framework for Tech Content Agent.

Features:
- JSON-formatted structured logs
- Correlation ID tracking (per ContentJob)
- Per-module loggers
- Console + file output
- Rich console formatting for development

Usage:
    from src.logger import get_logger, set_correlation_id

    logger = get_logger(__name__)
    set_correlation_id("job-abc123")
    logger.info("Processing source", extra={"platform": "youtube", "url": "..."})
"""

from __future__ import annotations

import json
import logging
import sys
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Context variable for correlation ID (thread/async-safe)
_correlation_id: ContextVar[str] = ContextVar("correlation_id", default="no-correlation")


def set_correlation_id(correlation_id: str) -> None:
    """Set the correlation ID for the current async context."""
    _correlation_id.set(correlation_id)


def get_correlation_id() -> str:
    """Get the current correlation ID."""
    return _correlation_id.get()


class StructuredJsonFormatter(logging.Formatter):
    """
    JSON log formatter that includes correlation ID and structured extra fields.
    
    Output format:
    {
        "timestamp": "2026-08-10T12:00:00Z",
        "level": "INFO",
        "logger": "src.agents.editorial",
        "correlation_id": "job-abc123",
        "message": "Generated script draft",
        "extra": {"script_version": 1, "word_count": 120}
    }
    """

    # Fields that are part of the standard LogRecord and should not be in "extra"
    RESERVED_ATTRS = frozenset({
        "args", "created", "exc_info", "exc_text", "filename", "funcName",
        "levelname", "levelno", "lineno", "module", "msecs", "message", "msg",
        "name", "pathname", "process", "processName", "relativeCreated",
        "stack_info", "thread", "threadName", "taskName",
    })

    def format(self, record: logging.LogRecord) -> str:
        log_entry: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(
                record.created, tz=timezone.utc
            ).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "correlation_id": get_correlation_id(),
            "message": record.getMessage(),
        }

        # Collect extra fields passed via logger.info("msg", extra={...})
        extra_fields = {}
        for key, value in record.__dict__.items():
            if key not in self.RESERVED_ATTRS and not key.startswith("_"):
                try:
                    json.dumps(value)  # Ensure serializable
                    extra_fields[key] = value
                except (TypeError, ValueError):
                    extra_fields[key] = str(value)

        if extra_fields:
            log_entry["extra"] = extra_fields

        # Include exception info if present
        if record.exc_info and record.exc_info[1]:
            log_entry["exception"] = self.formatException(record.exc_info)

        return json.dumps(log_entry, default=str)


class ReadableFormatter(logging.Formatter):
    """
    Human-readable formatter for development/debug use.
    
    Output: [2026-08-10 12:00:00] INFO [job-abc123] src.agents.editorial: Generated script draft
    """

    LEVEL_COLORS = {
        "DEBUG": "\033[36m",     # Cyan
        "INFO": "\033[32m",      # Green
        "WARNING": "\033[33m",   # Yellow
        "ERROR": "\033[31m",     # Red
        "CRITICAL": "\033[35m",  # Magenta
    }
    RESET = "\033[0m"

    def format(self, record: logging.LogRecord) -> str:
        timestamp = datetime.fromtimestamp(
            record.created, tz=timezone.utc
        ).strftime("%Y-%m-%d %H:%M:%S")
        
        color = self.LEVEL_COLORS.get(record.levelname, "")
        correlation = get_correlation_id()

        base = (
            f"{color}[{timestamp}] {record.levelname:8s}{self.RESET} "
            f"[{correlation}] {record.name}: {record.getMessage()}"
        )

        if record.exc_info and record.exc_info[1]:
            base += "\n" + self.formatException(record.exc_info)

        return base


def setup_logging(
    level: str = "INFO",
    log_format: str = "json",
    log_file: Path | None = None,
) -> None:
    """
    Configure the root logger for the application.

    Args:
        level: Log level (DEBUG, INFO, WARNING, ERROR, CRITICAL).
        log_format: Output format - "json" for structured, "text" for readable.
        log_file: Optional file path to also write logs to.
    """
    root_logger = logging.getLogger("src")
    root_logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    # Remove existing handlers
    root_logger.handlers.clear()

    # Choose formatter
    if log_format == "json":
        formatter = StructuredJsonFormatter()
    else:
        formatter = ReadableFormatter()

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    # File handler (always JSON for machine parsing)
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(str(log_file), encoding="utf-8")
        file_handler.setFormatter(StructuredJsonFormatter())
        root_logger.addHandler(file_handler)

    # Suppress noisy third-party loggers
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("telegram").setLevel(logging.WARNING)
    logging.getLogger("ollama").setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    """
    Get a logger for the given module name.

    Args:
        name: Usually __name__ from the calling module.

    Returns:
        Configured logger instance.
    """
    return logging.getLogger(name)
