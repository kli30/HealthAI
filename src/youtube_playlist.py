"""Sequential, resumable YouTube playlist extraction with conservative pacing.

Pacing limits load; it does not guarantee availability or authorize automated access.
"""

from __future__ import annotations

import json
import math
import os
import random
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

from src.youtube_text import ProviderError

_T = TypeVar("_T")


class PlaylistError(Exception):
    """A classified batch failure, preserving any partial video results."""

    def __init__(self, status: str, results: dict[str, dict[str, Any]] | None = None):
        super().__init__(status)
        self.status = status
        self.results = results if results is not None else {}


def _read_state(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        raise PlaylistError("state_error") from exc
    if not isinstance(value, dict) or value.get("version") != 1:
        raise PlaylistError("state_error")
    return value


def _write_state(path: Path, value: dict[str, Any]) -> None:
    """Replace atomically; do not expose a half-written checkpoint on interruption."""
    temporary: str | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except (OSError, ValueError) as exc:
        raise PlaylistError("state_error") from exc
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)


class RunLock:
    """Exclusive batch lock. An abandoned lock requires manual recovery."""

    def __init__(self, directory: Path):
        self.path = directory / "batch.lock"

    def __enter__(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError as exc:
            raise PlaylistError("busy") from exc
        except OSError as exc:
            raise PlaylistError("state_error") from exc
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(str(os.getpid()))

    def __exit__(self, *args: object) -> None:
        self.path.unlink()


class RequestPolicy:
    """Persistent scheduling shared by runs using one state directory.

    Callers must hold RunLock for the lifetime of this policy. Wall-clock times
    survive process restarts; a clock moving backwards delays rather than bursts.
    """

    def __init__(
        self,
        directory: Path,
        *,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
        uniform: Callable[[float, float], float] = random.uniform,
    ):
        self.path = directory / "access.json"
        self.clock, self.sleep, self.uniform = clock, sleep, uniform
        self.state = _read_state(self.path) or {
            "version": 1,
            "next_request": 0.0,
            "blocked_until": 0.0,
        }
        for key in ("next_request", "blocked_until"):
            value = self.state.get(key)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise PlaylistError("state_error")

    def before_request(self) -> None:
        now = self.clock()
        if now < self.state["blocked_until"]:
            raise ProviderError("blocked")
        while now < self.state["next_request"]:
            self.sleep(self.state["next_request"] - now)
            now = self.clock()
        delay = self.uniform(15.0, 30.0)
        if not math.isfinite(delay) or not 15 <= delay <= 30:
            raise ValueError("Request spacing must be between 15 and 30 seconds")
        self.state["next_request"] = now + delay
        _write_state(self.path, self.state)

    def block(self) -> None:
        self.state["blocked_until"] = max(
            self.state["blocked_until"], self.clock() + 300.0
        )
        _write_state(self.path, self.state)

    def retry(self, operation: Callable[[], _T]) -> _T:
        for attempt in range(3):
            try:
                return operation()
            except ProviderError as exc:
                if exc.status == "blocked":
                    self.block()
                if exc.status != "transient_error":
                    raise
                # Also retain backoff after exhaustion to discourage restart loops.
                self.state["next_request"] = max(
                    self.state["next_request"],
                    self.clock() + 60.0 * 2 ** min(attempt, 1),
                )
                _write_state(self.path, self.state)
                if attempt == 2:
                    raise
        raise AssertionError("unreachable")
