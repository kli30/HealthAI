"""Sequential, resumable YouTube playlist extraction with conservative pacing.

Pacing limits load; it does not guarantee availability or authorize automated access.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import tempfile
import time
from collections.abc import Callable, Iterable
from copy import deepcopy
from pathlib import Path
from typing import Any, TypeVar
from urllib.parse import parse_qs, urlsplit

from src.youtube_playlist_validation import register_playlist_validation
from src.youtube_text import (
    DefaultYouTubeProvider,
    ProviderError,
    TextProvider,
    YouTubeTextClient,
)

_PLAYLIST_ID = re.compile(r"(?:(?:PL|UU|FL|OL)[A-Za-z0-9_-]{10,126}|LL)\Z")
_VIDEO_ID = re.compile(r"[A-Za-z0-9_-]{11}\Z")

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


def normalize_playlist(playlist: object) -> tuple[str, str] | None:
    """Validate supported playlist IDs/URLs; never forward an arbitrary URL."""
    if not isinstance(playlist, str) or any(
        c.isspace() or ord(c) < 32 for c in playlist
    ):
        return None
    playlist_id = playlist
    if not _PLAYLIST_ID.fullmatch(playlist_id):
        try:
            parts = urlsplit(playlist)
            if (
                parts.scheme not in ("http", "https")
                or parts.netloc.lower()
                not in ("youtube.com", "www.youtube.com", "m.youtube.com")
                or parts.username
                or parts.password
                or parts.port is not None
                or parts.path not in ("/playlist", "/watch")
                or "%" in parts.path
                or "%" in parts.query
            ):
                return None
            values = parse_qs(parts.query, keep_blank_values=True).get("list", [])
            if len(values) != 1:
                return None
            playlist_id = values[0]
        except ValueError:
            return None
    if not _PLAYLIST_ID.fullmatch(playlist_id):
        return None
    return playlist_id, f"https://www.youtube.com/playlist?list={playlist_id}"


class DefaultPlaylistProvider:
    """Flat discovery only, including lazy pages while the extractor is open."""

    def ids(self, url: str, policy: RequestPolicy) -> Iterable[str]:
        normalized = normalize_playlist(url)
        if normalized is None:
            raise ProviderError("invalid_url")
        try:
            from yt_dlp import YoutubeDL
            from yt_dlp.utils import DownloadError, ExtractorError
        except ImportError as exc:
            raise ProviderError("dependency_missing") from exc

        class Logger:
            def debug(self, message: str) -> None:
                if "detected youtube feed looping" in message.casefold():
                    raise ProviderError("provider_error")

            def warning(self, message: str) -> None:
                if DefaultYouTubeProvider._is_block_signal(message):
                    raise ProviderError("blocked")
                if "incomplete data" in message.casefold():
                    # yt-dlp can warn and end lazy pagination normally. This is
                    # not evidence that the playlist has been fully enumerated.
                    raise ProviderError("provider_error")

            def error(self, message: str) -> None:
                self.warning(message)

        options = {
            "extract_flat": "in_playlist",
            "lazy_playlist": True,
            "skip_download": True,
            "noplaylist": False,
            "quiet": True,
            "no_warnings": True,
            "logger": Logger(),
            "ignoreerrors": False,
            "retries": 0,
            "extractor_retries": 0,
            "extractor_args": {"youtube": {"raise_incomplete_data": ["1"]}},
            "fragment_retries": 0,
            "socket_timeout": 10,
            "writesubtitles": False,
            "writeautomaticsub": False,
        }
        try:
            with YoutubeDL(options) as extractor:
                validation = register_playlist_validation(extractor)
                DefaultYouTubeProvider.pace_extractor(extractor, policy.before_request)
                info = extractor.extract_info(normalized[1], download=False)
                if not isinstance(info, dict) or info.get("_type") != "playlist":
                    raise ProviderError("provider_error")
                entries = info.get("entries")
                if isinstance(entries, (str, bytes, dict)) or not isinstance(
                    entries, Iterable
                ):
                    raise ProviderError("provider_error")
                for entry in entries:
                    if not isinstance(entry, dict):
                        raise ProviderError("provider_error")
                    video_id = entry.get("id")
                    if not isinstance(video_id, str) or not _VIDEO_ID.fullmatch(
                        video_id
                    ):
                        raise ProviderError("provider_error")
                    yield video_id
                if not validation.complete:
                    raise ProviderError("provider_error")
        except (DownloadError, ExtractorError) as exc:
            # Lazy iteration can surface raw ExtractorError outside extract_info.
            message = str(exc).casefold()
            status = (
                "blocked"
                if DefaultYouTubeProvider._is_block_signal(message)
                else "unavailable"
                if any(
                    t in message
                    for t in (
                        "private playlist",
                        "playlist does not exist",
                        "playlist is not available",
                    )
                )
                else "transient_error"
                if any(
                    t in message
                    for t in (
                        "timeout",
                        "timed out",
                        "connection",
                        "temporary failure",
                        "http error 500",
                        "http error 502",
                        "http error 503",
                    )
                )
                else "provider_error"
            )
            raise ProviderError(status) from exc


def _pending(video_id: str) -> dict[str, Any]:
    return {
        "video_id": video_id,
        "author": "",
        "url": f"https://www.youtube.com/watch?v={video_id}",
        "transcript": "",
        "status": "not_requested",
        "title": "",
        "description": "",
        "keywords": [],
        "transcript_status": "not_requested",
        "metadata_status": "not_requested",
    }


def _set_status(result: dict[str, Any]) -> None:
    transcript = result["transcript_status"]
    result["status"] = (
        ("ok" if result["metadata_status"] == "ok" else "partial")
        if transcript == "ok"
        else transcript
    )


class _ResumingProvider:
    def __init__(
        self,
        provider: TextProvider,
        policy: RequestPolicy,
        state: dict[str, Any],
        save: Callable[[], None],
    ):
        self.provider, self.policy, self.state, self.save = (
            provider,
            policy,
            state,
            save,
        )

    def _stage(self, video_id: str, stage: str) -> Any:
        result = self.state["results"].setdefault(video_id, _pending(video_id))
        status = result[f"{stage}_status"]
        if status == "ok":
            return (
                result["transcript"]
                if stage == "transcript"
                else {
                    k: result[k] for k in ("author", "title", "description", "keywords")
                }
            )
        if status in ("no_transcript", "unavailable"):
            raise ProviderError(status)

        def operation() -> Any:
            try:
                value = getattr(self.provider, stage)(video_id)
                if stage == "transcript":
                    if not isinstance(value, str) or not value.strip():
                        raise ProviderError("provider_error")
                    result["transcript"] = value
                else:
                    if not isinstance(value, dict):
                        raise ProviderError("provider_error")
                    for key in ("author", "title", "description"):
                        result[key] = (
                            value.get(key) if isinstance(value.get(key), str) else ""
                        )
                    tags = value.get("keywords", [])
                    result["keywords"] = (
                        [t for t in tags if isinstance(t, str)]
                        if isinstance(tags, list)
                        else []
                    )
                result[f"{stage}_status"] = "ok"
            except ProviderError as exc:
                if exc.status == "blocked":
                    self.policy.block()  # Durable before any result/checkpoint write.
                result[f"{stage}_status"] = exc.status
                _set_status(result)
                self.save()
                raise
            _set_status(result)
            self.save()  # Commit each stage, even if the process dies during the next.
            return (
                result["transcript"]
                if stage == "transcript"
                else {
                    k: result[k] for k in ("author", "title", "description", "keywords")
                }
            )

        return self.policy.retry(operation)

    def transcript(self, video_id: str) -> str:
        return self._stage(video_id, "transcript")

    def metadata(self, video_id: str) -> dict[str, Any]:
        return self._stage(video_id, "metadata")


class YouTubePlaylistClient:
    """Sequential batch client; reuse the same state directory across processes.

    Checkpoints are snapshots, not playlist refreshes. Successful/permanent stages
    are reused until the per-playlist checkpoint is explicitly removed. Transient
    stages can be resumed with at most two retries per stage per invocation.
    """

    def __init__(
        self,
        *,
        state_dir: Path | str | None = None,
        discover: Callable[[str, RequestPolicy], Iterable[str]] | None = None,
        provider_factory: Callable[
            [Callable[[], None]], TextProvider
        ] = DefaultYouTubeProvider,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
        uniform: Callable[[float, float], float] = random.uniform,
    ):
        cache = Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache")))
        self.state_dir = (
            Path(state_dir) if state_dir is not None else cache / "healthai" / "youtube"
        )
        self.discover = (
            discover if discover is not None else DefaultPlaylistProvider().ids
        )
        self.provider_factory = provider_factory
        self.clock, self.sleep, self.uniform = clock, sleep, uniform

    @staticmethod
    def _validate_checkpoint(state: dict[str, Any], playlist_id: str) -> None:
        ids = state.get("ids")
        results = state.get("results")
        if (
            state.get("playlist_id") != playlist_id
            or not isinstance(state.get("discovery_complete"), bool)
            or not isinstance(ids, list)
            or not isinstance(results, dict)
            or any(not isinstance(i, str) or not _VIDEO_ID.fullmatch(i) for i in ids)
            or len(set(ids)) != len(ids)
            or any(i not in ids for i in results)
        ):
            raise PlaylistError("state_error")
        statuses = {
            "ok",
            "not_requested",
            "blocked",
            "no_transcript",
            "unavailable",
            "transient_error",
            "provider_error",
            "dependency_missing",
        }
        for video_id, result in results.items():
            if not isinstance(result, dict) or set(result) != set(_pending(video_id)):
                raise PlaylistError("state_error")
            if (
                result["video_id"] != video_id
                or result["url"] != _pending(video_id)["url"]
            ):
                raise PlaylistError("state_error")
            if any(
                not isinstance(result[k], str)
                for k in ("author", "title", "description", "transcript", "status")
            ):
                raise PlaylistError("state_error")
            if any(
                not isinstance(result[k], str) or result[k] not in statuses
                for k in ("transcript_status", "metadata_status")
            ):
                raise PlaylistError("state_error")
            if not isinstance(result["keywords"], list) or any(
                not isinstance(t, str) for t in result["keywords"]
            ):
                raise PlaylistError("state_error")
            expected = dict(result)
            _set_status(expected)
            if result["status"] != expected["status"] or (
                result["transcript_status"] == "ok" and not result["transcript"].strip()
            ):
                raise PlaylistError("state_error")

    def get(self, playlist: str) -> dict[str, dict[str, Any]]:
        normalized = normalize_playlist(playlist)
        if normalized is None:
            raise PlaylistError("invalid_url")
        playlist_id, url = normalized
        with RunLock(self.state_dir):
            policy = RequestPolicy(
                self.state_dir, clock=self.clock, sleep=self.sleep, uniform=self.uniform
            )
            path = self.state_dir / f"{playlist_id}.json"
            state = _read_state(path)
            if state is None:
                state = {
                    "version": 1,
                    "playlist_id": playlist_id,
                    "ids": [],
                    "discovery_complete": False,
                    "results": {},
                }
            self._validate_checkpoint(state, playlist_id)

            def save() -> None:
                try:
                    _write_state(path, state)
                except PlaylistError as exc:
                    exc.results = results()
                    raise

            def results() -> dict[str, dict[str, Any]]:
                return {
                    i: deepcopy(state["results"].get(i, _pending(i)))
                    for i in state["ids"]
                }

            if not state["discovery_complete"]:
                if self.clock() < policy.state["blocked_until"]:
                    raise PlaylistError("blocked", results())

                def discover() -> None:
                    seen = set(state["ids"])
                    for video_id in self.discover(url, policy):
                        if not isinstance(video_id, str) or not _VIDEO_ID.fullmatch(
                            video_id
                        ):
                            raise ProviderError("provider_error")
                        if video_id not in seen:
                            state["ids"].append(video_id)
                            seen.add(video_id)
                            save()
                    state["discovery_complete"] = True
                    save()

                try:
                    policy.retry(discover)
                except ProviderError as exc:
                    raise PlaylistError(exc.status, results()) from exc
            provider = _ResumingProvider(
                self.provider_factory(policy.before_request), policy, state, save
            )
            client = YouTubeTextClient(provider=provider)
            for video_id in state["ids"]:
                saved = state["results"].get(video_id, {})
                needs_network = any(
                    saved.get(f"{stage}_status")
                    not in ("ok", "no_transcript", "unavailable")
                    for stage in ("transcript", "metadata")
                )
                if needs_network and self.clock() < policy.state["blocked_until"]:
                    raise PlaylistError("blocked", results())
                result = client.get(f"https://www.youtube.com/watch?v={video_id}")
                blocked = "blocked" in (
                    result["transcript_status"],
                    result["metadata_status"],
                )
                # Cooldown may suppress a stage before our provider can return
                # its persisted success. Never replace that data with placeholders.
                preserved = state["results"].get(video_id, {})
                for stage, keys in (
                    ("transcript", ("transcript",)),
                    ("metadata", ("author", "title", "description", "keywords")),
                ):
                    if preserved.get(f"{stage}_status") == "ok":
                        result[f"{stage}_status"] = "ok"
                        for key in keys:
                            result[key] = deepcopy(preserved[key])
                _set_status(result)
                state["results"][video_id] = result
                save()
                if blocked:
                    raise PlaylistError("blocked", results())
            return results()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Get playlist video texts sequentially with persistent pacing and resume"
    )
    parser.add_argument("playlist", help="Public YouTube playlist URL or ID")
    parser.add_argument(
        "--state-dir",
        type=Path,
        help="Shared local state/lock directory (default: user cache/healthai/youtube)",
    )
    args = parser.parse_args()
    try:
        results = YouTubePlaylistClient(state_dir=args.state_dir).get(args.playlist)
    except PlaylistError as exc:
        print(json.dumps(exc.results, ensure_ascii=False, indent=2))
        print(
            f"Playlist batch stopped: {exc.status}. Preserve the state directory for safe resume; do not loop retries.",
            file=sys.stderr,
        )
        return 1
    print(json.dumps(results, ensure_ascii=False, indent=2))
    if any(r["status"] != "ok" for r in results.values()):
        print(
            "Playlist batch completed with per-video failures; inspect stage statuses.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
