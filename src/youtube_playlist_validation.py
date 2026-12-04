"""Validate playlist renderers before yt-dlp can silently discard malformed data.

The registered extractor subclass is instance-local. It preserves upstream
parsing/network behavior while making unknown playlist layouts fail closed.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from src.youtube_text import ProviderError

_VIDEO_ID = re.compile(r"[A-Za-z0-9_-]{11}\Z")


def _items(
    value: Any, continuation: Callable[[dict[str, Any]], Any], expected_ids: set[str]
) -> None:
    if not isinstance(value, list):
        raise ProviderError("provider_error")
    for item in value:
        _item(item, continuation, expected_ids)


def _item(
    item: Any, continuation: Callable[[dict[str, Any]], Any], expected_ids: set[str]
) -> None:
    if not isinstance(item, dict):
        raise ProviderError("provider_error")
    renderers = [
        k for k in item if k.endswith(("Renderer", "ViewModel", "Continuation"))
    ]
    if len(renderers) != 1:
        raise ProviderError("provider_error")
    for key in (
        "playlistVideoRenderer",
        "playlistPanelVideoRenderer",
        "videoRenderer",
        "gridVideoRenderer",
    ):
        if key in item:
            renderer = item[key]
            video_id = renderer.get("videoId") if isinstance(renderer, dict) else None
            if not isinstance(video_id, str) or not _VIDEO_ID.fullmatch(video_id):
                raise ProviderError("provider_error")
            expected_ids.add(video_id)
            return
    for key in ("continuationItemRenderer", "continuationItemViewModel"):
        if key in item:
            if not continuation({"contents": [item]}):
                raise ProviderError("provider_error")
            return
    for key in (
        "sectionListRenderer",
        "itemSectionRenderer",
        "playlistVideoListRenderer",
        "playlistVideoListContinuation",
        "sectionListContinuation",
        "richGridRenderer",
        "gridRenderer",
    ):
        if key in item:
            renderer = item[key]
            if not isinstance(renderer, dict):
                raise ProviderError("provider_error")
            _items(
                renderer.get("items" if key == "gridRenderer" else "contents"),
                continuation,
                expected_ids,
            )
            if "continuations" in renderer:
                if not isinstance(renderer["continuations"], list):
                    raise ProviderError("provider_error")
                if renderer["continuations"] and not continuation(renderer):
                    raise ProviderError("provider_error")
            return
    if "richItemRenderer" in item:
        renderer = item["richItemRenderer"]
        if not isinstance(renderer, dict):
            raise ProviderError("provider_error")
        _item(renderer.get("content"), continuation, expected_ids)
        return
    if "messageRenderer" in item:
        renderer = item["messageRenderer"]
        if isinstance(renderer, dict) and isinstance(renderer.get("text"), dict):
            return  # Explicit empty-playlist message; never invent video entries.
    raise ProviderError("provider_error")


def _response(
    data: Any, continuation: Callable[[dict[str, Any]], Any], expected_ids: set[str]
) -> None:
    if not isinstance(data, dict):
        raise ProviderError("provider_error")
    found = False
    for key in ("onResponseReceivedActions", "onResponseReceivedEndpoints"):
        if key not in data:
            continue
        actions = data[key]
        if not isinstance(actions, list):
            raise ProviderError("provider_error")
        for action in actions:
            if not isinstance(action, dict) or not isinstance(
                action.get("appendContinuationItemsAction"), dict
            ):
                raise ProviderError("provider_error")
            _items(
                action["appendContinuationItemsAction"].get("continuationItems"),
                continuation,
                expected_ids,
            )
            found = True  # An explicitly empty item list is a valid final page.
    if "continuationContents" in data:
        contents = data["continuationContents"]
        if not isinstance(contents, dict) or not contents:
            raise ProviderError("provider_error")
        _item(contents, continuation, expected_ids)
        found = True
    if not found:
        raise ProviderError("provider_error")


@dataclass
class PlaylistValidation:
    started: int = 0
    finished: int = 0

    @property
    def complete(self) -> bool:
        return self.started > 0 and self.started == self.finished


def register_playlist_validation(extractor: Any) -> PlaylistValidation:
    """Replace this YoutubeDL instance's tab extractor via its registration API.

    The two overridden parser methods are upstream-private, so tests exercise
    the installed real parsers on both supported CI Python versions. New layouts
    are provider errors until explicitly supported, never proof of an empty page.
    """
    from yt_dlp.extractor.youtube import YoutubeTabIE

    evidence = PlaylistValidation()

    class ValidatedYoutubeTabIE(YoutubeTabIE):
        _batch_expected_ids: set[str] | None = None
        _batch_pending_tokens: set[str] | None = None
        _batch_requested_tokens: set[str] | None = None

        def _checked_continuation(self, renderer: dict[str, Any]) -> Any:
            query = self._extract_continuation(renderer)
            if query:
                token = query.get("continuation")
                if not isinstance(token, str) or not token:
                    raise ProviderError("provider_error")
                if (
                    self._batch_requested_tokens is not None
                    and token in self._batch_requested_tokens
                ):
                    raise ProviderError("provider_error")
                if self._batch_pending_tokens is not None:
                    self._batch_pending_tokens.add(token)
            return query

        @classmethod
        def ie_key(cls) -> str:
            return "YoutubeTab"

        def _entries(self, tab: Any, *args: Any, **kwargs: Any) -> Iterable[Any]:
            evidence.started += 1
            if not isinstance(tab, dict):
                raise ProviderError("provider_error")
            expected: set[str] = set()
            self._batch_expected_ids = expected
            self._batch_pending_tokens = set()
            self._batch_requested_tokens = set()
            _item(tab.get("content"), self._checked_continuation, expected)
            yielded: set[str] = set()
            try:
                try:
                    for entry in super()._entries(tab, *args, **kwargs):
                        if isinstance(entry, dict) and isinstance(entry.get("id"), str):
                            yielded.add(entry["id"])
                        yield entry
                except (
                    AttributeError,
                    KeyError,
                    TypeError,
                    IndexError,
                    ValueError,
                ) as exc:
                    # Scope raw schema-error mapping to this dependency parser.
                    raise ProviderError("provider_error") from exc
                if expected - yielded or self._batch_pending_tokens:
                    # Neither raw videos nor continuation tokens may disappear.
                    raise ProviderError("provider_error")
                evidence.finished += 1
            finally:
                self._batch_expected_ids = None
                self._batch_pending_tokens = None
                self._batch_requested_tokens = None

        def _extract_response(self, *args: Any, **kwargs: Any) -> Any:
            query = kwargs.get("query", args[1] if len(args) > 1 else None)
            is_continuation = isinstance(query, dict) and "continuation" in query
            if is_continuation:
                token = query["continuation"] if isinstance(query, dict) else None
                if not isinstance(token, str) or not token:
                    raise ProviderError("provider_error")
                if self._batch_requested_tokens is not None:
                    if token in self._batch_requested_tokens:
                        raise ProviderError("provider_error")
                    self._batch_requested_tokens.add(token)
                if self._batch_pending_tokens is not None:
                    self._batch_pending_tokens.discard(token)
            data = super()._extract_response(*args, **kwargs)
            if is_continuation:
                expected = self._batch_expected_ids
                _response(
                    data,
                    self._checked_continuation,
                    expected if expected is not None else set(),
                )
            return data

    extractor.add_info_extractor(ValidatedYoutubeTabIE(extractor))
    return evidence
