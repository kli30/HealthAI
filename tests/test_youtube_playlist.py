"""Offline playlist safety tests. No live YouTube access."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src.youtube_playlist import PlaylistError, RequestPolicy, RunLock
from src.youtube_text import DefaultYouTubeProvider, ProviderError


class FakeTime:
    def __init__(self):
        self.now = 1000.0
        self.sleeps = []

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


class SafetyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.time = FakeTime()

    def policy(self):
        return RequestPolicy(
            self.root,
            clock=self.time.clock,
            sleep=self.time.sleep,
            uniform=lambda a, b: 20.0,
        )

    def test_spacing_survives_new_policy_instance(self):
        self.policy().before_request()
        self.policy().before_request()
        self.assertEqual(self.time.sleeps, [20.0])
        self.assertEqual(self.time.now, 1020.0)

    def test_block_cooldown_persists_and_does_not_sleep_or_retry(self):
        policy = self.policy()
        attempts = []

        def blocked():
            attempts.append(self.time.now)
            raise ProviderError("blocked")

        with self.assertRaises(ProviderError):
            policy.retry(blocked)
        with self.assertRaises(ProviderError) as caught:
            self.policy().before_request()
        self.assertEqual(caught.exception.status, "blocked")
        self.assertEqual(attempts, [1000.0])
        self.assertEqual(self.time.sleeps, [])
        self.time.now = 1300.0
        self.policy().before_request()

    def test_transient_errors_get_only_two_retries_with_backoff(self):
        policy = self.policy()
        attempts = []

        def fail():
            policy.before_request()
            attempts.append(self.time.now)
            raise ProviderError("transient_error")

        with self.assertRaises(ProviderError):
            policy.retry(fail)
        self.assertEqual(attempts, [1000.0, 1060.0, 1180.0])
        self.assertEqual(self.time.sleeps, [60.0, 120.0])
        self.policy().before_request()
        self.assertGreaterEqual(self.time.now, 1300.0)

    def test_permanent_errors_are_not_retried(self):
        for status in (
            "no_transcript",
            "unavailable",
            "dependency_missing",
            "provider_error",
        ):
            calls = []

            def fail(calls=calls, status=status):
                calls.append(1)
                raise ProviderError(status)

            with self.subTest(status=status), self.assertRaises(ProviderError):
                self.policy().retry(fail)
            self.assertEqual(calls, [1])

    def test_corrupt_or_nonfinite_access_state_fails_closed(self):
        for content in (
            "not json",
            "[]",
            '{"version":1,"next_request":NaN,"blocked_until":0}',
        ):
            (self.root / "access.json").write_text(content)
            with (
                self.subTest(content=content),
                self.assertRaises(PlaylistError) as caught,
            ):
                self.policy()
            self.assertEqual(caught.exception.status, "state_error")

    def test_run_lock_excludes_another_caller_and_releases(self):
        with RunLock(self.root):
            with self.assertRaises(PlaylistError) as caught, RunLock(self.root):
                self.fail("Concurrent batch acquired lock")
            self.assertEqual(caught.exception.status, "busy")
        with RunLock(self.root):
            pass

    def test_transcript_http_boundary_is_paced(self):
        import requests

        calls = []

        def api(*, http_client):
            http_client.request("GET", "https://www.youtube.com/watch?v=abcdefgh_-1")
            return SimpleNamespace(list=lambda video_id: [])

        with (
            patch("youtube_transcript_api.YouTubeTranscriptApi", side_effect=api),
            patch.object(
                requests.Session,
                "request",
                side_effect=lambda *a, **k: calls.append("http"),
            ),
            self.assertRaises(ProviderError),
        ):
            DefaultYouTubeProvider(
                before_request=lambda: calls.append("pace")
            ).transcript("abcdefgh_-1")
        self.assertEqual(calls, ["pace", "http"])

    def test_metadata_http_boundary_is_paced(self):
        from yt_dlp import YoutubeDL

        calls = []

        def extract(extractor, url, download):
            extractor.urlopen("https://www.youtube.com/")
            return {"title": "Title", "channel": "Publisher"}

        with (
            patch.object(YoutubeDL, "extract_info", new=extract),
            patch.object(
                YoutubeDL, "urlopen", side_effect=lambda *a, **k: calls.append("http")
            ),
        ):
            result = DefaultYouTubeProvider(
                before_request=lambda: calls.append("pace")
            ).metadata("abcdefgh_-1")
        self.assertEqual(result["author"], "Publisher")
        self.assertEqual(calls, ["pace", "http"])
