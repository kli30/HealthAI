"""Offline playlist discovery, resume and CLI contracts."""

import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from src.youtube_playlist import (
    DefaultPlaylistProvider,
    PlaylistError,
    YouTubePlaylistClient,
    main,
    normalize_playlist,
)
from src.youtube_text import ProviderError
from tests.test_youtube_playlist import FakeTime

PLAYLIST = "PL0123456789ABCDEF"
URL = f"https://www.youtube.com/playlist?list={PLAYLIST}"
FIRST, SECOND = "abcdefgh_-1", "abcdefgh_-2"


class FakeProvider:
    def __init__(self, before_request, failures, calls):
        self.before_request, self.failures, self.calls = before_request, failures, calls

    def invoke(self, stage, video_id, value):
        self.before_request()
        self.calls.append((stage, video_id))
        errors = self.failures.get((stage, video_id), [])
        if errors:
            raise ProviderError(errors.pop(0))
        return value

    def transcript(self, video_id):
        return self.invoke("transcript", video_id, "Captions " + video_id)

    def metadata(self, video_id):
        return self.invoke(
            "metadata",
            video_id,
            {
                "author": "Publisher",
                "title": "Title",
                "description": "Full introduction",
                "keywords": ["health"],
            },
        )


class BatchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.time = FakeTime()
        self.calls, self.discovery_calls = [], []
        self.failures = {}
        self.ids = [FIRST, SECOND]

    def discover(self, url, policy):
        policy.before_request()
        self.discovery_calls.append(url)
        yield from self.ids

    def client(self, discover=None, state_dir=None):
        return YouTubePlaylistClient(
            state_dir=state_dir or self.root,
            discover=discover or self.discover,
            provider_factory=lambda before_request: FakeProvider(
                before_request, self.failures, self.calls
            ),
            clock=self.time.clock,
            sleep=self.time.sleep,
            uniform=lambda a, b: 20.0,
        )

    def test_url_validation_never_contacts_arbitrary_hosts(self):
        for value in (
            PLAYLIST,
            URL,
            f"https://www.youtube.com/watch?v={FIRST}&list={PLAYLIST}",
        ):
            with self.subTest(value=value):
                self.assertEqual(normalize_playlist(value), (PLAYLIST, URL))
        for value in (
            None,
            "bad",
            "https://evil.example/playlist?list=" + PLAYLIST,
            URL + "&list=" + PLAYLIST,
            URL.replace("https://", "ftp://"),
            URL.replace("www.youtube.com", "user@www.youtube.com"),
            URL.replace("www.youtube.com", "www.youtube.com:443"),
            URL + "%20",
            URL + " ",
        ):
            with self.subTest(value=value):
                self.assertIsNone(normalize_playlist(value))
        with self.assertRaises(PlaylistError) as caught:
            self.client().get("https://evil.example/")
        self.assertEqual(caught.exception.status, "invalid_url")
        self.assertEqual(self.calls + self.discovery_calls, [])

    def test_unique_mapping_and_second_run_uses_checkpoint_without_requests(self):
        self.ids = [FIRST, FIRST, SECOND]
        first = self.client().get(URL)
        self.assertEqual(list(first), [FIRST, SECOND])
        self.assertEqual(first[FIRST]["author"], "Publisher")
        self.assertEqual(first[FIRST]["status"], "ok")
        self.assertEqual(first[SECOND]["description"], "Full introduction")
        self.assertEqual(self.client().get(URL), first)
        self.assertEqual(len(self.calls), 4)
        self.assertEqual(self.discovery_calls, [URL])
        self.assertEqual(self.time.sleeps, [20.0] * 4)

    def test_empty_playlist_returns_empty_dict(self):
        self.ids = []
        self.assertEqual(self.client().get(URL), {})
        self.assertEqual(self.calls, [])

    def test_block_stops_remaining_videos_and_persists_cooldown(self):
        self.failures[("transcript", FIRST)] = ["blocked"]
        with self.assertRaises(PlaylistError) as caught:
            self.client().get(URL)
        result = caught.exception.results
        self.assertEqual(caught.exception.status, "blocked")
        self.assertEqual(result[FIRST]["transcript_status"], "blocked")
        self.assertEqual(result[SECOND]["status"], "not_requested")
        self.assertEqual(self.calls, [("transcript", FIRST)])
        before = list(self.time.sleeps)
        with self.assertRaises(PlaylistError):
            self.client().get(URL)
        self.assertEqual(self.calls, [("transcript", FIRST)])
        self.assertEqual(self.time.sleeps, before)
        self.time.now += 300
        resumed = self.client().get(URL)
        self.assertEqual(resumed[SECOND]["status"], "ok")
        self.assertEqual(self.discovery_calls, [URL])

    def test_metadata_block_resume_does_not_refetch_successful_captions(self):
        self.failures[("metadata", FIRST)] = ["blocked"]
        with self.assertRaises(PlaylistError) as caught:
            self.client().get(URL)
        self.assertEqual(
            caught.exception.results[FIRST]["transcript"], "Captions " + FIRST
        )
        self.time.now += 300
        result = self.client().get(URL)
        self.assertEqual(result[FIRST]["status"], "ok")
        self.assertEqual(self.calls.count(("transcript", FIRST)), 1)
        self.assertEqual(self.calls.count(("metadata", FIRST)), 2)

    def test_transient_stage_has_maximum_three_attempts_then_continues(self):
        self.failures[("transcript", FIRST)] = ["transient_error"] * 3
        result = self.client().get(URL)
        self.assertEqual(result[FIRST]["status"], "transient_error")
        self.assertEqual(result[FIRST]["metadata_status"], "ok")
        self.assertEqual(result[SECOND]["status"], "ok")
        self.assertEqual(self.calls.count(("transcript", FIRST)), 3)
        self.assertIn(60.0, self.time.sleeps)
        self.assertIn(120.0, self.time.sleeps)

    def test_absent_captions_are_not_retried_on_resume(self):
        self.failures[("transcript", FIRST)] = ["no_transcript"]
        result = self.client().get(URL)
        self.assertEqual(result[FIRST]["status"], "no_transcript")
        self.assertEqual(result[FIRST]["author"], "Publisher")
        self.client().get(URL)
        self.assertEqual(self.calls.count(("transcript", FIRST)), 1)

    def test_lazy_discovery_failure_preserves_ids_but_never_claims_completion(self):
        def broken(url, policy):
            policy.before_request()
            self.discovery_calls.append(url)
            yield FIRST
            raise ProviderError("transient_error")

        with self.assertRaises(PlaylistError) as caught:
            self.client(discover=broken).get(URL)
        self.assertEqual(caught.exception.status, "transient_error")
        self.assertEqual(list(caught.exception.results), [FIRST])
        self.assertEqual(self.calls, [])
        self.assertEqual(len(self.discovery_calls), 3)
        result = self.client().get(URL)
        self.assertEqual(list(result), [FIRST, SECOND])
        self.assertEqual(result[SECOND]["status"], "ok")

    def test_invalid_discovered_id_is_failure_not_silent_success(self):
        self.ids = [FIRST, "not an id"]
        with self.assertRaises(PlaylistError) as caught:
            self.client().get(URL)
        self.assertEqual(caught.exception.status, "provider_error")
        self.assertEqual(self.calls, [])

    def test_corrupt_checkpoint_fails_before_any_requests_and_is_not_overwritten(self):
        path = self.root / f"{PLAYLIST}.json"
        path.write_text("not json")
        with self.assertRaises(PlaylistError) as caught:
            self.client().get(URL)
        self.assertEqual(caught.exception.status, "state_error")
        self.assertEqual(path.read_text(), "not json")
        self.assertEqual(self.calls + self.discovery_calls, [])

    def test_checkpoint_survives_interruption_between_stages(self):
        original = FakeProvider.metadata

        def interrupt(provider, video_id):
            raise KeyboardInterrupt()

        with (
            patch.object(FakeProvider, "metadata", new=interrupt),
            self.assertRaises(KeyboardInterrupt),
        ):
            self.client().get(URL)
        with patch.object(FakeProvider, "metadata", new=original):
            result = self.client().get(URL)
        self.assertEqual(result[FIRST]["status"], "ok")
        self.assertEqual(self.calls.count(("transcript", FIRST)), 1)

    def test_real_cli_competing_process_is_rejected_before_network(self):
        from src.youtube_playlist import RunLock

        with RunLock(self.root):
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.youtube_playlist",
                    URL,
                    "--state-dir",
                    str(self.root),
                ],
                check=False,
                capture_output=True,
                text=True,
                timeout=20,
            )
        self.assertEqual(result.returncode, 1)
        self.assertEqual(json.loads(result.stdout), {})
        self.assertIn("busy", result.stderr)

    def test_real_cli_rejects_invalid_host_without_creating_state(self):
        path = self.root / "unused"
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "src.youtube_playlist",
                "https://evil.example/",
                "--state-dir",
                str(path),
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=20,
        )
        self.assertEqual(result.returncode, 1)
        self.assertEqual(json.loads(result.stdout), {})
        self.assertIn("invalid_url", result.stderr)
        self.assertFalse(path.exists())

    def test_cli_stdout_is_json_and_partial_failure_is_nonzero(self):
        output, errors = io.StringIO(), io.StringIO()
        self.failures[("metadata", FIRST)] = ["blocked"]
        with (
            patch(
                "src.youtube_playlist.YouTubePlaylistClient", return_value=self.client()
            ),
            patch("sys.argv", ["youtube_playlist", URL, "--state-dir", str(self.root)]),
            redirect_stdout(output),
            redirect_stderr(errors),
        ):
            self.assertEqual(main(), 1)
        self.assertEqual(
            json.loads(output.getvalue())[SECOND]["status"], "not_requested"
        )
        self.assertIn("blocked", errors.getvalue())

    def test_cooldown_is_durable_before_saving_blocked_video(self):
        from src.youtube_playlist import _write_state

        self.failures[("metadata", FIRST)] = ["blocked"]

        def crash(path, value):
            if (
                value.get("results", {}).get(FIRST, {}).get("metadata_status")
                == "blocked"
            ):
                raise KeyboardInterrupt()
            return _write_state(path, value)

        with (
            patch("src.youtube_playlist._write_state", side_effect=crash),
            self.assertRaises(KeyboardInterrupt),
        ):
            self.client().get(URL)
        saved = json.loads((self.root / "access.json").read_text())
        self.assertGreaterEqual(saved["blocked_until"], self.time.now + 300)

    def test_state_write_failure_carries_known_partial_results(self):
        from src.youtube_playlist import _write_state

        def fail_write(path, value):
            if value.get("results", {}).get(FIRST, {}).get("metadata_status") == "ok":
                raise PlaylistError("state_error")
            return _write_state(path, value)

        with (
            patch("src.youtube_playlist._write_state", side_effect=fail_write),
            self.assertRaises(PlaylistError) as caught,
        ):
            self.client().get(URL)
        self.assertEqual(caught.exception.status, "state_error")
        self.assertEqual(
            caught.exception.results[FIRST]["transcript"], "Captions " + FIRST
        )

    def test_real_upstream_incomplete_continuation_does_not_complete_discovery(self):
        from yt_dlp import YoutubeDL
        from yt_dlp.extractor.youtube import YoutubeTabIE

        def initial_entries(extractor, renderer, continuation_list):
            continuation_list[0] = {"continuation": "NEXT_PAGE"}
            yield {"id": FIRST}

        def playlist(extractor, url, download):
            tab = {"content": {"sectionListRenderer": {"contents": []}}}
            iterator = extractor.get_info_extractor("YoutubeTab")._entries(
                tab, PLAYLIST, {}, None, None
            )
            return {"_type": "playlist", "entries": iterator}

        client = self.client(discover=DefaultPlaylistProvider().ids)
        with (
            patch.object(YoutubeDL, "extract_info", new=playlist),
            patch.object(YoutubeTabIE, "_extract_entries", new=initial_entries),
            patch.object(
                YoutubeTabIE, "_call_api", return_value={"responseContext": {}}
            ) as api,
            self.assertRaises(PlaylistError) as caught,
        ):
            client.get(URL)
        self.assertEqual(caught.exception.status, "provider_error")
        self.assertEqual(list(caught.exception.results), [FIRST])
        self.assertEqual(self.calls, [])
        self.assertEqual(api.call_count, 1)
        state = json.loads((self.root / f"{PLAYLIST}.json").read_text())
        self.assertFalse(state["discovery_complete"])
        resumed = self.client().get(URL)
        self.assertEqual(list(resumed), [FIRST, SECOND])

    def test_real_upstream_valid_continuation_completes_discovery(self):
        from yt_dlp import YoutubeDL
        from yt_dlp.extractor.youtube import YoutubeTabIE

        def initial_entries(extractor, renderer, continuation_list):
            continuation_list[0] = {"continuation": "NEXT_PAGE"}
            yield {"id": FIRST}

        def playlist(extractor, url, download):
            tab = {"content": {"sectionListRenderer": {"contents": []}}}
            return {
                "_type": "playlist",
                "entries": extractor.get_info_extractor("YoutubeTab")._entries(
                    tab, PLAYLIST, {}, None, None
                ),
            }

        payload = {
            "onResponseReceivedActions": [
                {
                    "appendContinuationItemsAction": {
                        "continuationItems": [
                            {
                                "playlistVideoRenderer": {
                                    "videoId": SECOND,
                                    "title": {"runs": [{"text": "Second"}]},
                                    "lengthSeconds": "10",
                                }
                            }
                        ]
                    }
                }
            ]
        }
        with (
            patch.object(YoutubeDL, "extract_info", new=playlist),
            patch.object(YoutubeTabIE, "_extract_entries", new=initial_entries),
            patch.object(YoutubeTabIE, "_call_api", return_value=payload) as api,
        ):
            result = self.client(discover=DefaultPlaylistProvider().ids).get(URL)
        self.assertEqual(list(result), [FIRST, SECOND])
        self.assertEqual(result[SECOND]["status"], "ok")
        self.assertEqual(api.call_count, 1)
        saved = json.loads((self.root / f"{PLAYLIST}.json").read_text())
        self.assertTrue(saved["discovery_complete"])

    def test_raw_malformed_continuations_cannot_be_silently_discarded(self):
        from yt_dlp import YoutubeDL
        from yt_dlp.extractor.youtube import YoutubeTabIE

        def initial_entries(extractor, renderer, continuation_list):
            continuation_list[0] = {"continuation": "NEXT_PAGE"}
            yield {"id": FIRST}

        def playlist(extractor, url, download):
            tab = {"content": {"sectionListRenderer": {"contents": []}}}
            return {
                "_type": "playlist",
                "entries": extractor.get_info_extractor("YoutubeTab")._entries(
                    tab, PLAYLIST, {}, None, None
                ),
            }

        items = [
            {"playlistVideoRenderer": {"title": {"runs": [{"text": "Missing ID"}]}}},
            {"playlistVideoRenderer": {"videoId": "bad"}},
            {"unrecognizedVideoRenderer": {"videoId": SECOND}},
            {"playlistPanelVideoRenderer": {"videoId": SECOND}},
            {"continuationItemRenderer": {"continuationEndpoint": {}}},
            None,
        ]
        for index, item in enumerate(items):
            root = self.root / str(index)
            payload = {
                "onResponseReceivedActions": [
                    {"appendContinuationItemsAction": {"continuationItems": [item]}}
                ]
            }
            with (
                self.subTest(item=item),
                patch.object(YoutubeDL, "extract_info", new=playlist),
                patch.object(YoutubeTabIE, "_extract_entries", new=initial_entries),
                patch.object(YoutubeTabIE, "_call_api", return_value=payload) as api,
                self.assertRaises(PlaylistError) as caught,
            ):
                self.client(discover=DefaultPlaylistProvider().ids, state_dir=root).get(
                    URL
                )
            self.assertEqual(caught.exception.status, "provider_error")
            self.assertEqual(api.call_count, 1)
            state = json.loads((root / f"{PLAYLIST}.json").read_text())
            self.assertFalse(state["discovery_complete"])
        self.assertEqual(self.calls, [])

    def test_raw_malformed_initial_page_is_not_an_empty_playlist(self):
        from yt_dlp import YoutubeDL

        def playlist(extractor, url, download):
            tab = {
                "content": {
                    "sectionListRenderer": {
                        "contents": [
                            {
                                "itemSectionRenderer": {
                                    "contents": [
                                        {
                                            "playlistVideoListRenderer": {
                                                "contents": [
                                                    {
                                                        "playlistVideoRenderer": {
                                                            "title": {
                                                                "simpleText": "Missing ID"
                                                            }
                                                        }
                                                    }
                                                ]
                                            }
                                        }
                                    ]
                                }
                            }
                        ]
                    }
                }
            }
            return {
                "_type": "playlist",
                "entries": extractor.get_info_extractor("YoutubeTab")._entries(
                    tab, PLAYLIST, {}, None, None
                ),
            }

        with (
            patch.object(YoutubeDL, "extract_info", new=playlist),
            self.assertRaises(PlaylistError) as caught,
        ):
            self.client(discover=DefaultPlaylistProvider().ids).get(URL)
        self.assertEqual(caught.exception.status, "provider_error")
        self.assertEqual(self.calls, [])

    def test_real_upstream_explicit_empty_continuation_completes(self):
        from yt_dlp import YoutubeDL
        from yt_dlp.extractor.youtube import YoutubeTabIE

        def initial_entries(extractor, renderer, continuation_list):
            continuation_list[0] = {"continuation": "NEXT_PAGE"}
            yield {"id": FIRST}

        def playlist(extractor, url, download):
            tab = {"content": {"sectionListRenderer": {"contents": []}}}
            return {
                "_type": "playlist",
                "entries": extractor.get_info_extractor("YoutubeTab")._entries(
                    tab, PLAYLIST, {}, None, None
                ),
            }

        payload = {
            "onResponseReceivedActions": [
                {"appendContinuationItemsAction": {"continuationItems": []}}
            ]
        }
        with (
            patch.object(YoutubeDL, "extract_info", new=playlist),
            patch.object(YoutubeTabIE, "_extract_entries", new=initial_entries),
            patch.object(YoutubeTabIE, "_call_api", return_value=payload),
        ):
            result = self.client(discover=DefaultPlaylistProvider().ids).get(URL)
        self.assertEqual(list(result), [FIRST])
        self.assertEqual(result[FIRST]["status"], "ok")
        state = json.loads((self.root / f"{PLAYLIST}.json").read_text())
        self.assertTrue(state["discovery_complete"])

    def test_real_initial_video_and_empty_playlist_are_accepted(self):
        from yt_dlp import YoutubeDL

        for index, contents in enumerate(
            (
                [],
                [
                    {
                        "itemSectionRenderer": {
                            "contents": [
                                {
                                    "playlistVideoListRenderer": {
                                        "contents": [
                                            {
                                                "playlistVideoRenderer": {
                                                    "videoId": FIRST,
                                                    "title": {"simpleText": "First"},
                                                }
                                            }
                                        ]
                                    }
                                }
                            ]
                        }
                    }
                ],
            )
        ):

            def playlist(extractor, url, download, contents=contents):
                tab = {"content": {"sectionListRenderer": {"contents": contents}}}
                return {
                    "_type": "playlist",
                    "entries": extractor.get_info_extractor("YoutubeTab")._entries(
                        tab, PLAYLIST, {}, None, None
                    ),
                }

            with (
                self.subTest(contents=contents),
                patch.object(YoutubeDL, "extract_info", new=playlist),
            ):
                result = self.client(
                    discover=DefaultPlaylistProvider().ids,
                    state_dir=self.root / str(index),
                ).get(URL)
            self.assertEqual(list(result), [] if index == 0 else [FIRST])

    def test_repeated_upstream_continuation_is_not_claimed_complete(self):
        from yt_dlp import YoutubeDL
        from yt_dlp.extractor.youtube import YoutubeTabIE

        def initial_entries(extractor, renderer, continuation_list):
            continuation_list[0] = {"continuation": "REPEATED"}
            yield {"id": FIRST}

        def playlist(extractor, url, download):
            tab = {"content": {"sectionListRenderer": {"contents": []}}}
            return {
                "_type": "playlist",
                "entries": extractor.get_info_extractor("YoutubeTab")._entries(
                    tab, PLAYLIST, {}, None, None
                ),
            }

        payload = {
            "onResponseReceivedActions": [
                {
                    "appendContinuationItemsAction": {
                        "continuationItems": [
                            {"playlistVideoRenderer": {"videoId": SECOND}},
                            {
                                "continuationItemRenderer": {
                                    "continuationEndpoint": {
                                        "continuationCommand": {"token": "REPEATED"}
                                    }
                                }
                            },
                        ]
                    }
                }
            ]
        }
        with (
            patch.object(YoutubeDL, "extract_info", new=playlist),
            patch.object(YoutubeTabIE, "_extract_entries", new=initial_entries),
            patch.object(YoutubeTabIE, "_call_api", return_value=payload),
            self.assertRaises(PlaylistError) as caught,
        ):
            self.client(discover=DefaultPlaylistProvider().ids).get(URL)
        self.assertEqual(caught.exception.status, "provider_error")
        self.assertEqual(self.calls, [])

    def test_default_discovery_requires_validated_completion_evidence(self):
        from yt_dlp import YoutubeDL

        with (
            patch.object(
                YoutubeDL,
                "extract_info",
                return_value={"_type": "playlist", "entries": [{"id": FIRST}]},
            ),
            self.assertRaises(PlaylistError) as caught,
        ):
            self.client(discover=DefaultPlaylistProvider().ids).get(URL)
        self.assertEqual(caught.exception.status, "provider_error")
        self.assertEqual(list(caught.exception.results), [FIRST])
        self.assertEqual(self.calls, [])
        state = json.loads((self.root / f"{PLAYLIST}.json").read_text())
        self.assertFalse(state["discovery_complete"])

    def test_transcript_block_resume_preserves_successful_metadata(self):
        self.failures[("transcript", FIRST)] = ["provider_error"]
        first = self.client().get(URL)
        self.assertEqual(first[FIRST]["metadata_status"], "ok")
        self.failures[("transcript", FIRST)] = ["blocked"]
        with self.assertRaises(PlaylistError) as caught:
            self.client().get(URL)
        blocked = caught.exception.results[FIRST]
        self.assertEqual(blocked["transcript_status"], "blocked")
        self.assertEqual(blocked["metadata_status"], "ok")
        self.assertEqual(blocked["author"], "Publisher")
        saved = json.loads((self.root / f"{PLAYLIST}.json").read_text())["results"][
            FIRST
        ]
        self.assertEqual(saved["metadata_status"], "ok")
        self.assertEqual(saved["description"], "Full introduction")
        self.time.now += 300
        resumed = self.client().get(URL)
        self.assertEqual(resumed[FIRST]["status"], "ok")
        self.assertEqual(self.calls.count(("metadata", FIRST)), 1)

    def test_block_cooldown_applies_to_another_playlist(self):
        self.failures[("transcript", FIRST)] = ["blocked"]
        with self.assertRaises(PlaylistError):
            self.client().get(URL)
        before = len(self.discovery_calls)
        with self.assertRaises(PlaylistError) as caught:
            self.client().get("PLanother0123456789")
        self.assertEqual(caught.exception.status, "blocked")
        self.assertEqual(len(self.discovery_calls), before)

    def test_discovery_http_block_is_not_retried(self):
        from yt_dlp import YoutubeDL

        attempts = []

        def blocked(extractor, url, download):
            attempts.append(url)
            extractor.report_warning("HTTP Error 429: Too Many Requests")
            return {"_type": "playlist", "entries": []}

        with patch.object(YoutubeDL, "extract_info", new=blocked):
            client = YouTubePlaylistClient(
                state_dir=self.root,
                clock=self.time.clock,
                sleep=self.time.sleep,
                uniform=lambda a, b: 20,
            )
            with self.assertRaises(PlaylistError) as caught:
                client.get(URL)
        self.assertEqual(caught.exception.status, "blocked")
        self.assertEqual(attempts, [URL])
        self.assertEqual(self.calls, [])

    def test_bad_checkpoint_schema_is_not_overwritten(self):
        self.client().get(URL)
        path = self.root / f"{PLAYLIST}.json"
        valid = json.loads(path.read_text())
        variants = []
        for key, bad in (
            ("ids", [FIRST, FIRST]),
            ("discovery_complete", "yes"),
            ("results", []),
            ("playlist_id", "PLdifferent012345"),
        ):
            variants.append({**valid, key: bad})
        broken_result = {
            **valid["results"][FIRST],
            "transcript": "",
            "transcript_status": "ok",
        }
        variants.append({**valid, "results": {FIRST: broken_result}})
        for data in variants:
            content = json.dumps(data)
            path.write_text(content)
            before = len(self.calls), len(self.discovery_calls)
            with self.subTest(data=data), self.assertRaises(PlaylistError) as caught:
                self.client().get(URL)
            self.assertEqual(caught.exception.status, "state_error")
            self.assertEqual(path.read_text(), content)
            self.assertEqual((len(self.calls), len(self.discovery_calls)), before)

    def test_default_discovery_rejects_malformed_entries(self):
        from yt_dlp import YoutubeDL

        from src.youtube_playlist import RequestPolicy

        policy = RequestPolicy(
            self.root,
            clock=self.time.clock,
            sleep=self.time.sleep,
            uniform=lambda a, b: 20,
        )
        payloads = [
            None,
            {},
            {"_type": "playlist", "entries": None},
            {"_type": "playlist", "entries": [None]},
            {"_type": "playlist", "entries": [{"id": "bad"}]},
        ]
        for payload in payloads:
            with (
                self.subTest(payload=payload),
                patch.object(YoutubeDL, "extract_info", return_value=payload),
                self.assertRaises(ProviderError) as caught,
            ):
                list(DefaultPlaylistProvider().ids(URL, policy))
            self.assertEqual(caught.exception.status, "provider_error")

    def test_default_discovery_paces_pagination_and_disables_downloads_retries(self):
        from yt_dlp import YoutubeDL

        times = []

        def extract(extractor, url, download):
            self.assertFalse(download)
            self.assertEqual(url, URL)
            self.assertEqual(extractor.params["retries"], 0)
            self.assertEqual(extractor.params["extractor_retries"], 0)
            self.assertEqual(extractor.params["extract_flat"], "in_playlist")

            extractor.urlopen("https://www.youtube.com/")
            tab = {
                "content": {
                    "sectionListRenderer": {
                        "contents": [
                            {
                                "itemSectionRenderer": {
                                    "contents": [
                                        {
                                            "playlistVideoListRenderer": {
                                                "contents": [
                                                    {
                                                        "playlistVideoRenderer": {
                                                            "videoId": FIRST
                                                        }
                                                    },
                                                    {
                                                        "continuationItemRenderer": {
                                                            "continuationEndpoint": {
                                                                "continuationCommand": {
                                                                    "token": "NEXT_PAGE"
                                                                }
                                                            }
                                                        }
                                                    },
                                                ]
                                            }
                                        }
                                    ]
                                }
                            }
                        ]
                    }
                }
            }
            return {
                "_type": "playlist",
                "entries": extractor.get_info_extractor("YoutubeTab")._entries(
                    tab, PLAYLIST, {}, None, None
                ),
            }

        def api(ie, *args, **kwargs):
            ie._downloader.urlopen("https://www.youtube.com/")
            return {
                "onResponseReceivedActions": [
                    {
                        "appendContinuationItemsAction": {
                            "continuationItems": [
                                {"playlistVideoRenderer": {"videoId": SECOND}}
                            ]
                        }
                    }
                ]
            }

        from yt_dlp.extractor.youtube import YoutubeTabIE

        from src.youtube_playlist import RequestPolicy

        policy = RequestPolicy(
            self.root,
            clock=self.time.clock,
            sleep=self.time.sleep,
            uniform=lambda a, b: 20,
        )
        with (
            patch.object(YoutubeDL, "extract_info", new=extract),
            patch.object(YoutubeTabIE, "_call_api", new=api),
            patch.object(
                YoutubeDL,
                "urlopen",
                side_effect=lambda *a, **k: times.append(self.time.now),
            ),
        ):
            result = list(DefaultPlaylistProvider().ids(URL, policy))
        self.assertEqual(result, [FIRST, SECOND])
        self.assertEqual(times, [1000.0, 1020.0])
