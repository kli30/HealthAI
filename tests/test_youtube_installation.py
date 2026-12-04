"""Installation and CLI regressions for PR #5's missing metadata dependency."""

import builtins
import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from email.parser import Parser
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from packaging.requirements import Requirement

from src.youtube_text import DefaultYouTubeProvider, main


class InstallationTests(unittest.TestCase):
    def test_default_wheel_install_requires_both_youtube_providers(self):
        # Catch shipping captions/metadata only behind an extra: ordinary installs
        # must resolve both providers, not just the explicitly requested extra.
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as output:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "hatchling",
                    "build",
                    "-t",
                    "wheel",
                    "-d",
                    output,
                ],
                cwd=root,
                check=True,
                capture_output=True,
                text=True,
            )
            wheel = next(Path(output).glob("*.whl"))
            with ZipFile(wheel) as archive:
                metadata_path = next(
                    name
                    for name in archive.namelist()
                    if name.endswith(".dist-info/METADATA")
                )
                metadata = Parser().parsestr(archive.read(metadata_path).decode())
        requirements = [
            Requirement(value) for value in metadata.get_all("Requires-Dist", [])
        ]
        default_dependencies = {
            requirement.name
            for requirement in requirements
            if requirement.marker is None or requirement.marker.evaluate({"extra": ""})
        }
        self.assertTrue(
            {"youtube-transcript-api", "yt-dlp"} <= default_dependencies,
            f"Default installation omits YouTube providers: {default_dependencies}",
        )

    def test_cli_missing_metadata_dependency_preserves_json_and_shows_repair(self):
        original_import = builtins.__import__

        def without_metadata(name, *args, **kwargs):
            if name == "yt_dlp":
                raise ImportError("Not installed")
            return original_import(name, *args, **kwargs)

        output, errors = io.StringIO(), io.StringIO()
        with (
            patch("builtins.__import__", side_effect=without_metadata),
            patch.object(DefaultYouTubeProvider, "transcript", return_value="Captions"),
            patch("sys.argv", ["youtube_text", "https://youtu.be/AStzN-cG19g"]),
            redirect_stdout(output),
            redirect_stderr(errors),
        ):
            exit_code = main()
        result = json.loads(output.getvalue())
        self.assertEqual(exit_code, 1)
        self.assertEqual(result["transcript"], "Captions")
        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["metadata_status"], "dependency_missing")
        self.assertIn("yt-dlp", errors.getvalue())
        self.assertIn("uv sync", errors.getvalue())
        self.assertIn("python -m pip install", errors.getvalue())

    def test_successful_cli_has_no_dependency_warning(self):
        output, errors = io.StringIO(), io.StringIO()
        with (
            patch.object(DefaultYouTubeProvider, "transcript", return_value="Captions"),
            patch.object(
                DefaultYouTubeProvider,
                "metadata",
                return_value={
                    "author": "Publisher",
                    "title": "Title",
                    "description": "Introduction\n0:00 Chapter\nhttps://example.com",
                    "keywords": ["health"],
                },
            ),
            patch("sys.argv", ["youtube_text", "https://youtu.be/AStzN-cG19g"]),
            redirect_stdout(output),
            redirect_stderr(errors),
        ):
            self.assertEqual(main(), 0)
        result = json.loads(output.getvalue())
        self.assertEqual(result["author"], "Publisher")
        self.assertEqual(result["title"], "Title")
        self.assertEqual(
            result["description"], "Introduction\n0:00 Chapter\nhttps://example.com"
        )
        self.assertEqual(result["keywords"], ["health"])
        self.assertEqual(result["metadata_status"], "ok")
        self.assertEqual(errors.getvalue(), "")
