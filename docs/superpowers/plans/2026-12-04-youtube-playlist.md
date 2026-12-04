# YouTube Playlist Batch Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox syntax for tracking.

**Goal:** Implement issue #6 with conservative request scheduling and resumable sequential extraction.

**Architecture:** A batch client wraps the existing single-video provider and orchestrator. A shared on-disk request ledger and exclusive run lock make pacing/cooldown survive process restarts; per-playlist checkpoints preserve partial successes. Actual HTTP requests are paced through optional backward-compatible provider hooks.

**Tech Stack:** Python >=3.10, existing yt-dlp and youtube-transcript-api, stdlib persistence/locking, offline unittest/pytest, Ruff, mypy.

**Spec:** `docs/superpowers/specs/2026-12-04-youtube-playlist-design.md`

## Global Constraints
- Separate branch from latest `dev`; PR targets `dev`; no merge.
- Dictionary keyed by unique IDs, same per-video fields as #4.
- Sequential requests; 15–30 seconds randomized default request spacing.
- Maximum two retries of transient failures only; 60/120 second backoff.
- Stop on block, persist at least 300-second cooldown, retain partial successes.
- No live playlist requests, evasion, media downloads, credentials, or paid services.

## Review Focus
- Lazy pagination failing after some IDs must not mark discovery complete (Task 2).
- A resumed failed metadata stage must not re-fetch successful captions (Task 2).
- Crashes, corrupt state, and competing processes must fail closed (Task 1/2).
- A provider's internal HTTP call must not bypass pacing (Task 1).
- Invalid/unavailable entries and duplicate IDs must not produce false all-success output (Task 2).

### Task 1: Request-level safety primitives
**Files:** modify `src/youtube_text.py`; create `src/youtube_playlist.py`, `tests/test_youtube_playlist.py`.
**Interfaces:** optional `DefaultYouTubeProvider(before_request: Callable[[], None] | None = None)`; batch policy with `before_request()`, persistent cooldown and backoff; an exclusive run-lock context manager.
- [ ] Write failing tests for pacing real transcript Session requests and yt-dlp urlopen boundaries; saved scheduling/cooldown, retry caps and exclusive locking.
- [ ] Run `python -m pytest tests/test_youtube_playlist.py -q`; observe failures for missing behavior.
- [ ] Implement minimum hook and safety primitives; write atomic JSON with fail-closed validation.
- [ ] Run new tests plus existing suite; run lint/types and commit.

### Task 2: Playlist orchestration, CLI and delivery
**Files:** extend `src/youtube_playlist.py`, `tests/test_youtube_playlist.py`; update `README.md`, `.github/workflows/youtube-text.yml`.
**Interfaces:** `normalize_playlist(playlist: object) -> tuple[str, str] | None`; `YouTubePlaylistClient.get(playlist: str) -> dict[str, dict[str, Any]]`; `PlaylistError(status, results)`; `python -m src.youtube_playlist PLAYLIST --state-dir PATH`.
- [ ] Add failing tests for URL/ID validation, discovery success/empty/duplicate/malformed/lazy pagination failure; bounded transient retries; stop on block with unrequested entries; restart/resume including successful stage reuse; corrupt checkpoint; CLI JSON/status.
- [ ] Run targeted tests and verify RED before implementing each behavior.
- [ ] Implement flat metadata-only playlist discovery and resumable sequential per-video orchestration. Preserve explicit partial/error statuses. No automatic continuation after block.
- [ ] Document API, CLI, state privacy, stale locks, timing/retry semantics, and limitations; extend CI path and quality-gate commands to batch module.
- [ ] Run full `python -m pytest --capture=sys -q`, unittest discovery, Ruff lint/format, mypy, `uv lock --check`, and `git diff --check`; commit and push only this feature branch.
- [ ] Create/read back PR, wait for CI, dispatch independent full-diff review, fix Critical/Major findings with regression tests and repeat review as repository instructions require. Post verified review/test summary and notify Kevin with link.
