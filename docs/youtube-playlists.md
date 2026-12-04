# YouTube playlist batches (issue #6)

The batch API returns `{video_id: result}` with the same per-video fields as the
single-video client. It processes one stage at a time, with no worker threads or
media downloads, using the same two installed YouTube dependencies.

## Run

From the repository root, activate your Python environment containing
`youtube-transcript-api` and `yt-dlp` (or use `uv run python` after `uv sync`):

```bash
python -m src.youtube_playlist \
  'https://www.youtube.com/playlist?list=YOUR_PLAYLIST_ID' \
  --state-dir /path/to/shared-youtube-state > video-texts.json
```

`YOUR_PLAYLIST_ID` is a placeholder, not a verified live playlist. Public playlist
URLs (`/playlist?list=...` or `/watch?...&list=...`) and IDs with `PL`, `UU`, `FL`,
`OL` prefixes are supported, plus `LL` (usually requires login and can fail;
this client does not authenticate). Input is validated and canonicalized before
providers run. Duplicate video IDs produce one dictionary entry, in first-seen
order. Invalid or malformed provider entries fail explicitly, not silently.
Raw selected-tab and continuation structures are validated before yt-dlp can
skip entries. Normal iterator exhaustion is accepted only after all validated
raw video IDs were yielded and all discovered continuation tokens were consumed;
cycles, incomplete pages, unknown renderers and discarded entries fail closed.
This uses an instance-local registered extractor subclass with two upstream-private
parser overrides, covered by real-parser positive and negative fixtures. A new
YouTube layout may return `provider_error` until support is updated; it is never
silently treated as an empty or complete playlist.

```python
from src.youtube_playlist import PlaylistError, YouTubePlaylistClient

client = YouTubePlaylistClient(state_dir='/path/to/shared-youtube-state')
try:
    results = client.get('https://www.youtube.com/playlist?list=YOUR_PLAYLIST_ID')
except PlaylistError as error:
    results = error.results  # partial results, including discovered pending IDs
    print(error.status)      # e.g. blocked, transient_error, invalid_url, busy
```

## Request discipline and blocking

- Each outbound provider request dispatch is spaced by randomized **15–30
  seconds** using hooks at the transcript HTTP-session and yt-dlp `urlopen`
  boundaries. This includes playlist pagination and provider-internal request
  calls, not just pauses between videos. Library-handled redirects are not
  separately scheduled. Per-request/socket timeouts remain 10 seconds; the batch
  can take a long time and has no total wall-clock deadline.
- Transient timeouts/connection failures/recognized server errors get at most
  **two retries after the first attempt**, per stage per invocation, with
  **60/120-second** backoff. Failed discovery uses the same budget and restarts
  enumeration while deduplicating previously discovered IDs. Provider-internal
  retries are disabled. No retry for confirmed absence, unavailable content,
  missing packages, or unclassified provider errors.
- A recognized block/403/429/bot challenge **ends the run immediately**. No retry
  of the blocked operation. A persisted **minimum five-minute cooldown** applies
  across playlists sharing the state directory. A new run during cooldown stops
  without making network calls or sleeping through the cooldown automatically.
  Successful cached stages remain available; pending entries are `not_requested`.
- No traffic disguise, browser simulation, proxy rotation, cookie harvesting,
  login, or block bypass is configured. Random pacing limits load; it does **not**
  guarantee that YouTube will permit access or avoid blocking. [YouTube's terms](https://www.youtube.com/static?template=terms)
  restrict automated access without permission; sequential requests are not proof
  of permission. Use only where authorized and stop if access is restricted.

## Resume, concurrency and state

- Default state directory: `$XDG_CACHE_HOME/healthai/youtube`, or
  `~/.cache/healthai/youtube`. One `access.json` stores request timing/cooldown; one
  `<playlist_id>.json` stores discovered IDs, discovery completion and partial
  per-stage successes. Atomic writes and owner-only newly created state files
  avoid partial JSON exposure. Public video text is saved in **local plaintext**;
  protect the directory and avoid putting it in source control.
- Re-run the same command with the **same state directory** to resume. Successful
  captions and metadata are reused independently, including after interruption
  between stages. Confirmed `no_transcript`/`unavailable` stages are reused too.
  Other failures can be retried on a later explicit invocation, still respecting
  saved pacing/backoff/cooldown. Do not run retry loops.
- A completed checkpoint is a **snapshot**, not a fresh playlist listing. To
  deliberately refresh it, remove only that playlist's checkpoint while no run
  is active; preserve `access.json` so request history/cooldown still applies.
  Corrupt/unsupported state fails closed as `state_error` and is not overwritten.
- An exclusive `batch.lock` prevents concurrent batches sharing this directory
  (including competing threads/processes). Callers using another state directory,
  the single-video CLI, or another machine are **not coordinated**. Share one
  directory for all batch callers on this host. After a hard crash, verify no
  process is still running before manually removing a stale `batch.lock`; never
  delete the timing ledger to bypass cooldown.
- If discovery fails after some pages, it remains incomplete and no video stages
  are started; discovered IDs are returned as pending in `PlaylistError.results`.
  After a video-stage block, already completed results are retained and the rest
  remain pending. Private/deleted videos can return `unavailable` without stopping
  otherwise healthy processing.
- Known non-blocking limitation: if writing the shared timing ledger fails, the
  batch stops before sending the next request, but its error may contain an empty
  partial-result mapping. Already committed video/stage data remains in the
  per-playlist checkpoint. Preserve that checkpoint when diagnosing storage errors.

## Output and verification

The CLI writes only the result dictionary as JSON to stdout and diagnostics to
stderr. Exit codes: **0** for all-success (including an empty valid playlist),
**1** for incomplete/failed discovery, blocking, state/lock errors, or any per-video
failure; **2** for argument errors. No live playlist crawl is used in the tests.

Offline checks (install build/test tools from README first):

```bash
python -m pytest --capture=sys -q
ruff check src/youtube_text.py src/youtube_playlist*.py tests
ruff format --check src/youtube_text.py src/youtube_playlist*.py tests
mypy --explicit-package-bases --follow-untyped-imports src/youtube_text.py src/youtube_playlist*.py tests
```
