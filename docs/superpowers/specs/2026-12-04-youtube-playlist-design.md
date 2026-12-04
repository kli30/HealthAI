# Issue #6: conservative YouTube playlist text batches

## Intent and scope
Return a dictionary keyed by unique video ID, with the same per-video fields as issue #4, from a public YouTube playlist URL or playlist ID. Kevin authorized proceeding with the conservative design. No guarantee against YouTube blocking is possible. Terms restrict automated access without permission; pacing is load control, not human impersonation or authorization.

## Approach
Reuse `YouTubeTextClient` and its default provider. Add a separate batch module and CLI, serial playlist discovery and extraction, request-level randomized pacing, no simultaneous runs sharing the state directory, and atomic resumable state. Rejected alternatives: concurrency increases load; a paid/API-key service adds an unrequested dependency and does not replace caption retrieval; disguising traffic or bypassing blocks is out of scope.

## Interfaces and outcomes
`YouTubePlaylistClient.get(playlist: str) -> dict[str, dict[str, Any]]` returns one entry per unique discovered video ID. Invalid input and failed/incomplete discovery raise a classified `PlaylistError` carrying partial results. A blocked per-video stage stops the batch immediately; discovered but unattempted entries have explicit `not_requested` statuses. CLI prints only the result dictionary on stdout, diagnostics on stderr, and exits nonzero for incomplete/failed batches.

## Safety and persistence
- No threads, downloads, cookies, proxies, browser simulation, or block evasion.
- Pace actual outbound requests, including provider-internal calls and playlist pagination: randomized 15–30 second minimum spacing by default.
- At most two retries after the first attempt for transient failures only, with 60/120 second exponential backoff. Actual blocks never retry in the same run.
- Persist next permitted request time and a minimum five-minute cooldown for blocks. A later process must honor the saved cooldown without sleeping through it to continue automatically.
- One exclusive lock for a state directory; concurrent callers fail closed. Crashed-process stale lock recovery is manual and documented.
- Per-playlist checkpoint stores unique IDs, discovery completion and per-video results. Reuse successful captions/metadata independently. Resume must not fabricate completion, overwrite a corrupt checkpoint, or silently discard failures.
- Default state directory is the user's cache directory; CLI can override it. State includes public video text and must be described as local plaintext.

## Verification
Offline tests with injectable time/sleep/random and mocked HTTP/provider boundaries cover strict URL validation, empty/duplicate/malformed playlist entries, pagination failure, transient retry budgets, genuine blocking, persistent cooldown, restart/resume, partial stage preservation, exclusive locking, corrupt state, and JSON CLI behavior. Real provider HTTP hooks must be exercised offline. No live playlist crawl during development. Existing single-video behavior remains compatible; CI covers Python 3.10 and 3.13, lint, formatting, types, lockfile consistency. PR targets `dev`, with independent review after CI and no merge without explicit approval.
