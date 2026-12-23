# Changelog

All notable changes to Alexandria Audiobook2 are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
This repository currently ships from the rolling `main` branch and has no published GitHub Releases yet.
Earlier tags (`v0.1` through `v1.5`) come from pre-rewrite history rather than GitHub Releases on this repository.

## [Unreleased]

### Added

- Three-pass script generation (split, attribute, instruct) with per-pass sizing, checkpoints, pause, and resume.
- Measured attribution prompt presets in Setup (`default`, `michel`, `michel2`, `michel2_full`, `michel2_shot`, and `michel2_spoken`) plus opt-in labels-only review.
- Local and remote LLM profiles with `env:NAME` API keys, failover, reasoning-effort controls, a manual file transport, and independent GPU-placement locking.
- Per-speaker identity anchors, style change points, series casts, nickname discovery, clone-reference rights metadata, and drift checks.
- Voice Lab pipeline (Preparer, deduplication, batch LoRA training, profiling, and naming) and blind adapter evaluation with promote/rollback receipts.
- Export formats covering 128 kbps MP3, chapter export with filename templates, multi-track Audacity packages, chaptered M4B, and EPUB read-along.
- External Voice Design preview and capability reporting (`#3381`), and per-line delivery forwarding for supported external clone voices (`#3394`).
- PC-98 Light and PC-98 Dark UI themes (`#3527`).
- Step 1 options for `SYSTEM` labels (`#3249`), per-book bracket roles (`#3106`, `#3405`), and treating quoted thought and mimicry as speech (`#3465`).
- Automated quality checks: Ruff (`#3124`), `pip-audit` (`#3283`), Bandit reason enforcement (`#3282`), sandboxed Schemathesis route fuzzing (`#3431`), changed-lines mutation testing (`#3436`), HypoFuzz (`#3511`), and the Vale prose check (`#3453`, `#3479`).

### Changed

- Consolidated EPUB import, alignment, read-along, and export text extraction and member-name validation (`#3187`).
- Updated script progress reporting to show standard finish reasons and count only accepted work (`#3388`).
- Refined `RECIPES.md` table formatting and Vale prose compliance (`#3574`), and documented repository label audit rules (`#3569`).

### Fixed

- Fixed external TTS clone delivery defaults, response byte limits, local staging error mapping, and preview language handling (`#3571`).
- Fixed Auto quote-gate handling for multi-paragraph document leads (`#3566`).
- Fixed small UI option localization, chunk-refresh pinning, JS bracing, and focus audit gaps (`#3561`).
- Kept Editor readings on repeated lines and surfaced lost pronunciation rules (`#3329`).
- Improved CJK quote handling, HTML context parsing, and Japanese naming hints (`#3108`, `#3148`).

### Security

- Added Host and Origin/Referer middleware in `app/request_origin.py` to block DNS-rebinding and cross-site requests (`GHSA-vp9p-437w-q5x9`).
- Kept optional HTTP Basic Auth (`ALEXANDRIA_AUTH_PASSWORD`), default loopback binding (`ALEXANDRIA_HOST=127.0.0.1`), and baseline security headers (`X-Content-Type-Options`, `Referrer-Policy`, and report-only CSP).
- Updated Pillow to 13.0.0 (Python 3.10 keeps 12.3.0) and DOMPurify to 3.5.2. The installers no longer add `gradio` and `orjson`, which the app does not use, and an update removes them.
- Removed casting and EPUB read-aloud path leaks from error messages and aligned export admission faults (`#3557`).
