# Security policy

## Supported versions

Alexandria Audiobook2 ships from the rolling `main` branch. There are no maintained versioned release branches or backports.

| Branch | Supported |
| --- | --- |
| `main` | Yes |
| Earlier tags (`v0.1` through `v1.5`) | No |

## Reporting a vulnerability

Do not report security vulnerabilities in public issues, pull requests, or discussions.

Use GitHub Security Advisories to report a vulnerability privately:

[https://github.com/on22s/alexandria-audiobook2/security/advisories/new](https://github.com/on22s/alexandria-audiobook2/security/advisories/new)

Include in your report:

- The affected component, route, or file path and the commit SHA you tested.
- A minimal reproduction using synthetic or public-domain input.
- The security impact you observed and any suggested fix.

Do not include copyrighted book text, private prompts, generated audio, API keys, private endpoints, or local filesystem paths.

If the private advisory button is not available yet, open a minimal public issue that asks the maintainer to turn on Private Vulnerability Reporting, with no exploit details or private data.

## Response expectations

This project is maintained on a best-effort basis. The maintainer responds through the advisory thread once triage starts. Please allow time for investigation and a fix before disclosing details publicly.

## Scope

In scope:

- HTTP request validation and access controls in `app/app.py` and `app/request_origin.py` (optional Basic Auth, Host validation for DNS rebinding, Origin and Referer checks for cross-site requests, and baseline security headers).
- Handling of untrusted EPUB, TXT, MD, DOCX, and audio uploads in `app/routers/*.py` and `app/utils.py`, including path traversal, symlink escapes, archive expansion, and filename sanitization via `secure_filename`.
- Leaks of API keys, private endpoints, local filesystem paths, or book text into logs, error responses, or support reports.
- Command injection or unsafe deserialization in the app backend and `tools/voice_lab/` scripts.
- Vulnerabilities in pinned runtime dependencies in `app/requirements.txt` and `app/constraints-fastapi.txt`.

Outside the default trust boundary:

- Running the app on a LAN or public interface without setting `ALEXANDRIA_AUTH_PASSWORD`. By default, `app/app.py` binds to `127.0.0.1` (`ALEXANDRIA_HOST`). `Dockerfile` sets `ALEXANDRIA_HOST=0.0.0.0` for container forwarding, while `docker-compose.yml` publishes `127.0.0.1:4200:4200`. If you publish the port beyond loopback, set `ALEXANDRIA_AUTH_PASSWORD` and configure `ALEXANDRIA_ALLOWED_HOSTS` / `CORS_ORIGINS` / `ALEXANDRIA_ALLOWED_ORIGINS`.
- Other local processes running as the same OS user, or other apps served under `*.localhost` (as noted in `app/request_origin.py`).
- Malicious third-party LLM servers, Gradio TTS endpoints, or model weights that a user chooses to configure or load.
- Optional third-party services such as ngrok tunnels when using Google Colab.

## Existing security controls

- Default loopback bind (`ALEXANDRIA_HOST=127.0.0.1`) in `app/app.py` and loopback port mapping in `docker-compose.yml`.
- Optional HTTP Basic Auth via `ALEXANDRIA_AUTH_USERNAME` and `ALEXANDRIA_AUTH_PASSWORD`.
- Host and Origin/Referer middleware in `app/request_origin.py` (added to fix `GHSA-vp9p-437w-q5x9`).
- Baseline response headers (`X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, and `Content-Security-Policy-Report-Only`).
- `env:NAME` indirection so LLM API keys do not need to be stored in `config.json`.
- Automated CI security lint (`bandit` in `.github/workflows/bandit.yml`) and weekly dependency auditing (`pip-audit` in `.github/workflows/pip-audit.yml`).
