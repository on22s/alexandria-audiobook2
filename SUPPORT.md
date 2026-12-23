# Support

This guide explains where to ask questions, report bugs, suggest features, and report security issues for Alexandria Audiobook2.

## Ask a question

Check these resources before opening an issue:

- [Troubleshooting Wiki](https://github.com/on22s/alexandria-audiobook2/wiki/Troubleshooting) for common setup, GPU, and runtime fixes.
- [First Launch guide](README.md#first-launch-what-to-expect) for initial setup, model downloads, VRAM needs, and LLM server tips.
- [Documentation map](docs/README.md) for user guides, recovery notes, operations notes, and experiment indexes.
- [Q&A Discussions](https://github.com/on22s/alexandria-audiobook2/discussions/categories/q-a) for usage, hardware, model, or workflow questions.
- [Show and Tell](https://github.com/on22s/alexandria-audiobook2/discussions/categories/show-and-tell) to share finished audiobooks, voice setups, and tips.

## Report a bug

Search [existing issues](https://github.com/on22s/alexandria-audiobook2/issues) first to avoid duplicates.
If the problem is new, open a [Bug Report](https://github.com/on22s/alexandria-audiobook2/issues/new?template=bug_report.yml).

Include these details so the issue can be reproduced:

- Operating system, GPU model, and VRAM.
- TTS mode (**Local Model (built in)**, **External Server**, or **Apple MLX (experimental, Apple Silicon)**) and voice type if relevant.
- Model or backend name used for LLM annotation and speech generation.
- Clear steps to reproduce the problem and the observed behavior.
- Redacted diagnostics from **Setup > Speech engine > Refresh report**. Review the JSON preview before downloading or sharing it. Nothing uploads automatically.

Do not post raw exception chains, copyrighted book text, private prompts, generated audio, API keys, private endpoints, or local filesystem paths.
Keep Pinokio Get Help logs and full session logs private unless you review and redact them first.

## Suggest a feature

Search [existing issues](https://github.com/on22s/alexandria-audiobook2/issues) first to see if someone already suggested it.
Open a [Feature Request](https://github.com/on22s/alexandria-audiobook2/issues/new?template=feature_request.yml) with the problem you want to solve and any workarounds you tried.
For early ideas or open-ended design feedback, start a topic in [GitHub Discussions](https://github.com/on22s/alexandria-audiobook2/discussions).

## Report a security vulnerability

Do not report security vulnerabilities in public issues, pull requests, or discussions.
Follow [SECURITY.md](SECURITY.md) to submit a private report through GitHub Security Advisories.

## Contributing and community standards

Read [Contributing](.github/CONTRIBUTING.md) before submitting a pull request.
Participation in this repository follows [Code of Conduct](CODE_OF_CONDUCT.md).
