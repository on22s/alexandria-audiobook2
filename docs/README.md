# Documentation map

The repository root is kept for the app entry points and the documents people
most often need. Supporting guides and reference material are grouped here.

## Find a document

| If you need… | Go to… |
|---|---|
| Setup, operating, and feature guides | [`guides/`](guides/) |
| Keeping and auditioning prior audio performances | [`guides/TAKE_HISTORY.md`](guides/TAKE_HISTORY.md) |
| Interrupted synthesis working-file cleanup | [`guides/SYNTHESIS_WORKSPACE_RECOVERY.md`](guides/SYNTHESIS_WORKSPACE_RECOVERY.md) |
| A book that will not open after an interrupted save or switch | [`guides/BOOK_SWITCH_RECOVERY.md`](guides/BOOK_SWITCH_RECOVERY.md) (also [中文](guides/BOOK_SWITCH_RECOVERY_CN.md), [日本語](guides/BOOK_SWITCH_RECOVERY_JA.md), [Español](guides/BOOK_SWITCH_RECOVERY_ES.md)) |
| Thunder measurements and inference-stack notes | [`guides/THUNDER_COMPUTE.md`](guides/THUNDER_COMPUTE.md), [`operations/`](operations/) |
| Model and adapter evaluation results | [`results/`](results/), [`../RECIPES.md`](../RECIPES.md), [`../RESULTS_INDEX.md`](../RESULTS_INDEX.md) |
| Project overview and serving instructions | [`wiki/`](wiki/Home.md) |
| Historical handoffs and dated investigations | [`history/`](history/README.md) |
| Audits, benchmark records, and screenshots | [`audits/`](audits/), [`benchmarks/`](benchmarks/raw/README.md), [`screenshots/`](screenshots/) |
| Voice-feature benchmark utility | [`tools/experiments/voice_feature_benchmark.py`](../tools/experiments/voice_feature_benchmark.py) |
| Voice Lab stage scripts | [`tools/voice_lab/`](../tools/voice_lab/) |

## Root documents

- [`../README.md`](../README.md) is the app and project starting point; [`../README_CN.md`](../README_CN.md) is its Chinese edition; [`../README_JA.md`](../README_JA.md) and [`wiki/Home-JA.md`](wiki/Home-JA.md) provide Japanese documentation; [`../README_ES.md`](../README_ES.md) and [`wiki/Home-ES.md`](wiki/Home-ES.md) provide Spanish documentation.
- [`../GOALS.md`](../GOALS.md) records project goals and evidence; [`../RECIPES.md`](../RECIPES.md) records tested settings and results.
- [`../RESULTS_INDEX.md`](../RESULTS_INDEX.md) indexes experiment artifacts; [`../HF_MODEL_GUIDE.md`](../HF_MODEL_GUIDE.md) explains the public model releases.
- [`../.github/CONTRIBUTING.md`](../.github/CONTRIBUTING.md) covers contributions. `CLAUDE.md` contains repository-agent workflow rules.

Pinokio launcher files remain at the root because Pinokio expects them there.

Task guides are available in **Workspace** under **What would you like to finish?** inside the app. They cover first-book generation, character repair, dataset preparation, and export, with explicit navigation and listening checkpoints. Guide content lives in `app/static/js/app-guides.js`.
