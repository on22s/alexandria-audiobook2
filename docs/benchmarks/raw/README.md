# Raw benchmark reports

- [CPU speaker-window experiments, 2026-10-22](cpu-speaker-windows-20261022/README.md):
  384 controlled ECAPA measurements, frozen calibration/test protocols, and
  both failed pilot decisions, with an offline evidence checker.
- [#1434 finished-take verifier, 2026-10-24](speech-verification-1434-20261024/README.md):
  334 cases (190 real controls, 144 designed PCM faults) through the unchanged
  verifier: no control render rejected, long head/tail cuts always noticed, mid-line repeats missed
  18 of 32 times.

The July script generation and review reports retain case counts only. Their
private source rows are outside this repository. Reproducing those historical
measurements requires the original local inputs.

Naming: `<stage>_<target>_<date>[_<variant>].json`. `_original` is the run a
`../../guides/THUNDER_COMPUTE.md` table row currently cites; `_rerun` is a later
validation pass (e.g. after the 2026-07-18 harness/environment fixes);
`_unused-attempt` is a discarded run kept for completeness, not cited
anywhere.

Do not archive private source rows. Once a stage's report is folded into
`../../guides/THUNDER_COMPUTE.md`, copy it here before the scratch `reports/benchmarks/`
copy can be removed. Only 2 of the campaign's 13 stages had their original
reports preserved before this convention started (2026-07-18) - the other 11
need to be re-run and archived here properly, rather than reconstructed from
the doc's prose after the fact.
