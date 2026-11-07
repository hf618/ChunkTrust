# Reproducibility status

This release separates code availability, installation checks, inference tests,
and reproduction of reported numbers. A source export is not a fresh benchmark
rerun. Fast-WAM is outside this release.

## Manuscript result reference

`results/paper_tables.json` records the manuscript's printed aggregate values,
with table/page references and the SHA-256 of the source PDF.
`results/paper_summary.json` is the corresponding compact export. Run
`python scripts/summarize_results.py` to regenerate it.

| Cohort | Manuscript values (%) | Reference |
|---|---|---|
| RoboTwin 50 tasks, pi0.5, Base / AHS | 56.70 / 63.50 | Table 1; full breakdown Table 8 |
| RoboCasa 24 tasks, pi0.5, Base / AHS | 40.08 / 42.50 | Table 1; full breakdown Table 10 |
| QHA held-out, AHS / QHA-only / AHS+QHA | 40.00 / 39.50 / 42.75 | Tables 2B and 7 |
| RTC pi0.5 Hard and Easy | Per-method success and cost references | Tables 13–15 |

These files are labeled `paper_reported_aggregate`. They contain table-level
references, not episode outcome records or evidence of a fresh benchmark rerun.
Printed precision is retained. Table 12's local QHA runtime profile is a separate
cohort from Table 2B/7 success rates and is exported separately.

To analyze separately recorded episodes, run
`python scripts/summarize_results.py --episodes /path/to/episodes.csv`.
That path computes the supplied outcomes and marks its output `episode_recomputed`.
See the [result catalog](../results/README.md) for scope and source metadata.

Table 2A's eight-task QHA result-to-checkpoint association is not established by
this aggregate reference. The published step-5000 heads and the identified
six-task step-10000 head retain their documented checkpoint scope.

## Protocol preservation

- Keep prediction horizon H separate from execution budget K. Expected-round
  selection can produce integer horizons between sparse anchors.
- Fourier analysis runs along the action sequence at each denoising step, with
  the configured full prediction length used for zero padding.
- Episode memory is reset between episodes. Resume includes both Beta state and
  random-generator state. Executed history contains only targets actually sent.
  The historical device bridge records policy prefixes instead; see the
  preserved differences in the [real-robot guide](real_robot.md).
- Keep QHA training targets, sparse/dense evidence, candidate basis, temperature,
  prior strength and checkpoint tied to each cohort.
- Held-out base policies remain task-specific. Only QHA is task-held-out.
- The manuscript full-suite RoboTwin cohort includes strict paired and documented
  fallback sources. It is not entirely paired; preserve this distinction in new-run metadata.
- RTC uses the controlled clock and first legal waypoint boundary. The fixed
  comparator is K=40, H=50, with AHS anchors 10/20/30/40 and no QHA. Earlier K20
  fixed controls are excluded. Historical AHS storage labels are not execution K.
- Latency summaries include all outcomes. Wait percentage is total idle physics
  time divided by total physics time; observation age is averaged per episode, then equally over episodes and tasks, as specified in Appendix D.2.

## Tests and their limits

`pytest` compares the portable selector against AST-extracted original numerical
methods for both PI backends, checks FFT invariance after suffix expiration,
checks QHA fusion against the original, and exercises episode reset and JSON
state restoration. The simple example uses synthetic inputs and is not a result.

The CPU QHA smoke checks three optimization steps on synthetic frozen features
and a parameter roundtrip. It does not establish full-policy training or a
simulator rollout. Existing experimental validation reports are historical;
new release validation is recorded separately in `docs/verification.json`.

The located robot-workstation source is now exported as pinned RoboDriver and
AgileX OpenPI overlays. CPU tests cover device mapping, clipping/gating,
historical selector arithmetic, trace serialization and preparation without
opening hardware or loading checkpoints. Only fixed-prefix and synchronous AHS
rollouts are included; the source export adds no asynchronous device protocol.
This source recovery does not establish a new robot run or resolve missing
calibration and full process-score records.

A separate real-checkpoint smoke passed two predictions and one RoboTwin
Place Bread Basket Easy episode (seed 100005). This validates the prepared source
checkout against existing installed dependencies; it is not a fresh dependency
installation or a success-rate estimate.
