# Changelog

## 0.1.4 (2026-12-22)
Corrections after peer review (SoftwareX, November 2026). Severities of existing findings are unchanged;
exit codes change only where a requested check did not run, as described below.
- Lineage (A10): value frequencies are counted over the whole searched corpus in a first pass. Before,
  they were counted per chunk while the bound used the corpus size, so the decision depended on chunk
  size and row order (identical tables gave 100 % containment at chunk 1,000 and 0 % at chunk 100).
  Reports record `chunk` and `value_frequencies`. An iterable of chunks is read twice, so it is
  materialised. The one-candidate-per-band-hash limit within a chunk is documented.
- Audit: every report records, per unit, whether its check was performed, unsupported or not comparable
  (`results.checks`). A unit named with `--units`, capture under `--cross-capture`, and lineage
  containment are required; if one cannot be checked, an ERROR `check-not-performed` is raised (audit,
  sensitivity) or the check is marked not comparable (lineage). Default units that cannot be supported
  get an INFO `unit-not-checked`.
- Gate: validates a report (tool, schema version, command, input digests, results, check record,
  well-formed findings) before evaluating it, and fails when a required check was not performed unless
  `--allow-incomplete` is given. Commands with `--fail-on` apply the same rule. Reports written before
  0.1.4 lack the check record and are rejected (exit 3).
- Audit of an existing split: the supplied split is checked against the validity rules
  (`results.split_validity`, ERROR `invalid-split`); `--open-set` reports unseen test classes as WARN.
  Supplied indices must be integer positions in range without repeats. Unit validity rows are labelled
  as referring to newly generated splits. Rules documented in docs/validity_rules.md.
- Sensitivity: the unit's training set and `C_train` now have identical class counts. Where the
  row-random pool is short of a class, the unit's rows of that class are subsampled (reported as
  `unit_rows_dropped`, INFO `control-reduced-training`); where it lacks a class, the fold has no control
  (WARN `control-infeasible`). Before, the control was silently smaller (90 against 80 rows in one case).
  Fold rows record `n_train_before_match`, `n_control_train` and `control_by_class`. F and the controls
  may change slightly in folds where rows were dropped.
- Sensitivity checkpoints begin with a run specification (input digest, column mapping, features,
  settings, version) and every fold stores the model's identity; a resume with any difference stops
  with an error. Resumed reports keep their test-composition rows. A partial last line left by an
  interrupted write is dropped; a corrupt earlier line stops the run. Checkpoints from earlier versions
  are rejected.
- Markdown reports show single-record results such as `split_validity`.
- Reports record preprocessing (`config.preprocessing`): the profile, the effective value of every
  profile option including defaults (`defaults_used`), each transform applied, the column mapping, the
  feature list and the columns left out (roles, excluded, non-numeric). Input records carry two digests:
  `sha256` of the analysed table after preprocessing and `source_sha256` of the table before it.
  Unknown profile options are rejected. `fix_time=True`, the CIC-IDS2017 default, is recorded like any
  other option; the profile description no longer calls transforms opt-in.

## 0.1.3 (2026-10-29; tag v0.1.3, archived at doi:10.5281/zenodo.23762930)
- Lineage reports, for each direction, the containment found by the other matcher (`other_matcher`:
  `frozen` when the primary matcher is `a10`, and the reverse). Findings, severities and therefore `gate`
  still use the primary matcher only (A10 by default). CLI: `--single-matcher` turns this off.
- Lineage reports a within-corpus baseline for each direction (`baseline`): the containment of a random half
  of the searched-from corpus in its other half, on the same aligned columns and with the same matcher.
  It is printed next to the containment in the finding message. Reason: corpora built with the same flow
  extractor can share many near-identical short flows without sharing rows; containment near the baseline
  is weak evidence of reuse. CLI: `--no-baseline` turns this off. Both additions multiply the run time.
- Sensitivity fold rows record `n_test_groups` and `ci_few_groups`; levels whose group-bootstrap intervals
  rest on fewer than 10 test groups (for example leave-one-capture-out folds) get an INFO finding
  `interval-few-groups`.
- No change to matching, containment, severities or exit codes of earlier versions (tested).

## 0.1.2 (development version, not released)
- Bug fix: `metrics.wilson` now returns exactly 0 as the lower bound when k = 0 and exactly 1 as the
  upper bound when k = n. Before, floating-point rounding could return a tiny positive lower bound
  (about 2e-19 for n = 1000 or 1200), so an interval did not contain a true share of 0. Containment
  values, matches, severities and exit codes are unchanged; only reported interval limits at the
  edges change.

## 0.1.1 (development version, not released)
- Lineage: new default matcher `a10`. A candidate row pair is accepted only if the values on which it
  agrees carry at least log2(n_B) + `info_margin` bits (default 20) of self-information, estimated from
  value frequencies in the other corpus; seed pairs for column refinement must pass the same bound.
  Reason: on real OpenFlow corpora that share no rows, 0.1.0 reported containment of 0.014-0.448
  through chance agreement on low-information values (labels, a few host addresses, zero counters).
  This change was made after those results were seen (post hoc); 0.1.0 failed its pre-specified
  negative-control criterion.
- `matcher="frozen"` (CLI `--matcher frozen`) reproduces the 0.1.0 matcher exactly.
- Reports record `matcher`, `info_margin` and, per direction, `rejected_low_info`.
- New `lineage_matches()` returns the row-level result for one direction.

## 0.1.0 (development version, not released)
- Unit extractors (row, duplicate, 5-tuple, host pair, session, capture), stratified group splits with validity checks.
- Split-overlap audit, unit-validity audit, capture checks; JSON/Markdown reports; CLI with gate exit codes.
- Sensitivity curves with training- and test-composition controls and group-bootstrap intervals.
- Cross-corpus lineage detection under schema changes; flow-key/time join.
- Synthetic injection benchmark and cross-tool comparison harness.
