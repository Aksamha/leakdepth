# Split validity rules

leakdepth judges a train/test split **valid** when all of the following hold
(`leakdepth.split.check_validity`):

| Rule | Assumption it enforces |
|---|---|
| Neither train nor test is empty | An evaluation needs data on both sides. |
| Every non-benign class in test also occurs in train | The protocol evaluates detection of attack classes the model could learn; it is not an open-set or zero-day protocol. Benign traffic is exempt. |
| The attack share of test is at least `MIN_ATTACK_SHARE` (0.01) | Binary macro-F1 is meaningful only when test holds enough attacks. |
| The test fraction lies within 0.5–1.5 × the target (warning only) | Applies to newly generated splits, which aim at `test_frac`. |

The rules do **not** check temporal order, label noise, class balance beyond the attack share,
or whether the split respects any particular unit; overlap at each unit is measured separately.

## Two different questions

An audit answers two questions and reports them apart (since 0.1.4):

- **`split_validity`** – is the split *you supplied* valid under the rules above? An invalid
  supplied split raises the ERROR finding `invalid-split`. Supplied row positions must be integers
  in `[0, n)` without repeats; otherwise the audit stops with an input error.
- **`unit_validity`** – could a *newly generated* group split of the whole table be valid at each
  unit (feasibility)? Each row carries `"applies_to": "newly generated split"`. These results say
  nothing about the supplied split.

A protocol with deliberately unseen test classes (for example, novel-attack detection) will be
reported as invalid; read `split_validity.reasons` and decide whether that is intended.
