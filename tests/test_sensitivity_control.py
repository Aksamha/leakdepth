"""Regression tests for reviewer report R3-3 (SoftwareX, Nov 2026).

Before 0.1.4 the training control silently took fewer rows than the level's training set when
the row-random pool lacked rows of a class, and the report did not show it. Since 0.1.4 both
training sets have identical class counts: the level's rows of a short class are subsampled to
what the pool holds, and a fold whose pool lacks a class has no control."""
import numpy as np
import pandas as pd

from leakdepth import ColumnMap, FlowTable, sensitivity
from leakdepth.inject import COLUMNS, plant
from leakdepth.sensitivity import matched_training_sets


def _ninety_ten(n=100, seed=0):
    r = np.random.default_rng(seed)
    df = pd.DataFrame({"x": r.normal(size=n), "z": r.normal(size=n), "cls": np.tile(["BENIGN", "A"], n // 2),
                       "day": ["d1"] * 90 + ["d2"] * 10})
    return FlowTable(df, ColumnMap(label="cls", capture="day"), "toy")


def _counts(cls, idx):
    return pd.Series(cls[idx]).value_counts().sort_index().to_dict()


def test_sets_have_identical_class_counts_when_pool_is_short():
    r = np.random.default_rng(0)
    cls = np.array(["a"] * 100 + ["b"] * 100)
    unit = np.r_[0:60, 100:130]                        # 60 a, 30 b
    pool = np.r_[60:100, 130:200]                      # 40 a, 70 b
    tr, ctrl, info = matched_training_sets(unit, pool, cls, r)
    assert info["feasible"] and _counts(cls, tr) == _counts(cls, ctrl) == {"a": 40, "b": 30}
    assert info["unit_rows_dropped"] == 20 and info["by_class"]["a"]["unit_rows_dropped"] == 20
    assert set(tr) <= set(unit) and set(ctrl) <= set(pool)


def test_sets_unchanged_when_pool_suffices():
    r = np.random.default_rng(1)
    cls = np.array(["a"] * 500 + ["b"] * 100)
    unit = np.r_[0:37, 500:513]
    pool = np.r_[37:500, 513:600]
    tr, ctrl, info = matched_training_sets(unit, pool, cls, r)
    assert np.array_equal(tr, np.sort(unit)) and _counts(cls, ctrl) == {"a": 37, "b": 13}
    assert info["unit_rows_dropped"] == 0


def test_infeasible_when_pool_lacks_a_class():
    r = np.random.default_rng(2)
    cls = np.array(["a"] * 50 + ["b"] * 10)
    tr, ctrl, info = matched_training_sets(np.r_[0:20, 50:60], np.arange(20, 50), cls, r)
    assert not info["feasible"] and len(ctrl) == 0 and len(tr) == 30


def test_reviewer_example_now_matches_exactly():
    rep = sensitivity(_ninety_ten(), ["capture"], seeds=[0], n_boot=20)
    f = rep.results["folds"]
    big = f[(f.unit == "capture") & (f.n_train_before_match == 90)].iloc[0]
    assert big.n_train == big.n_control_train == 80 and big.unit_rows_dropped == 10 and big.control_feasible
    assert any(x.id == "control-reduced-training" for x in rep.findings)


def test_typical_data_keeps_its_control_curve():
    p = plant("session", 0.0, 21, n_sessions=200)
    t = FlowTable(pd.concat([p.train, p.test], ignore_index=True), COLUMNS, "syn")
    rep = sensitivity(t, ["hostpair", "session:300", "capture"], seeds=[0, 1], n_boot=20)
    f = rep.results["folds"]
    lv = f[f.unit != "row"]
    assert lv.control_feasible.all() and (lv.n_train == lv.n_control_train).all()
    curve = rep.results["curve"].set_index("unit")
    for u in ("hostpair", "session:300", "capture"):
        assert np.isfinite(curve.loc[u, "d_full_mean"]) and curve.loc[u, "n_folds_control_infeasible"] == 0
