"""Regression tests for reviewer report R3-5 (SoftwareX, Nov 2026).

Before 0.1.4 the audit measured overlap of a supplied split but assessed validity only for
newly generated splits of the combined table, so an invalid supplied split could pass unnoticed."""
import numpy as np
import pandas as pd
import pytest

from leakdepth import ColumnMap, FlowTable, audit
from leakdepth.audit import check_partition
from leakdepth.cli import main
from leakdepth.split import check_validity


def _reviewer_table():
    r = np.random.default_rng(0)
    cls = ["BENIGN"] * 40 + ["A"] * 40 + ["B"] * 20
    df = pd.DataFrame({"x": r.normal(size=100), "z": r.normal(size=100), "cls": cls})
    return FlowTable(df, ColumnMap(label="cls"), "rev")


def test_invalid_supplied_split_is_reported():
    t = _reviewer_table()
    tr, te = np.arange(80), np.arange(80, 100)
    assert not check_validity(t.cls, t.y, tr, te, "BENIGN").valid
    rep = audit(t, tr, te, units=["dup"])
    sv = rep.results["split_validity"]
    assert sv["applies_to"] == "supplied split" and not sv["valid"] and sv["unseen_classes"] == ["B"]
    assert any(f.id == "invalid-split" and f.severity == "ERROR" for f in rep.findings)
    assert all(r["applies_to"] == "newly generated split" for r in rep.results["unit_validity"])
    assert rep.failing("ERROR")


def test_valid_supplied_split_passes():
    t = _reviewer_table()
    te = np.r_[30:40, 70:80, 95:100]                  # every class in both train and test
    tr = np.setdiff1d(np.arange(100), te)
    rep = audit(t, tr, te, units=["dup"])
    assert rep.results["split_validity"]["valid"]
    assert not any(f.id == "invalid-split" for f in rep.findings)


@pytest.mark.parametrize("tr,te,msg", [
    ([0, 1, 200], [3, 4], "lie in"),
    ([-1, 2], [3], "lie in"),
    ([0, 0, 1], [3], "repeated"),
    ([0.5, 1], [3], "integer"),
    ([[0, 1]], [3], "one-dimensional"),
])
def test_supplied_indices_are_validated(tr, te, msg):
    with pytest.raises(ValueError, match=msg):
        check_partition(100, tr, te)


def test_float_integral_indices_accepted():
    a, b = check_partition(10, np.array([0.0, 1.0]), [2])
    assert a.dtype.kind == "i" and list(a) == [0, 1]


def test_cli_fails_on_invalid_supplied_split(tmp_path):
    t = _reviewer_table()
    df = t.df.assign(part=["train"] * 80 + ["test"] * 20)
    p = tmp_path / "s.csv"
    df.to_csv(p, index=False)
    assert main(["audit", str(p), "--label", "cls", "--split-col", "part", "--units", "dup",
                 "--fail-on", "ERROR", "--quiet"]) == 1


def test_open_set_protocol_downgrades_unseen_classes():
    t = _reviewer_table()
    rep = audit(t, np.arange(80), np.arange(80, 100), units=["dup"], open_set=True)
    sv = rep.results["split_validity"]
    assert sv["valid"] and sv["open_set"] and sv["unseen_classes"] == ["B"]
    ids = {(f.id, f.severity) for f in rep.findings}
    assert ("open-set-split", "WARN") in ids and not any(i == "invalid-split" for i, _ in ids)


def test_boolean_masks_are_rejected_with_a_clear_message():
    with pytest.raises(ValueError, match="integer row positions"):
        check_partition(4, np.array([True, False, True, False]), [1])
