"""Regression tests for reviewer report R3-4 (SoftwareX, Nov 2026).

Before 0.1.4 a requested check that the table could not support was dropped silently, so an
audit could pass the gate without having run, and the gate accepted any JSON object with a
``findings`` list."""
import json

import numpy as np
import pandas as pd
import pytest

from leakdepth import ColumnMap, FlowTable, audit, lineage
from leakdepth.cli import main, validate_report


def _no_capture_table(n=200, seed=0):
    r = np.random.default_rng(seed)
    df = pd.DataFrame({"src": r.integers(0, 20, n).astype(str), "dst": r.integers(0, 20, n).astype(str),
                       "cls": r.choice(["BENIGN", "A"], n), "x": r.random(n)})
    return FlowTable(df, ColumnMap(label="cls", benign="BENIGN", src="src", dst="dst"), "nocap")


def test_required_capture_check_without_metadata_fails():
    t = _no_capture_table()
    rep = audit(t, np.arange(150), np.arange(150, 200), units=["capture"], cross_capture=True)
    ids = [(f.id, f.severity) for f in rep.findings]
    assert ("check-not-performed", "ERROR") in ids
    assert rep.failing("WARN") and rep.failing("ERROR")
    assert rep.results["checks"] == [{"unit": "capture", "required": True, "status": "unsupported",
                                      "missing_roles": ["capture"]}]


def test_cross_capture_without_split_is_also_flagged():
    rep = audit(_no_capture_table(), cross_capture=True)
    assert any(f.id == "check-not-performed" and f.unit == "capture" for f in rep.findings)


def test_unsupported_default_units_are_recorded_not_failed():
    rep = audit(_no_capture_table())
    checks = {c["unit"]: c for c in rep.results["checks"]}
    assert checks["hostpair"]["status"] == "performed"
    assert checks["capture"]["status"] == "unsupported" and not checks["capture"]["required"]
    assert checks["session:300"]["status"] == "unsupported"
    assert not any(f.id == "check-not-performed" for f in rep.findings)
    assert any(f.id == "unit-not-checked" and f.severity == "INFO" for f in rep.findings)


def test_gate_fails_on_unperformed_required_check(tmp_path):
    t = _no_capture_table()
    rep = audit(t, np.arange(150), np.arange(150, 200), units=["capture"], cross_capture=True)
    p = tmp_path / "r.json"
    rep.to_json(str(p))
    assert main(["gate", str(p), "--fail-on", "WARN", "--quiet"]) == 1
    assert main(["gate", str(p), "--fail-on", "ERROR", "--quiet"]) == 1


@pytest.mark.parametrize("doc", [{"findings": []}, {}, [], {"tool": "leakdepth", "findings": []}])
def test_gate_rejects_arbitrary_json(tmp_path, doc):
    p = tmp_path / "x.json"
    p.write_text(json.dumps(doc))
    assert main(["gate", str(p), "--quiet"]) == 3
    assert validate_report(doc)


def test_gate_rejects_malformed_findings(tmp_path):
    rep = audit(_no_capture_table()).to_dict()
    rep["findings"] = [{"id": "x", "severity": "FATAL", "check": "c", "message": "m"}]
    assert any("unknown severity" in e for e in validate_report(rep))
    rep["findings"] = [{"severity": "ERROR"}]
    assert any("lacks" in e for e in validate_report(rep))


def test_lineage_not_comparable_is_incomplete(tmp_path):
    a = pd.DataFrame({"u": range(50), "v": range(50)})
    b = pd.DataFrame({"p": [f"s{i}" for i in range(50)], "q": [f"t{i}" for i in range(50)]})
    rep = lineage(a, b, "A", "B", compare_matchers=False, baseline=False)
    assert rep.results["checks"][0]["status"] == "not_comparable"
    p = tmp_path / "l.json"
    rep.to_json(str(p))
    assert main(["gate", str(p), "--quiet"]) == 1
    assert main(["gate", str(p), "--quiet", "--allow-incomplete"]) == 0


def test_complete_report_still_passes(tmp_path):
    rep = audit(_no_capture_table(), units=["hostpair"])
    p = tmp_path / "ok.json"
    rep.to_json(str(p))
    assert validate_report(json.loads(p.read_text())) == []
    assert main(["gate", str(p), "--quiet"]) == 0


def test_required_capture_with_one_group_is_not_comparable(tmp_path):
    t = _no_capture_table()
    df = t.df.assign(day="d1")
    t1 = FlowTable(df, ColumnMap(label="cls", benign="BENIGN", src="src", dst="dst", capture="day"), "one")
    rep = audit(t1, np.arange(150), np.arange(150, 200), cross_capture=True)
    cap = [c for c in rep.results["checks"] if c["unit"] == "capture"][0]
    assert cap["status"] == "not_comparable" and cap["n_groups"] == 1
    assert any(f.id == "check-not-performed" and f.severity == "ERROR" for f in rep.findings)


def test_sensitivity_records_unsupported_requested_levels():
    from leakdepth import sensitivity
    rep = sensitivity(_no_capture_table(), ["capture", "session:300"], seeds=[0], n_boot=10)
    st = {c["unit"]: c["status"] for c in rep.results["checks"]}
    assert st == {"capture": "unsupported", "session:300": "unsupported"}
    assert sum(f.id == "check-not-performed" for f in rep.findings) == 2


def test_gate_rejects_report_without_check_record(tmp_path):
    rep = audit(_no_capture_table(), units=["hostpair"]).to_dict()
    del rep["results"]["checks"]
    assert any("before leakdepth 0.1.4" in e for e in validate_report(rep))
    p = tmp_path / "old.json"
    p.write_text(json.dumps(rep))
    assert main(["gate", str(p), "--quiet"]) == 3


def test_command_exit_code_agrees_with_gate(tmp_path):
    a = pd.DataFrame({"u": range(50), "v": range(50)})
    b = pd.DataFrame({"p": [f"s{i}" for i in range(50)], "q": [f"t{i}" for i in range(50)]})
    a.to_csv(tmp_path / "a.csv", index=False)
    b.to_csv(tmp_path / "b.csv", index=False)
    out = tmp_path / "l.json"
    rc = main(["lineage", str(tmp_path / "a.csv"), str(tmp_path / "b.csv"), "--fail-on", "WARN", "--quiet",
               "--single-matcher", "--no-baseline", "--out-json", str(out)])
    assert rc == 1 and main(["gate", str(out), "--fail-on", "WARN", "--quiet"]) == 1


def test_markdown_shows_split_validity():
    t = _no_capture_table()
    md = audit(t, np.arange(150), np.arange(150, 200), units=["hostpair"]).to_markdown()
    assert "## split_validity" in md and "supplied split" in md
