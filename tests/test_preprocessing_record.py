"""Regression tests for reviewer report R3-6 (SoftwareX, Nov 2026).

Before 0.1.4 a profile transform (e.g. blank_to_zero=True for UNSW-NB15) was applied but the
report configuration held only test_frac and seed: no profile, options, column mapping, feature
selection or source digest."""
import json

import numpy as np
import pandas as pd
import pytest

from leakdepth import ColumnMap, FlowTable, audit, sensitivity
from leakdepth.cli import main
from leakdepth.profiles import load


def _unsw(n=200, seed=0):
    r = np.random.default_rng(seed)
    cat = r.choice(["", "Exploits", " Backdoors "], n)
    return pd.DataFrame({"srcip": r.choice(["a", "b", "c", "d"], n), "dstip": r.choice(["e", "f"], n),
                         "sport": r.integers(1, 9, n), "dsport": 80, "proto": "tcp",
                         "Stime": 1421900000 + np.arange(n) * 20000, "Ltime": 0, "attack_cat": cat,
                         "label": (cat != "").astype(int), "ct_ftp_cmd": np.where(r.random(n) < .5, np.nan, 1.0),
                         "ct_flw_http_mthd": 0.0, "is_ftp_login": 0.0, "dur": r.random(n), "service": "-"})


def _cic():
    return pd.DataFrame({"flow_id": ["a", "b", "c", "d"], "source_ip": ["1", "2", "3", "4"],
                         "destination_ip": ["2", "1", "4", "3"], "source_port": [1, 2, 3, 4],
                         "destination_port": [80] * 4, "protocol": [6] * 4,
                         "Timestamp": ["4/7/2017 1:28", "5/7/2017 9:05", "5/7/2017 9:06", "6/7/2017 2:00"],
                         "attack_label": ["BENIGN", "DoS", "BENIGN", "DoS"], "Flow Duration": [1.0, 2.0, 3.0, 4.0]})


def test_reviewer_example_records_profile_options_and_transforms():
    t = load(_unsw(), "unsw-nb15", blank_to_zero=True)
    rep = audit(t, units=["dup"]).to_dict()
    pre = rep["config"]["preprocessing"]
    assert pre["profile"] == "unsw-nb15" and pre["options"] == {"blank_to_zero": True}
    assert any("ct_ftp_cmd" in x and "to 0" in x for x in pre["transforms"])
    assert pre["column_map"]["label"] == "attack_cat" and pre["column_map"]["exclude"] == ["Ltime"]
    assert "dur" in pre["features"] and "Ltime" in pre["not_features"]["excluded"]
    assert "service" in pre["not_features"]["non_numeric"] and "srcip" in pre["not_features"]["roles"]


def test_two_digests_with_distinct_meanings():
    df = _unsw()
    t = load(df, "unsw-nb15", blank_to_zero=True)
    inp = audit(t, units=["dup"]).to_dict()["inputs"][0]
    assert inp["sha256"] != inp["source_sha256"]
    assert "after preprocessing" in inp["sha256_is_of"] and "before" in inp["source_sha256_is_of"]
    other = load(df, "unsw-nb15")                       # same source, different transform
    inp2 = audit(other, units=["dup"]).to_dict()["inputs"][0]
    assert inp2["source_sha256"] == inp["source_sha256"] and inp2["sha256"] != inp["sha256"]


def test_default_options_are_recorded_as_defaults():
    pre = audit(load(_cic(), "cic-ids2017"), units=["dup"]).to_dict()["config"]["preprocessing"]
    assert pre["options"] == {"fix_time": True} and pre["defaults_used"] == ["fix_time"]
    assert any("+12 h" in x for x in pre["transforms"])
    off = audit(load(_cic(), "cic-ids2017", fix_time=False), units=["dup"]).to_dict()["config"]["preprocessing"]
    assert off["options"] == {"fix_time": False} and off["defaults_used"] == []
    assert not any("+12 h" in x for x in off["transforms"])


def test_unknown_profile_option_is_rejected():
    with pytest.raises(KeyError, match="unknown option"):
        load(_unsw(), "unsw-nb15", blank_to_zerro=True)


def test_plain_table_has_equal_digests_and_no_profile():
    df = _unsw()
    t = FlowTable(df, ColumnMap(label="attack_cat", benign=""), "plain")
    rep = audit(t, units=["dup"]).to_dict()
    assert rep["inputs"][0]["sha256"] == rep["inputs"][0]["source_sha256"]
    assert rep["config"]["preprocessing"]["profile"] is None


def test_sensitivity_report_and_checkpoint_carry_preprocessing(tmp_path):
    res = tmp_path / "f.jsonl"
    t = load(_unsw(), "unsw-nb15", blank_to_zero=True)
    rep = sensitivity(t, ["hostpair"], seeds=[0], n_boot=10, resume=str(res)).to_dict()
    assert rep["config"]["preprocessing"]["options"] == {"blank_to_zero": True}
    head = json.loads(res.read_text().splitlines()[0])
    assert head["spec"]["profile"] == "unsw-nb15" and head["spec"]["profile_options"] == {"blank_to_zero": True}


def test_cli_profile_options_reach_the_report(tmp_path):
    p, cfg, out = tmp_path / "u.csv", tmp_path / "c.json", tmp_path / "r.json"
    _unsw().to_csv(p, index=False)
    cfg.write_text(json.dumps({"profile_options": {"blank_to_zero": True}}))
    main(["audit", str(p), "--profile", "unsw-nb15", "--config", str(cfg), "--units", "dup", "--quiet",
          "--out-json", str(out)])
    pre = json.loads(out.read_text())["config"]["preprocessing"]
    assert pre["profile"] == "unsw-nb15" and pre["options"] == {"blank_to_zero": True}
