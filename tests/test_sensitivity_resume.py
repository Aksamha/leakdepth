"""Regression tests for reviewer report R3-1 (SoftwareX, Nov 2026).

Before 0.1.4 a checkpoint was keyed only by seed, unit, model and fold, so resuming with a
different input reused old fold results without fitting any model, and the resumed report
lost its test-composition rows."""
import json

import pandas as pd
import pytest

from leakdepth import FlowTable, sensitivity
from leakdepth.inject import COLUMNS, plant

LEVELS = ["hostpair", "capture"]


def _table(n_sessions, seed=21):
    p = plant("session", 0.0, seed, n_sessions=n_sessions)
    return FlowTable(pd.concat([p.train, p.test], ignore_index=True), COLUMNS, "syn")


def test_resume_with_other_input_is_rejected(tmp_path):
    res = tmp_path / "f.jsonl"
    sensitivity(_table(200), LEVELS, seeds=[0], n_boot=20, resume=str(res))
    with pytest.raises(ValueError, match="different run.*input_sha256"):
        sensitivity(_table(400), LEVELS, seeds=[0], n_boot=20, resume=str(res))


@pytest.mark.parametrize("change", [{"test_frac": 0.3}, {"n_boot": 21}, {"train_cap": 1000}])
def test_resume_with_other_settings_is_rejected(tmp_path, change):
    res = tmp_path / "f.jsonl"
    t = _table(200)
    sensitivity(t, LEVELS, seeds=[0], n_boot=20, resume=str(res))
    kw = {"seeds": [0], "n_boot": 20, "resume": str(res)} | change
    with pytest.raises(ValueError, match="different run"):
        sensitivity(t, LEVELS, **kw)


def test_resume_with_other_column_map_is_rejected(tmp_path):
    res = tmp_path / "f.jsonl"
    t = _table(200)
    sensitivity(t, LEVELS, seeds=[0], n_boot=20, resume=str(res))
    t2 = FlowTable(t.df, COLUMNS.with_(exclude=(t.feature_names[0],)), "syn")
    with pytest.raises(ValueError, match="different run"):
        sensitivity(t2, LEVELS, seeds=[0], n_boot=20, resume=str(res))


def test_compatible_resume_reuses_results_and_keeps_composition(tmp_path):
    res = tmp_path / "f.jsonl"
    t = _table(300)
    first = sensitivity(t, LEVELS, seeds=[0], n_boot=20, resume=str(res))
    n_lines = len(res.read_text().splitlines())
    again = sensitivity(t, LEVELS, seeds=[0], n_boot=20, resume=str(res))
    assert len(res.read_text().splitlines()) == n_lines
    pd.testing.assert_frame_equal(first.results["folds"], again.results["folds"])
    pd.testing.assert_frame_equal(first.results["test_composition"], again.results["test_composition"])
    assert again.to_dict()["config"]["run_spec_digest"] == first.to_dict()["config"]["run_spec_digest"]


def test_extending_seeds_on_a_compatible_checkpoint(tmp_path):
    res = tmp_path / "f.jsonl"
    t = _table(300)
    sensitivity(t, LEVELS, seeds=[0], n_boot=20, resume=str(res))
    both = sensitivity(t, LEVELS, seeds=[0, 1], n_boot=20, resume=str(res))
    assert set(both.results["folds"].seed) == {0, 1}


def test_checkpoint_without_specification_is_rejected(tmp_path):
    res = tmp_path / "old.jsonl"
    res.write_text(json.dumps({"seed": 0, "unit": "row", "model": "hgb", "fold": "0", "F": 0.9}) + "\n")
    with pytest.raises(ValueError, match="no run specification"):
        sensitivity(_table(200), LEVELS, seeds=[0], n_boot=20, resume=str(res))


def test_resume_with_other_callable_model_is_rejected(tmp_path):
    from sklearn.dummy import DummyClassifier
    from sklearn.linear_model import LogisticRegression
    res = tmp_path / "f.jsonl"
    t = _table(200)

    def m():
        return LogisticRegression(max_iter=200)
    sensitivity(t, LEVELS, models=[m], seeds=[0], n_boot=10, resume=str(res))

    def m():  # noqa: F811  same label, different estimator
        return DummyClassifier()
    with pytest.raises(ValueError, match="computed with model"):
        sensitivity(t, LEVELS, models=[m], seeds=[0], n_boot=10, resume=str(res))


def test_truncated_last_line_is_dropped_and_run_resumes(tmp_path):
    res = tmp_path / "f.jsonl"
    t = _table(200)
    first = sensitivity(t, LEVELS, seeds=[0], n_boot=10, resume=str(res))
    lines = res.read_text().splitlines(keepends=True)
    res.write_text("".join(lines[:-1]) + lines[-1][: len(lines[-1]) // 2])
    again = sensitivity(t, LEVELS, seeds=[0], n_boot=10, resume=str(res))
    assert len(again.results["folds"]) == len(first.results["folds"])
    assert all(json.loads(x) for x in res.read_text().splitlines())


def test_corrupt_middle_line_is_rejected(tmp_path):
    res = tmp_path / "f.jsonl"
    t = _table(200)
    sensitivity(t, LEVELS, seeds=[0], n_boot=10, resume=str(res))
    lines = res.read_text().splitlines(keepends=True)
    lines[1] = "{broken\n"
    res.write_text("".join(lines))
    with pytest.raises(ValueError, match="corrupt at line 2"):
        sensitivity(t, LEVELS, seeds=[0], n_boot=10, resume=str(res))
