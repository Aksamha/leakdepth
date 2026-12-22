"""Audits: leakage of an existing split per unit, validity of group splits per unit,
and capture-level checks."""
from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd

from . import groups as G
from .report import Finding, Report, frame_digest
from .split import MIN_ATTACK_SHARE, check_validity, confined_classes, constrained_group_split, leave_one_group_out
from .table import FlowTable

DEFAULT_UNITS = ("row", "dup", "5tuple", "hostpair", "session:300", "capture")
FEW_GROUPS = 10  # units with fewer groups are evaluated by leave-one-group-out


def default_thresholds(cross_capture: bool = False) -> dict:
    """Overlap share (of test rows) at or above which a finding is raised, and its severity."""
    return {"dup": (0.0, "ERROR"), "5tuple": (0.005, "WARN"), "hostpair": (0.005, "WARN"),
            "session": (0.005, "WARN"), "capture": (0.0, "ERROR" if cross_capture else "INFO")}


def concat(train: FlowTable, test: FlowTable) -> tuple:
    """Stack two tables with the same column map; return (table, train_idx, test_idx)."""
    if train.cols != test.cols:
        raise ValueError("train and test use different column maps")
    df = pd.concat([train.df, test.df], ignore_index=True)
    n = len(train)
    return FlowTable(df, train.cols, train.name), np.arange(n), np.arange(n, len(df))


def input_record(t: FlowTable) -> dict:
    """Input record. ``sha256`` is the digest of the analysed table, after any profile transform;
    ``source_sha256`` that of the table before preprocessing (equal when there was none)."""
    h = frame_digest(t.df)
    src = t.provenance.get("source_sha256") or h
    return {"name": t.name, "rows": len(t), "columns": t.df.shape[1], "sha256": h, "source_sha256": src,
            "sha256_is_of": "analysed table, after preprocessing", "source_sha256_is_of": "table before preprocessing"}


def preprocessing_record(t: FlowTable) -> dict:
    """Everything needed to rebuild the analysed table from the source (since 0.1.4)."""
    import dataclasses
    feats = list(t.feature_names)
    roles = set(t.cols.roles().values())
    excl = set(t.cols.exclude)
    other = [c for c in t.df.columns if c not in feats]
    return {"profile": t.provenance.get("profile"), "options": t.provenance.get("options", {}),
            "defaults_used": t.provenance.get("defaults_used", []),
            "transforms": t.provenance.get("transforms", []),
            "column_map": {k: (list(v) if isinstance(v, tuple) else v) for k, v in dataclasses.asdict(t.cols).items()},
            "features": feats,
            "not_features": {"roles": [c for c in other if c in roles],
                             "excluded": [c for c in other if c in excl and c not in roles],
                             "non_numeric": [c for c in other if c not in roles and c not in excl]}}


def table_report(command: str, t: FlowTable) -> Report:
    rep = Report(command, inputs=[input_record(t)])
    rep.config["preprocessing"] = preprocessing_record(t)
    return rep


def _units(t: FlowTable, units: Iterable[str] | None) -> list:
    return [u for u in (units or DEFAULT_UNITS) if G.supported(t, u)]


def record_unit_checks(t: FlowTable, units: Iterable[str] | None, cross_capture: bool, rep: Report,
                       defaults: Sequence[str] = DEFAULT_UNITS) -> None:
    """Record, for every unit, whether its check was performed or could not be (since 0.1.4).

    Units named by the user, and the capture unit under ``cross_capture``, are *required*:
    if the table lacks the metadata they need (``unsupported``), or the unit has fewer than two
    groups so no train/test comparison exists (``not_comparable``), an ERROR finding
    ``check-not-performed`` is raised, so a gate cannot pass a check that never ran. Default
    units the table cannot support are recorded as unsupported with an INFO finding."""
    required = set(units) if units else set()
    if cross_capture:
        required.add("capture")
    names = list(dict.fromkeys(list(units or defaults) + (["capture"] if cross_capture else [])))
    seen = {c["unit"] for c in rep.results.get("checks", [])}
    checks = rep.results.setdefault("checks", [])
    for u in names:
        if u == "row" or u in seen:
            continue
        need = [r for r in G.requirements(u) if not t.has(r)]
        status, extra = ("unsupported", {"missing_roles": need}) if need else ("performed", {})
        if not need and u in required:
            ng = int(len(np.unique(G.extract(t, u))))
            extra = {"n_groups": ng}
            if ng < 2:
                status = "not_comparable"
        checks.append({"unit": u, "required": u in required, "status": status, **extra})
        if status == "performed":
            continue
        why = " (required by --cross-capture)" if u == "capture" and cross_capture else ""
        if status == "not_comparable":
            msg = f"unit {u} was requested{why} but has fewer than two groups, so train and test cannot be compared"
        else:
            msg = f"unit {u} was requested{why} but cannot be checked: missing " + ", ".join(need)
        if u in required:
            rep.add(Finding("check-not-performed", "configuration", "ERROR", msg, u, extra))
        else:
            rep.add(Finding("unit-not-checked", "configuration", "INFO",
                            f"default unit {u} not checked: missing " + ", ".join(need), u, extra))


def split_overlap(t: FlowTable, tr: np.ndarray, te: np.ndarray, unit: str) -> dict:
    g = G.extract(t, unit)
    gtr = np.unique(g[tr])
    shared_rows = np.isin(g[te], gtr)
    gte = np.unique(g[te])
    return {"unit": unit, "n_groups": len(np.unique(g)),
            "test_rows_overlapping": int(shared_rows.sum()),
            "overlap_share": float(shared_rows.mean()) if len(te) else 0.0,
            "test_groups_shared": float(np.isin(gte, gtr).mean()) if len(gte) else 0.0}


def check_partition(n: int, train_idx: Sequence[int], test_idx: Sequence[int]) -> tuple:
    """Validate supplied row positions: integers in [0, n) with no repeats within either side."""
    out = []
    for name, idx in (("train", train_idx), ("test", test_idx)):
        a = np.asarray(idx)
        if a.ndim != 1:
            raise ValueError(f"{name} indices must be one-dimensional")
        if a.size and not np.issubdtype(a.dtype, np.integer):
            if np.issubdtype(a.dtype, np.floating) and np.all(np.mod(a, 1) == 0):
                a = a.astype(np.int64)
            else:
                raise ValueError(f"{name} indices must be integer row positions")
        a = a.astype(np.int64, copy=False)
        if a.size and (a.min() < 0 or a.max() >= n):
            raise ValueError(f"{name} indices must lie in [0, {n}); got {int(a.min())}..{int(a.max())}")
        if a.size != np.unique(a).size:
            raise ValueError(f"{name} indices contain {a.size - np.unique(a).size} repeated rows")
        out.append(a)
    return tuple(out)


def supplied_split_validity(t: FlowTable, tr: np.ndarray, te: np.ndarray, open_set: bool = False) -> dict:
    """Validity of the partition the user supplied, under the rules of ``check_validity``:
    every non-benign test class occurs in train, the test attack share is at least
    ``MIN_ATTACK_SHARE`` and neither side is empty."""
    v = check_validity(t.cls, t.y, tr, te, str(t.cols.benign))
    reasons = [r for r in v.reasons if not (open_set and r.startswith("test classes absent from train"))]
    return {"applies_to": "supplied split", "valid": not reasons, "reasons": reasons, "open_set": open_set,
            "unseen_classes": v.unseen_classes, "test_attack_share": v.test_attack_share,
            "test_fraction": v.test_fraction, "n_train": int(len(tr)), "n_test": int(len(te)),
            "rules": {"non_benign_test_classes_in_train": not open_set, "min_test_attack_share": MIN_ATTACK_SHARE,
                      "non_empty": True}}


def audit_split(t: FlowTable, train_idx: Sequence[int], test_idx: Sequence[int],
                units: Iterable[str] | None = None, cross_capture: bool = False,
                thresholds: dict | None = None, report: Report | None = None, open_set: bool = False) -> Report:
    """Measure, for every unit, how much of the test set shares a group with train, and check
    the supplied split itself against the validity rules (since 0.1.4). With ``open_set`` the
    protocol intends test classes unseen in training: they are reported as a WARN, not an ERROR."""
    tr, te = check_partition(len(t), train_idx, test_idx)
    rep = report or table_report("audit", t)
    sv = supplied_split_validity(t, tr, te, open_set)
    rep.results["split_validity"] = sv
    if not sv["valid"]:
        rep.add(Finding("invalid-split", "split-validity", "ERROR",
                        "the supplied split is invalid: " + "; ".join(sv["reasons"]), None, sv))
    if open_set and sv["unseen_classes"]:
        rep.add(Finding("open-set-split", "split-validity", "WARN",
                        f"test classes absent from train (declared open-set protocol): {sv['unseen_classes']}", None,
                        {"unseen_classes": sv["unseen_classes"]}))
    th = default_thresholds(cross_capture) | (thresholds or {})
    rows = []
    idx_overlap = np.intersect1d(tr, te)
    if len(idx_overlap):
        rep.add(Finding("index-overlap", "split", "ERROR", f"{len(idx_overlap)} row indices are in both train and test",
                        "row", {"n": len(idx_overlap)}))
    record_unit_checks(t, units, cross_capture, rep)
    for u in _units(t, units):
        if u == "row":
            continue
        r = split_overlap(t, tr, te, u)
        rows.append(r)
        base = u.split(":")[0]
        if base in th:
            lim, sev = th[base]
            hit = r["overlap_share"] > 0 if lim == 0 else r["overlap_share"] >= lim
            if hit:
                rep.add(Finding(f"overlap-{base}", "split-overlap", sev,
                                f"{r['overlap_share']:.2%} of test rows share a {u} group with train",
                                u, r))
    rep.results["split_overlap"] = rows
    rep.config.setdefault("audit", {}).update({"units": list(_units(t, units)), "cross_capture": cross_capture,
                                                "thresholds": {k: list(v) for k, v in th.items()}})
    return rep


def unit_validity(t: FlowTable, unit: str, test_frac: float = 0.2, seed: int = 0,
                  tries: int = 50) -> dict:
    """Validity of a fresh group split at ``unit`` (leave-one-group-out when there
    are fewer than ``FEW_GROUPS`` groups: valid if at least one fold is valid)."""
    g = G.extract(t, unit)
    ng = len(np.unique(g))
    benign = str(t.cols.benign)
    out = {"unit": unit, "applies_to": "newly generated split", "n_groups": ng,
           "confined_classes": confined_classes(g, t.cls, benign)}
    if ng < 2:
        return out | {"scheme": "none", "valid": False, "reasons": ["fewer than two groups"], "folds_valid": 0}
    if ng < FEW_GROUPS:
        folds = []
        for _gid, tr, te in leave_one_group_out(g):
            v = check_validity(t.cls, t.y, tr, te, benign)
            folds.append(v)
        ok = [v for v in folds if v.valid]
        reasons = sorted({r for v in folds for r in v.reasons})
        return out | {"scheme": "leave-one-group-out", "valid": bool(ok), "folds": len(folds),
                      "folds_valid": len(ok), "reasons": [] if ok else reasons}
    tr, te, v = constrained_group_split(g, t.cls, t.y, test_frac, seed, benign, tries)
    return out | {"scheme": "group-split", "valid": v.valid, "tries": v.tries, "reasons": v.reasons,
                  "warnings": v.warnings, "test_fraction": v.test_fraction,
                  "test_attack_share": v.test_attack_share}


def audit_units(t: FlowTable, units: Iterable[str] | None = None, test_frac: float = 0.2, seed: int = 0,
                report: Report | None = None) -> Report:
    rep = report or table_report("audit", t)
    record_unit_checks(t, units, False, rep)
    rows = []
    for u in _units(t, units):
        if u == "row":
            continue
        r = unit_validity(t, u, test_frac, seed)
        rows.append(r)
        if not r["valid"]:
            rep.add(Finding(f"invalid-{u.split(':')[0]}", "unit-validity", "WARN",
                            f"no valid newly generated split at unit {u}: " + "; ".join(r["reasons"]), u, r))
        elif r["scheme"] == "leave-one-group-out" and r["folds_valid"] < r["folds"]:
            rep.add(Finding(f"partial-{u.split(':')[0]}", "unit-validity", "INFO",
                            f"{r['folds'] - r['folds_valid']} of {r['folds']} newly generated held-out {u} folds "
                            "are invalid", u, r))
    rep.results["unit_validity"] = rows
    rep.results["unit_validity_note"] = ("feasibility of newly generated group splits of the whole table at each "
                                         "unit; it says nothing about the supplied split (see split_validity)")
    rep.config.setdefault("audit", {}).update({"test_frac": test_frac, "seed": seed})
    return rep


def capture_checks(t: FlowTable, min_diff: float = 0.5, report: Report | None = None) -> Report:
    """Capture-dependent encodings (missing share differs between capture units)
    and classes confined to one capture unit."""
    rep = report or table_report("audit", t)
    if not t.has("capture"):
        return rep
    cap = t.meta("capture")
    miss = t.missing_by(cap)
    rows = []
    for c in miss.columns:
        lo, hi = float(miss[c].min()), float(miss[c].max())
        if hi - lo >= min_diff:
            r = {"column": c, "min_missing_share": lo, "max_missing_share": hi,
                 "by_capture": {str(k): float(v) for k, v in miss[c].items()}}
            rows.append(r)
            rep.add(Finding("capture-encoding", "capture", "WARN",
                            f"column '{c}' is missing in {hi:.1%} of rows in one capture unit and {lo:.1%} in another",
                            "capture", r))
    for c in confined_classes(G.g_capture(t), t.cls, str(t.cols.benign)):
        rep.add(Finding("capture-confined-class", "capture", "WARN",
                        f"class '{c}' occurs in one capture unit only", "capture", {"class": c}))
    rep.results["capture_encoding"] = rows
    return rep


def audit(t: FlowTable, train_idx=None, test_idx=None, units=None, cross_capture: bool = False,
          test_frac: float = 0.2, seed: int = 0, thresholds: dict | None = None, open_set: bool = False) -> Report:
    """Full audit: unit validity, capture checks and, if a split is given, overlap."""
    rep = table_report("audit", t)
    record_unit_checks(t, units, cross_capture, rep)
    if train_idx is not None and test_idx is not None:
        audit_split(t, train_idx, test_idx, units, cross_capture, thresholds, rep, open_set)
    audit_units(t, units, test_frac, seed, rep)
    capture_checks(t, report=rep)
    return rep
