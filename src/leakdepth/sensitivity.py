"""Split-unit sensitivity curves with training- and test-composition controls."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import time
import zlib
from collections.abc import Callable, Iterable, Sequence

import numpy as np
import pandas as pd

from . import groups as G
from ._version import __version__
from .audit import FEW_GROUPS, input_record, preprocessing_record, record_unit_checks, table_report
from .metrics import bootstrap_f1, ci, composition_weights, macro_f1
from .report import Finding, Report
from .split import check_validity, constrained_group_split, leave_one_group_out
from .table import FlowTable

DEFAULT_LEVELS = ("dup", "5tuple", "hostpair", "session:60", "session:300", "session:1800", "capture")


def _signed_log1p(X):
    return np.sign(X) * np.log1p(np.abs(X))


def make_model(name: str, seed: int):
    """Built-in models: 'hgb', 'rf', 'lr' (signed log1p + scaling)."""
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import FunctionTransformer, StandardScaler
    if name == "hgb":
        return HistGradientBoostingClassifier(random_state=seed)
    if name == "rf":
        return make_pipeline(SimpleImputer(strategy="median"),
                             RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=seed))
    if name == "lr":
        return make_pipeline(SimpleImputer(strategy="median"), FunctionTransformer(_signed_log1p),
                             StandardScaler(), LogisticRegression(solver="saga", max_iter=100, tol=1e-3,
                                                                  random_state=seed))
    raise KeyError(f"unknown model '{name}' (use 'hgb', 'rf', 'lr' or pass a callable)")


def stratified_cap(idx: np.ndarray, cls: np.ndarray, cap: int, rng) -> np.ndarray:
    """At most ``cap`` rows of ``idx``, keeping the class mix."""
    if cap is None or len(idx) <= cap:
        return np.sort(idx)
    out = []
    c = cls[idx]
    for k in np.unique(c):
        ii = idx[c == k]
        n = max(1, int(round(cap * len(ii) / len(idx))))
        out.append(rng.choice(ii, size=min(n, len(ii)), replace=False))
    return np.sort(np.concatenate(out))


def matched_training_sets(unit_tr: np.ndarray, pool: np.ndarray, cls: np.ndarray, rng) -> tuple:
    """Unit training rows and a row-random control with identical class counts (since 0.1.4).

    For every class the common count is min(unit rows, pool rows). When the pool is short of a
    class, the unit's training rows of that class are subsampled to the same count, so the two
    sets always match exactly; the reduction is reported. If the pool has no row of a class that
    the unit trains on, matching is infeasible (``feasible=False``) and no control is drawn."""
    uc, pc = cls[unit_tr], cls[pool]
    want = pd.Series(uc).value_counts()
    have = pd.Series(pc).value_counts()
    by_class, keep, ctrl = {}, [], []
    feasible = True
    for k, need in want.items():
        m = int(min(need, have.get(k, 0)))
        by_class[str(k)] = {"unit_rows": int(need), "pool_rows": int(have.get(k, 0)), "used": m,
                            "unit_rows_dropped": int(need) - m}
        if m == 0:
            feasible = False
            continue
        ui, pi = unit_tr[uc == k], pool[pc == k]
        keep.append(ui if m == len(ui) else rng.choice(ui, size=m, replace=False))
        ctrl.append(rng.choice(pi, size=m, replace=False))
    if not feasible:
        return np.sort(unit_tr), np.array([], dtype=int), {"feasible": False, "by_class": by_class,
                                                          "unit_rows_dropped": 0}
    tr = np.sort(np.concatenate(keep))
    info = {"feasible": True, "by_class": by_class, "unit_rows_dropped": int(len(unit_tr) - len(tr))}
    return tr, np.sort(np.concatenate(ctrl)), info


def matched_sample(pool: np.ndarray, cls: np.ndarray, target_cls: np.ndarray, n: int, rng) -> np.ndarray:
    """``n`` rows of ``pool`` with the class mix of ``target_cls`` (limited by availability)."""
    mix = pd.Series(target_cls).value_counts(normalize=True)
    pc = cls[pool]
    out = []
    for k, p in mix.items():
        ii = pool[pc == k]
        m = min(int(round(n * p)), len(ii))
        if m > 0:
            out.append(rng.choice(ii, size=m, replace=False))
    return np.sort(np.concatenate(out)) if out else np.array([], dtype=int)


def _fit_predict(model_fn, X: pd.DataFrame, y: np.ndarray, tr, te):
    if len(np.unique(y[tr])) < 2:
        return None
    m = model_fn()
    m.fit(X.iloc[tr], y[tr])
    return m.predict(X.iloc[te]).astype(np.int8)


def _splits(t: FlowTable, unit: str, test_frac: float, seed: int, tries: int):
    g = G.extract(t, unit)
    benign = str(t.cols.benign)
    ng = len(np.unique(g))
    if ng < 2:
        return g, [], "none"
    if ng < FEW_GROUPS:
        folds = []
        for gid, tr, te in leave_one_group_out(g):
            v = check_validity(t.cls, t.y, tr, te, benign)
            folds.append((str(gid), tr, te, v))
        return g, folds, "leave-one-group-out"
    tr, te, v = constrained_group_split(g, t.cls, t.y, test_frac, seed, benign, tries)
    return g, [("0", tr, te, v)], "group-split"


CHECKPOINT_FORMAT = 1


def run_spec(t: FlowTable, test_frac: float, train_cap: int | None, n_boot: int, tries: int) -> dict:
    """Everything a checkpointed fold result depends on, besides its seed, unit, model and fold.

    Since 0.1.4 a resume is accepted only if this specification matches the one stored in the
    checkpoint, so results computed on another input or configuration are never reused."""
    cols = {k: (list(v) if isinstance(v, tuple) else v) for k, v in dataclasses.asdict(t.cols).items()}
    rec = input_record(t)
    pre = preprocessing_record(t)
    return {"input_sha256": rec["sha256"], "source_sha256": rec["source_sha256"], "rows": len(t),
            "profile": pre["profile"], "profile_options": pre["options"], "column_map": cols,
            "features": list(t.feature_names), "test_frac": test_frac, "train_cap": train_cap,
            "n_boot": n_boot, "tries": tries, "leakdepth": __version__}


def spec_digest(spec: dict) -> str:
    return hashlib.sha256(json.dumps(spec, sort_keys=True, default=str).encode()).hexdigest()


def _load_done(path, spec: dict | None = None):
    """Results already in checkpoint ``path``; raises ``ValueError`` if it was written for another run."""
    done = {}
    if not path or not os.path.exists(path) or os.path.getsize(path) == 0:
        return done
    digest = spec_digest(spec) if spec is not None else None
    with open(path) as f:
        raw = [x for x in f if x.strip()]
    lines = []
    for i, x in enumerate(raw):
        try:
            lines.append(json.loads(x))
        except json.JSONDecodeError:
            if i < len(raw) - 1:
                raise ValueError(f"checkpoint {path} is corrupt at line {i + 1}; use a new checkpoint file") from None
            # an interrupted write leaves a partial last line: drop it so the run can resume
            with open(path, "w") as f:
                f.writelines(raw[:-1])
    head = lines[0] if lines else {}
    if spec is not None:
        if head.get("leakdepth_checkpoint") != CHECKPOINT_FORMAT:
            raise ValueError(f"checkpoint {path} has no run specification (written before leakdepth 0.1.4); "
                             "start a new checkpoint file")
        if head.get("spec_digest") != digest:
            old = head.get("spec", {})
            diff = sorted(k for k in set(old) | set(spec) if old.get(k) != spec.get(k))
            raise ValueError(f"checkpoint {path} was written for a different run (differs in: {', '.join(diff)}); "
                             "use a new checkpoint file or the original input and settings")
    for r in lines:
        if "leakdepth_checkpoint" in r:
            continue
        if digest is not None and r.get("spec_digest") != digest:
            raise ValueError(f"checkpoint {path} holds a result from a different run")
        done[(r["seed"], r["unit"], r["model"], r["fold"])] = r
    return done


def model_identity(mname, mfn) -> str:
    """What a checkpointed fold's model was: the built-in name, or the class and parameters
    of the estimator a callable returns (stored with every fold since 0.1.4)."""
    if isinstance(mname, str):
        return f"builtin:{mname}"
    m = mfn()
    params = m.get_params() if hasattr(m, "get_params") else {}
    return f"{type(m).__module__}.{type(m).__qualname__}:" + json.dumps(params, sort_keys=True, default=repr)


def _reuse(done: dict, key: tuple, mspec: str) -> dict:
    r = done[key]
    if r.get("model_spec") != mspec:
        raise ValueError(f"checkpoint fold {key} was computed with model {r.get('model_spec')!r}, not {mspec!r}; "
                         "use a new checkpoint file")
    return {k: v for k, v in r.items() if k not in ("spec_digest", "model_spec")}


def _composition(cls, te, seed, unit, fid) -> dict:
    cc = pd.Series(cls[te]).value_counts(normalize=True)
    return {"seed": seed, "unit": unit, "fold": fid, **{str(k): round(float(val), 6) for k, val in cc.items()}}


FEW_CI_GROUPS = 10  # group-bootstrap intervals over fewer test groups are flagged as uninformative


def sensitivity(t: FlowTable, levels: Iterable[str] = DEFAULT_LEVELS, models: Sequence = ("hgb",),
                seeds: Sequence[int] = (0,), test_frac: float = 0.2, train_cap: int | None = 300_000,
                n_boot: int = 1000, tries: int = 50, resume: str | None = None,
                log: Callable[[str], None] | None = None) -> Report:
    """For each level, seed and model: F(L) on L's split, and two controls built on
    the row-random split L0: C_train (L0 train matched to L's training size and
    class mix, scored on L0 test) and C_full (C_train scored on L0 test reweighted
    to L's test class mix). Folds/results are appended to ``resume`` (JSONL) and
    skipped when rerun. The level's training set and C_train have identical class counts: where the
    row-random pool is short of a class, the level's rows of that class are subsampled to match
    (reported as ``unit_rows_dropped``); where the pool lacks a class entirely, the fold keeps F
    and its control comparisons are not computed (``control_feasible`` false)."""
    requested_levels = None if levels is DEFAULT_LEVELS else list(levels)
    levels = [u for u in levels if G.supported(t, u) and u != "row"]
    X = t.X("float32")
    y, cls = t.y, t.cls
    spec = run_spec(t, test_frac, train_cap, n_boot, tries)
    digest = spec_digest(spec)
    done = _load_done(resume, spec)
    rows, comp, invalid = [], [], []
    if resume and not done and (not os.path.exists(resume) or os.path.getsize(resume) == 0):
        with open(resume, "w") as f:
            f.write(json.dumps({"leakdepth_checkpoint": CHECKPOINT_FORMAT, "spec_digest": digest, "spec": spec}) + "\n")

    def emit(r, mspec):
        rows.append(r)
        if resume:
            with open(resume, "a") as f:
                f.write(json.dumps(r | {"spec_digest": digest, "model_spec": mspec}) + "\n")

    for seed in seeds:
        rng = np.random.default_rng(10_000 + seed)
        tr0, te0, v0 = constrained_group_split(np.arange(len(t)), cls, y, test_frac, seed, str(t.cols.benign), tries)
        tr0c = stratified_cap(tr0, cls, train_cap, rng)
        for mi, mname in enumerate(models):
            label = mname if isinstance(mname, str) else getattr(mname, "__name__", f"model{mi}")
            mfn = (lambda s=seed, n=mname: make_model(n, s)) if isinstance(mname, str) else (lambda n=mname: n())
            mspec = model_identity(mname, mfn)
            key0 = (seed, "row", label, "0")
            if key0 in done:
                rows.append(_reuse(done, key0, mspec))
                f0 = done[key0]["F"]
            else:
                p0 = _fit_predict(mfn, X, y, tr0c, te0)
                f0 = macro_f1(y[te0], p0)
                lo, hi = ci(bootstrap_f1(y[te0], p0, None, None, n_boot, seed))
                emit({"seed": seed, "unit": "row", "model": label, "fold": "0", "valid": True, "F": f0,
                      "F_lo": lo, "F_hi": hi, "n_train": len(tr0c), "n_test": len(te0),
                      "test_attack_share": float(y[te0].mean())}, mspec)
            for unit in levels:
                g, folds, scheme = _splits(t, unit, test_frac, seed, tries)
                if not any(v.valid for *_, v in folds):
                    if mi == 0:
                        invalid.append({"seed": seed, "unit": unit, "scheme": scheme,
                                        "reasons": sorted({r for *_, v in folds for r in v.reasons}) or ["fewer than two groups"]})
                    continue
                for fid, tr, te, v in folds:
                    if not v.valid:
                        continue
                    key = (seed, unit, label, fid)
                    if key in done:
                        rows.append(_reuse(done, key, mspec))
                        if mi == 0:
                            comp.append(_composition(cls, te, seed, unit, fid))
                        continue
                    t0 = time.time()
                    frng = np.random.default_rng([seed, zlib.crc32(unit.encode()), zlib.crc32(fid.encode())])
                    trc0 = stratified_cap(tr, cls, train_cap, frng)
                    trc, ctr, cinfo = matched_training_sets(trc0, tr0, cls, frng)
                    pL = _fit_predict(mfn, X, y, trc, te)
                    if pL is None:
                        continue
                    fL = macro_f1(y[te], pL)
                    dL = bootstrap_f1(y[te], pL, g[te], None, n_boot, seed + 1)
                    if cinfo["feasible"]:
                        pc = _fit_predict(mfn, X, y, ctr, te0)
                        fct = macro_f1(y[te0], pc)
                        dct = bootstrap_f1(y[te0], pc, None, None, n_boot, seed + 2)
                    else:
                        pc, fct, dct = None, float("nan"), np.array([])
                    w, miss = composition_weights(cls[te0], cls[te])
                    if miss or not cinfo["feasible"]:
                        fcf, dcf = float("nan"), np.array([])
                    else:
                        fcf = macro_f1(y[te0], pc, w)
                        dcf = bootstrap_f1(y[te0], pc, None, w, n_boot, seed + 2)
                    r = {"seed": seed, "unit": unit, "model": label, "fold": fid, "scheme": scheme, "valid": True,
                         "tries": v.tries, "n_train": len(trc), "n_test": len(te),
                         "test_attack_share": float(y[te].mean()), "F": fL, "F_lo": ci(dL)[0], "F_hi": ci(dL)[1],
                         "F_L0": f0, "C_train": fct, "C_full": fcf, "d_raw": f0 - fL, "d_train": fct - fL,
                         "d_train_lo": ci(dct - dL)[0] if len(dct) else float("nan"),
                         "d_train_hi": ci(dct - dL)[1] if len(dct) else float("nan"),
                         "d_full": fcf - fL if len(dcf) else float("nan"),
                         "d_full_lo": ci(dcf - dL)[0] if len(dcf) else float("nan"),
                         "d_full_hi": ci(dcf - dL)[1] if len(dcf) else float("nan"),
                         "classes_missing_from_L0_test": miss,
                         "n_train_before_match": len(trc0), "n_control_train": len(ctr),
                         "control_feasible": cinfo["feasible"], "unit_rows_dropped": cinfo["unit_rows_dropped"],
                         "control_by_class": cinfo["by_class"],
                         "n_test_groups": int(len(np.unique(g[te]))),
                         "ci_few_groups": bool(len(np.unique(g[te])) < FEW_CI_GROUPS),
                         "seconds": round(time.time() - t0, 2)}
                    emit(r, mspec)
                    if log:
                        log(f"seed {seed} {label} {unit} fold {fid}: F={fL:.4f} d_full={r['d_full']:.4f}")
                    if mi == 0:
                        comp.append(_composition(cls, te, seed, unit, fid))
    rep = table_report("sensitivity", t)
    rep.config.update({"levels": list(levels), "models": [m if isinstance(m, str) else str(m) for m in models],
                       "seeds": list(seeds), "test_frac": test_frac, "train_cap": train_cap, "n_boot": n_boot,
                       "run_spec_digest": digest, "resumed_folds": sum(1 for k in done if k[1] != "row")})
    record_unit_checks(t, requested_levels, False, rep, defaults=DEFAULT_LEVELS)
    curve = summarize(pd.DataFrame(rows)) if rows else pd.DataFrame()
    rep.results["curve"] = curve
    rep.results["folds"] = pd.DataFrame(rows)
    rep.results["test_composition"] = pd.DataFrame(comp).fillna(0.0) if comp else pd.DataFrame()
    rep.results["invalid_levels"] = invalid
    few = sorted({r["unit"] for r in rows if r.get("ci_few_groups")})
    for u in few:
        ng = min(r["n_test_groups"] for r in rows if r.get("unit") == u and r.get("ci_few_groups"))
        rep.add(Finding("interval-few-groups", "sensitivity", "INFO",
                        f"level {u}: group-bootstrap intervals use as few as {ng} test groups (< {FEW_CI_GROUPS}) "
                        "and are not informative; compare seeds instead", u, {"min_test_groups": ng}))
    for u in sorted({r["unit"] for r in rows if r.get("control_feasible") is False}):
        bad = [r for r in rows if r.get("unit") == u and r.get("control_feasible") is False]
        rep.add(Finding("control-infeasible", "sensitivity", "WARN",
                        f"level {u}: in {len(bad)} fold(s) the row-random pool lacks a class the level trains on, "
                        "so no composition-matched control exists; C_train, C_full, d_train and d_full are not "
                        "computed for those folds", u, {"folds": len(bad)}))
    dropped = [r for r in rows if r.get("unit_rows_dropped")]
    for u in sorted({r["unit"] for r in dropped}):
        mx = max(r["unit_rows_dropped"] / max(1, r["n_train_before_match"]) for r in dropped if r["unit"] == u)
        rep.add(Finding("control-reduced-training", "sensitivity", "INFO",
                        f"level {u}: the level's training set was reduced by up to {mx:.2%} so that its class "
                        "counts equal those available to the row-random control", u, {"max_share_dropped": mx}))
    for u in sorted({i["unit"] for i in invalid}):
        rs = sorted({r for i in invalid if i["unit"] == u for r in i["reasons"]})
        rep.add(Finding(f"invalid-{u.split(':')[0]}", "unit-validity", "WARN",
                        f"level {u} not scored (no valid split): " + "; ".join(rs), u, {"reasons": rs}))
    return rep


def summarize(folds: pd.DataFrame) -> pd.DataFrame:
    """Mean over folds, then over seeds, per (unit, model). Folds whose control was infeasible
    have no control values and are counted in ``n_folds_control_infeasible``."""
    num = [c for c in ("F", "C_train", "C_full", "d_raw", "d_train", "d_full", "test_attack_share") if c in folds]
    per_seed = folds.groupby(["unit", "model", "seed"], sort=False)[num].mean().reset_index()
    out = per_seed.groupby(["unit", "model"], sort=False)[num].agg(["mean", "std"])
    out.columns = [f"{a}_{b}" for a, b in out.columns]
    out = out.reset_index()
    out["n_seeds"] = per_seed.groupby(["unit", "model"], sort=False).size().to_numpy()
    if "control_feasible" in folds:
        cnt = folds.assign(_u=folds["control_feasible"].eq(False)).groupby(["unit", "model"], sort=False)["_u"].sum()
        out["n_folds_control_infeasible"] = cnt.reindex(pd.MultiIndex.from_frame(out[["unit", "model"]])).to_numpy().astype(int)
    return out
