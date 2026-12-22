"""Portable P40/P41 analysis core, preparation draft.

No project-specific file access, pickle loading, network access or exports.
Inputs must be an authorised in-memory analytical DataFrame: one unique
station/date row, observed or reconstructed nonnegative integer gr_sum,
calendar time_id (calendar days from a caller-selected origin), categorical
station and weekday, pressure changes in 5 hPa units (current minus preceding
calendar day), station-centred pressures in 10 hPa units (using the original
reference domains), precipitation in mm, and 22 daily lag temperatures in C.

Supply the COMPLETE original temperature-basis reference domain, not only
the final analysis period. Crossbasis knots and centring depend on that
domain. Time/previous-pressure splines are constructed on the selected
analysis sample. This module does not reconstruct suppressed clinical counts,
raw weather, historical pressure reference domains or sample QC exclusions.
The caller is responsible for those verified upstream operations.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json

import numpy as np
import pandas as pd

PRECIP = tuple(f"suma_opadu_{part}_{day}" for day in ("0", "m1")
               for part in ("dzien", "noc"))
TEMP = tuple(f"temp_lag_{j}" for j in range(22))
CB = tuple(f"temp_cb_{j}_{k}" for j in range(1, 5) for k in range(1, 5))
PRESS = ("p_diff_5", "p_m1_centered_10", "p0_centered_10")
COMMON = " + ".join((*PRECIP, "C(kod_st)", "C(dzien_tygodnia)",
                    "cr(time_id, df=14, constraints='center')"))
FORMULAS = {
    "P40": "gr_sum ~ p_diff_5 + " + COMMON
           + " + cr(p_m1_centered_10, df=4, constraints='center') + " + " + ".join(CB),
    "P41": "gr_sum ~ p0_centered_10 + " + COMMON + " + " + " + ".join(CB),
}
CONTRASTS = {"P40": ("p_diff_5", -1.0), "P41": ("p0_centered_10", -0.5)}
METRICS = ("Beta", "SE", "ECR", "CI_lower", "CI_upper", "Change_pct", "p_value")
Z = 1.96
DK_MAXLAG = 14


def single_blas_thread():
    """Limit BLAS threads when threadpoolctl is available."""
    try:
        from threadpoolctl import threadpool_limits
        return threadpool_limits(limits=1, user_api="blas")
    except ImportError:
        return nullcontext()


def required(condition, message):
    if not bool(condition):
        raise ValueError(message)


def calendar_dates(values):
    d = pd.to_datetime(values, errors="raise", format="mixed")
    required(not d.isna().any(), "Missing date")
    required(d.dt.tz is None and d.eq(d.dt.normalize()).all(),
             "Dates must be timezone-naive calendar dates at midnight")
    return d


def validate_frame(frame, origin):
    required(isinstance(frame, pd.DataFrame), "Expected pandas DataFrame")
    required(frame.columns.is_unique, "Duplicate column names")
    columns = ("date", "kod_st", "dzien_tygodnia", "time_id", "gr_sum", *PRESS, *PRECIP, *TEMP)
    missing = sorted(set(columns) - set(frame.columns))
    required(not missing, "Missing input columns: " + ", ".join(missing))
    required(len(frame) > 0, "Empty reference domain")
    d = calendar_dates(frame.date)
    s = frame.kod_st.astype("string")
    required(not s.isna().any() and not s.str.strip().eq("").any(), "Missing station")
    required(not s.str.strip().ne(s).any(), "Station code includes surrounding whitespace")
    required(not pd.MultiIndex.from_arrays([s, d]).duplicated().any(),
             "Duplicate station/date keys")
    w = frame.dzien_tygodnia
    required(not w.isna().any() and not w.astype("string").str.strip().eq("").any(),
             "Missing weekday")
    # Require the supplied labels to be a consistent one-to-one encoding of weekdays.
    pairs = pd.DataFrame({"weekday": d.dt.dayofweek.to_numpy(), "label": w.astype(str).to_numpy()}).drop_duplicates()
    required(pairs.weekday.is_unique and pairs.label.is_unique, "Inconsistent weekday encoding")
    numeric = ["time_id", "gr_sum", *PRESS, *PRECIP, *TEMP]
    for name in numeric:
        required(pd.api.types.is_numeric_dtype(frame[name]) and not pd.api.types.is_bool_dtype(frame[name]),
                 f"Expected numeric column: {name}")
        required(np.isfinite(frame[name].to_numpy(dtype=float)).all(), f"Nonfinite input: {name}")
    y = frame.gr_sum.to_numpy(dtype=float)
    required((y >= 0).all() and (y == np.floor(y)).all(), "Counts must be nonnegative integers")
    required((frame[list(PRECIP)].to_numpy(float) >= 0).all(), "Negative precipitation")
    expected = (d - pd.Timestamp(origin)).dt.days.to_numpy()
    required(np.array_equal(frame.time_id.to_numpy(float), expected), "Incorrect calendar time_id")
    return d


def temperature_crossbasis(frame):
    from patsy import dmatrix

    T = frame[list(TEMP)].to_numpy(float)
    required(T.shape == (len(frame), 22) and np.isfinite(T).all(),
             "Invalid temperature history")
    bt = np.asarray(dmatrix("cr(x, df=4, constraints='center') - 1",
                           {"x": T.ravel()}, return_type="dataframe", eval_env=-1))
    bt = bt.reshape(len(T), 22, 4)
    bl = np.asarray(dmatrix("cr(lag, df=4) - 1",
                           {"lag": np.arange(22, dtype=float)}, eval_env=-1))
    return np.einsum("nlj,lk->njk", bt, bl, optimize=True).reshape(len(T), 16)


def select_period(frame, start, end):
    d = calendar_dates(frame.date)
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    required(start <= end, "Invalid analysis period")
    mask = d.between(start, end)
    required(mask.any(), "Empty analysis sample")
    return frame.loc[mask].reset_index(drop=True)


def prepare_primary(reference, *, origin, start, end):
    """Regenerate the 4x4 crossbasis before selecting the analysis period.

    Preserves input row order and categorical encodings; returns only an
    in-memory selected DataFrame. Existing CB columns are not trusted inputs.
    """
    validate_frame(reference, origin)
    data = reference.copy()
    basis = temperature_crossbasis(data)
    for i, name in enumerate(CB):
        data[name] = basis[:, i]
    return select_period(data, start, end)


def make_design(selected, model):
    import patsy

    required(model in FORMULAS, "Unknown model")
    y, X = patsy.dmatrices(FORMULAS[model], selected, return_type="dataframe",
                           NA_action="raise", eval_env=-1)
    cols = list(X.columns)
    y = y.iloc[:, 0].to_numpy(float)
    X = X.to_numpy(dtype=float)
    t = selected.time_id.to_numpy(dtype=np.int64)
    required(len(y) == len(X) == len(t) == len(selected), "Unexpected design row removal")
    required(np.array_equal(y, selected.gr_sum.to_numpy(float)), "Outcome order mismatch")
    required(np.isfinite(X).all(), "Nonfinite design")
    term, scale = CONTRASTS[model]
    required(cols.count(term) == 1, "Pressure term missing or duplicated")
    c = np.zeros(len(cols))
    c[cols.index(term)] = scale
    return y, X, t, c, cols


def fit_design(y, X, t, c):
    import statsmodels.api as sm
    from statsmodels.stats.sandwich_covariance import cov_nw_groupsum, weights_bartlett
    from scipy.stats import norm

    fit = sm.GLM(y, X, family=sm.families.Poisson()).fit()
    required(fit.converged and int(fit.df_model) + 1 == X.shape[1], "Fit failed or rank changed")
    v = np.asarray(cov_nw_groupsum(fit, nlags=DK_MAXLAG, time=t,
                                  weights_func=weights_bartlett, use_correction="hac"))
    required(v.shape == (X.shape[1], X.shape[1]) and np.isfinite(v).all(), "Invalid DK covariance")
    beta, var = float(c @ fit.params), float(c @ v @ c)
    required(np.isfinite(beta) and np.isfinite(var) and var > 0, "Invalid contrast variance")
    se = float(np.sqrt(var))
    r = dict(Beta=beta, SE=se, ECR=float(np.exp(beta)),
             CI_lower=float(np.exp(beta-Z*se)), CI_upper=float(np.exp(beta+Z*se)),
             Change_pct=float(100*np.expm1(beta)), p_value=float(2*norm.sf(abs(beta/se))))
    required(np.isfinite(list(r.values())).all(), "Nonfinite result")
    return r, dict(Converged=bool(fit.converged), N=len(y), Parameters=X.shape[1],
                   DK_maxlag=DK_MAXLAG, CI_critical_value=Z)


def fit_primary(reference, *, origin, start, end):
    with single_blas_thread():
        selected = prepare_primary(reference, origin=origin, start=start, end=end)
        results = []
        for model in FORMULAS:
            y, X, t, c, _ = make_design(selected, model)
            metrics, info = fit_design(y, X, t, c)
            results.append(dict(Model=model, **info, **metrics))
    return pd.DataFrame(results)


def synthetic_reference():
    """Invented fixture, independent of all research inputs and results."""
    rng = np.random.default_rng(81573)
    origin = pd.Timestamp("2001-01-01")
    days = 210
    parts = []
    for i in range(8):
        d = pd.DataFrame({"date": pd.date_range(origin, periods=days),
                          "kod_st": f"DEMO-{i+1:02d}", "time_id": np.arange(days)})
        d["dzien_tygodnia"] = d.date.dt.dayofweek
        pressure = rng.normal(1000+i, 7, days+1)
        d["p_diff_5"] = np.diff(pressure)/5
        d["p0_centered_10"] = (pressure[1:]-pressure[1:].mean())/10
        d["p_m1_centered_10"] = (pressure[:-1]-pressure[:-1].mean())/10
        for name in PRECIP:
            d[name] = rng.gamma(0.9, 1.5, days)
        history = rng.normal(12+i*0.2, 5, days+21)
        history += 4*np.sin(np.arange(days+21)/35)
        for j, name in enumerate(TEMP):
            d[name] = history[21-j:21-j+days]
        d["gr_sum"] = rng.poisson(np.exp(1.7 + 0.05*i - 0.013*d.p_diff_5))
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def smoke_test():
    ref = synthetic_reference()
    pd.testing.assert_frame_equal(ref, synthetic_reference())
    origin, start, end = "2001-01-01", "2001-01-01", "2001-06-30"
    for kind in ("duplicate", "negative_count", "bad_time", "missing", "infinite"):
        bad = ref.copy()
        if kind == "duplicate":
            bad = pd.concat([bad, bad.iloc[[0]]], ignore_index=True)
        elif kind == "negative_count":
            bad.loc[0, "gr_sum"] = -1
        elif kind == "bad_time":
            bad.loc[0, "time_id"] = 1
        elif kind == "missing":
            bad = bad.drop(columns=TEMP[0])
        else:
            bad.loc[0, TEMP[0]] = np.inf
        try:
            validate_frame(bad, origin)
        except ValueError:
            pass
        else:
            raise RuntimeError(f"Invalid synthetic input accepted: {kind}")
    r = fit_primary(ref, origin=origin, start=start, end=end)
    required(len(r) == 2 and r.Converged.all(), "Synthetic fit incomplete")
    required(r.N.eq(8*181).all() and r.Parameters.tolist() == [53, 49],
             "Synthetic sample or dimensions changed")
    required((r.CI_lower < r.ECR).all() and (r.ECR < r.CI_upper).all(),
             "Invalid synthetic confidence intervals")
    required(r.p_value.between(0, 1).all(), "Invalid synthetic p-values")
    print("SYNTHETIC INPUT CONTRACT: PASSED (5 rejection tests)")
    print(r.to_string(index=False))
    print("PORTABLE PRIMARY MODELS — SYNTHETIC SMOKE TEST: PASSED")
    return r


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", action="store_true", required=True,
                        help="Run using only invented in-memory inputs")
    parser.parse_args()
    smoke_test()
