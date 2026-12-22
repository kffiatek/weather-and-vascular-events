"""Portable extended count-regression core (Phase 3B.3A draft).

Requires Portable_Primary_Models.py. No study paths, file access, clinical
data, arbitrary formula evaluation or network calls. All inputs are caller-
supplied in-memory analytical frames with verified pressure centring, time
index, reconstructed outcome counts and temperature histories. The
temperature basis is constructed over the supplied complete reference
domain; sample-specific time and pressure splines are constructed only
after selecting dates/stations. QC exclusions restrict the already-fitted
design basis (not a newly estimated spline basis).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import numpy as np
import pandas as pd
import Portable_Primary_Models as primary

VARIANTS = ((7,4,4),(14,4,4),(21,4,4),(21,3,4),(21,5,4),(21,4,3),(21,4,5))
STANDARD = (21,4,4)
OUTCOMES = ("gr_sum", *(f"gr_{i}" for i in range(1,8)), "gr_sum_no_hf")
BANDWIDTHS = (0,3,7,14,21,28)


def keys(frame):
    d = primary.calendar_dates(frame.date)
    s = frame.kod_st.astype("string")
    primary.required(not s.isna().any(), "Missing station code")
    ix = pd.MultiIndex.from_arrays([s, d], names=["kod_st","date"])
    primary.required(ix.is_unique, "Duplicate station/date keys")
    return ix


def basis_names(variant):
    primary.required(variant in VARIANTS, "Unsupported temperature variant")
    _,dt,dl=variant
    return tuple(f"temp_cb_{j}_{k}" for j in range(1,dt+1) for k in range(1,dl+1))


def crossbasis(reference, variant=STANDARD):
    from patsy import dmatrix
    names=basis_names(variant)
    lag,dt,dl=variant
    T=reference[list(primary.TEMP[:lag+1])].to_numpy(float)
    primary.required(len(T)>0 and np.isfinite(T).all(),"Invalid reference temperatures")
    bt=np.asarray(dmatrix(f"cr(x, df={dt}, constraints='center') - 1",
                {"x":T.ravel()},return_type="dataframe",eval_env=-1)).reshape(len(T),lag+1,dt)
    bl=np.asarray(dmatrix(f"cr(lag, df={dl}) - 1",
                {"lag":np.arange(lag+1,dtype=float)},eval_env=-1))
    cb=np.einsum("nlj,lk->njk",bt,bl,optimize=True).reshape(len(T),len(names))
    return cb


def outcome_values(frame,outcome):
    primary.required(outcome in OUTCOMES, "Unsupported outcome")
    if outcome=="gr_sum_no_hf":
        y=frame.gr_sum.to_numpy(float)-frame.gr_2.to_numpy(float)
    else:
        y=frame[outcome].to_numpy(float)
    primary.required(np.isfinite(y).all() and (y>=0).all() and np.equal(y,np.floor(y)).all(),
                     "Invalid count outcome")
    return y


def formula(mode,outcome="gr_sum",variant=STANDARD,crude=False):
    primary.required(mode in primary.CONTRASTS and outcome in OUTCOMES, "Unknown model or outcome")
    if crude:
        return f"{outcome} ~ {primary.CONTRASTS[mode][0]}"
    rhs=primary.FORMULAS[mode].split("~",1)[1].strip()
    # Replace the standard temperature terms with the explicit supported variant.
    prefix=rhs.rsplit(" + " + " + ".join(primary.CB),1)[0]
    return f"{outcome} ~ {prefix} + " + " + ".join(basis_names(variant))


def select_sample(frame,*,start,end,outcome="gr_sum",exclude_zero_stations=False):
    d=primary.select_period(frame,start,end)
    if exclude_zero_stations:
        y=outcome_values(d,outcome)
        totals=pd.Series(y,index=d.index).groupby(d.kod_st,observed=True).transform("sum")
        d=d.loc[totals>0].reset_index(drop=True)
        primary.required(len(d)>0,"No outcome-positive stations")
    return d


@dataclass
class Design:
    y: np.ndarray
    X: np.ndarray
    time: np.ndarray
    contrast: np.ndarray
    columns: tuple
    keys: pd.MultiIndex


def build_design(selected, reference, basis, *, mode, outcome="gr_sum", variant=STANDARD,
                 crude=False, remove_unused_categories=False):
    import patsy
    names=basis_names(variant)
    d=selected.copy()
    ix=keys(d)
    source_ix=keys(reference)
    loc=source_ix.get_indexer(ix)
    primary.required((loc>=0).all(),"Sample keys outside reference domain")
    d[outcome]=outcome_values(d,outcome)
    if not crude:
        basis=np.asarray(basis)
        primary.required(basis.shape==(len(reference),len(names)) and np.isfinite(basis).all(),
                         "Invalid supplied regenerated basis")
        for i,name in enumerate(names):
            d[name]=basis[loc,i]
    if remove_unused_categories:
        for name in ("kod_st","dzien_tygodnia"):
            if isinstance(d[name].dtype,pd.CategoricalDtype):
                d[name]=d[name].cat.remove_unused_categories()
    y,X=patsy.dmatrices(formula(mode,outcome,variant,crude),d,return_type="dataframe",
                       NA_action="raise",eval_env=-1)
    y=y.iloc[:,0].to_numpy(float)
    cols=tuple(X.columns)
    X=X.to_numpy(float)
    t=d.time_id.to_numpy(np.int64)
    primary.required(len(y)==len(d) and np.array_equal(y,d[outcome].to_numpy(float)),
                     "Response row order mismatch")
    primary.required(np.isfinite(X).all(),"Nonfinite design")
    term,scale=primary.CONTRASTS[mode]
    primary.required(cols.count(term)==1,"Contrast term missing or duplicated")
    c=np.zeros(len(cols));c[cols.index(term)]=scale
    return Design(y,X,t,c,cols,ix)


def restrict_design(design,mask):
    mask=np.asarray(mask)
    primary.required(mask.dtype.kind=="b" and mask.shape==(len(design.y),) and mask.any(),
                     "Invalid frozen-design mask")
    return Design(design.y[mask],design.X[mask],design.time[mask],
                  design.contrast.copy(),design.columns,design.keys[mask])


def temperature_qc_keep(design, flagged):
    """Exclude specified station dates and all subsequent dates within 21 days.
    'flagged' has one row per flagged measurement (kod_st,date).
    """
    st=np.asarray(design.keys.get_level_values("kod_st"),dtype=str)
    dates=pd.DatetimeIndex(design.keys.get_level_values("date"))
    bad=np.zeros(len(st),dtype=bool)
    for r in flagged.itertuples(index=False):
        code=str(r.kod_st)
        day=pd.Timestamp(r.date)
        bad |= (st==code)&(dates>=day)&(dates<=day+pd.Timedelta(days=21))
    return ~bad


def fit(design,bandwidths=(14,)):
    import statsmodels.api as sm
    from statsmodels.stats.sandwich_covariance import cov_nw_groupsum,weights_bartlett
    from scipy.stats import norm
    y,X,t,c=design.y,design.X,design.time,design.contrast
    primary.required(np.isfinite(y).all() and np.isfinite(X).all(),"Nonfinite inputs")
    primary.required(all(b in BANDWIDTHS for b in bandwidths) and len(set(bandwidths))==len(bandwidths),
                     "Unsupported or duplicate DK bandwidth")
    f=sm.GLM(y,X,family=sm.families.Poisson()).fit()
    primary.required(f.converged and int(f.df_model)+1==X.shape[1],"Nonconvergent or rank-deficient model")
    beta=float(c@f.params)
    records={}
    for b in bandwidths:
        V=np.asarray(cov_nw_groupsum(f,nlags=b,time=t,weights_func=weights_bartlett,use_correction="hac"))
        var=float(c@V@c)
        primary.required(np.isfinite(V).all() and np.isfinite(var) and var>0,"Invalid DK covariance")
        se=float(np.sqrt(var)); z=1.96
        records[b]=dict(Beta=beta,SE=se,ECR=float(np.exp(beta)),CI_lower=float(np.exp(beta-z*se)),
                        CI_upper=float(np.exp(beta+z*se)),Change_pct=float(100*np.expm1(beta)),
                        p_value=float(2*norm.sf(abs(beta/se))))
        primary.required(np.isfinite(list(records[b].values())).all(),"Nonfinite contrast")
    mu=np.asarray(f.mu)
    expected_zeros=float(np.exp(-mu).sum())
    info=dict(N=len(y),Parameters=X.shape[1],Events=int(y.sum()),
              Stations=design.keys.get_level_values("kod_st").nunique(),
              Dates=design.keys.get_level_values("date").nunique(),AIC=float(f.aic),
              Pearson_dispersion=float(f.pearson_chi2/f.df_resid),
              Observed_zeros=int(np.count_nonzero(y==0)),Expected_zeros=expected_zeros,
              Zero_ratio=float(np.count_nonzero(y==0)/expected_zeros),
              Full_rank=True,Converged=True)
    return records,info


def fdr_bh(p):
    from statsmodels.stats.multitest import multipletests
    p=np.asarray(p,dtype=float)
    primary.required(p.ndim==1 and len(p)>0 and np.isfinite(p).all() and ((0<=p)&(p<=1)).all(),
                     "Invalid p-value vector")
    return multipletests(p,method="fdr_bh")[1]


def smoke_test():
    ref=primary.synthetic_reference()
    rng=np.random.default_rng(81459)
    for j in range(1,8):
        ref[f"gr_{j}"]=rng.poisson(1.0,size=len(ref))
    ref.loc[ref.kod_st.eq("DEMO-01"),"gr_1"]=0
    ref["gr_sum"]=ref[[f"gr_{j}" for j in range(1,8)]].sum(axis=1)
    primary.validate_frame(ref,"2001-01-01")
    start,end="2001-01-01","2001-06-30"
    sel=select_sample(ref,start=start,end=end)
    with primary.single_blas_thread():
        cb=crossbasis(ref,STANDARD)
        np.testing.assert_allclose(cb,primary.temperature_crossbasis(ref),rtol=1e-10,atol=1e-10)
        d=build_design(sel,ref,cb,mode="P40")
        r,info=fit(d,BANDWIDTHS)
        primary.required(len(r)==6 and info["Parameters"]==53,"Bandwidth smoke test failed")
        g=select_sample(ref,start=start,end=end,outcome="gr_1",exclude_zero_stations=True)
        primary.required(g.kod_st.nunique()==7 and len(g)==7*181,"Zero-station filter failed")
        variant=(21,4,3)
        v=crossbasis(ref,variant)
        gd=build_design(g,ref,v,mode="P41",outcome="gr_1",variant=variant,remove_unused_categories=True)
        _,gi=fit(gd)
        primary.required(gi["Parameters"]==44,"Variant design dimensions failed")
        flags=pd.DataFrame({"kod_st":["DEMO-02"],"date":["2001-03-01"]})
        keep=temperature_qc_keep(d,flags)
        fd=restrict_design(d,keep)
        primary.required(len(d.y)-len(fd.y)==22,"Frozen QC mask failed")
        np.testing.assert_array_equal(fd.X,d.X[keep])
        fit(fd)
        crude=build_design(sel,ref,None,mode="P41",crude=True)
        _,ci=fit(crude)
        primary.required(ci["Parameters"]==2,"Crude dimensions failed")
        nh=build_design(sel,ref,cb,mode="P40",outcome="gr_sum_no_hf")
        np.testing.assert_array_equal(nh.y,sel.gr_sum-sel.gr_2)
        fit(nh)
        np.testing.assert_allclose(fdr_bh([.01,.04,.03,.20]),[.04,.0533333333333,.0533333333333,.20])
    print("EXTENDED SYNTHETIC TEST: PASSED (5 fits, 10 contrasts; frozen mask, variant and BH)")
    return True


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--synthetic",action="store_true",required=True)
    p.parse_args()
    smoke_test()
