"""Portable advanced pressure-lag models, Phase 3B.3B.1 draft.

No file access, clinical records or project-specific paths. The caller supplies
verified analytical rows and the full temperature reference domain. Current
temperature basis: lags 0–21; prior basis: lags 1–21. Meteorological QC removes
rows from the original frozen design rather than rebuilding any spline.
"""
from __future__ import annotations
import argparse
import numpy as np
import pandas as pd
from scipy.stats import norm, chi2
import Portable_Primary_Models as primary
import Portable_Extended_Models as ext

MODELS=("P51","P52","P53","P54")
OUTCOMES=("gr_sum","gr_2")
NET={"P53":"p_change_8days_5","P54":"p_change_prior_7days_5"}
WINDOWS={"P40":((0,1),(0,1)),"P41":((0,),(0,1)),
         "P51":(tuple(range(9)),(0,1)),"P52":(tuple(range(1,9)),(1,)),
         "P53":((0,8),(0,1)),"P54":((1,8),(1,))}
METRICS=primary.METRICS
required=primary.required

def prior_only(model):
    required(model in MODELS,"Unsupported distributed model")
    return model in ("P52","P54")

def basis_names(prior):
    prefix="prior" if prior else "current"
    return tuple(f"{prefix}_temp_cb_{j}_{k}" for j in range(1,5) for k in range(1,5))

def crossbasis(reference,prior=False):
    from patsy import dmatrix
    T=reference[[f"temp_lag_{j}" for j in range(int(prior),22)]].to_numpy(float)
    required(len(T)>0 and np.isfinite(T).all(),"Invalid temperature reference")
    n,L=T.shape
    bt=np.asarray(dmatrix("cr(x, df=4, constraints='center') - 1",{"x":T.ravel()},
                         eval_env=-1)).reshape(n,L,4)
    bl=np.asarray(dmatrix("cr(lag, df=4) - 1",{"lag":np.arange(L,dtype=float)},eval_env=-1))
    return np.einsum("nlj,lk->njk",bt,bl,optimize=True).reshape(n,16)

def pressure_terms(model):
    first=int(prior_only(model))
    return (NET[model],) if model in NET else tuple(f"p_diff_lag_{j}" for j in range(first,8))

def formula(model,outcome):
    required(outcome in OUTCOMES,"Unsupported outcome")
    prior=prior_only(model)
    terms=(*pressure_terms(model), *primary.PRECIP[2*int(prior):],
           "C(kod_st)","C(dzien_tygodnia)",
           "cr(time_id, df=14, constraints='center')",
           "cr(p_m8_centered_10, df=4, constraints='center')",*basis_names(prior))
    return outcome+" ~ "+" + ".join(terms)

def vector(columns,terms,scale=-1.):
    c=np.zeros(len(columns))
    for term in terms:
        required(columns.count(term)==1,"Contrast term missing or duplicated")
        c[columns.index(term)]=scale
    return c

def build_design(selected,reference,basis,model,outcome):
    import patsy
    d=selected.copy()
    ix=ext.keys(d)
    loc=ext.keys(reference).get_indexer(ix)
    required((loc>=0).all(),"Sample outside temperature reference")
    names=basis_names(prior_only(model))
    basis=np.asarray(basis)
    required(basis.shape==(len(reference),16) and np.isfinite(basis).all(),"Invalid basis")
    for j,name in enumerate(names):d[name]=basis[loc,j]
    y=ext.outcome_values(d,outcome)
    d[outcome]=y
    Y,X=patsy.dmatrices(formula(model,outcome),d,return_type="dataframe",NA_action="raise",eval_env=-1)
    cols=tuple(X.columns); X=X.to_numpy(float)
    t=d.time_id.to_numpy(float)
    required(np.isfinite(t).all() and (t>=0).all() and np.equal(t,np.floor(t)).all(),
             "Invalid calendar index")
    required(np.array_equal(Y.iloc[:,0].to_numpy(float),y) and np.isfinite(X).all(),"Invalid design")
    return ext.Design(y,X,t.astype(np.int64),vector(cols,pressure_terms(model)),cols,ix)

def fit(d):
    import statsmodels.api as sm
    from statsmodels.stats.sandwich_covariance import cov_nw_groupsum,weights_bartlett
    required(np.isfinite(d.X).all() and np.isfinite(d.y).all() and
             (d.y>=0).all() and (d.y==np.floor(d.y)).all(),"Invalid fit inputs")
    f=sm.GLM(d.y,d.X,family=sm.families.Poisson()).fit()
    required(f.converged and int(f.df_model)+1==d.X.shape[1],"Nonconvergent or rank-deficient fit")
    v=np.asarray(cov_nw_groupsum(f,nlags=14,time=d.time,weights_func=weights_bartlett,use_correction="hac"))
    b=np.asarray(f.params)
    required(v.shape==(len(b),len(b)) and np.isfinite(v).all() and np.isfinite(b).all() and
             np.allclose(v,v.T,rtol=1e-9,atol=1e-10),"Invalid DK covariance")
    expected_zeros=float(np.exp(-np.asarray(f.mu)).sum())
    info=dict(N=len(d.y),Events=int(d.y.sum()),Parameters=len(b),
              Stations=d.keys.get_level_values("kod_st").nunique(),
              Dates=d.keys.get_level_values("date").nunique(),DK_maxlag=14,
              Log_likelihood=float(f.llf),AIC=float(f.aic),
              Pearson_dispersion=float(f.pearson_chi2/f.df_resid),
              Observed_zeros=int(np.count_nonzero(d.y==0)),Expected_zeros=expected_zeros,
              Zero_ratio=float(np.count_nonzero(d.y==0)/expected_zeros))
    return b,v,info

def contrast(b,v,c,z=1.96):
    estimate=float(c@b); variance=float(c@v@c)
    required(np.isfinite(variance) and variance>0,"Invalid contrast variance")
    se=float(np.sqrt(variance))
    res=dict(Beta=estimate,SE=se,ECR=float(np.exp(estimate)),
             CI_lower=float(np.exp(estimate-z*se)),CI_upper=float(np.exp(estimate+z*se)),
             Change_pct=float(100*np.expm1(estimate)),p_value=float(2*norm.sf(abs(estimate/se))))
    required(np.isfinite(list(res.values())).all(),"Nonfinite contrast")
    return res

def wald(b,v,R):
    R=np.asarray(R,float)
    required(R.ndim==2 and R.shape[1]==len(b) and np.linalg.matrix_rank(R)==len(R),"Invalid restriction")
    q=R@b; W=R@v@R.T
    required(np.isfinite(W).all(),"Nonfinite Wald covariance")
    value=float(q@np.linalg.solve(W,q))
    required(np.isfinite(value) and value>=-1e-10,"Invalid Wald statistic")
    return dict(Wald_chi2=max(0.,value),DF=len(R),p_value=float(chi2.sf(max(0.,value),len(R))))

def contrasts(model,columns):
    """Table-specific contrast vectors. S11A is 5 hPa PER lag, not 5 hPa total."""
    if model in primary.CONTRASTS:
        t,s=primary.CONTRASTS[model]
        yield "S8B","5-hPa lower exposure",vector(columns,[t],s),1.96,{"Cutoff":"2019-11-30"}
    elif model in NET:
        yield "S11C","5-hPa lower net pressure change",vector(columns,[NET[model]]),1.96,{}
    else:
        first=int(prior_only(model))
        for j in range(first,8):
            yield "S10C",f"Lag {j}",vector(columns,[f"p_diff_lag_{j}"]),float(norm.ppf(.975)),{"Lag":j}
        for start in range(first,2):
            yield "S11A",f"Cumulative lags {start}-7",vector(columns,[f"p_diff_lag_{j}" for j in range(start,8)]),1.96,{"First_lag":start,"Last_lag":7}

def wald_tests(model,columns):
    if model not in ("P51","P52"):return
    first=int(prior_only(model))
    R=np.array([vector(columns,[f"p_diff_lag_{j}"],1.) for j in range(first,8)])
    if not first:yield "S10D","Overall association",R,{"Test":"Overall association"}
    yield "S10D","Delayed association",R if first else R[1:],{"Test":"Delayed association"}
    yield "S11B","Equality of lag coefficients",R[1:]-R[0],{}

def exclusion_keep(d,flags,model):
    """Flags supplied by caller: unique (kod_st,date,Field) with Pressure or Rain_union."""
    required(set(flags.columns)=={"kod_st","date","Field"} and
             not flags.duplicated().any() and set(flags.Field).issubset({"Pressure","Rain_union"}),
             "Invalid flag registry")
    required(model in WINDOWS,"Unsupported exposure window")
    s=d.keys.get_level_values("kod_st").astype(str)
    dates=d.keys.get_level_values("date")
    bad=np.zeros(len(s),dtype=bool)
    for field,lags in zip(("Pressure","Rain_union"),WINDOWS[model]):
        f=flags.loc[flags.Field.eq(field)]
        if len(f)==0:continue
        ix=pd.MultiIndex.from_arrays([f.kod_st.astype(str),primary.calendar_dates(f.date)])
        required(ix.is_unique,"Duplicate exposure flags")
        for lag in lags:
            shifted=pd.MultiIndex.from_arrays([s,dates-pd.Timedelta(days=lag)])
            bad |= shifted.isin(ix)
    return ~bad

def nested_design(distributed,net,m):
    """Verify net-change design equals distributed design with equal lag coefficients."""
    required(m in ("P51","P52") and distributed.keys.equals(net.keys) and
             np.array_equal(distributed.y,net.y),"Different samples for nested comparison")
    lag=pressure_terms(m)
    name=NET["P53" if m=="P51" else "P54"]
    common=tuple(c for c in distributed.columns if c not in lag)
    required(common==tuple(c for c in net.columns if c!=name),"Non-pressure columns differ")
    ii=[distributed.columns.index(x) for x in lag]
    jj=[distributed.columns.index(x) for x in common]
    kk=[net.columns.index(x) for x in common]
    return (np.allclose(distributed.X[:,ii].sum(axis=1),net.X[:,net.columns.index(name)],rtol=1e-10,atol=1e-10)
            and np.allclose(distributed.X[:,jj],net.X[:,kk],rtol=1e-10,atol=1e-10))

def smoke_test():
    ref=primary.synthetic_reference()
    rng=np.random.default_rng(81584)
    ref["gr_2"]=rng.binomial(ref.gr_sum.to_numpy(),.3)
    for _,g in ref.groupby("kod_st",sort=False):
        p=rng.normal(1000,7,len(g)+8)
        for j in range(8):
            ref.loc[g.index,f"p_diff_lag_{j}"]=(p[8-j:8-j+len(g)]-p[7-j:7-j+len(g)])/5
        ref.loc[g.index,"p_m8_centered_10"]=(p[:len(g)]-p[:len(g)].mean())/10
    ref["p_change_8days_5"]=ref[[f"p_diff_lag_{j}" for j in range(8)]].sum(axis=1)
    ref["p_change_prior_7days_5"]=ref[[f"p_diff_lag_{j}" for j in range(1,8)]].sum(axis=1)
    with primary.single_blas_thread():
        cbs={k:crossbasis(ref,k) for k in (False,True)}
        np.testing.assert_allclose(cbs[False],ext.crossbasis(ref),rtol=1e-10,atol=1e-10)
        sel=primary.select_period(ref,"2001-01-01","2001-06-30")
        ds={}
        for m in MODELS:
            d=build_design(sel,ref,cbs[prior_only(m)],m,"gr_sum");ds[m]=d
            b,v,i=fit(d)
            for _,_,c,z,_ in contrasts(m,d.columns):contrast(b,v,c,z)
            for _,_,R,_ in wald_tests(m,d.columns):wald(b,v,R)
        required(nested_design(ds["P51"],ds["P53"],"P51"),"Failed nested 0–7 basis")
        required(nested_design(ds["P52"],ds["P54"],"P52"),"Failed nested 1–7 basis")
        flags=pd.DataFrame({"kod_st":["DEMO-02"],"date":["2001-03-01"],"Field":["Pressure"]})
        keep=exclusion_keep(ds["P51"],flags,"P51")
        required((~keep).sum()==9,"Wrong lag exclusion window")
        d=ext.restrict_design(ds["P51"],keep)
        np.testing.assert_array_equal(d.X,ds["P51"].X[keep]);fit(d)
        # Exact algebraic fixture independent of model fitting.
        a=contrast(np.array([.01,.02]),np.diag([.04,.09]),np.array([-1.,-1.]))
        required(np.isclose(a["Beta"],-.03) and np.isclose(a["SE"],np.sqrt(.13)),"Contrast algebra failed")
        required(np.isclose(wald(np.array([1.,2.]),np.eye(2),np.eye(2))["Wald_chi2"],5.),"Wald algebra failed")
    print("ADVANCED SYNTHETIC TEST: PASSED (5 fits; lag contrasts, Wald, nesting and frozen mask)")
    return True

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--synthetic",action="store_true",required=True)
    p.parse_args()
    smoke_test()
