"""Poisson residuals, numerical stationarity, design equivalence and ACF.
The study's S4C convention is calendar_acfs (Pearson residuals paired at
actual calendar-day lags) with acf_summary ddof=1. Observation-index
ACFs are diagnostic alternatives only. Missing dates are not imputed.

All inputs are caller-supplied in-memory arrays. No research files are read.
The directly executed example uses invented data only.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import linalg, special, stats, optimize
import Portable_Historical_Models as core

def require(test, message):
    if not bool(test):
        raise AssertionError(message)

ACF_LAGS=tuple(range(1,29))
STD_LIMIT=1e-6
DEC_LIMIT=1e-8

def residual(y,mu,name):
    require(np.isfinite(mu).all() and (mu>0).all(),"Nonpositive fitted mean")
    e=y-mu
    if name=="Pearson":return e/np.sqrt(mu)
    if name=="Response":return e
    if name=="Working":return e/mu
    if name=="Anscombe":return 1.5*(np.power(y,2/3)-np.power(mu,2/3))/np.power(mu,1/6)
    require(name=="Deviance","Unknown residual type")
    d=2*(special.xlogy(y,y/mu)-e)
    require(d.min()>=-1e-10,"Negative squared deviance residual")
    return np.sign(e)*np.sqrt(np.maximum(d,0))

def acf_vector(r,method):
    r=np.asarray(r,float);n=len(r)
    require(n>max(ACF_LAGS)+2 and np.isfinite(r).all(),"Invalid residual series")
    centered=r-r.mean();ss=centered@centered
    require(ss>0,"Constant residual series")
    vals=[]
    for k in ACF_LAGS:
        if method=="Pairwise_Pearson":
            u=r[:-k];v=r[k:];u=u-u.mean();v=v-v.mean()
            val=(u@v)/np.sqrt((u@u)*(v@v))
        else:
            val=(centered[:-k]@centered[k:])/ss
            if method=="Global_mean_adjusted":val*=n/(n-k)
        vals.append(val)
    require(np.isfinite(vals).all(),"Nonfinite residual ACF")
    return np.asarray(vals)

def station_acfs(y,mu,station,date,kind,method):
    r=residual(y,mu,kind);vals=[]
    for st in sorted(set(station)):
        ii=np.flatnonzero(station==st)
        ii=ii[np.argsort(date[ii],kind="stable")]
        vals.append(acf_vector(r[ii],method))
    return np.stack(vals)

def acf_summary(a,b,ddof):
    require(a.shape==b.shape and a.shape[1]==28,"ACF matrix dimensions")
    rows=[]
    for j,k in enumerate(ACF_LAGS):
        x=a[:,j];y=b[:,j];rec=dict(Lag=k,Stations=len(x))
        for label,v in (("P3",x),("P6",y)):
            rec.update({f"{label}_mean":v.mean(),f"{label}_SD":v.std(ddof=ddof),
                        f"{label}_median":np.median(v),f"{label}_Q1":np.quantile(v,.25),
                        f"{label}_Q3":np.quantile(v,.75),f"{label}_minimum":v.min(),
                        f"{label}_maximum":v.max()})
        rec["Mean_difference_P6_minus_P3"]=(y-x).mean()
        rec["Stations_with_lower_absolute_ACF"]=int((np.abs(y)<np.abs(x)).sum())
        rows.append(rec)
    return rows

def stationarity(X,y,b):
    # Column scaling controls numerical condition, while standardized score
    # and Newton decrement are invariant to the scaling.
    mu=np.exp(X@b);n,p=X.shape
    scale=np.sqrt(np.einsum("ij,ij->j",X,X)/n)
    require((scale>0).all() and np.isfinite(mu).all(),"Invalid optimum check")
    Z=X/scale;g=Z.T@(y-mu);I=Z.T@(Z*mu[:,None])
    factor=linalg.cho_factor(I,lower=True,check_finite=False)
    step=linalg.cho_solve(factor,g,check_finite=False)
    std=float(np.max(np.abs(g)/np.sqrt(np.diag(I))))
    dec=float(g@step)
    raw=float(np.max(np.abs(X.T@(y-mu))))
    bound=float(STD_LIMIT*np.max(np.sqrt(np.diag(I))*scale))
    return dict(Maximum_absolute_score=raw,Maximum_standardised_score=std,
        Newton_decrement_squared=dec,Absolute_score_bound_from_standardised_threshold=bound,
        Numerical_optimality_verified=bool(raw<=bound and std<=STD_LIMIT and 0<=dec<=DEC_LIMIT))

def equivalence(X45,X50):
    require(X45.shape==X50.shape,"Equivalent designs must have same dimensions")
    # Independent least-squares recovery of full invertible linear change of basis.
    T,_,rank,_=linalg.lstsq(X50,X45,lapack_driver="gelsy")
    mx=float(np.max(np.abs(X50@T-X45)))
    rank_t=int(np.linalg.matrix_rank(T))
    return dict(Design_columns=X45.shape[1],Design_mapping_rank=rank_t,
       Design_reconstruction_max_difference=mx,
       Invertible_design_mapping=bool(rank==rank_t==X45.shape[1] and np.allclose(X50@T,X45,atol=1e-10,rtol=1e-10)))

def _diagnostic_synthetic_test():
    rng=np.random.default_rng(20261222)
    n=720;r=rng.normal(size=n)
    ref=np.correlate(r-r.mean(),r-r.mean(),mode="full")[n-1:]
    require(np.allclose(acf_vector(r,"Global_mean_biased"),ref[1:29]/ref[0],rtol=1e-12,atol=1e-12),"ACF synthetic mismatch")
    require(np.allclose(acf_vector(r,"Pairwise_Pearson"),[np.corrcoef(r[:-k],r[k:])[0,1] for k in ACF_LAGS]),"Pairwise ACF mismatch")
    X=np.column_stack([np.ones(n),rng.normal(size=(n,4))])
    y=rng.poisson(np.exp(X@np.array([2.,.1,-.2,.1,.04])))
    f=core.poisson(X,y)
    opt=stationarity(X,y,f.params)
    require(f.converged and opt["Numerical_optimality_verified"],"Synthetic Poisson stationarity failed")
    T=np.eye(5);T[2,1]=.8;T[4,4]=2
    require(equivalence(X,X@T)["Invertible_design_mapping"],"Synthetic equivalent designs not matched")
    require(not equivalence(X,np.column_stack([X[:,:4],rng.normal(size=n)]))["Invertible_design_mapping"],"Non-equivalent design accepted")
    f2=core.poisson(X@T,y)
    require(f2.converged and np.allclose(f.fitted,f2.fitted,rtol=1e-8,atol=1e-8),"Synthetic equivalent fitted means differ")
    require(np.isfinite(residual(y,f.fitted,"Deviance")).all(),"Invalid synthetic residuals")
    print("S4 DIAGNOSTIC CORE — SYNTHETIC TESTS: PASSED",flush=True)

def calendar_acfs(y,mu,station,date):
    r=residual(y,mu,"Pearson")
    output=[];matched_pairs=[];observation_pairs=[]
    for st in sorted(set(station)):
        ii=np.flatnonzero(station==st)
        ix=pd.DatetimeIndex(date[ii]).normalize()
        require(ix.is_unique and not ix.hasnans,"Invalid station calendar")
        rr=r[ii];row=[];counts=[];obs=[]
        for k in ACF_LAGS:
            j=ix.get_indexer(ix+pd.Timedelta(days=k))
            keep=j>=0
            x=rr[keep];z=rr[j[keep]]
            require(len(x)>2 and np.std(x)>0 and np.std(z)>0,"Degenerate lag-specific pairs")
            row.append(float(np.corrcoef(x,z)[0,1]))
            counts.append(len(x));obs.append(len(ii)-k)
        output.append(row);matched_pairs.append(counts);observation_pairs.append(obs)
    return np.asarray(output),np.sum(matched_pairs,axis=0),np.sum(observation_pairs,axis=0)

def _calendar_synthetic_test():
    rng=np.random.default_rng(20261222)
    days=pd.date_range("2020-01-01",periods=120).delete([2,4,50,88])
    y=rng.poisson(5,size=len(days));mu=np.full(len(y),5.)
    vals,pairs,obs=calendar_acfs(y,mu,np.repeat("A",len(y)),days.to_numpy())
    r=pd.Series((y-mu)/np.sqrt(mu),index=days).reindex(pd.date_range(days.min(),days.max()))
    expected=np.array([r.autocorr(lag=k) for k in ACF_LAGS])
    require(np.allclose(vals[0],expected,atol=1e-12,rtol=1e-12) and pairs[0]<obs[0],"Calendar lag synthetic test failed")
    print("CALENDAR-LAG SYNTHETIC TEST: PASSED")

def synthetic_test():
    _diagnostic_synthetic_test()
    _calendar_synthetic_test()
    print("Portable_Historical_Diagnostics: SYNTHETIC TESTS PASSED")


if __name__ == "__main__":
    synthetic_test()
