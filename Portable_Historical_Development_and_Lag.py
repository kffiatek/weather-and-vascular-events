"""Historical exposure information, calendar-time DK, lag/Wald contrasts
and IRLS penultimate-weight covariance diagnostic.
Cumulative lower-pressure contrasts use -1 at each included lag.
Exposure standard deviations use ddof=0.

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

LAGS=(0,3,7,14,21,28)
BOUND=1e-8

def close(a,b,abs_tol,rel_tol):
    a=np.asarray(a);b=np.asarray(b)
    require(a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all(),"Array shape or finite check failed")
    return float(np.max(np.abs(a-b),initial=0)),int(np.count_nonzero(~np.isclose(a,b,atol=abs_tol,rtol=rel_tol)))

def vector(cols,terms,weights):
    c=np.zeros(len(cols))
    for term,w in zip(terms,weights,strict=True):
        require(cols.count(term)==1,"Contrast term missing or ambiguous: "+term)
        c[cols.index(term)]=w
    return c

def daily_influence(X,y,b,time):
    """Poisson inverse Fisher times daily scores; calendar time, no compressed gaps."""
    n,p=X.shape;time=np.asarray(time,np.int64);mu=np.exp(X@b)
    require(time.shape==(n,) and time.min()>=0 and np.isfinite(mu).all() and (mu>0).all(),"Invalid DK inputs")
    d=np.sqrt(np.einsum("ij,ij->j",X,X)/n)
    Z=X/d
    H=Z.T@(Z*mu[:,None])
    factor=linalg.cho_factor(H,lower=True,check_finite=False)
    U=np.zeros((int(time.max())+1,p))
    np.add.at(U,time,Z*(y-mu)[:,None])
    return linalg.cho_solve(factor,U.T,check_finite=False).T/d*np.sqrt(n/(n-p))

def dk(U,L):
    V=U.T@U
    for j in range(1,L+1):
        G=U[j:].T@U[:-j]
        V+=(1-j/(L+1))*(G+G.T)
    return (V+V.T)/2

def contrast(b,V,c):
    est=float(c@b);v=float(c@V@c)
    require(v>0 and np.isfinite(v),"Invalid contrast variance")
    se=np.sqrt(v);p=float(2*stats.norm.sf(abs(est/se)))
    return dict(Beta=est,SE=se,ECR=np.exp(est),CI_lower=np.exp(est-1.96*se),
                CI_upper=np.exp(est+1.96*se),Change_pct=100*np.expm1(est),
                p_value=p,Nominally_significant=p<.05)

def wald(b,V,R):
    require(np.linalg.matrix_rank(R)==len(R),"Dependent Wald restrictions")
    q=R@b;S=R@V@R.T
    stat=float(q@linalg.solve(S,q,assume_a="pos"))
    require(np.isfinite(stat) and stat>=0,"Invalid chi-square")
    p=float(stats.chi2.sf(stat,len(R)))
    return dict(Wald_chi2=stat,DF=len(R),p_value=p,Nominally_significant=p<.05)

def residualise(x,Z,w=None):
    """OLS/WLS projected residual. Scaled Cholesky for full-rank nuisance design."""
    n,p=Z.shape
    scale=np.sqrt(np.einsum("ij,ij->j",Z,Z)/n)
    require((scale>0).all(),"Zero nuisance column")
    Q=Z/scale
    if w is None:
        H=Q.T@Q;rhs=Q.T@x
    else:
        require(w.shape==(n,) and np.isfinite(w).all() and (w>0).all(),"Invalid weights")
        H=Q.T@(Q*w[:,None]);rhs=Q.T@(w*x)
    b=linalg.cho_solve(linalg.cho_factor(H,lower=True,check_finite=False),rhs,check_finite=False)
    r=x-Q@b
    return r

def exposure_info(X,j,mu,scale):
    x=X[:,j]; Z=np.delete(X,j,axis=1)
    r=residualise(x,Z); rw=residualise(x,Z,mu)
    rss=float(r@r);tss=float(np.sum((x-x.mean())**2))
    wrss=float(mu@(rw**2));wtss=float(mu@((x-np.average(x,weights=mu))**2))
    require(min(rss,tss,wrss,wtss)>0,"Degenerate exposure residualization")
    return dict(Raw_SD_hPa=x.std(ddof=0)*scale,R2=1-rss/tss,
                Residual_SD_hPa=r.std(ddof=0)*scale,
                Residual_variance_pct=100*rss/tss,OLS_R2=1-rss/tss,
                OLS_residual_SD_hPa=r.std(ddof=0)*scale,Weighted_R2=1-wrss/wtss,
                Weighted_residual_SD_hPa=np.sqrt(wrss/mu.sum())*scale,
                Fisher_information=wrss,Model_based_SE=1/np.sqrt(wrss))

def _development_synthetic_test():
    rng=np.random.default_rng(20261221)
    n=1200
    X=np.column_stack([np.ones(n),rng.normal(size=(n,4))])
    y=rng.poisson(np.exp(X@np.array([2.,.1,-.2,.1,.04])))
    fit=core.poisson(X,y);require(fit.converged,"Synthetic Poisson did not converge")
    # Include missing calendar dates to distinguish true-time lag arithmetic.
    time=np.repeat(np.arange(60),20)*2
    U=daily_influence(X,y,fit.params,time)
    mu=fit.fitted
    score=X*(y-mu)[:,None]
    bread=np.linalg.inv(X.T@(X*mu[:,None]))
    for L in LAGS:
        S=np.zeros((X.shape[1],X.shape[1]))
        groups={t:score[time==t].sum(axis=0) for t in np.unique(time)}
        for a,u in groups.items():
            for j in range(-L,L+1):
                if a+j in groups:S+=(1-abs(j)/(L+1))*np.outer(u,groups[a+j])
        ref=bread@S@bread*n/(n-X.shape[1])
        require(np.allclose(dk(U,L),ref,atol=1e-11,rtol=1e-8),"Synthetic DK differs")
    r=exposure_info(X,1,mu,5)
    inv=np.linalg.inv(X.T@(X*mu[:,None]))
    require(np.isclose(r["Fisher_information"],1/inv[1,1],rtol=1e-10),"Synthetic Fisher Schur complement differs")
    z=np.delete(X,1,axis=1);x=X[:,1]
    direct=x-z@np.linalg.lstsq(z,x,rcond=None)[0]
    require(np.isclose(r["R2"],1-direct@direct/np.sum((x-x.mean())**2),atol=1e-12),"Synthetic OLS residualization differs")
    R=np.eye(5)[[2,3]]
    p=wald(fit.params,dk(U,14),R)
    require(p["DF"]==2 and 0<=p["p_value"]<=1,"Synthetic Wald invalid")
    print("DEVELOPMENT INFERENCE CORE — SYNTHETIC TESTS: PASSED",flush=True)

def effect(b,V,c,z):
    beta=float(c@b);v=float(c@V@c)
    require(v>0 and np.isfinite(v),"Invalid contrast variance")
    se=float(np.sqrt(v));p=float(2*stats.norm.sf(abs(beta/se)))
    return dict(Beta=beta,SE=se,ECR=float(np.exp(beta)),CI_lower=float(np.exp(beta-z*se)),
        CI_upper=float(np.exp(beta+z*se)),Change_pct=float(100*np.expm1(beta)),p_value=p,
        Nominally_significant=p<.05)

def lag_terms(first,last=7):return [f"p_diff_lag_{j}" for j in range(first,last+1)]

def net_term(first):return "p_change_8days_5" if first==0 else "p_change_prior_7days_5"

def lag_vector(cols,first,last=7):return vector(cols,lag_terms(first,last),[-1.]*(last-first+1))

def net_vector(cols,first):return vector(cols,[net_term(first)],[-1.])

def restrictions(cols,first,last=7,equality=False):
    R=np.stack([vector(cols,[t],[1.]) for t in lag_terms(first,last)])
    return R[1:]-R[0] if equality else R

def model_based_cov(X,mu):
    scale=np.sqrt(np.einsum("ij,ij->j",X,X)/len(mu));require((scale>0).all(),"Zero design column")
    Z=X/scale;H=Z.T@(Z*mu[:,None])
    v=linalg.cho_solve(linalg.cho_factor(H,lower=True,check_finite=False),np.eye(len(scale)),check_finite=False)
    return (v/scale[:,None])/scale[None,:]

def nested(d,n,first):
    X,cols,y,st,dt=d;Z,ncols,ny,ns,nd=n
    require(np.array_equal(y,ny) and np.array_equal(st,ns) and np.array_equal(dt,nd),"Nested models not same sample/order")
    terms=lag_terms(first)
    require(all(cols.count(t)==1 for t in terms) and ncols.count(net_term(first))==1,"Unexpected lag terms")
    remain=[x for x in cols if x not in terms]
    require(set(remain)==set(ncols)-{net_term(first)} and len(cols)-len(ncols)==len(terms)-1,"Incorrect nuisance design/parameter count")
    mx=0.
    for j,c in enumerate(ncols):
        ref=X[:,[cols.index(t) for t in terms]].sum(axis=1) if c==net_term(first) else X[:,cols.index(c)]
        diff=float(np.max(np.abs(Z[:,j]-ref)))
        mx=max(mx,diff)
        require(np.allclose(Z[:,j],ref,rtol=1e-10,atol=1e-10),"Nested design column differs: "+c)
    return mx

def common_temperature(ref,adj,first):
    X,c,y,st,dt=ref;Z,nc,ny,ns,nd=adj
    require(np.array_equal(y,ny) and np.array_equal(st,ns) and np.array_equal(dt,nd),"Reference/temperature sample differs")
    extra=set(nc)-set(c);prefix="current_temp_cb_" if first==0 else "prior_temp_cb_"
    require(set(c)<=set(nc) and extra=={f"{prefix}{i}_{j}" for i in range(1,5) for j in range(1,5)},"Temperature terms not the sole addition")
    diff=0.
    for j,k in enumerate(c):
        v=Z[:,nc.index(k)];diff=max(diff,float(np.max(np.abs(X[:,j]-v))))
        require(np.allclose(X[:,j],v,rtol=1e-10,atol=1e-10),"Non-temperature column differs: "+k)
    return diff,len(extra)

def _lag_synthetic_test():
    rng=np.random.default_rng(20261222);n=800
    cols=["Intercept",*lag_terms(0),"nuisance"]
    X=np.column_stack([np.ones(n),rng.normal(size=(n,9))])
    c=["Intercept",net_term(0),"nuisance"]
    Z=np.column_stack([X[:,0],X[:,1:9].sum(axis=1),X[:,-1]])
    y=rng.poisson(np.exp(X@np.r_[1.5,np.repeat(.04,8),-.1]))
    st=np.repeat(np.arange(20),40);dt=np.tile(np.arange(40),20)
    require(nested((X,cols,y,st,dt),(Z,c,y,st,dt),0)<1e-12,"Synthetic net design mismatch")
    f=core.poisson(X,y);require(f.converged,"Synthetic fit failed")
    V=dk(daily_influence(X,y,f.params,dt),14)
    require(np.isclose(effect(f.params,V,lag_vector(cols,0),1.96)["Beta"],-f.params[1:9].sum()),"Synthetic cumulative contrast wrong")
    R=restrictions(cols,0,equality=True)
    require(np.array_equal(R@np.r_[0.,np.ones(8),0.],np.zeros(7)),"Synthetic equality restriction wrong")
    require(wald(f.params,V,R)["DF"]==7,"Synthetic Wald degrees of freedom wrong")
    v=model_based_cov(X,f.fitted)
    require(np.allclose(v,np.linalg.inv(X.T@(X*f.fitted[:,None])),atol=1e-10,rtol=1e-8),"Synthetic model covariance mismatch")
    print("HISTORICAL LAG MODEL CORE — SYNTHETIC TESTS: PASSED",flush=True)

def covariance_check(X,y,b0,cv):
    import statsmodels.api as sm
    # Refit with default historic IRLS initialization, never archived b0.
    model = sm.GLM(y, X, family=sm.families.Poisson())
    fit = model.fit()
    require(fit.converged and float(fit.scale)==1.0, "Historical IRLS did not converge at unit scale")
    b=np.asarray(fit.params,dtype=float)
    mu=np.exp(X@b0)
    ll0=core.poisson_ll(y,X@b0,mu)
    max_b,b_bad=close(b,b0,1e-6,1e-6)
    max_mu,mu_bad=close(np.asarray(fit.fittedvalues),mu,1e-5,1e-6)
    ll_diff=abs(float(fit.llf)-ll0)
    require(b_bad==mu_bad==0 and ll_diff<=1e-5,"IRLS refit differs from archived model")
    hist=fit.fit_history.get("params",[])
    require(len(hist)>=3,"IRLS history too short")
    previous=np.asarray(hist[-2],dtype=float)
    require(previous.shape==b.shape and np.isfinite(previous).all(),
            "Invalid penultimate IRLS coefficients")
    previous_mu=np.exp(X@previous)
    require(np.isfinite(previous_mu).all() and (previous_mu>0).all(),
            "Invalid penultimate IRLS weights")
    independent=model_based_cov(X,previous_mu)
    direct=np.asarray(fit.cov_params(),dtype=float)
    normalized=np.asarray(fit.normalized_cov_params,dtype=float)
    final_fisher=model_based_cov(X,mu)
    for V in (cv,direct,independent):
        require(np.allclose(V,V.T,atol=1e-10,rtol=1e-8),"Non-symmetric covariance")
        linalg.cholesky(V,lower=True)
    d,db=close(direct,cv,1e-10,1e-8)
    ni,nib=close(normalized,cv,1e-10,1e-8)
    p,pb=close(independent,cv,1e-10,1e-8)
    q,qb=close(independent,direct,1e-10,1e-8)
    f,fb=close(final_fisher,cv,1e-10,1e-8)
    return dict(IRLS_iterations=int(fit.fit_history["iteration"]),IRLS_scale=float(fit.scale),
                Coefficient_max_difference=max_b,Coefficient_mismatches=b_bad,
                Fitted_mean_max_difference=max_mu,Fitted_mean_mismatches=mu_bad,
                Loglik_absolute_difference=ll_diff,IRLS_covariance_max_difference=d,
                IRLS_covariance_mismatches=db,IRLS_covariance_exact_entries=bool(np.array_equal(direct,cv)),
                Normalized_covariance_max_difference=ni,Normalized_covariance_mismatches=nib,
                Independent_penultimate_max_difference=p,Independent_penultimate_mismatches=pb,
                Independent_vs_IRLS_max_difference=q,Independent_vs_IRLS_mismatches=qb,
                Final_Fisher_max_difference=f,Final_Fisher_mismatches=fb,Positive_definite=True,
                Passed=bool(db==nib==pb==qb==0 and max(d,ni,p,q)<=BOUND))

def _covariance_synthetic_test():
    import statsmodels.api as sm
    rng=np.random.default_rng(20261220)
    X=np.column_stack([np.ones(1000),rng.normal(size=(1000,4)),
                      np.r_[np.ones(15),np.zeros(985)]])
    y=rng.poisson(np.exp(X@np.array([2.,.12,-.22,.06,.15,-.6])))
    ref=sm.GLM(y,X,family=sm.families.Poisson()).fit()
    require(ref.converged,"Synthetic IRLS did not converge")
    result=covariance_check(X,y,np.asarray(ref.params),np.asarray(ref.cov_params()))
    require(result["Passed"], "Synthetic historic covariance comparison failed")
    bad=np.asarray(ref.cov_params()).copy();bad[0,0]+=1e-5
    require(not covariance_check(X,y,np.asarray(ref.params),bad)["Passed"],
            "Synthetic altered archive incorrectly accepted")
    print("S11F IRLS COVARIANCE SYNTHETIC TESTS: PASSED",flush=True)

def _population_sd_test():
    x=np.arange(12,dtype=float)
    Z=np.column_stack([np.ones(12), x, x**2])
    mu=np.linspace(1.,3.,12)
    out=exposure_info(Z,1,mu,5.)
    require(np.isclose(out["Raw_SD_hPa"], x.std(ddof=0)*5,rtol=1e-12),"Population SD mismatch")
    r=residualise(x,np.delete(Z,1,axis=1))
    require(np.isclose(out["OLS_residual_SD_hPa"],r.std(ddof=0)*5,rtol=1e-12),"Residual population SD mismatch")

def synthetic_test():
    _development_synthetic_test()
    _population_sd_test()
    _lag_synthetic_test()
    _covariance_synthetic_test()
    print("Portable_Historical_Development_and_Lag: SYNTHETIC TESTS PASSED")


if __name__ == "__main__":
    synthetic_test()
