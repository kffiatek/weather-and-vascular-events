"""Portable numerical likelihood fits on verified design matrices.

No file access, private paths, archived starting coefficients, or data
generation from withheld clinical information. No robust inference here:
historical covariance/contrasts are a separate audit.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy import linalg, special

@dataclass
class Fit:
    params: np.ndarray
    fitted: np.ndarray
    loglik: float
    aic: float
    converged: bool
    iterations: int
    score_max_standardized: float
    newton_decrement_squared: float
    rank: int
    diagnostics: dict

def require(test, message):
    if not bool(test):
        raise ValueError(message)

def validate(X,y,family):
    X=np.asarray(X,dtype=np.float64)
    y=np.asarray(y,dtype=np.float64)
    if y.ndim==2 and y.shape[1]==1:y=y[:,0]
    require(X.ndim==2 and y.ndim==1 and X.shape[0]==len(y), "Invalid X/y dimensions")
    require(X.shape[0]>X.shape[1]>=1 and np.isfinite(X).all() and np.isfinite(y).all(), "Invalid design domain")
    require(np.array_equal(X[:,0],np.ones(len(y))),"Expected registered intercept in first column")
    if family in ("Poisson","Negative binomial"):
        require((y>=0).all() and (y==np.floor(y)).all() and y.sum()>0,"Invalid counts")
    return X,y

def poisson_ll(y,eta,mu):
    return float(np.sum(y*eta-mu-special.gammaln(y+1)))

def poisson(X,y):
    # Scaled Newton/IRLS with Cholesky solves; avoid repeated N x p SVDs
    # for the registered date fixed-effect models. No archive-based start.
    n,p=X.shape
    scale=np.sqrt(np.einsum("ij,ij->j",X,X)/n)
    require((scale>0).all(),"Zero design column")
    Z=np.ascontiguousarray(X/scale)
    b=np.zeros(p);b[0]=np.log(y.mean())
    const=float(special.gammaln(y+1).sum())
    def evaluate(b):
        eta=Z@b
        if not np.isfinite(eta).all() or eta.max()>600:return None
        mu=np.exp(eta)
        if (mu<=0).any():return None
        return eta,mu,float(y@eta-mu.sum()-const)
    converged=False
    for it in range(1,101):
        eta,mu,ll=evaluate(b)
        g=Z.T@(y-mu)
        H=Z.T@(Z*mu[:,None])
        factor=linalg.cho_factor(H,lower=True,check_finite=False)
        step=linalg.cho_solve(factor,g,check_finite=False)
        std=float(np.max(np.abs(g)/np.sqrt(np.diag(H))))
        dec=float(g@step)
        if std<=1e-7 and 0<=dec<=1e-8:
            converged=True;break
        accepted=False
        for j in range(30):
            q=b+step*(0.5**j)
            state=evaluate(q)
            if state is not None and state[2]>=ll-1e-8:
                b=q;accepted=True;break
        if not accepted:break
    # Evaluate final state (also after hitting maximum iterations).
    eta,mu,ll=evaluate(b)
    g=Z.T@(y-mu); H=Z.T@(Z*mu[:,None])
    factor=linalg.cho_factor(H,lower=True,check_finite=False)
    std=float(np.max(np.abs(g)/np.sqrt(np.diag(H))))
    dec=float(g@linalg.cho_solve(factor,g,check_finite=False))
    converged=bool(std<=1e-7 and 0<=dec<=1e-8)
    dev=float(2*np.sum(special.xlogy(y,y/mu)-(y-mu)))
    obs=int(np.count_nonzero(y==0));exp=float(np.exp(-mu).sum())
    return Fit(b/scale,mu,ll,2*p-2*ll,converged,it,std,dec,p,
        dict(Pearson_dispersion=float(np.sum((y-mu)**2/mu)/(n-p)),
             Deviance_dispersion=dev/(n-p),Observed_zeros=obs,
             Expected_zeros=exp,Zero_ratio=obs/exp if exp>0 else np.nan))

def ols(X,y):
    n,p=X.shape
    b,_,rank,_=linalg.lstsq(X,y,cond=None,lapack_driver="gelsy")
    require(rank==p,"Rank-deficient OLS design")
    mu=X@b;res=y-mu;ssr=float(res@res);tss=float(np.sum((y-y.mean())**2))
    require(ssr>0 and tss>0,"Degenerate OLS response")
    ll=-n/2*(np.log(2*np.pi)+1+np.log(ssr/n))
    score=float(np.max(np.abs(X.T@res)/np.sqrt(np.einsum("ij,ij->j",X,X))))
    return Fit(b,mu,ll,2*p-2*ll,score<=1e-7,1,score,np.nan,int(rank),
        dict(R2=1-ssr/tss,Raw_SD_hPa=float(y.std(ddof=1)*5),
             Residual_SD_hPa=float(res.std(ddof=1)*5),SSR=ssr))

def nb2(X,y):
    # Only the historical NB2 comparator uses statsmodels. Alpha is estimated
    # jointly by discrete NB2 ML, NOT a fixed-alpha GLM or archived initial value.
    import statsmodels.api as sm
    pfit=poisson(X,y)
    require(pfit.converged,"Poisson initializer did not converge")
    m=pfit.fitted
    alpha=max(1e-4,float(np.sum((y-m)**2-y)/np.sum(m*m)))
    model=sm.NegativeBinomial(y,X,loglike_method="nb2")
    fit=model.fit(start_params=np.r_[pfit.params,alpha],method="bfgs",
                  maxiter=1000,gtol=1e-9,disp=False)
    params=np.asarray(fit.params); mu=np.asarray(fit.predict())
    require(params[-1]>0 and np.isfinite(params).all() and np.isfinite(mu).all(),
            "Invalid NB2 fit")
    score=model.score(params)
    H=-model.hessian(params)
    require(np.isfinite(H).all() and (np.diag(H)>0).all(),"Invalid NB2 observed information")
    fac=linalg.cho_factor(H,lower=True,check_finite=False)
    std=float(np.max(np.abs(score)/np.sqrt(np.diag(H))))
    dec=float(score@linalg.cho_solve(fac,score,check_finite=False))
    # Stationarity evidence is separate from optimiser's historical metadata.
    converged=bool(std<=1e-5 and 0<=dec<=1e-7)
    return Fit(params,mu,float(fit.llf),float(fit.aic),converged,
               int(fit.mle_retvals.get("fcalls",0)),std,dec,X.shape[1],
               dict(Alpha=float(params[-1]),Optimizer_converged=bool(fit.mle_retvals.get("converged",False))))

def fit_model(X,y,family):
    X,y=validate(X,y,family)
    if family=="Poisson":return poisson(X,y)
    if family=="Gaussian least squares":return ols(X,y)
    if family=="Negative binomial":return nb2(X,y)
    raise ValueError("Unsupported registered family")

def synthetic_test(include_nb=True):
    rng=np.random.default_rng(20261220)
    n=1600
    X=np.column_stack([np.ones(n),rng.normal(size=(n,4))])
    b=np.array([1.7,.12,-.2,.09,.04])
    mu=np.exp(X@b)
    y=rng.poisson(mu)
    f=fit_model(X,y,"Poisson")
    require(f.converged,"Synthetic Poisson did not converge")
    # Independent score equation solved using SciPy root, without core fitting.
    from scipy.optimize import root
    r=root(lambda beta:X.T@(y-np.exp(X@beta)),np.zeros(X.shape[1]),
           jac=lambda beta:-X.T@(X*np.exp(X@beta)[:,None]))
    require(r.success and np.allclose(f.params,r.x,rtol=1e-7,atol=1e-8),"Synthetic Poisson disagreement")
    z=X@b+rng.normal(size=n)
    o=fit_model(X,z,"Gaussian least squares")
    require(o.converged and np.allclose(o.params,np.linalg.lstsq(X,z,rcond=None)[0],
                                     rtol=1e-9,atol=1e-9),"Synthetic OLS disagreement")
    if include_nb:
        # Positive dispersion, enough observations to avoid the boundary.
        a=.35; yn=rng.negative_binomial(1/a,1/(1+a*mu))
        nb=fit_model(X,yn,"Negative binomial")
        require(nb.converged and nb.params[-1]>0,"Synthetic NB2 stationarity failed")
        # Independent direct NB2 likelihood calculation, evaluated at refit.
        rr=1/nb.params[-1]; mm=nb.fitted
        ll=np.sum(special.gammaln(yn+rr)-special.gammaln(rr)-special.gammaln(yn+1)
                  +rr*np.log(rr/(rr+mm))+yn*np.log(mm/(rr+mm)))
        require(np.isclose(ll,nb.loglik,rtol=1e-10,atol=1e-8),"Synthetic NB2 likelihood disagreement")
    for bad in (y.astype(float)+.5,-y):
        try:fit_model(X,bad,"Poisson")
        except ValueError:pass
        else:raise AssertionError("Invalid synthetic count input accepted")
    return True
if __name__=="__main__":
    synthetic_test()
    print("HISTORICAL NUMERICAL CORE — SYNTHETIC TEST: PASSED")
