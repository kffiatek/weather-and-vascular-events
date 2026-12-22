"""Independent NB2 optimum and one/two-way CR1 cluster covariance.
The historical approximate NB-P3 coefficients are not built into this module.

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

NEW_SCORE=1e-7
NEW_DECREMENT=1e-8

class NB2:
    """NB2: Var(Y|X)=mu+alpha*mu**2; theta=(scaled beta, log(alpha))."""
    def __init__(self,X,y):
        X,y=core.validate(X,y,"Negative binomial")
        self.y=y;self.n,self.p=X.shape
        self.scale=np.sqrt(np.einsum("ij,ij->j",X,X)/self.n)
        require(np.all(self.scale>0),"Empty design column")
        self.Z=np.ascontiguousarray(X/self.scale)
        # Exact integer-count rising-factorial identity for gamma differences:
        # gamma(y+r)/gamma(r)/r**y = product_{k=0}^{y-1}(1+alpha*k).
        # Group this term by count, not by station/date, to avoid cancellation.
        yi=y.astype(np.int64)
        require(yi.max()<=1_000_000,"Unexpected outcome support")
        hist=np.bincount(yi)
        self.k=np.arange(len(hist)-1,dtype=float)
        self.tail=np.cumsum(hist[:0:-1],dtype=np.int64)[::-1].astype(float)
        self.constant=float(special.gammaln(y+1).sum())
    def theta(self,params):
        a=np.asarray(params,dtype=float)
        require(a.shape==(self.p+1,) and np.isfinite(a).all() and a[-1]>0,
                "Invalid NB2 parameters")
        return np.r_[a[:-1]*self.scale,np.log(a[-1])]
    def params(self,theta):
        return np.r_[theta[:-1]/self.scale,np.exp(theta[-1])]
    def evaluate(self,theta,hessian=True):
        theta=np.asarray(theta,dtype=float)
        require(theta.shape==(self.p+1,) and np.isfinite(theta).all(),"Invalid theta")
        with np.errstate(over="raise",invalid="raise",divide="raise"):
            alpha=np.exp(theta[-1]);r=1/alpha
            eta=self.Z@theta[:-1];mu=np.exp(eta)
            require(np.isfinite(mu).all() and np.all(mu>0),"Invalid expected counts")
            q=alpha*mu;v=q/(1+q);logq=np.log1p(q)
            ak=alpha*self.k;w=ak/(1+ak)
            rise=float(self.tail@np.log1p(ak))
            ll=float(rise+self.y@eta-(self.y+r)@logq-self.constant)
            # Gradient in scaled beta and log-alpha coordinates.
            g_beta=self.Z.T@((self.y-mu)/(1+q))
            g_t=float(self.tail@w+np.sum(r*(logq-v)-self.y*v))
            g=np.r_[g_beta,g_t]
            if not hessian:return ll,g,None,eta,mu
            bb_weight=mu*(1+alpha*self.y)/(1+q)**2
            bb=-self.Z.T@(self.Z*bb_weight[:,None])
            bt=self.Z.T@(-(self.y-mu)*q/(1+q)**2)
            tt=float(self.tail@(w*(1-w))+np.sum(-r*logq+2*r*v-(self.y+r)*v*(1-v)))
            H=np.empty((self.p+1,self.p+1),dtype=float)
            H[:-1,:-1]=bb;H[:-1,-1]=bt;H[-1,:-1]=bt;H[-1,-1]=tt
            H=(H+H.T)*0.5
            require(np.isfinite(ll) and np.isfinite(g).all() and np.isfinite(H).all(),
                    "Nonfinite likelihood derivatives")
            return ll,g,H,eta,mu

def stationarity(g,H):
    info=-H
    eig=float(linalg.eigvalsh(info,subset_by_index=(0,0))[0])
    if not np.all(np.diag(info)>0) or eig<=0:
        return np.nan,np.nan,eig
    factor=linalg.cho_factor(info,lower=True,check_finite=False)
    score=float(np.max(np.abs(g)/np.sqrt(np.diag(info))))
    decrement=float(g@linalg.cho_solve(factor,g,check_finite=False))
    return score,decrement,eig

def independent_fit(model):
    # Independent Poisson starting point and dispersion moment estimator.
    X=model.Z*model.scale
    f=core.poisson(X,model.y)
    require(f.converged,"Poisson initializer not stationary")
    alpha=max(1e-4,float(np.sum((model.y-f.fitted)**2-model.y)/
                          np.sum(f.fitted**2)))
    theta=model.theta(np.r_[f.params,alpha])
    del X,f
    trace=[]
    for it in range(1,101):
        ll,g,H,eta,mu=model.evaluate(theta)
        score,dec,eig=stationarity(g,H)
        trace.append(dict(Iteration=it,Log_likelihood=ll,
                          Maximum_standardised_score=score,
                          Newton_decrement_squared=dec,Information_min_eigenvalue=eig))
        if eig>0 and score<=NEW_SCORE and 0<=dec<=NEW_DECREMENT:
            return theta,it,trace
        info=-H
        # Diagonal preconditioning; add a shift only if needed for ascent.
        d=np.sqrt(np.maximum(np.abs(np.diag(info)),1e-12))
        scaled=info/d[:,None]/d[None,:]
        mineig=float(linalg.eigvalsh(scaled,subset_by_index=(0,0))[0])
        shift=max(0.0,1e-6-mineig)
        fac=linalg.cho_factor(scaled+shift*np.eye(len(g)),lower=True,check_finite=False)
        step=linalg.cho_solve(fac,g/d,check_finite=False)/d
        require(np.isfinite(step).all() and g@step>0,"Newton direction not ascent")
        # No tolerance changes. Tiny summation error in objective is allowed
        # for the line search only, not for final archive comparisons.
        accepted=False
        for j in range(40):
            candidate=theta+step*0.5**j
            try:new_ll,*_=model.evaluate(candidate,hessian=False)
            except (FloatingPointError,AssertionError,ValueError,OverflowError):continue
            if np.isfinite(new_ll) and new_ll>=ll-1e-8:
                theta=candidate;accepted=True;break
        if not accepted:break
    return theta,it,trace

def _nb2_synthetic_test():
    rng=np.random.default_rng(20261220)
    n=1600
    X=np.column_stack([np.ones(n),rng.normal(size=(n,4))])
    beta=np.array([1.7,.12,-.2,.09,.04]);a=.35
    mu=np.exp(X@beta);y=rng.negative_binomial(1/a,1/(1+a*mu))
    model=NB2(X,y)
    t=model.theta(np.r_[beta,a])
    for q in (t,t+np.array([.08,-.03,.04,.01,-.05,.2])):
        ll,g,H,_,mu=model.evaluate(q);alpha=np.exp(q[-1])
        direct=stats.nbinom.logpmf(y,1/alpha,1/(1+alpha*mu)).sum()
        require(np.isclose(ll,direct,rtol=1e-12,atol=1e-9),"Synthetic likelihood identity")
        h=1e-5;g_num=np.zeros_like(g);H_num=np.zeros_like(H)
        for j in range(len(q)):
            e=np.zeros_like(q);e[j]=h
            lp,gp,*_=model.evaluate(q+e,hessian=False)
            lm,gm,*_=model.evaluate(q-e,hessian=False)
            g_num[j]=(lp-lm)/(2*h);H_num[:,j]=(gp-gm)/(2*h)
        require(np.allclose(g,g_num,rtol=1e-5,atol=2e-6),"Synthetic analytic score")
        require(np.allclose(H,H_num,rtol=1e-5,atol=2e-5),"Synthetic analytic Hessian")
    tfit,it,_=independent_fit(model)
    ll,g,H,_,mu=model.evaluate(tfit);score,dec,eig=stationarity(g,H)
    require(eig>0 and score<=NEW_SCORE and 0<=dec<=NEW_DECREMENT,"Synthetic Newton stationarity")
    # Independent root solution to the NB2 score equations (different solver).
    r=optimize.root(lambda x:model.evaluate(x,hessian=False)[1],t,
                    jac=lambda x:model.evaluate(x)[2])
    require(r.success and np.allclose(tfit,r.x,rtol=1e-6,atol=1e-7),
            "Synthetic independent root comparison")
    print("NB2 LIKELIHOOD / SCORE / HESSIAN / OPTIMIZER SYNTHETIC TEST: PASSED",flush=True)

def grouped_meat(influence,groups):
    """CR1 with number of score columns p (includes NB2 dispersion)."""
    n,p=influence.shape
    ids,levels=pd.factorize(groups,sort=False)
    m=len(levels)
    require(np.all(ids>=0) and m>=2 and n>p,"Invalid cluster dimensions")
    sums=np.zeros((m,p))
    np.add.at(sums,ids,influence)
    factor=(m/(m-1))*((n-1)/(n-p))
    return factor*(sums.T@sums),m

def sandwiches(score,info,station,date,scale):
    """Information inverse times score influence; then CR1 per component.

    Original NB2 alpha coordinate is used before sandwich construction, including
    the observed-information chain-rule term at nonstationary historical params.
    scale converts the fitted beta coordinates back to the original columns.
    """
    s=np.asarray(score,float);I=np.asarray(info,float);n,p=s.shape
    require(I.shape==(p,p) and np.isfinite(I).all() and np.isfinite(s).all(),"Invalid score/information")
    d=np.sqrt(np.diag(I))
    require(np.isfinite(d).all() and np.all(d>0),"Nonpositive information diagonal")
    factor=linalg.cho_factor(I/d[:,None]/d[None,:],lower=True,check_finite=False)
    inf=(linalg.cho_solve(factor,(s/d).T,check_finite=False)/d[:,None]).T/scale
    vs,g=grouped_meat(inf,station)
    vd,h=grouped_meat(inf,date)
    ix=pd.MultiIndex.from_arrays([station,date])
    vi,i=grouped_meat(inf,ix)
    require(i==n,"Expected one observation per station-date")
    return vs,vs+vd-vi,g,h

def nb_covariance(model,theta,station,date):
    ll,g,H,eta,mu=model.evaluate(theta)
    a=np.exp(theta[-1]);r=1/a;y=model.y
    q=a*mu
    sb=model.Z*((y-mu)/(1+q))[:,None]
    # Per-observation NB2 derivative wrt actual alpha (not log alpha).
    sr=special.digamma(y+r)-special.digamma(r)-np.log1p(q)+(mu-y)/(r+mu)
    st=-r*sr
    require(np.allclose(sb.sum(axis=0),g[:-1],rtol=1e-8,atol=1e-6) and
            np.isclose(st.sum(),g[-1],rtol=1e-8,atol=1e-6),"Per-row NB2 scores do not sum to verified analytic score")
    deriv=np.r_[np.ones(model.p),1/a]
    H_alpha=H*deriv[:,None]*deriv[None,:]
    # t=ln(alpha), so d²t/dalpha²=-1/alpha².
    H_alpha[-1,-1]-=g[-1]/a**2
    return sandwiches(np.column_stack([sb,st/a]),-H_alpha,station,date,
                      np.r_[model.scale,1.0])

def poisson_covariance(X,y,b,station,date):
    eta=X@b;mu=np.exp(eta)
    Z=X/np.sqrt(np.einsum("ij,ij->j",X,X)/len(y))
    scale=np.sqrt(np.einsum("ij,ij->j",X,X)/len(y))
    return sandwiches(Z*(y-mu)[:,None],Z.T@(Z*mu[:,None]),station,date,scale)

def summary(params,ll,vs,v2,j,n,g,h,dispersion):
    b=float(params[j])
    require(vs[j,j]>0 and v2[j,j]>0,"Nonpositive variance for exposure contrast")
    se=float(np.sqrt(vs[j,j]));se2=float(np.sqrt(v2[j,j]))
    df=min(g,h)-1
    z=float(stats.norm.ppf(.975));tc=float(stats.t.ppf(.975,df))
    result=dict(N=n,Beta=b,ECR=float(np.exp(b)),
                SE_station_cluster=se,CI_lower_station_cluster=float(np.exp(b-z*se)),
                CI_upper_station_cluster=float(np.exp(b+z*se)),p_station_cluster=float(2*stats.norm.sf(abs(b/se))),
                Log_likelihood=float(ll),AIC=float(2*len(params)-2*ll),
                SE_two_way=se2,CI_lower_two_way=float(np.exp(b-tc*se2)),
                CI_upper_two_way=float(np.exp(b+tc*se2)),p_two_way=float(2*stats.t.sf(abs(b/se2),df)),
                SE_inflation_ratio=se2/se,Alpha=0.0)
    if dispersion:
        a=float(params[-1]);require(vs[-1,-1]>0,"Nonpositive alpha variance")
        sa=float(np.sqrt(vs[-1,-1]))
        result.update(Alpha=a,Alpha_SE=sa,Alpha_CI_lower=a-z*sa,Alpha_CI_upper=a+z*sa,
                      Alpha_p_Wald=float(2*stats.norm.sf(abs(a/sa))))
    return result

def _cluster_synthetic_test():
    _nb2_synthetic_test()
    rng=np.random.default_rng(20261221)
    # Complete small station-date panel; one outcome per intersection.
    st=np.repeat(np.arange(20),40);dt=np.tile(np.arange(40),20)
    n=len(st)
    X=np.column_stack([np.ones(n),rng.normal(size=(n,3))])
    b=np.array([1.7,.12,-.2,.09]);a=.23;mu=np.exp(X@b)
    y=rng.negative_binomial(1/a,1/(1+a*mu))
    model=NB2(X,y);theta=model.theta(np.r_[b,a])
    vs,v2,g,h=nb_covariance(model,theta,st,dt)
    # Independent direct likelihood derivative at nonstationary original alpha
    # and finite-difference Hessian in unscaled original coordinates.
    params=np.r_[b,a]
    def direct_score(p):
        z=X@p[:-1];mu=np.exp(z);r=1/p[-1]
        ar=(special.digamma(y+r)-special.digamma(r)+np.log(r/(r+mu))
            +(mu-y)/(r+mu))*(-r*r)
        return np.column_stack([X*((y-mu)/(1+p[-1]*mu))[:,None],ar])
    s=direct_score(params);p=len(params);H=np.empty((p,p));eps=1e-5
    for j in range(p):
        d=np.zeros(p);d[j]=eps
        H[:,j]=(direct_score(params+d).sum(axis=0)-direct_score(params-d).sum(axis=0))/(2*eps)
    bread=np.linalg.inv(-H)
    def direct_cluster(group):
        levels=np.unique(group);m=len(levels)
        U=np.vstack([s[group==k].sum(axis=0) for k in levels])
        return (m/(m-1))*((n-1)/(n-p))*bread@(U.T@U)@bread.T
    c1=direct_cluster(st);c2=c1+direct_cluster(dt)-direct_cluster(np.arange(n))
    require(np.allclose(vs,c1,rtol=1e-6,atol=1e-9) and np.allclose(v2,c2,rtol=1e-6,atol=1e-9),
            "Synthetic clustered NB2 covariance differs from independent calculation")
    # Poisson sandwich on a nonstationary, synthetic coefficient vector.
    vp,vp2,_,_=poisson_covariance(X,y,b,st,dt)
    s=X*(y-mu)[:,None];p=len(b);bread=np.linalg.inv(X.T@(X*mu[:,None]))
    c1=direct_cluster(st);c2=c1+direct_cluster(dt)-direct_cluster(np.arange(n))
    require(np.allclose(vp,c1,rtol=1e-9,atol=1e-10) and np.allclose(vp2,c2,rtol=1e-9,atol=1e-10),
            "Synthetic clustered Poisson covariance differs")
    print("S4B CLUSTER SANDWICH SYNTHETIC TESTS: PASSED (NB2 and Poisson)",flush=True)

def synthetic_test():
    _cluster_synthetic_test()
    print("Portable_NB2_and_Cluster_Inference: SYNTHETIC TESTS PASSED")


if __name__ == "__main__":
    synthetic_test()
