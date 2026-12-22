"""Portable Phase 3B.3B.2 inference and hypothetical allocation core.
No local paths, source identifiers, file access or outputs. Caller supplies
authorised analytical designs and canonically ordered, validated count arrays.
The four allocation scenarios are assumptions, not estimated missing-count
distributions or formal multiple imputation. Only existing listed rows are used.
"""
from __future__ import annotations
from functools import lru_cache
from itertools import product
import argparse
import numpy as np
import pandas as pd
import Portable_Primary_Models as primary
import Portable_Extended_Models as ext
import Portable_Advanced_Models as adv

required=primary.required
SCENARIOS={"A_historical_balanced":0,"B_positive_exact_uniform":1,
           "C_positive_week_uncertainty":2,"D_zero_allowed_stress":3}
GROUPS=tuple(f"gr_{j}" for j in range(1,8))

def calendar_hac(scores,bandwidth=14):
    """Bartlett HAC sum (without dividing by T). Rows are calendar days."""
    s=np.asarray(scores,float)
    required(s.ndim==2 and np.isfinite(s).all() and len(s)>bandwidth>=0,"Invalid scores/bandwidth")
    V=s.T@s
    for lag in range(1,bandwidth+1):
        a=s[lag:].T@s[:-lag]
        V+=(1.-lag/(bandwidth+1))*(a+a.T)
    return (V+V.T)/2

def fit_influence(d,first,last):
    """One Poisson GLM, signed/scaled exposure contrast and calendar influence.
    Model-specific sqrt(n/(n-k)) factors give the cross-model HAC correction.
    A common calendar is essential even if the group-specific samples differ.
    """
    import statsmodels.api as sm
    from statsmodels.stats.sandwich_covariance import cov_nw_groupsum,weights_bartlett
    X,y,c=np.asarray(d.X,float),np.asarray(d.y,float),np.asarray(d.contrast,float)
    t=np.asarray(d.time)
    required(t.shape==y.shape and np.equal(t,np.floor(t)).all() and (t>=first).all() and
             (t<=last).all() and len(y)>X.shape[1],"Invalid time domain")
    f=sm.GLM(y,X,family=sm.families.Poisson()).fit()
    n,k=X.shape
    required(f.converged and int(f.df_model)+1==k,"Nonconvergent or rank-deficient fit")
    mu=np.asarray(f.mu)
    H=X.T@(X*mu[:,None])
    h=np.linalg.solve(H,c)
    signed=(X@h)*(y-mu)
    daily=np.bincount(t.astype(np.int64)-first,weights=signed,minlength=last-first+1)*np.sqrt(n/(n-k))
    v=np.asarray(cov_nw_groupsum(f,nlags=14,time=t.astype(np.int64),weights_func=weights_bartlett,use_correction="hac"))
    r=adv.contrast(np.asarray(f.params),v,c)
    required(np.isclose(calendar_hac(daily[:,None])[0,0],r["SE"]**2,rtol=1e-8,atol=1e-13),
             "Joint influence diagonal differs from individual DK covariance")
    zero=float(np.exp(-mu).sum())
    info=dict(N=n,Parameters=k,Events=int(y.sum()),Stations=d.keys.get_level_values("kod_st").nunique(),
              Dates=d.keys.get_level_values("date").nunique(),Maxlags=14,AIC=float(f.aic),
              Pearson_dispersion=float(f.pearson_chi2/f.df_resid),Observed_zeros=int((y==0).sum()),
              Expected_zeros=zero,Zero_ratio=float((y==0).sum()/zero),Full_rank=True,Converged=True)
    return r,info,daily

def heterogeneity(beta,influence):
    b=np.asarray(beta,float);s=np.asarray(influence,float)
    required(b.ndim==1 and len(b)>=2 and s.ndim==2 and s.shape[1]==len(b),"Invalid joint input")
    V=calendar_hac(s)
    diag=np.diag(V)
    required((diag>0).all() and np.isfinite(V).all(),"Invalid joint covariance")
    corr=V/np.sqrt(np.outer(diag,diag))
    R=np.eye(len(b))[1:]-np.eye(len(b))[0]
    return adv.wald(b,V,R),V,corr

def holm(p):
    p=np.asarray(p,float)
    required(p.ndim==1 and len(p)>0 and np.isfinite(p).all() and ((0<=p)&(p<=1)).all(),"Invalid p-values")
    ix=np.argsort(p,kind="stable")
    q=np.empty_like(p);q[ix]=np.minimum(1,np.maximum.accumulate(p[ix]*np.arange(len(p),0,-1)))
    return q

def count_array(a):
    a=np.asarray(a)
    required(a.ndim==1 and a.dtype.kind in "iu" and (a>=0).all(),"Expected nonnegative integer count array")
    return a.astype(np.int64,copy=False)

@lru_cache(maxsize=None)
def compositions(k,total,lo,balanced):
    required(1<=k<=7 and lo in (0,1),"Invalid group size/lower bound")
    if balanced:
        q,r=divmod(total,k);pool=(q,) if r==0 else (q,q+1)
        required(min(pool)>=lo and max(pool)<=4,"Impossible balanced allocation")
    else:pool=range(lo,5)
    opts=np.asarray([x for x in product(pool,repeat=k) if sum(x)==total],dtype=np.int8).reshape(-1,k)
    required(len(opts)>0,"No feasible allocation")
    opts.setflags(write=False)
    return opts

def blocks(gid,dm,exact,residual,size):
    """Group IDs are consecutive, by first appearance in canonical source order.
    Preserve stable within-group ordering to reproduce the original RNG mapping.
    """
    gid=count_array(gid);size=count_array(size)
    dm=np.asarray(dm);exact=np.asarray(exact);residual=np.asarray(residual,float)
    required(dm.dtype.kind=="b" and dm.shape==gid.shape and exact.dtype.kind=="b" and
             exact.shape==residual.shape==size.shape and len(gid)>0 and len(size)>0 and
             gid.max()<len(size) and np.array_equal(np.bincount(gid,minlength=len(size)),size),
             "Invalid group metadata")
    required(np.isfinite(residual[exact]).all() and np.equal(residual[exact],np.floor(residual[exact])).all(),
             "Noninteger exact residual")
    ii=np.flatnonzero(dm);ii=ii[np.argsort(gid[ii],kind="stable")]
    gg=gid[ii]; cuts=np.r_[0,np.flatnonzero(np.diff(gg))+1,len(ii)]
    e={};m={}
    for left,right in zip(cuts[:-1],cuts[1:]):
        if left==right:continue
        pos=ii[left:right];k=len(pos);group=int(gg[left])
        if exact[group]:
            r=int(residual[group]);required(k<=r<=4*k and k<=7,"Infeasible positive exact allocation")
            e.setdefault((k,r),[]).append(pos)
        else:
            required(k==size[group] and k<=4,"Infeasible masked weekly total")
            m.setdefault(k,[]).append(pos)
    e={k:np.stack(v) for k,v in e.items()};m={k:np.stack(v) for k,v in m.items()}
    required(sum(v.size for v in [*e.values(),*m.values()])==int(dm.sum()),"Incomplete suppressed row coverage")
    return e,m

def draw(base,exact,masked,scenario,rep,master_seed):
    base=count_array(base)
    required(scenario in SCENARIOS and isinstance(rep,(int,np.integer)) and rep>=0 and
             isinstance(master_seed,(int,np.integer)) and 0<=master_seed<2**32,"Invalid RNG input")
    s=SCENARIOS[scenario]
    rng=np.random.default_rng(np.random.SeedSequence([master_seed,s,rep]))
    a=base.copy();lo=0 if s==3 else 1
    for (k,total),idx in sorted(exact.items()):
        opts=compositions(k,total,lo,s==0)
        a[idx]=opts[rng.integers(len(opts),size=len(idx))]
    for k,idx in sorted(masked.items()):
        if s<=1:a[idx]=1;continue
        totals=rng.integers(k*lo,5,size=len(idx))
        for total in np.unique(totals):
            sub=idx[totals==total]
            opts=compositions(k,int(total),lo,False)
            a[sub]=opts[rng.integers(len(opts),size=len(sub))]
    return a

def panel(a,bins,n):
    a=count_array(a);bins=count_array(bins)
    required(a.shape==bins.shape and n>0 and (bins<n*7).all() and int(a.sum())<2**53,
             "Invalid aggregation input")
    out=np.bincount(bins,weights=a,minlength=n*7).reshape(n,7).astype(np.int64)
    required(out.sum()==a.sum(),"Count conservation failure")
    return out

def validate_alloc(a,base,gid,dm,exact,known_week,size,scenario):
    a=count_array(a);base=count_array(base);gid=count_array(gid)
    dm=np.asarray(dm,bool);exact=np.asarray(exact,bool);size=count_array(size)
    known_week=np.asarray(known_week,float);lo=0 if SCENARIOS[scenario]==3 else 1
    required(a.shape==base.shape==gid.shape==dm.shape and exact.shape==size.shape==known_week.shape,
             "Allocation shape mismatch")
    sums=np.bincount(gid,weights=a,minlength=len(size))
    masked_sizes=np.bincount(gid,weights=dm,minlength=len(size))
    known=np.bincount(gid,weights=np.where(dm,0,base),minlength=len(size))
    residual=known_week-known
    floors=np.divide(residual,masked_sizes,out=np.full(len(size),np.nan),where=masked_sizes>0)
    eb=dm&exact[gid];wm=~exact[gid]
    checks=dict(Exact_daily_disagreements=int(np.count_nonzero(a[~dm]!=base[~dm])),
        Masked_daily_bound_violations=int(np.count_nonzero((a[dm]<lo)|(a[dm]>4))),
        Exact_week_total_disagreements=int(np.count_nonzero(sums[exact]!=known_week[exact])),
        Masked_week_bound_violations=int(np.count_nonzero((sums[~exact]<lo*size[~exact])|(sums[~exact]>4))),
        Fixed_masked_week_disagreements=int(np.count_nonzero(a[wm]!=1)) if SCENARIOS[scenario]<=1 else 0,
        Balanced_rule_violations=int(np.count_nonzero((a[eb]!=np.floor(floors[gid[eb]]))&
                                                      (a[eb]!=np.ceil(floors[gid[eb]])))) if SCENARIOS[scenario]==0 else 0)
    required(all(v==0 for v in checks.values()),"Allocation constraint violation")
    if SCENARIOS[scenario]<=1:required(a.sum()==base.sum(),"Historical fixed-total rule changed")
    return checks

def allocation_row(a,q,base,orig,scenario,rep,seed,constraints):
    y=q.sum(axis=1)
    return dict(Scenario=scenario,Replicate=rep,Master_seed=seed,
                Full_source_events=int(a.sum()),Primary_events=int(y.sum()),
                Primary_events_difference=int(y.sum()-orig.sum()),
                Changed_source_cells=int(np.count_nonzero(a!=base)),
                Primary_station_days_changed=int(np.count_nonzero(y!=orig)),
                Primary_station_days_zero=int(np.count_nonzero(y==0)),
                Primary_mean_absolute_count_difference=float(np.mean(np.abs(y-orig))),
                **{f"Primary_{name}":int(q[:,j].sum()) for j,name in enumerate(GROUPS)},**constraints)

def refit(d,y):
    # Same frozen covariate matrix, sample keys and DK correction for every draw.
    y=count_array(y)
    required(y.shape==d.y.shape,"Response shape differs from frozen design")
    nd=ext.Design(y,d.X,d.time,d.contrast,d.columns,d.keys)
    b,v,info=adv.fit(nd)
    return adv.contrast(b,v,d.contrast),info

def summarize(f):
    rows=[]
    for (scenario,model),g in f.groupby(["Scenario","Model"],sort=False):
        b=g.Beta.to_numpy(float);e=g.ECR.to_numpy(float)
        d=g.Difference_percentage_points.to_numpy(float)
        n=len(g);required(n>=2,"At least two draws required")
        sd=float(np.std(b,ddof=1))
        rows.append(dict(Scenario=scenario,Model=model,Replicates=n,
          Primary_events_min=int(g.Primary_events.min()),Primary_events_max=int(g.Primary_events.max()),
          Beta_original=float(g.Beta_original.iloc[0]),Beta_mean=float(b.mean()),Beta_SD_between=sd,
          Beta_mean_MCSE=sd/np.sqrt(n),SE_median=float(g.SE.median()),
          ECR_original=float(g.ECR_original.iloc[0]),ECR_mean=float(e.mean()),ECR_min=float(e.min()),ECR_max=float(e.max()),
          Mean_effect_difference_pp=float(d.mean()),Max_abs_effect_difference_pp=float(np.abs(d).max()),
          Positive_beta_count=int((b>0).sum()),Conditional_CI_above_1_count=int((g.CI_lower>1).sum()),
          Conditional_CI_includes_1_count=int(((g.CI_lower<=1)&(g.CI_upper>=1)).sum()),
          Conditional_CI_below_1_count=int((g.CI_upper<1).sum()),
          ECR_empirical_q025=float(np.quantile(e,.025)),ECR_empirical_q975=float(np.quantile(e,.975))))
    return pd.DataFrame(rows)

def allocation_smoke():
    base=np.array([2,2,3,5,1,2,1,1,1,8],dtype=np.int64)
    gid=np.array([0,0,0,1,1,1,2,2,3,4],dtype=np.int64)
    dm=np.array([1,1,1,0,1,1,1,1,1,0],bool)
    exact=np.array([1,1,0,0,1],bool);size=np.array([3,3,2,1,1],dtype=np.int64)
    week=np.array([7,8,np.nan,np.nan,8]);residual=np.array([7,3,np.nan,np.nan,0])
    e,m=blocks(gid,dm,exact,residual,size)
    for scenario in SCENARIOS:
        for j in range(25):
            a=draw(base,e,m,scenario,j,17)
            np.testing.assert_array_equal(a,draw(base,e,m,scenario,j,17))
            validate_alloc(a,base,gid,dm,exact,week,size,scenario)
            panel(a,np.arange(len(a)),2)
    scores=np.arange(60,dtype=float).reshape(20,3)/100
    V=calendar_hac(scores,2)
    D=np.abs(np.arange(20)[:,None]-np.arange(20));K=np.maximum(0,1-D/3)
    np.testing.assert_allclose(V,scores.T@K@scores,atol=1e-12)
    np.testing.assert_allclose(holm([.03,.01,.04]),[.06,.03,.06])
    print("ALLOCATION/HAC ALGEBRA SYNTHETIC TEST: PASSED (100 draws; independent kernel calculation)")
    return True

def smoke_test():
    allocation_smoke()
    ref=primary.synthetic_reference()
    rng=np.random.default_rng(81586)
    ref["gr_1"]=rng.poisson(1.7,len(ref));ref["gr_2"]=rng.poisson(2.4,len(ref))
    ref.loc[ref.kod_st.eq("DEMO-01"),"gr_1"]=0
    ref["gr_sum"]=ref.gr_1+ref.gr_2
    with primary.single_blas_thread():
        cb=ext.crossbasis(ref)
        beta=[];daily=[]
        for outcome in ("gr_1","gr_2"):
            sel=ext.select_sample(ref,start="2001-01-01",end="2001-06-30",outcome=outcome,exclude_zero_stations=True)
            d=ext.build_design(sel,ref,cb,mode="P40",outcome=outcome,remove_unused_categories=True)
            r,i,s=fit_influence(d,0,180);beta.append(r["Beta"]);daily.append(s)
        w,V,C=heterogeneity(beta,np.column_stack(daily))
        required(w["DF"]==1 and np.allclose(np.diag(C),1),"Synthetic heterogeneity failed")
        sel=ext.select_sample(ref,start="2001-01-01",end="2001-06-30")
        d=ext.build_design(sel,ref,cb,mode="P41")
        refit(d,rng.poisson(3,len(d.y)))
    print("HETEROGENEITY/ALLOCATION MODEL SYNTHETIC TEST: PASSED (3 fits)")
    return True

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--synthetic",action="store_true",required=True)
    p.parse_args()
    smoke_test()
