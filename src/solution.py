# Export of completed notebook code cells, in original execution order.
# Run from repository root. See README for dependencies.

# %% Notebook cell 55
"""Complete computational solution for IML HW2.
Reproduces the data-generation protocols and random seeds from HW2_IML.ipynb.
Outputs are saved under ./results (JSON tables and labeled PNG plots).
"""
from __future__ import annotations
import json
import math
from pathlib import Path
from typing import Any
import numpy as np
import scipy
from scipy.special import betaln, expit, logsumexp
from scipy.stats import beta as beta_dist, binom, betabinom
from scipy.optimize import minimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
OUT = Path("results")
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"figure.figsize": (7, 4.5), "axes.grid": True, "font.size": 9})
def to_builtin(obj: Any):
    if isinstance(obj, dict): return {str(k): to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)): return [to_builtin(v) for v in obj]
    if isinstance(obj, np.ndarray): return obj.tolist()
    if isinstance(obj, (np.floating,)): return float(obj)
    if isinstance(obj, (np.integer,)): return int(obj)
    if isinstance(obj, (np.bool_,)): return bool(obj)
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return "nan" if math.isnan(obj) else ("inf" if obj > 0 else "-inf")
    return obj
def save_json(name: str, data: Any):
    (OUT / name).write_text(json.dumps(to_builtin(data), indent=2, ensure_ascii=False), encoding="utf-8")
def savefig(name: str):
    plt.tight_layout()
    plt.savefig(OUT / name, dpi=180, bbox_inches="tight")
    plt.close()
rng_data = np.random.Generator(np.random.PCG64(25737))
y = rng_data.binomial(n=1, p=0.30, size=1000).astype(int)
sample_sizes = (10, 100, 1000)
priors = ((1, 1), (2, 2), (8, 2))
all_heads = np.ones(10, dtype=int)
all_tails = np.zeros(10, dtype=int)
def validate_binary(observations):
    z = np.asarray(observations)
    if z.ndim != 1 or z.size == 0 or not np.isin(z, [0, 1]).all():
        raise ValueError("observations must be a nonempty 1D binary array")
    return z.astype(int, copy=False)
def bernoulli_nll(theta: float, observations) -> float:
    z = validate_binary(observations)
    if not np.isscalar(theta) or not (0.0 <= float(theta) <= 1.0):
        raise ValueError("theta must be in [0,1]")
    theta = float(theta)
    H, T = int(z.sum()), int(z.size-z.sum())
    if theta == 0.0:
        return 0.0 if H == 0 else float("inf")
    if theta == 1.0:
        return 0.0 if T == 0 else float("inf")
    return float(-H*np.log(theta)-T*np.log1p(-theta))
def estimate_mle(observations) -> float:
    z = validate_binary(observations)
    return float(z.mean())
def posterior_parameters(observations, a: float, b: float):
    z = validate_binary(observations)
    if a < 1 or b < 1:
        raise ValueError("this assignment requires prior/posterior shapes >= 1")
    return float(a+z.sum()), float(b+z.size-z.sum())
def posterior_summary(a_post: float, b_post: float):
    if a_post < 1 or b_post < 1:
        raise ValueError("posterior shapes must be >= 1")
    s = a_post+b_post
    mean = a_post/s
    var = a_post*b_post/(s*s*(s+1))
    if a_post > 1 and b_post > 1:
        mode = (a_post-1)/(s-2)
    elif a_post == 1 and b_post > 1:
        mode = 0.0
    elif a_post > 1 and b_post == 1:
        mode = 1.0
    else:
        mode = 0.5
    return {"map": float(mode), "mean": float(mean), "variance": float(var)}
def grid_posterior(observations, a, b, grid_size):
    z = validate_binary(observations)
    theta_grid = (np.arange(grid_size, dtype=float)+0.5)/grid_size
    H, T = int(z.sum()), int(z.size-z.sum())
    logw = (a+H-1)*np.log(theta_grid)+(b+T-1)*np.log1p(-theta_grid)
    logw -= np.max(logw)
    weights = np.exp(logw)
    masses = weights/weights.sum()
    return theta_grid, masses
def grid_moments(theta_grid, posterior_masses):
    m = float(np.sum(theta_grid*posterior_masses))
    v = float(np.sum((theta_grid-m)**2*posterior_masses))
    return m, v
def sample_future_heads(a_post, b_post, m, n_samples, rng):
    theta = rng.beta(a_post, b_post, size=n_samples)
    return rng.binomial(m, theta)
def compare_coin_models(observations):
    z = validate_binary(observations)
    H, T, N = int(z.sum()), int(z.size-z.sum()), int(z.size)
    log_m0 = -N*np.log(2.0)
    log_m1 = float(betaln(H+2, T+2)-betaln(2, 2))
    log_bf = log_m1-log_m0
    log_p_m0 = -np.logaddexp(0.0, log_bf)
    return {"log_evidence_m0": float(log_m0), "log_evidence_m1": log_m1,
            "log_bayes_factor_10": float(log_bf),
            "posterior_probability_m1": float(expit(log_bf)),
            "log_posterior_probability_m0": float(log_p_m0)}
def run_q1():
    result = {}
    z10 = y[:10]
    H10, T10 = int(z10.sum()), int(10-z10.sum())
    mle10 = estimate_mle(z10)
    grid = np.linspace(0.001, 0.999, 600)
    plt.figure()
    plt.plot(grid, [bernoulli_nll(t, z10) for t in grid], label="Summed NLL")
    plt.axvline(mle10, ls="--", label=f"MLE = {mle10:.3f}")
    plt.xlabel(r"$\theta$"); plt.ylabel("Negative log-likelihood")
    plt.title("Q1(a): Bernoulli NLL for first 10 observations"); plt.legend()
    savefig("q1a_nll.png")
    boundaries = {}
    for name, arr in (("all_heads", all_heads), ("all_tails", all_tails)):
        theta_hat = estimate_mle(arr)
        boundaries[name] = {"heads": int(arr.sum()), "tails": int(len(arr)-arr.sum()),
                            "mle": theta_hat, "nll_at_mle": bernoulli_nll(theta_hat, arr)}
    boundaries["all_heads"]["future_tail_probability_mle"] = 0.0
    boundaries["all_heads"]["tail_log_loss"] = float("inf")
    result["a"] = {"N": 10, "heads": H10, "tails": T10, "mle": mle10, "boundary": boundaries}

    b_rows=[]
    for a,b in priors:
        ap,bp=posterior_parameters(z10,a,b); sm=posterior_summary(ap,bp)
        b_rows.append({"prior": f"Beta({a},{b})", "a_post": ap, "b_post": bp,
                       "mle":mle10, **sm})
    boundary_rows=[]
    for a,b in ((1,1),(2,2)):
        ap,bp=posterior_parameters(all_heads,a,b); sm=posterior_summary(ap,bp)
        boundary_rows.append({"prior":f"Beta({a},{b})", "a_post":ap,"b_post":bp,**sm,
                              "future_tail_map_plugin":1-sm["map"],
                              "future_tail_integrated":bp/(ap+bp)})
    result["b"]={"D10":b_rows,"all_heads":boundary_rows}
    c1=[]
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    for ax,N in zip(axes,sample_sizes):
        z=y[:N]; H=int(z.sum()); mle=H/N
        th=np.linspace(0.001,0.999,600)
        for a,b in priors:
            ap,bp=posterior_parameters(z,a,b); sm=posterior_summary(ap,bp)
            lo,hi=beta_dist.ppf([0.025,0.975],ap,bp)
            c1.append({"N":N,"H":H,"prior":f"Beta({a},{b})","mle":mle,
                       "map":sm["map"],"mean":sm["mean"],"variance":sm["variance"],
                       "ci95_low":float(lo),"ci95_high":float(hi)})
            ax.plot(th,beta_dist.pdf(th,ap,bp),label=f"Beta({a},{b})")
        ax.axvline(0.30,ls="--",color="black",label="True 0.30" if N==10 else None)
        ax.set_title(f"N={N}, H={H}"); ax.set_xlabel(r"$\theta$")
        if N==10: ax.set_ylabel("Posterior density")
        ax.legend(fontsize=7)
    fig.suptitle("Q1(c1): Posterior densities for nested samples")
    savefig("q1c1_posterior_densities.png")
    result["c1"]=c1
    rng_repeats=np.random.Generator(np.random.PCG64(25739)); R=2000
    c2=[]
    for N in (10,100):
        samples=rng_repeats.binomial(1,0.30,size=(R,N))
        heads=samples.sum(axis=1)
        estimates={"MLE":heads/N,
                   "Posterior mean Beta(2,2)":(heads+2)/(N+4),
                   "Posterior mean Beta(8,2)":(heads+8)/(N+10)}
        mse_vals=[]
        for name,est in estimates.items():
            avg=float(est.mean()); bias=avg-0.30
            var=float(np.mean((est-avg)**2)); mse=float(np.mean((est-0.30)**2))
            theo_bias=( (2 if "Beta(2,2)" in name else 8 if "Beta(8,2)" in name else 0)
                       -0.30*(4 if "Beta(2,2)" in name else 10 if "Beta(8,2)" in name else 0))
            if name=="MLE": tb=0.0; tv=0.30*0.70/N
            elif "Beta(2,2)" in name:
                tb=(2-4*0.30)/(N+4); tv=N*0.30*0.70/(N+4)**2
            else:
                tb=(8-10*0.30)/(N+10); tv=N*0.30*0.70/(N+10)**2
            tmse=tv+tb**2
            c2.append({"N":N,"estimator":name,"bias":bias,"variance":var,"MSE":mse,
                       "bias_variance_sum":var+bias*bias,"identity_error":mse-(var+bias*bias),
                       "theory_bias":tb,"theory_variance":tv,"theory_MSE":tmse})
            mse_vals.append(mse)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    names=["MLE","Posterior mean Beta(2,2)","Posterior mean Beta(8,2)"]
    for ax,N in zip(axes,(10,100)):
        rows=[r for r in c2 if r["N"]==N]
        vals=[r["MSE"] for r in rows]
        ax.bar(range(3),vals,tick_label=["MLE","B(2,2)","B(8,2)"])
        ax.set_title(f"N={N}"); ax.set_ylabel("Empirical MSE")
    fig.suptitle("Q1(c2): Repeated-sampling MSE (2000 replications)")
    savefig("q1c2_mse.png")
    result["c2"]=c2
    result["c3_formula"]={"posterior_mean": "(H+a)/(N+a+b)",
        "bias":"(a-(a+b)*theta0)/(N+a+b)",
        "variance":"N*theta0*(1-theta0)/(N+a+b)^2",
        "MSE":"variance+bias^2"}
    D1000=y[:1000]; H,T=int(D1000.sum()),int(1000-D1000.sum())
    d1=[]
    for theta in (0.01,0.30,0.99):
        with np.errstate(under="ignore"):
            product=float(theta**H*(1-theta)**T)
        loglik=float(H*np.log(theta)+T*np.log1p(-theta))
        d1.append({"theta":theta,"direct_product":product,"log_likelihood":loglik})
    # D2 grid error table.
    exact_ap,exact_bp=posterior_parameters(z10,2,2)
    exact=posterior_summary(exact_ap,exact_bp)
    d2=[]
    for K in (100,1000,10000):
        tg,pm=grid_posterior(z10,2,2,K); gm,gv=grid_moments(tg,pm)
        d2.append({"K":K,"mean":gm,"variance":gv,"abs_mean_error":abs(gm-exact["mean"]),
                   "abs_variance_error":abs(gv-exact["variance"]),"mass_sum":float(pm.sum())})
    tg,pm=grid_posterior(z10,2,2,1000)
    plt.figure(); plt.plot(tg,pm*1000,label="Midpoint-grid density")
    plt.plot(tg,beta_dist.pdf(tg,exact_ap,exact_bp),ls="--",label="Exact Beta density")
    plt.xlabel(r"$\theta$"); plt.ylabel("Density"); plt.title("Q1(d): Grid approximation, K=1000")
    plt.legend(); savefig("q1d_grid_density.png")
    result["d"]={"D1000":d1,"grid":d2,"exact_posterior":exact}
    ap,bp=posterior_parameters(z10,2,2); m=10
    rng_predict=np.random.Generator(np.random.PCG64(25738))
    pred=sample_future_heads(ap,bp,m,20000,rng_predict)
    k=np.arange(m+1)
    exact_pmf=betabinom.pmf(k,m,ap,bp)
    plug_theta=ap/(ap+bp); plug_pmf=binom.pmf(k,m,plug_theta)
    sim_pmf=np.bincount(pred,minlength=m+1)/len(pred)
    plt.figure(); plt.bar(k-0.18,sim_pmf,width=.36,label="Simulated")
    plt.plot(k,exact_pmf,"o-",label="Beta-Binomial")
    plt.plot(k,plug_pmf,"s--",label="Plug-in Binomial")
    plt.xlabel("Future head count"); plt.ylabel("Probability")
    plt.title("Q1(e): Posterior predictive count, m=10"); plt.legend()
    savefig("q1e_predictive_pmf.png")
    post_mean=ap/(ap+bp); post_var=ap*bp/((ap+bp)**2*(ap+bp+1))
    pred_mean=m*post_mean
    pred_var=m*post_mean*(1-post_mean)+m*(m-1)*post_var
    sim_mean=float(pred.mean()); sim_var=float(pred.var())
    plug_mean=m*plug_theta; plug_var=m*plug_theta*(1-plug_theta)
    result["e"]={"posterior_shapes":[ap,bp],"posterior_mean":post_mean,"posterior_variance":post_var,
                  "analytic_predictive_mean":pred_mean,"analytic_predictive_variance":pred_var,
                  "simulated_mean":sim_mean,"simulated_variance":sim_var,
                  "MCSE_simulated_mean":float(np.sqrt(pred_var/len(pred))),
                  "simulated_mean_deviation":sim_mean-pred_mean,
                  "plug_in_mean":plug_mean,"plug_in_variance":plug_var,
                  "predictive_covariance_two_tosses":post_var,
                  "analytic_pmf":exact_pmf,"plug_in_pmf":plug_pmf,"simulated_pmf":sim_pmf}
    evidence=[{"N":N,**compare_coin_models(y[:N])} for N in (10,1000)]
    result["f"]=evidence
    return result

# %% Notebook cell 56
all_results = {"versions": {"numpy": np.__version__, "scipy": scipy.__version__}}
all_results["Q1"] = run_q1()
print("Question 1 completed; outputs saved in", OUT.resolve())

# %% Notebook cell 58
import pandas as pd
from IPython.display import display, Image

q1 = all_results["Q1"]
print("(b) Posterior summaries for D10")
display(pd.DataFrame(q1["b"]["D10"]))
print("(b) All-heads boundary comparison")
display(pd.DataFrame(q1["b"]["all_heads"]))
print("(c1) Nested-sample posterior table")
display(pd.DataFrame(q1["c1"]))
print("(c2) Repeated-sampling bias, variance, MSE, and theory")
display(pd.DataFrame(q1["c2"]))
print("(d) Grid approximation errors")
display(pd.DataFrame(q1["d"]["grid"]))
print("(e) Predictive moments")
display(pd.DataFrame([{k:v for k,v in q1["e"].items() if not isinstance(v, list)}]))
print("(f) Model comparison")
display(pd.DataFrame(q1["f"]))
for fn in ["q1a_nll.png", "q1c1_posterior_densities.png", "q1c2_mse.png", "q1d_grid_density.png", "q1e_predictive_pmf.png"]:
    print(fn)
    display(Image(filename=str(OUT / fn)))

# %% Notebook cell 60
rng_q2=np.random.Generator(np.random.PCG64(25740)); n_q2=100
x1_q2=rng_q2.normal(loc=3.0,scale=3.0,size=n_q2)
noise_q2=rng_q2.normal(loc=4.0,scale=2.0,size=n_q2)
x2_q2=0.5*x1_q2+noise_q2
X_q2=np.column_stack((x1_q2,x2_q2)).astype(np.float64)
def empirical_moments_q2(X):
    X=np.asarray(X,dtype=np.float64)
    if X.ndim!=2 or X.shape[0]<1: raise ValueError("X must be a nonempty matrix")
    mu=X.mean(axis=0); Xc=X-mu
    cov=Xc.T@Xc/X.shape[0]
    return mu,cov
def sorted_eigenpairs_q2(covariance):
    vals,U=np.linalg.eigh(covariance)
    idx=np.argsort(vals)[::-1]
    return vals[idx],U[:,idx]
def fit_whitener_q2(X,reg=0.0,rtol=1e-12):
    mu,cov=empirical_moments_q2(X)
    vals,U=sorted_eigenpairs_q2(cov)
    if reg==0.0 and vals[-1] <= rtol*vals[0]:
        raise ValueError("covariance is numerically rank deficient")
    shifted=vals+reg
    if np.any(shifted<=0): raise ValueError("regularized covariance is not positive definite")
    W=(U*(1/np.sqrt(shifted)))@U.T
    return mu,W
def apply_whitener_q2(X,fitted_mean,W):
    return (np.asarray(X)-fitted_mean)@W.T
def covariance_diagnostics_q2(X,rtol=1e-12):
    _,cov=empirical_moments_q2(X); vals,_=sorted_eigenpairs_q2(cov)
    threshold=rtol*max(vals[0],0.0); rank=int(np.sum(vals>threshold))
    cond=float(np.linalg.cond(cov)) if vals[-1]>0 else float("inf")
    if rank<2: cond=float("inf")
    return {"eigenvalues_desc":vals,"determinant":float(np.linalg.det(cov)),
            "condition_number":cond,"numerical_rank":rank,"covariance":cov}
def run_q2():
    res={}
    mu,cov=empirical_moments_q2(X_q2)
    mu_true=np.array([3.0,5.5]); cov_true=np.array([[9.0,4.5],[4.5,6.25]])
    centered=X_q2-mu
    trace=float(np.trace(cov)); frob=float(np.linalg.norm(centered,"fro")**2/len(X_q2))
    res["a"]={"mean":mu,"covariance":cov,"population_mean":mu_true,"population_covariance":cov_true,
              "trace_cov":trace,"centered_frobenius_squared_over_N":frob,"trace_identity_residual":trace-frob}
    vals,U=sorted_eigenpairs_q2(cov); Lam=np.diag(vals)
    orth_res=float(np.linalg.norm(U.T@U-np.eye(2),"fro"))
    rec_res=float(np.linalg.norm(cov-U@Lam@U.T,"fro"))
    Z=(X_q2-mu)@U
    _,covZ=empirical_moments_q2(Z)
    norm_res=float(np.linalg.norm(np.linalg.norm(X_q2-mu,"fro")-np.linalg.norm(Z,"fro")))
    res["b"]={"eigenvalues":vals,"eigenvectors_columns":U,"orthogonality_residual":orth_res,
              "reconstruction_residual":rec_res,"trace_eigen_sum_error":float(vals.sum()-np.trace(cov)),
              "det_eigen_product_error":float(np.prod(vals)-np.linalg.det(cov)),
              "eigen_coordinate_covariance":covZ,"eigen_covariance_residual":float(np.linalg.norm(covZ-Lam,"fro")),
              "centered_norm_difference":norm_res,"det_U":float(np.linalg.det(U))}
    plt.figure(); plt.scatter(X_q2[:,0],X_q2[:,1],s=18,alpha=.65,label="Samples")
    for j in range(2): plt.arrow(mu[0],mu[1],vals[j]*U[0,j],vals[j]*U[1,j],width=.03,head_width=.25,length_includes_head=True,label=f"Eigenvector {j+1}: length = eigenvalue")
    plt.xlim(-15,15); plt.ylim(-15,15); plt.gca().set_aspect("equal",adjustable="box")
    plt.xlabel(r"$X_1$"); plt.ylabel(r"$X_2$"); plt.title("Q2(b): Samples and eigenvalue-scaled eigenvectors")
    plt.legend(fontsize=7); savefig("q2b_eigenvectors.png")
    plt.figure(); plt.scatter(Z[:,0],Z[:,1],s=18,alpha=.7)
    plt.gca().set_aspect("equal",adjustable="box"); plt.xlabel("Eigen-coordinate 1"); plt.ylabel("Eigen-coordinate 2")
    plt.title("Q2(b): Centered samples in eigenvector coordinates"); savefig("q2b_eigen_coordinates.png")
    mu_fit,W=fit_whitener_q2(X_q2)
    Xw=apply_whitener_q2(X_q2,mu_fit,W); muw,covw=empirical_moments_q2(Xw)
    Xcenter=X_q2-mu_fit; sd=np.sqrt(np.diag(cov)); Xstd=Xcenter/sd
    _,covstd=empirical_moments_q2(Xstd)
    delta=X_q2[0]-X_q2[1]
    d_white=float(np.linalg.norm(W@delta)**2)
    d_mahal=float(delta@np.linalg.solve(cov,delta))
    d_eucl=float(delta@delta)
    R=np.array([[0.,-1.],[1.,0.]])
    Xwr=Xw@R.T; _,covwr=empirical_moments_q2(Xwr)
    res["c"]={"whitened_mean":muw,"whitened_covariance":covw,
              "whitened_covariance_residual_I":float(np.linalg.norm(covw-np.eye(2),"fro")),
              "standardized_covariance":covstd,"standardized_correlation":float(covstd[0,1]),
              "distance_white":d_white,"distance_mahalanobis":d_mahal,"distance_euclidean":d_eucl,
              "distance_relation_abs_error":abs(d_white-d_mahal),"rotated_whitened_covariance":covwr,
              "rotated_covariance_residual_I":float(np.linalg.norm(covwr-np.eye(2),"fro"))}
    fig,axes=plt.subplots(1,3,figsize=(12,4))
    axes[0].scatter(Xcenter[:,0],Xcenter[:,1],s=12); axes[0].set_title("Centered")
    axes[1].scatter(Xstd[:,0],Xstd[:,1],s=12); axes[1].set_title("Coordinate-standardized")
    axes[2].scatter(Xw[:,0],Xw[:,1],s=12); axes[2].set_title("Whitened")
    for ax in axes: ax.set_aspect("equal",adjustable="box")
    savefig("q2c_transform_comparison.png")
    rng_cond=np.random.Generator(np.random.PCG64(25741)); z=rng_cond.normal(size=200); e=rng_cond.normal(size=200)
    epsilons=(1.0,1e-2,1e-4,1e-6,0.0); alphas=(1e-6,1e-3,1e-1)
    diag_rows=[]; regular_rows=[]; cond_points=[]
    for eps in epsilons:
        B=np.column_stack((z,z+eps*e))
        d=covariance_diagnostics_q2(B)
        math_cond=float("inf") if eps==0 else d["condition_number"]
        diag_rows.append({"epsilon":eps,"eigenvalues":d["eigenvalues_desc"],"determinant":d["determinant"],
                          "condition_number_numeric":d["condition_number"],"condition_number_mathematical":math_cond,
                          "numerical_rank":d["numerical_rank"]})
        if eps>0: cond_points.append((eps,d["condition_number"]))
        try:
            mub,Wb=fit_whitener_q2(B); Yb=apply_whitener_q2(B,mub,Wb); _,cb=empirical_moments_q2(Yb)
            status={"accepted":True,"residual_I":float(np.linalg.norm(cb-np.eye(2),"fro"))}
        except ValueError:
            status={"accepted":False,"residual_I":None}
        diag_rows[-1]["unregularized_fit"]=status
        if eps in (1e-6,0.0):
            vals_eps=d["eigenvalues_desc"]
            for alpha in alphas:
                gamma=alpha*vals_eps[0]
                shifted=vals_eps+gamma
                predicted=vals_eps/shifted
                Wreg= None
                _,S=empirical_moments_q2(B); lam,V=sorted_eigenpairs_q2(S)
                Wreg=(V*(1/np.sqrt(lam+gamma)))@V.T
                Yreg=(B-B.mean(axis=0))@Wreg.T; _,creg=empirical_moments_q2(Yreg)
                eigtrans=sorted_eigenpairs_q2(creg)[0]
                regular_rows.append({"epsilon":eps,"alpha":alpha,"gamma":gamma,
                    "predicted_eigenvalues":predicted,"empirical_transformed_eigenvalues":eigtrans,
                    "covariance_residual_I":float(np.linalg.norm(creg-np.eye(2),"fro")),
                    "W_spectral_norm":float(np.linalg.norm(Wreg,2))})
    plt.figure();
    valsplot=np.array(cond_points)
    plt.loglog(valsplot[:,0],valsplot[:,1],"o-")
    plt.xlabel(r"$\epsilon$"); plt.ylabel("Condition number")
    plt.title("Q2(d): Empirical condition number vs epsilon (epsilon=0 is singular)")
    savefig("q2d_conditioning.png")
    res["d"]={"diagnostics":diag_rows,"regularization":regular_rows,
              "scaled_identity_det_1e-4":1e-8,"scaled_identity_condition_number":1.0}
    rng_new=np.random.Generator(np.random.PCG64(25742))
    x1new=rng_new.normal(loc=3.0,scale=3.0,size=5000)
    enew=rng_new.normal(loc=4.0,scale=2.0,size=5000)
    Xnew=np.column_stack((x1new,0.5*x1new+enew))
    Ynew=apply_whitener_q2(Xnew,mu_fit,W)
    munew,cnew=empirical_moments_q2(Ynew)
    pop_mu=W@(mu_true-mu_fit)
    pop_cov=W@cov_true@W.T
    res["e"]={"new_mean":munew,"new_covariance":cnew,
              "new_covariance_residual_I":float(np.linalg.norm(cnew-np.eye(2),"fro")),
              "conditional_population_mean":pop_mu,"conditional_population_covariance":pop_cov,
              "population_covariance_residual_I":float(np.linalg.norm(pop_cov-np.eye(2),"fro"))}
    return res

# %% Notebook cell 61
all_results["Q2"] = run_q2()
print("Question 2 completed; outputs saved in", OUT.resolve())

# %% Notebook cell 63
q2 = all_results["Q2"]
print("(a) Sample/population moments")
display(pd.DataFrame([{"sample_mean": q2["a"]["mean"], "population_mean": q2["a"]["population_mean"],
                      "sample_covariance": q2["a"]["covariance"], "population_covariance": q2["a"]["population_covariance"],
                      "trace_identity_residual": q2["a"]["trace_identity_residual"]}]))
print("(b) Eigen diagnostics")
display(pd.DataFrame([{k:v for k,v in q2["b"].items() if k not in ("eigenvectors_columns", "eigen_coordinate_covariance")}]))
print("(c) Whitening and distance diagnostics")
display(pd.DataFrame([{k:v for k,v in q2["c"].items() if k not in ("whitened_covariance", "standardized_covariance", "rotated_whitened_covariance")}]))
print("(d) Conditioning diagnostics")
display(pd.DataFrame(q2["d"]["diagnostics"]))
print("(d) Regularization diagnostics")
display(pd.DataFrame(q2["d"]["regularization"]))
print("(e) New-sample diagnostics")
display(pd.DataFrame([{k:v for k,v in q2["e"].items()}]))
for fn in ["q2b_eigenvectors.png", "q2b_eigen_coordinates.png", "q2c_transform_comparison.png", "q2d_conditioning.png"]:
    print(fn)
    display(Image(filename=str(OUT / fn)))

# %% Notebook cell 65
rng_q3_A=np.random.Generator(np.random.PCG64(25743))
A2_q3=rng_q3_A.normal(size=(12,2)); A10_q3=rng_q3_A.normal(size=(40,10))
instances_q3={"d=2":A2_q3,"d=10":A10_q3}
def in_domain_q3(x,A):
    x=np.asarray(x,dtype=float)
    return bool(np.all(A@x<1.0) and np.all(np.abs(x)<1.0))
def objective_q3(x,A):
    if not in_domain_q3(x,A): return float("inf")
    Ax=A@x
    return float(-np.log1p(-Ax).sum()-np.log1p(-x*x).sum())
def gradient_q3(x,A):
    x=np.asarray(x,dtype=float); r=1-A@x
    if np.any(r<=0) or np.any(np.abs(x)>=1): raise ValueError("x outside domain")
    return A.T@(1/r)+2*x/(1-x*x)
def hessian_q3(x,A):
    x=np.asarray(x,dtype=float); r=1-A@x
    if np.any(r<=0) or np.any(np.abs(x)>=1): raise ValueError("x outside domain")
    return A.T@((1/r**2)[:,None]*A)+np.diag(2*(1+x*x)/(1-x*x)**2)
def central_difference_checks_q3(A):
    d=A.shape[1]; h=1e-5
    xprobe=.1*np.ones(d)/max(1.0,np.linalg.norm(A@np.ones(d),ord=np.inf))
    rows=[]
    for label,x in (("zero",np.zeros(d)),("probe",xprobe)):
        g=gradient_q3(x,A); H=hessian_q3(x,A)
        gfd=np.zeros(d); Hfd=np.zeros((d,d))
        for j in range(d):
            ej=np.zeros(d);ej[j]=h
            gfd[j]=(objective_q3(x+ej,A)-objective_q3(x-ej,A))/(2*h)
            Hfd[:,j]=(gradient_q3(x+ej,A)-gradient_q3(x-ej,A))/(2*h)
        rows.append({"point":label,"relative_gradient_error":float(np.linalg.norm(gfd-g)/max(1,np.linalg.norm(g))),
                     "relative_hessian_error":float(np.linalg.norm(Hfd-H,"fro")/max(1,np.linalg.norm(H,"fro")))})
    return rows
def backtracking_q3(x,direction,A,f_x,grad_x,rho=.5,c=1e-4,max_checks=60):
    if float(grad_x@direction)>=0: raise ValueError("direction is not descent")
    eta=1.0; checks=0; obj_calls=0
    for _ in range(max_checks):
        checks+=1; cand=x+eta*direction
        if in_domain_q3(cand,A):
            fc=objective_q3(cand,A); obj_calls+=1
            if fc<=f_x+c*eta*(grad_x@direction):
                return eta,cand,fc,checks,obj_calls,True
        eta*=rho
    return 0.0,x.copy(),f_x,checks,obj_calls,False
def solve_problem_A_q3(A,method="gd",rho=.5,c=1e-4,tol=1e-6,max_steps=5000):
    x=np.zeros(A.shape[1]); f=objective_q3(x,A); obj_calls=1; grad_calls=0; hess_calls=0; domain_checks=0; solves=0
    iters=[x.copy()]; f_hist=[f]; g_hist=[]; steps=[]; dec=[]; status="iteration_limit"
    for _ in range(max_steps):
        g=gradient_q3(x,A); grad_calls+=1; gn=float(np.linalg.norm(g)); g_hist.append(gn)
        if gn<=tol: status="converged"; break
        if method=="gd": p=-g
        elif method=="newton":
            H=hessian_q3(x,A); hess_calls+=1
            p=-np.linalg.solve(H,g); solves+=1
            dec.append(float(-g@p))
        else: raise ValueError("method must be gd or newton")
        eta,xnew,fnew,checks,oc,ok=backtracking_q3(x,p,A,f,g,rho=rho,c=c)
        domain_checks+=checks; obj_calls+=oc
        if not ok: status="line_search_failed"; break
        x=xnew;f=fnew;steps.append(eta);iters.append(x.copy());f_hist.append(f)
    if status=="iteration_limit":
        g=gradient_q3(x,A);grad_calls+=1;g_hist.append(float(np.linalg.norm(g)))
        if np.linalg.norm(g)<=tol: status="converged"
    return {"x":x,"status":status,"iterates":np.array(iters),"objectives":np.array(f_hist),
            "gradient_norms":np.array(g_hist),"steps":np.array(steps),"newton_decrement_sq":np.array(dec),
            "objective_calls":obj_calls,"gradient_calls":grad_calls,"hessian_calls":hess_calls,
            "domain_checks":domain_checks,"linear_solves":solves}
def run_backtracking_q3(x,direction,A,f_x,grad_x,rho=.5,c=1e-4,max_checks=60):
    return backtracking_q3(x,direction,A,f_x,grad_x,rho,c,max_checks)
rng_q3_Z=np.random.Generator(np.random.PCG64(25744))
Z_q3=rng_q3_Z.normal(size=(200,2))+np.array([2.0,1.0])
angle=np.pi/4; R_q3=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
kappas_q3=(1.0,100.0)
Q_cases_q3={k:R_q3@np.diag([1.0,k])@R_q3.T for k in kappas_q3}
def quadratic_objective_q3(w,Z,Q):
    D=np.asarray(w)[None,:]-Z
    return float(.5*np.mean(np.einsum("ni,ij,nj->n",D,Q,D)))
def quadratic_gradient_q3(w,Z,Q,index=None):
    if index is None: return Q@(np.asarray(w)-Z.mean(axis=0))
    return Q@(np.asarray(w)-Z[int(index)])
def quadratic_gap_q3(w,w_star,Q):
    d=np.asarray(w)-np.asarray(w_star)
    return float(.5*d@Q@d)
def run_quadratic_full_q3(Z,Q,eta,beta=0.0,n_steps=300):
    w=np.zeros(Z.shape[1]);v=np.zeros_like(w);hist=[w.copy()]
    for _ in range(n_steps):
        g=quadratic_gradient_q3(w,Z,Q)
        v=beta*v+g;w=w-eta*v;hist.append(w.copy())
    return np.asarray(hist)
def run_quadratic_sgd_q3(Z,Q,kappa,seed,schedule="constant",budget=20000,monitor_every=200):
    rng=np.random.Generator(np.random.PCG64(seed));w=np.zeros(Z.shape[1]);hist=[w.copy()];budgets=[0]
    for t in range(budget):
        eta0=.1/kappa
        eta=eta0 if schedule=="constant" else eta0/(1+t/2000.0)
        idx=int(rng.integers(0,len(Z)))
        g=quadratic_gradient_q3(w,Z,Q,index=idx)
        w=w-eta*g
        if (t+1)%monitor_every==0:
            hist.append(w.copy());budgets.append(t+1)
    return np.asarray(budgets),np.asarray(hist)
def run_q3():
    res={}
    derivative={}; gd_runs={}; newton_runs={}
    for label,A in instances_q3.items():
        derivative[label]=central_difference_checks_q3(A)
        for rho in (.25,.5,.8):
            run=solve_problem_A_q3(A,method="gd",rho=rho,max_steps=5000)
            gd_runs[f"{label},rho={rho}"]={"final_x":run["x"],"status":run["status"],
                "final_objective":run["objectives"][-1],"final_gradient_norm":run["gradient_norms"][-1],
                "updates":len(run["steps"]),"objective_calls":run["objective_calls"],
                "gradient_calls":run["gradient_calls"],"domain_checks":run["domain_checks"],
                "hessian_calls":run["hessian_calls"],"linear_solves":run["linear_solves"]}
            if rho==.5: gd_mid=run
            if label=="d=2": gd_2_rho05=run
        rn=solve_problem_A_q3(A,method="newton",rho=.5,max_steps=100)
        newton_runs[label]={"final_x":rn["x"],"status":rn["status"],
            "final_objective":rn["objectives"][-1],"final_gradient_norm":rn["gradient_norms"][-1],
            "updates":len(rn["steps"]),"objective_calls":rn["objective_calls"],
            "gradient_calls":rn["gradient_calls"],"hessian_calls":rn["hessian_calls"],
            "domain_checks":rn["domain_checks"],"linear_solves":rn["linear_solves"],
            "decrement_squared":rn["newton_decrement_sq"],"accepted_steps":rn["steps"]}
        if label=="d=2": newton_2=rn
        fig,axes=plt.subplots(1,2,figsize=(10,4))
        for rho in (.25,.5,.8):
            rr=solve_problem_A_q3(A,method="gd",rho=rho,max_steps=5000)
            axes[0].plot(rr["objectives"],label=f"rho={rho}")
            axes[1].plot(rr["steps"],label=f"rho={rho}")
        axes[0].set_xlabel("Update"); axes[0].set_ylabel("Objective")
        axes[1].set_xlabel("Update"); axes[1].set_ylabel("Accepted step size")
        axes[0].set_title(f"Q3(b): GD objective, {label}");axes[1].set_title("Backtracking steps")
        axes[0].legend();axes[1].legend();savefig(f"q3b_gd_{label.replace('=','')}.png")
    res["a"]={"derivative_checks":derivative,"gradient_descent":gd_runs,"newton":newton_runs}
    A=A2_q3
    grid=np.linspace(-.8,.8,180);XX,YY=np.meshgrid(grid,grid);FF=np.full_like(XX,np.nan)
    for i in range(XX.shape[0]):
        for j in range(XX.shape[1]):
            xx=np.array([XX[i,j],YY[i,j]])
            if in_domain_q3(xx,A): FF[i,j]=objective_q3(xx,A)
    plt.figure(figsize=(6,5));plt.contour(XX,YY,FF,levels=22)
    plt.plot(gd_2_rho05["iterates"][:,0],gd_2_rho05["iterates"][:,1],"o-",ms=2,label="GD rho=0.5")
    plt.plot(newton_2["iterates"][:,0],newton_2["iterates"][:,1],"s-",ms=3,label="Newton")
    plt.xlabel(r"$x_1$");plt.ylabel(r"$x_2$");plt.title("Q3(c): Feasible-domain contours and iterates")
    plt.legend();savefig("q3c_contours_paths.png")
    for label,A in instances_q3.items():
        rg=solve_problem_A_q3(A,method="gd",rho=.5,max_steps=5000)
        rn=solve_problem_A_q3(A,method="newton",rho=.5,max_steps=100)
        fig,axes=plt.subplots(1,2,figsize=(10,4))
        axes[0].plot(rg["objectives"],label="GD");axes[0].plot(rn["objectives"],label="Newton")
        axes[1].semilogy(np.maximum(rg["gradient_norms"],1e-18),label="GD")
        axes[1].semilogy(np.maximum(rn["gradient_norms"],1e-18),label="Newton")
        axes[0].set_title(f"Q3(c): Objective histories, {label}");axes[1].set_title("Gradient norm")
        axes[0].set_xlabel("Update");axes[1].set_xlabel("Update");axes[0].legend();axes[1].legend()
        savefig(f"q3c_gd_newton_{label.replace('=','')}.png")
    qB={}
    for kappa,Q in Q_cases_q3.items():
        wstar=Z_q3.mean(axis=0)
        momentum={};gaps={}
        for beta_m in (0.0,.5,.9):
            hist=run_quadratic_full_q3(Z_q3,Q,eta=1.0/kappa,beta=beta_m,n_steps=300)
            momentum[str(beta_m)]=hist
            gaps[str(beta_m)]=np.array([quadratic_gap_q3(w,wstar,Q) for w in hist])
        qB[str(int(kappa))]={"w_star":wstar,"momentum_final_gaps":{b:float(g[-1]) for b,g in gaps.items()},
                             "momentum_paths":momentum,"momentum_gaps":gaps}
        plt.figure()
        for b,g in gaps.items():
            nz=np.where(g>0,g,np.nan)
            plt.semilogy(np.arange(len(g)),nz,label=f"beta={b}")
        plt.xlabel("Full-gradient update");plt.ylabel("Objective gap");plt.title(f"Q3(d): Momentum, kappa={int(kappa)}")
        plt.legend();savefig(f"q3d_momentum_k{int(kappa)}.png")
    Q=Q_cases_q3[100.0];wstar=Z_q3.mean(axis=0)
    plt.figure();plt.scatter(Z_q3[:,0],Z_q3[:,1],s=8,alpha=.2,label="Data")
    for b in (0.0,.5,.9):
        hh=qB["100"]["momentum_paths"][str(b)]
        plt.plot(hh[:,0],hh[:,1],label=f"beta={b}")
    plt.scatter([wstar[0]],[wstar[1]],marker="*",s=100,label="w*")
    plt.xlabel(r"$w_1$");plt.ylabel(r"$w_2$");plt.title("Q3(d): Momentum trajectories, kappa=100");plt.legend()
    savefig("q3d_momentum_trajectories.png")
    plain={}
    for eta in (.5/100,1/100,2.1/100):
        hh=run_quadratic_full_q3(Z_q3,Q,eta=eta,beta=0,n_steps=100)
        gg=np.array([quadratic_gap_q3(w,wstar,Q) for w in hh])
        plain[str(eta)]={"final_gap":float(gg[-1]),"gaps":gg}
    plt.figure()
    for eta,dct in plain.items(): plt.semilogy(np.maximum(dct["gaps"],1e-300),label=f"eta={eta}")
    plt.xlabel("Update");plt.ylabel("Objective gap");plt.title("Q3(d): Plain GD step-size stability, kappa=100");plt.legend()
    savefig("q3d_gd_stability.png")
    wprobe=np.array([0.2,-0.3]); allg=np.array([quadratic_gradient_q3(wprobe,Z_q3,Q,index=i) for i in range(len(Z_q3))])
    grad_diff=float(np.linalg.norm(allg.mean(axis=0)-quadratic_gradient_q3(wprobe,Z_q3,Q)))
    sgd_results={}; budgets_expected=np.arange(0,20001,200)
    for kappa,Q in Q_cases_q3.items():
        runs={"constant":[],"decreasing":[]}
        for schedule in ("constant","decreasing"):
            for seed in range(25745,25750):
                budgets,history=run_quadratic_sgd_q3(Z_q3,Q,kappa,seed,schedule,budget=20000,monitor_every=200)
                gaps=np.array([quadratic_gap_q3(w,Z_q3.mean(axis=0),Q) for w in history])
                runs[schedule].append(gaps)
        gd_hist=run_quadratic_full_q3(Z_q3,Q,eta=1/kappa,beta=0,n_steps=100)
        mom_hist=run_quadratic_full_q3(Z_q3,Q,eta=1/kappa,beta=.9,n_steps=100)
        gd_gaps=np.array([quadratic_gap_q3(w,wstar,Q) for w in gd_hist])
        mom_gaps=np.array([quadratic_gap_q3(w,wstar,Q) for w in mom_hist])
        summ={}
        plt.figure()
        for schedule in ("constant","decreasing"):
            ar=np.stack(runs[schedule]); mean=ar.mean(axis=0); std=ar.std(axis=0,ddof=1)
            summ[schedule]={"final_mean_gap":float(mean[-1]),"final_std_gap":float(std[-1]),
                            "mean_gaps":mean,"std_gaps":std}
            plt.plot(budgets_expected,mean,label=f"SGD {schedule}")
            plt.fill_between(budgets_expected,mean-std,mean+std,alpha=.18)
        plt.plot(budgets_expected,gd_gaps,label="Full GD (200 units/update)")
        plt.plot(budgets_expected,mom_gaps,label="Full momentum beta=.9")
        plt.xlabel("Gradient-equivalent budget");plt.ylabel("Objective gap")
        plt.title(f"Q3(e): Paired SGD schedules, kappa={int(kappa)}")
        plt.legend(fontsize=7);savefig(f"q3e_sgd_k{int(kappa)}.png")
        sgd_results[str(int(kappa))]={"seed_ids":list(range(25745,25750)),"final_summary":summ,
                                     "full_gd_final_gap":float(gd_gaps[-1]),
                                     "full_momentum_final_gap":float(mom_gaps[-1]),
                                     "budgets":budgets_expected}
    res["d"]={"momentum":qB,"plain_gd_stability":plain}
    res["e"]={"per_sample_mean_gradient_residual":grad_diff,"paired_sgd":sgd_results}
    return res

# %% Notebook cell 66
all_results["Q3"] = run_q3()
print("Question 3 completed; outputs saved in", OUT.resolve())

# %% Notebook cell 68
q3 = all_results["Q3"]
print("(a) Central-difference derivative checks")
derivative_rows = [{"instance": label, **row} for label, rows in q3["a"]["derivative_checks"].items() for row in rows]
display(pd.DataFrame(derivative_rows))
print("(b) Gradient-descent work counters")
display(pd.DataFrame([{"run":k, **v} for k,v in q3["a"]["gradient_descent"].items()]))
print("(c) Newton work counters")
display(pd.DataFrame([{"instance":k, **{kk:vv for kk,vv in v.items() if kk not in ("decrement_squared", "accepted_steps")}} for k,v in q3["a"]["newton"].items()]))
print("(d) Final momentum gaps")
display(pd.DataFrame([{"kappa":k, "beta=0":v["momentum_final_gaps"]["0.0"],
                       "beta=0.5":v["momentum_final_gaps"]["0.5"], "beta=0.9":v["momentum_final_gaps"]["0.9"]}
                      for k,v in q3["d"]["momentum"].items()]))
print("(d) Plain-GD step stability")
display(pd.DataFrame([{"eta":k, "final_gap":v["final_gap"]} for k,v in q3["d"]["plain_gd_stability"].items()]))
print("(e) Paired SGD summaries")
sgd_rows=[]
for k,v in q3["e"]["paired_sgd"].items():
    for sched,ss in v["final_summary"].items():
        sgd_rows.append({"kappa":k,"schedule":sched,"final_mean_gap":ss["final_mean_gap"],"final_std_gap":ss["final_std_gap"]})
display(pd.DataFrame(sgd_rows))
print("Per-sample/full-gradient mean residual:", q3["e"]["per_sample_mean_gradient_residual"])
for fn in ["q3b_gd_d2.png", "q3b_gd_d10.png", "q3c_contours_paths.png", "q3c_gd_newton_d2.png", "q3c_gd_newton_d10.png",
            "q3d_momentum_k1.png", "q3d_momentum_k100.png", "q3d_momentum_trajectories.png", "q3d_gd_stability.png",
            "q3e_sgd_k1.png", "q3e_sgd_k100.png"]:
    print(fn)
    display(Image(filename=str(OUT / fn)))

# %% Notebook cell 70
def analytic_kkt_q4(c):
    if not 0<=c<=1: raise ValueError("c must be in [0,1]")
    if c<=.5:
        x=np.array([.5,.5]);lam=-.5;mu=0.0
    else:
        x=np.array([c,1-c]);lam=c-1;mu=2*c-1
    return {"x":x,"lambda":lam,"mu":mu,"value":float(.5*x@x)}
def numerical_solution_q4(c):
    fun=lambda x:.5*float(x@x)
    jac=lambda x:np.asarray(x,dtype=float)
    constraints=[{"type":"eq","fun":lambda x:x[0]+x[1]-1,
                  "jac":lambda x:np.array([1.,1.])},
                 {"type":"ineq","fun":lambda x:x[0]-c,
                  "jac":lambda x:np.array([1.,0.])}]
    x0=np.array([c+.25,.75-c])
    return minimize(fun,x0,jac=jac,constraints=constraints,method="SLSQP",
                    options={"ftol":1e-12,"maxiter":100,"disp":False})
def multipliers_from_stationarity_q4(x):
    return float(-x[1]),float(x[0]-x[1])
def kkt_residuals_q4(x,lam,mu,c):
    grad=x+lam*np.array([1.,1.])+mu*np.array([-1.,0.])
    g=c-x[0]
    return {"stationarity":float(np.linalg.norm(grad)),"equality":float(abs(x.sum()-1)),
            "inequality":float(max(g,0.0)),"dual":float(max(-mu,0.0)),
            "complementarity":float(abs(mu*g))}
def run_q4():
    res={}; checks=[]
    for c in (.2,.5,.8):
        ana=analytic_kkt_q4(c);opt=numerical_solution_q4(c)
        lam,mu=multipliers_from_stationarity_q4(opt.x)
        rr=kkt_residuals_q4(opt.x,lam,mu,c)
        checks.append({"c":c,"analytic_x":ana["x"],"numeric_x":opt.x,
            "analytic_lambda":ana["lambda"],"numeric_lambda":lam,
            "analytic_mu":ana["mu"],"numeric_mu":mu,
            "analytic_value":ana["value"],"numeric_value":float(opt.fun),
            "solver_success":bool(opt.success),"solver_status":int(opt.status),"solver_message":str(opt.message),
            **{f"residual_{k}":v for k,v in rr.items()}})
    cgrid=np.linspace(0,1,41); xs=[]; vals=[]; mus=[]
    for c in cgrid:
        d=analytic_kkt_q4(float(c));xs.append(d["x"][0]);vals.append(d["value"]);mus.append(d["mu"])
    fig,axes=plt.subplots(1,3,figsize=(12,3.8))
    axes[0].plot(cgrid,xs);axes[0].set_title(r"$x_1^*(c)$");axes[0].set_xlabel("c")
    axes[1].plot(cgrid,vals);axes[1].set_title(r"$V(c)$");axes[1].set_xlabel("c")
    axes[2].plot(cgrid,mus);axes[2].set_title(r"$\mu^*(c)$");axes[2].set_xlabel("c")
    for ax in axes: ax.axvline(.5,ls="--",color="black")
    savefig("q4c_kkt_sensitivity.png")
    h=1e-5;sensitivity=[]
    for c in (.2,.8):
        fd=(analytic_kkt_q4(c+h)["value"]-analytic_kkt_q4(c-h)["value"])/(2*h)
        ana=analytic_kkt_q4(c)
        sensitivity.append({"c":c,"central_difference_Vprime":fd,"multiplier_mu":ana["mu"],
                            "absolute_error":abs(fd-ana["mu"])})
    res={"numerical_checks":checks,"sensitivity":sensitivity,
         "transition":{"c":.5,"x":[.5,.5],"lambda":-.5,"mu":0.0,"value":.25}}
    return res

# %% Notebook cell 71
all_results["Q4"] = run_q4()
save_json("results.json", all_results)
print("Question 4 completed. All four questions are complete.")
print("Final machine-readable results:", (OUT / "results.json").resolve())

# %% Notebook cell 73
q4 = all_results["Q4"]
print("(b) Analytical/numerical comparison and KKT residuals")
display(pd.DataFrame(q4["numerical_checks"]))
print("(d) Sensitivity finite-difference checks")
display(pd.DataFrame(q4["sensitivity"]))
print("(c) Binding transition")
display(pd.DataFrame([q4["transition"]]))
display(Image(filename=str(OUT / "q4c_kkt_sensitivity.png")))
