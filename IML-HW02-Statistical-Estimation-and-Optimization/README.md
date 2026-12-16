# Introduction to Machine Learning — Homework 02
## Statistical Estimation, Whitening, and Numerical Optimization

This assignment connects statistical estimation to numerical linear algebra and optimization. Four independent exercises study Bernoulli inference, covariance and whitening, unconstrained/domain-restricted algorithms, and constrained quadratic optimization.

**Course:** Introduction to Machine Learning · Department of Electrical Engineering · Sharif University of Technology · Fall 2026.

## Contents

- [Completed notebook (all code, derivations and saved outputs)](notebooks/completed.ipynb)
- [Assignment notebook template](notebooks/assignment_template.ipynb)
- [Complete numerical output transcript](docs/numerical-outputs.md)
- [Python source export](src/solution.py)
- [Theoretical assignment and submitted solution](docs/theoretical-work.md)
- [Original theory problem set](reports/theory-assignment.pdf)
- [Original theory solution](reports/theory-solution.pdf)
- [Original computational report](reports/computational-report.pdf)
- [Machine-readable results and full histories](results/results.json)

## Key results

| Verification | Saved result |
|---|---:|
| Bernoulli head counts (N=10, 100, 1000) | 1, 27, 303 |
| MLE at N=10 | 0.1 |
| Beta(2,2) posterior mean at N=10 | 0.214286 |
| Future head count variance: predictive / plug-in | 2.69388 / 1.68367 |
| Log Bayes factor at N=1000 | 76.68575 |
| Newton updates, d=2 / d=10 | 3 / 5 |
| GD updates (ρ=0.5), d=2 / d=10 | 12 / 62 |
| KKT active-set transition | c=0.5 |

## Experimental methods and results


### Question 1 — From observations to predictions

### Derivation and numerical result

For an ordered Bernoulli sample with $H=\sum_i y_i$ heads and $T=N-H$ tails,

$$
L(\theta;D_N)=\prod_{i=1}^N\theta^{y_i}(1-\theta)^{1-y_i}
=\theta^H(1-\theta)^T,
$$

and, for $0<\theta<1$,

$$
\operatorname{NLL}(\theta)=-H\log\theta-T\log(1-\theta).
$$

Differentiating gives $-H/\theta+T/(1-\theta)=0$, hence $\widehat\theta_{\rm MLE}=H/N$ (with the endpoint solutions $0$ and $1$ when all observations are tails or heads). Dividing the summed NLL by $N$ multiplies the objective by a positive constant, so it does not change its minimizer. The per-observation empirical-risk loss is

$$\ell(\theta;y)=-y\log\theta-(1-y)\log(1-\theta).$$

For the supplied first ten observations, $H=1$, $T=9$, and $\widehat\theta_{\rm MLE}=0.1$. The all-heads sample has MLE $1$ and NLL $0$; the all-tails sample has MLE $0$ and NLL $0$. At the all-heads MLE, the plug-in probability of a future tail is $1-\widehat\theta=0$, so observing a tail incurs $-\log 0=+\infty$ log-loss. Perfect in-sample fit does not protect against unseen outcomes: an endpoint estimate assigns zero probability to the opposite class. At impossible endpoint events the NLL is mathematically infinite; the implementation explicitly handles $0\log0$ as zero and never clips probabilities.

### Beta posterior and boundary behavior

The prior density is proportional to $\theta^{a-1}(1-\theta)^{b-1}$. Multiplication by the Bernoulli likelihood gives

$$\theta\mid D_N\sim\operatorname{Beta}(a+H,b+T).$$

Writing $a'=a+H$ and $b'=b+T$, its mean and variance are

$$\mathbb E[\theta\mid D_N]=\frac{a'}{a'+b'},\qquad
\operatorname{Var}(\theta\mid D_N)=\frac{a'b'}{(a'+b')^2(a'+b'+1)}.$$

When $a'>1$ and $b'>1$, the unique interior mode is $(a'-1)/(a'+b'-2)$. If $a'=1,b'>1$ the mode is at $0$; if $a'>1,b'=1$ it is at $1$; when both equal one the density is uniform and every point is a mode (the code reports $0.5$ by convention). Mean and mode differ because the posterior is generally asymmetric and the mean is a probability-weighted average, whereas the mode is the density maximizer.

For $D_{10}$ the MLE is $0.1$. The posterior summaries are:

| Prior | Posterior | MAP | Mean | Variance |
|---|---:|---:|---:|---:|
| $\operatorname{Beta}(1,1)$ | $\operatorname{Beta}(2,10)$ | 0.1000 | 0.1667 | 0.010684 |
| $\operatorname{Beta}(2,2)$ | $\operatorname{Beta}(3,11)$ | 0.1667 | 0.2143 | 0.011224 |
| $\operatorname{Beta}(8,2)$ | $\operatorname{Beta}(9,11)$ | 0.4444 | 0.4500 | 0.011786 |

For ten heads, the uniform prior gives $\operatorname{Beta}(11,1)$: MAP $1$, posterior mean $11/12$, MAP plug-in tail probability $0$, and integrated tail probability $1/12$. The $\operatorname{Beta}(2,2)$ prior gives $\operatorname{Beta}(12,2)$: MAP $11/12$, mean $6/7$, MAP plug-in tail probability $1/12$, and integrated tail probability $1/7$. Thus a prior does not always remove a zero MAP plug-in probability: the posterior can still have a boundary mode when one posterior shape is exactly one. Integrated prediction averages over posterior uncertainty and is positive here.

### Prior influence and repeated-sampling risk

For $N$ observations, the posterior mean under $\operatorname{Beta}(a,b)$ is

$$\widehat\theta_{a,b}=\frac{H+a}{N+a+b}.$$

Under repeated sampling with fixed true probability $\theta_0$,

$$\operatorname{Bias}(\widehat\theta_{a,b})=
\frac{a-(a+b)\theta_0}{N+a+b},\qquad
\operatorname{Var}(\widehat\theta_{a,b})=
\frac{N\theta_0(1-\theta_0)}{(N+a+b)^2},$$

and $\operatorname{MSE}=\operatorname{Var}+\operatorname{Bias}^2$. The MLE is the special case with zero bias and variance $\theta_0(1-\theta_0)/N$.

The nine nested-sample rows and six repeated-sampling rows are computed and displayed in the results section below. For the one supplied sequence, the head counts are 1, 27, and 303 at $N=10,100,1000$. The prior effect is strongest at $N=10$ and becomes much smaller relative to the likelihood at $N=1000$; the posterior variance also shrinks substantially with sample size. The sample sequence is nested, so it is not required that every statistic move monotonically.

In the 2000-replication experiment, the $\operatorname{Beta}(2,2)$ prior has empirical MSE about $0.01403$ at $N=10$ versus $0.02099$ for the MLE, because its modest bias is offset by a lower sampling variance. The $\operatorname{Beta}(8,2)$ prior is centered at $0.8$, far from $\theta_0=0.3$, and has much larger MSE (about $0.06793$ at $N=10$). At $N=100$, the corresponding MSEs are about $0.00200$, $0.00206$, and $0.00398$. An incorrectly centered prior can therefore reduce MSE in some settings only if its variance reduction outweighs its squared bias; this particular strongly mismatched prior does not. Monte Carlo values differ slightly from exact formulas because only 2000 datasets are sampled.

Posterior variance is uncertainty conditional on one observed dataset. Sampling variance measures how an estimator changes across repeated datasets. A narrow posterior or one favorable estimate says nothing by itself about average repeated-sampling error, and these calculations do not establish frequentist coverage of the credible intervals.

### Numerical stability and grid approximation

For $D_{1000}$ the observed counts are $H=303,T=697$. The direct likelihood product is $0$ in floating-point arithmetic at $\theta=0.01$ and $0.99$, while the corresponding log-likelihoods remain finite (approximately $-1402.372$ and $-3212.849$). At $\theta=0.30$ the product is approximately $3.99\times10^{-267}$ and the log-likelihood is $-613.406$. A zero direct product in the first and third cases is underflow, not a mathematical zero likelihood: all factors are positive for these interior probabilities.

The exact posterior for $D_{10}$ and $\operatorname{Beta}(2,2)$ is $\operatorname{Beta}(3,11)$, with mean $0.2142857143$ and variance $0.01122448980$. The midpoint-grid masses are normalized after subtracting the largest log weight. The absolute mean/variance errors decrease from about $1.96\times10^{-7}$ / $4.84\times10^{-8}$ at $K=100$, to $1.97\times10^{-11}$ / $4.85\times10^{-12}$ at $K=1000$, and to machine precision at $K=10000$. The mass sum is one up to rounding.

Each grid value is a probability mass over a bin of width $\Delta\theta=1/K$, not a density height. The plotted approximate density is therefore $K$ times the normalized mass. The log-sum-exp style stabilization avoids overflow/underflow in the weights and improves grid normalization.

### Posterior predictive distribution

With posterior $\theta\mid D_{10}\sim\operatorname{Beta}(3,11)$ and a group of $m=10$ future tosses, integrating out the shared group parameter gives

$$P(K_{\rm future}=k\mid D_{10})=\binom{m}{k}\frac{B(a'+k,b'+m-k)}{B(a',b')},$$

a Beta–Binomial distribution. Let $\mu=\mathbb E[\theta\mid D]$ and $v=\operatorname{Var}(\theta\mid D)$. By total expectation and variance,

$$\mathbb E[K\mid D]=m\mu,\qquad
\operatorname{Var}(K\mid D)=m\mu(1-\mu)+m(m-1)v.$$

Here the predictive mean is $2.14286$ and variance is $2.69388$. The 20,000-sample simulation gives mean $2.14045$ and variance $2.71892$, consistent with Monte Carlo variability (the standard error of the simulated mean is about $0.01161$). A plug-in Binomial with success probability $\mu$ has the same mean but variance only $1.68367$.

For two distinct future tosses $Y_i,Y_j$, conditional independence holds given $\theta$, but marginally

$$\operatorname{Cov}(Y_i,Y_j\mid D)=\operatorname{Var}(\theta\mid D)=v>0.$$

A single posterior draw of $\theta$ is shared across the group, so integrating it out induces positive dependence. A plug-in Binomial fixes $\theta=\mu$ and misses this extra variation; it consequently underestimates the predictive count variance.

### Model evidence

Under $M_0$ the coin is fair, so the evidence for the ordered sequence is $p(D_N\mid M_0)=2^{-N}$. Under $M_1$ with a $\operatorname{Beta}(2,2)$ prior,

$$p(D_N\mid M_1)=\int_0^1\theta^H(1-\theta)^T\,6\theta(1-\theta)\,d\theta
=\frac{B(H+2,T+2)}{B(2,2)}.$$

With equal prior model probabilities, posterior odds equal the Bayes factor $BF_{10}=p(D\mid M_1)/p(D\mid M_0)$, and $P(M_1\mid D)=\operatorname{expit}(\log BF_{10})$. For $N=10$, $\log BF_{10}=1.96863$ and $P(M_1\mid D)=0.87746$. For $N=1000$, $\log BF_{10}=76.68575$ and the posterior probability of $M_1$ rounds to $1$ in ordinary double precision (the log posterior probability of $M_0$ is about $-76.68575$). Computation is performed in log space to avoid numerical underflow.

#### Saved figures

![Bernoulli negative log-likelihood and its maximum-likelihood solution.](results/q1a_nll.png)

*Bernoulli negative log-likelihood and its maximum-likelihood solution.*


![Posterior densities for all three priors at N=10, 100 and 1000.](results/q1c1_posterior_densities.png)

*Posterior densities for all three priors at N=10, 100 and 1000.*


![Empirical and theoretical repeated-sampling mean-squared errors.](results/q1c2_mse.png)

*Empirical and theoretical repeated-sampling mean-squared errors.*


![Exact Beta density compared with normalized posterior grids.](results/q1d_grid_density.png)

*Exact Beta density compared with normalized posterior grids.*


![Beta–Binomial posterior predictive mass, simulation, and plug-in Binomial.](results/q1e_predictive_pmf.png)

*Beta–Binomial posterior predictive mass, simulation, and plug-in Binomial.*


### Question 2 — Covariance, whitening, and conditioning

### Population and empirical moments

Because $X_1$ and $E$ are independent, $\mathbb E[X_1]=3$ and $\mathbb E[X_2]=0.5(3)+4=5.5$. Also,

$$\operatorname{Var}(X_1)=9,\quad
\operatorname{Cov}(X_1,X_2)=0.5\operatorname{Var}(X_1)=4.5,$$

$$\operatorname{Var}(X_2)=0.25(9)+4=6.25,$$

so $\mu=(3,5.5)^T$ and $\Sigma=\begin{bmatrix}9&4.5\\4.5&6.25\end{bmatrix}$. The 100 pairs are independent across rows, while the two coordinates within a row are dependent through the shared $X_1$ term.

The empirical mean is $(3.00930,5.57636)^T$ and empirical covariance (normalization $1/N$) is $\begin{bmatrix}9.29374&3.89300\\3.89300&5.05368\end{bmatrix}$. Finite-sample moments need not equal the population values. With $X_c=X-\mathbf 1\widehat\mu^T$,

$$\operatorname{tr}(X_c^TX_c/N)=\frac1N\sum_i\|x_i-\widehat\mu\|_2^2
=\frac1N\|X_c\|_F^2,$$

which is exactly the trace identity. Its computed residual is $0$ for this sample.

### Eigenvector coordinates

The empirical eigendecomposition is $\widehat\Sigma=U\Lambda U^T$, with eigenvalues in descending order $11.60654$ and $2.74088$. The numerical checks give $\|U^TU-I\|_F\approx2.57\times10^{-17}$ and $\|\widehat\Sigma-U\Lambda U^T\|_F\approx1.33\times10^{-15}$. The sum/product of the eigenvalues agree with the trace/determinant to floating-point precision.

For row observations, centered eigenvector coordinates are $Z=(X-\widehat\mu)U$. Their covariance is $U^T\widehat\Sigma U=\Lambda$, and orthogonality preserves the centered Frobenius norm. The observed covariance residual in eigen-coordinates is about $7.43\times10^{-15}$ and the centered norm difference is about $7.11\times10^{-15}$. Diagonal covariance is not identity because the principal-axis variances remain the eigenvalues, not one.

Changing the sign of one eigenvector leaves its eigenspace and the reconstruction unchanged; the associated coordinate is reflected. Orthogonality, eigenvalues, and covariance diagonalization remain valid. Flipping one vector changes $\det(U)$ from $+1$ to $-1$ and changes an orientation-preserving rotation into a reflection; flipping both preserves determinant $+1$. Eigenvector signs are therefore not uniquely determined.

### Whitening, standardization, and distances

With $\widehat\Sigma=U\Lambda U^T$, the symmetric whitening matrix is

$$W=U\Lambda^{-1/2}U^T,$$

so the column-vector transform is $y=W(x-\widehat\mu)$ and the row-matrix transform is $Y=(X-\mathbf1\widehat\mu^T)W^T$. Since $W$ is symmetric, the transpose is numerically the same matrix. The fitted whitened mean is approximately zero and its covariance is identity with Frobenius residual $1.67\times10^{-15}$.

Coordinate standardization divides each coordinate by its own standard deviation but does not decorrelate them. Its correlation remains approximately $0.56805$, whereas whitening removes the off-diagonal covariance. For $\delta=X_{0,:}-X_{1,:}$, the squared whitened distance is $\|W\delta\|^2=6.94648$, equal to $\delta^T\widehat\Sigma^{-1}\delta=6.94648$ up to $8.9\times10^{-16}$. The original squared Euclidean distance is $19.81599$, so whitening does not preserve Euclidean distances; it converts them to the covariance-weighted Mahalanobis geometry.

If $R$ is orthogonal, $(YR^T)^T(YR^T)/N=R(Y^TY/N)R^T=I$. Thus any further orthogonal rotation of whitened coordinates remains whitened, showing that whitening is not unique.

### Ill-conditioning and regularization

For independent standard-normal $z,e$, the population covariance of $(z,z+\varepsilon e)$ is

$$\Sigma_\varepsilon=\begin{bmatrix}1&1\\1&1+\varepsilon^2\end{bmatrix},\qquad
\det\Sigma_\varepsilon=\varepsilon^2.$$

For $\varepsilon>0$ this is mathematically full rank, with condition number increasing approximately as $4/\varepsilon^2$ for small $\varepsilon$. At $\varepsilon=0$ the columns coincide and the covariance is exactly rank one. The empirical table shows condition numbers about $6.96$, $4.52\times10^4$, and $4.52\times10^8$ for $\varepsilon=1,10^{-2},10^{-4}$; at $10^{-6}$ the smaller empirical eigenvalue falls below the specified relative rank threshold $10^{-12}\lambda_{\max}$ and is treated as numerical rank one. The exact zero case is also rank one. A tiny nonzero floating-point determinant at $\varepsilon=0$ is roundoff; mathematically it is zero.

Unregularized whitening is accepted through $\varepsilon=10^{-4}$, though the identity-covariance residual there is already about $5.9\times10^{-8}$; it is rejected for $10^{-6}$ and $0$. A rank-one dataset cannot be mapped to full-rank identity covariance by any linear transformation. The reference matrix $10^{-4}I_2$ has determinant $10^{-8}$ but condition number one, illustrating that determinant alone does not measure anisotropy or numerical instability.

With $\gamma=\alpha\lambda_{\max}$, the transformed covariance eigenvalues are $\lambda_i/(\lambda_i+\gamma)$, while $\|W_\gamma\|_2=1/\sqrt{\lambda_{\min}+\gamma}$. Increasing regularization reduces the amplification norm but moves the large-direction eigenvalue farther below one. In a rank-one sample the null direction stays exactly zero after transforming the data, so regularization cannot manufacture variation in that direction. The six requested regularization rows and residuals are shown below.

### New-sample evaluation with the fitted transform fixed

The original training mean $\widehat\mu$ and whitening matrix $W$ are applied unchanged to 5000 independent new observations. Their transformed empirical mean is approximately $(0.00957,-0.02063)^T$ and covariance is $\begin{bmatrix}0.93256&0.06901\\0.06901&1.24904\end{bmatrix}$, with identity residual about $0.27585$.

Conditioning on the fitted transform, a new observation has

$$\mathbb E[Y]=W(\mu-\widehat\mu),\qquad
\operatorname{Cov}(Y)=W\Sigma W^T.$$

The corresponding population values are approximately $(0.00693,-0.03867)^T$ and $\begin{bmatrix}0.91904&0.05988\\0.05988&1.23523\end{bmatrix}$, with identity residual $0.26279$. These differ from identity because the transform whitens the empirical training covariance, not necessarily the true population covariance. Refitting on the new sample would evaluate a different transform and would not test the original fitted one. With the transform fixed, more new samples make the empirical covariance converge toward $W\Sigma W^T$, not toward identity unless the training covariance equals the population covariance.

#### Saved figures

![Sample cloud with eigenvalue-scaled principal directions anchored at fitted mean.](results/q2b_eigenvectors.png)

*Sample cloud with eigenvalue-scaled principal directions anchored at fitted mean.*


![Centered samples in orthonormal eigenvector coordinates.](results/q2b_eigen_coordinates.png)

*Centered samples in orthonormal eigenvector coordinates.*


![Centered, standardized, and whitened geometries using equal axis scales.](results/q2c_transform_comparison.png)

*Centered, standardized, and whitened geometries using equal axis scales.*


![Near-collinearity, condition-number growth, and regularized whitening diagnostics.](results/q2d_conditioning.png)

*Near-collinearity, condition-number growth, and regularized whitening diagnostics.*


### Question 3 — Numerical optimization

### Derivatives, convexity, and checks

On the strict domain $Ax<\mathbf1$ and $|x_j|<1$, define $r=\mathbf1-Ax$. Differentiation gives

$$\nabla f_A(x)=A^T(r^{-1})+\frac{2x}{1-x\odot x},$$

$$\nabla^2 f_A(x)=A^T\operatorname{diag}(r^{-2})A+
\operatorname{diag}\!\left(\frac{2(1+x_j^2)}{(1-x_j^2)^2}\right).$$

The domain is an intersection of open affine half-spaces and the open box $(-1,1)^d$, hence is convex. The Hessian's second term is diagonal with strictly positive entries; the first is positive semidefinite. Therefore the Hessian is positive definite throughout the domain, the objective is strictly convex, and any stationary point is the unique global minimizer (when it exists).

Central-difference checks at zero and the prescribed feasible probe yield relative gradient/Hessian errors between about $5.4\times10^{-11}$ and $3.8\times10^{-10}$ for both dimensions, comfortably below $10^{-6}$. The analytic derivatives are therefore consistent with numerical differencing at the tested points.

### Gradient descent and backtracking

The algorithm uses $p_t=-\nabla f(x_t)$ and starts each search at $\eta=1$. A candidate is accepted only after it passes the strict-domain test and the Armijo inequality; infeasible candidates are rejected before evaluating logarithms. Feasibility alone is insufficient because a feasible step can increase the objective too much. A larger accepted step can also require more checks: for example, $\rho=0.8$ takes 111 updates and 1926 objective calls in $d=10$, while $\rho=0.5$ takes 62 updates and 362 objective calls. The shrink factor affects both accepted steps and the number of rejected trials.

All six GD runs converge to the same minimizer to the requested gradient tolerance. For $d=2$, update counts for $\rho=0.25,0.5,0.8$ are 35, 12, and 54; for $d=10$ they are 94, 62, and 111. At $\rho=0.5$, the final objective/gradient norm are approximately $(-0.383220,4.68\times10^{-7})$ in $d=2$ and $(-7.686551,2.66\times10^{-7})$ in $d=10$. The complete work counters and objective/step plots are displayed later.

### Newton's method and comparison

Newton's direction is obtained from the linear system $\nabla^2f(x_t)p_t=-\nabla f(x_t)$; no matrix inverse is formed. Since the Hessian is positive definite, for a nonzero gradient

$$\nabla f(x_t)^Tp_t=-\nabla f(x_t)^T[\nabla^2f(x_t)]^{-1}\nabla f(x_t)<0,$$

so it is a descent direction and the same domain-aware Armijo search can be used. Newton converges in 3 updates for $d=2$ and 5 for $d=10$, with final gradient norms about $8.81\times10^{-9}$ and $2.56\times10^{-12}$. At $\rho=0.5$, GD takes 12 and 62 updates respectively. Newton uses Hessian evaluations and linear solves (3 and 5 in the two cases), so iteration counts alone are not runtime or cost comparisons.

The squared Newton decrement is $\nu_t^2=-\nabla f(x_t)^Tp_t$. Together with accepted step lengths it is recorded for every Newton direction in the results object. Near the solution, decrement and gradient norm decrease rapidly; line search safeguards feasibility and sufficient decrease.

### Quadratic objective, momentum, and stability

Let $\bar z=N^{-1}\sum_i z_i$. Expanding the finite sum gives

$$F_\kappa(w)=\frac12(w-\bar z)^TQ_\kappa(w-\bar z)+\text{constant},$$

so $\nabla F_\kappa(w)=Q_\kappa(w-\bar z)$, $\nabla^2F_\kappa=Q_\kappa$, minimizer $w^*=\bar z$, and stable objective gap $\frac12(w-w^*)^TQ_\kappa(w-w^*)$. The eigenvalues of $Q_\kappa$ are $1$ and $\kappa$, hence its condition number is $\kappa$.

For $\kappa=1$, the step $\eta=1$ reaches the optimum in one gradient step; all momentum settings converge to numerical zero. For $\kappa=100$, momentum $\beta=0.9$ reduces the final gap after 300 updates to about $5.68\times10^{-13}$, compared with $5.38\times10^{-3}$ for plain GD ($\beta=0$) and $9.79\times10^{-6}$ for $\beta=0.5$. The improvement is more visible in the ill-conditioned case.

For plain GD, stability requires $0<\eta<2/\lambda_{\max}=2/\kappa$. At $\kappa=100$, the tested steps $0.005$ and $0.01$ are stable (final gaps about $0.821$ and $0.300$ after 100 updates), whereas $0.021$ exceeds the bound and diverges dramatically (gap about $4.32\times10^9$). The $\beta=0$ momentum recurrence is ordinary GD, which is checked by the implementation.

### SGD schedules and fair comparison

For uniformly sampled index $i$, the per-sample gradient is $g_i(w)=Q(w-z_i)$. Its expectation is

$$\mathbb E_i[g_i(w)]=\frac1N\sum_iQ(w-z_i)=Q(w-\bar z)=\nabla F(w),$$

so it is unbiased. At the fixed nonoptimal probe, averaging all 200 sample gradients differs from the full gradient by only $2.71\times10^{-14}$.

The five PCG64 seeds are paired across schedules and conditioning cases. At $\kappa=1$, the final mean gap is about $0.03636\pm0.02758$ for the constant schedule and $0.00417\pm0.00279$ for the decreasing schedule. At $\kappa=100$, it is about $1.23296\pm1.33694$ and $0.31967\pm0.32706$, respectively. These are across-seed mean and sample standard deviation, not confidence intervals. Full-gradient GD and momentum are shown on the same gradient-equivalent budget axis, charging 200 sample-gradient units per full-gradient update.

SGD need not decrease the full objective at every update: a noisy per-sample gradient can point in a direction that increases the full finite-sum objective. A constant step typically leaves a noise floor; a decreasing step reduces late noise but may make early progress slower. Equal update counts are not fair when one method evaluates one sample and another evaluates all 200; a single seed can also be atypical. This finite experiment supports the reported comparison for these data, step schedules, budgets, and seeds; it does not prove a universal ranking or a general convergence guarantee.

#### Saved figures

![Gradient-descent objective, gradient and step histories for d=2.](results/q3b_gd_d2.png)

*Gradient-descent objective, gradient and step histories for d=2.*


![Gradient-descent objective, gradient and step histories for d=10.](results/q3b_gd_d10.png)

*Gradient-descent objective, gradient and step histories for d=10.*


![Two-dimensional objective contours and GD/Newton trajectories.](results/q3c_contours_paths.png)

*Two-dimensional objective contours and GD/Newton trajectories.*


![Convergence comparison of GD and Newton for d=2.](results/q3c_gd_newton_d2.png)

*Convergence comparison of GD and Newton for d=2.*


![Convergence comparison of GD and Newton for d=10.](results/q3c_gd_newton_d10.png)

*Convergence comparison of GD and Newton for d=10.*


![Stable and unstable constant learning rates on the ill-conditioned quadratic.](results/q3d_gd_stability.png)

*Stable and unstable constant learning rates on the ill-conditioned quadratic.*


![Momentum comparison for condition number κ=1.](results/q3d_momentum_k1.png)

*Momentum comparison for condition number κ=1.*


![Momentum comparison for condition number κ=100.](results/q3d_momentum_k100.png)

*Momentum comparison for condition number κ=100.*


![Two-dimensional momentum trajectories on the ill-conditioned quadratic.](results/q3d_momentum_trajectories.png)

*Two-dimensional momentum trajectories on the ill-conditioned quadratic.*


![Paired SGD schedules versus full gradients at equal gradient budgets, κ=1.](results/q3e_sgd_k1.png)

*Paired SGD schedules versus full gradients at equal gradient budgets, κ=1.*


![Paired SGD schedules versus full gradients at equal gradient budgets, κ=100.](results/q3e_sgd_k100.png)

*Paired SGD schedules versus full gradients at equal gradient budgets, κ=100.*


### Question 4 — Constrained optimization and KKT

### Analytical KKT solution

With $h(x)=x_1+x_2-1$ and $g_c(x)=c-x_1\le0$, the KKT conditions under the stated sign convention are

- stationarity: $x+\lambda(1,1)^T+\mu(-1,0)^T=0$;
- primal feasibility: $x_1+x_2=1$ and $x_1\ge c$;
- dual feasibility: $\mu\ge0$;
- complementary slackness: $\mu(c-x_1)=0$.

The equality gives $x_2=1-x_1$. Without the inequality, the strictly convex objective is minimized at $(1/2,1/2)$. If $c\le1/2$, this point is feasible, so $x^*=(1/2,1/2)$, $\lambda^*=-1/2$, and $\mu^*=0$. If $c>1/2$, the inequality is active and $x^*=(c,1-c)$; stationarity gives $\lambda^*=c-1$ and $\mu^*=2c-1$. The transition is $c=1/2$, where the inequality is binding but its multiplier is zero.

The objective is strictly convex and the feasible set is convex, so the KKT point is the unique global minimizer. The analytical value is $V(c)=1/4$ for $c\le1/2$ and $V(c)=\tfrac12[c^2+(1-c)^2]$ for $c>1/2$.

### Numerical verification

SLSQP is run with the exact equality and sign-correct inequality $x_1-c\ge0$, analytical derivatives, the specified initial point, `ftol=1e-12`, and `maxiter=100`. The numerical solutions match the analytical values: $(0.5,0.5)$ for $c=0.2,0.5$ and $(0.8,0.2)$ for $c=0.8$. Multipliers are recovered from stationarity using $\lambda=-x_2$ and $\mu=x_1-x_2$, not taken from solver internals.

All three runs report successful status. The maximum stationarity, equality, inequality, dual-feasibility, and complementarity residuals are at or below floating-point roundoff (the largest displayed equality residual is about $1.1\times10^{-16}$). Solver status alone would not establish correctness: the constraints, sign convention, feasibility, multiplier signs, and all KKT residuals must also be checked.

### Binding and zero multiplier

At $c=0.5$, the optimum is $(0.5,0.5)$ and the inequality is exactly binding: $g_c(x^*)=0$. Nevertheless $\mu^*=0$. Therefore the statement “a binding inequality must have a strictly positive multiplier” is false. Complementary slackness requires only $\mu g_c(x)=0$; it permits a zero multiplier when the constraint binds. For $c<0.5$ the inequality is slack and $\mu=0$; for $c>0.5$ it binds and $\mu=2c-1>0$.

### Sensitivity of the optimal value

The value function is

$$V(c)=\begin{cases}
\frac14,&0\le c\le\frac12,\\[2mm]
\frac12\big(c^2+(1-c)^2\big),&\frac12<c\le1.
\end{cases}$$

Therefore $V'(c)=0$ for $c<1/2$ and $V'(c)=2c-1$ for $c>1/2$, which agrees with the inequality multiplier $\mu^*(c)$. Central differences with step $10^{-5}$ give $V'(0.2)=0$ and $V'(0.8)\approx0.6000000000006$, matching multipliers $0$ and $0.6$ to numerical precision.

At the transition, the left derivative is $0$ and the right derivative is also $2(1/2)-1=0$, so $V$ is differentiable at $c=1/2$ (although its second derivative changes from zero to two). The multiplier is the marginal increase in optimal cost from tightening the lower bound, and is zero until the constraint forces the solution away from $(1/2,1/2)$.

#### Saved figures

![Optimal first coordinate, optimal value and multiplier over the constraint parameter c.](results/q4c_kkt_sensitivity.png)

*Optimal first coordinate, optimal value and multiplier over the constraint parameter c.*


## Reproduction

From the repository root, use Python 3 and install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebooks/completed.ipynb
```

Restart the kernel and run all cells in order. The original seeded generation protocols and saved outputs are preserved. The notebook is the primary runnable artifact. The Python export is provided for code inspection and standalone use where the notebook display helpers are supported.

Run from the repository root to regenerate the labeled PNGs and JSON under `results/`; the code uses the original PCG64 seeds. The source archive did not contain a separate script, so `src/solution.py` was exported from the notebook.

## Theory and provenance

The theoretical assignment and handwritten solution are retained as PDFs. Topics include Bayesian estimation for heterogeneous measurement noise, weighted projection onto a linear subspace, matrix calculus and exact uniqueness conditions, optimization convergence and mean versus mean-square convergence, and quadratic models on the sphere including singular cases. The computer assignment applies these foundations in the experiments below.

The figures in this README are original saved simulation outputs extracted from the submitted notebook or the included results directory; no observations have been fabricated. The original assignment and submitted notebook/PDF files are retained, organized by purpose. Archive containers and operating-system metadata are omitted as redundant. Small numerical differences may occur on rerun.
