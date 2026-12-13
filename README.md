# Introduction to Machine Learning — Homework 01
## Multivariate Gaussians, High-Dimensional Geometry, and Bayesian Decisions

This assignment builds probability and statistical decision-making methods from first principles: Gaussian simulation, numerical linear algebra, high-dimensional geometry, rare-event Monte Carlo, Bayesian categorical prediction, and cost-sensitive classification.

**Course:** Introduction to Machine Learning · Department of Electrical Engineering · Sharif University of Technology · Fall 2026.

## Contents

- [Completed notebook (all code, derivations and saved outputs)](notebooks/completed.ipynb)
- [Assignment notebook template](notebooks/assignment_template.ipynb)
- [Complete numerical output transcript](docs/numerical-outputs.md)
- [Python source export](src/solution.py)
- [Theoretical assignment and submitted solution](docs/theoretical-work.md)
- [Original theory problem set](reports/theory-assignment.pdf)
- [Original theory solution](reports/theory-solution.pdf)

## Key results

| Verification | Saved result |
|---|---:|
| Box–Muller variance (100,000 draws) | 1.002 |
| Empirical CDF error log–log slope | −0.551 |
| Cholesky reconstruction relative error (ill-conditioned test) | 1.41 × 10⁻¹⁶ |
| First isotropic density underflow dimension | 811 |
| 50%-mass radius / √d at d=100 | 0.996665 |
| Whitening round-trip maximum error | 2.22 × 10⁻¹⁶ |
| Categorical held-out NLL: ML / MAP / posterior predictive | ∞ / 39.704313 / 39.141803 |
| Fault detection mean MC cost: minimum risk / MAP | 0.264080 / 0.369705 |

## Experimental methods and results


### Question 1 — Multivariate Gaussians and High-Dimensional Geometry

#### Part 1 — Uniform-to-Gaussian sampling

##### 1.1 Box-Muller

Put $R=\sqrt{-2\log U_1}$ and $\Theta=2\pi U_2$. For $r\ge0$,
$P(R\le r)=P(U_1\ge e^{-r^2/2})=1-e^{-r^2/2}$, so
$f_R(r)=r e^{-r^2/2}$; independently, $\Theta$ is uniform on $[0,2\pi)$.
The map $(r,\theta)\mapsto(z_1,z_2)=(r\cos\theta,r\sin\theta)$ has
absolute Jacobian $r$. Apart from the origin and an angular cut, which have
probability zero, the change-of-variables formula gives
$$f_{Z_1,Z_2}(z_1,z_2)=\frac{r e^{-r^2/2}}{2\pi r}
=\frac{e^{-z_1^2/2}}{\sqrt{2\pi}}\frac{e^{-z_2^2/2}}{\sqrt{2\pi}}.$$
Thus both marginals are standard normal and the factorization proves independence.
Independent uniform pairs produce independent normal pairs. Using
`1.0 - rng.random(...)` keeps $U_1$ in $(0,1]$, avoiding $\log 0$;
discarding the final value when $n$ is odd preserves the distribution.

##### 1.2 `box_muller`

##### 1.3 `std_normal_cdf` via `math.erf`

![Log–log empirical CDF gap versus sample size; compares with the theoretical n⁻¹ᐟ² rate.](results/cell-012-figure-01.png)

*Log–log empirical CDF gap versus sample size; compares with the theoretical n⁻¹ᐟ² rate.*


##### 1.4 Moments of $Z$

Since $\varphi'(z)=-z\varphi(z)$, integration by parts gives, for $k\ge2$,
$$E[Z^k]=-\int_{-\infty}^{\infty}z^{k-1}\varphi'(z)\,dz
=\underbrace{[-z^{k-1}\varphi(z)]_{-\infty}^{\infty}}_{0}
+(k-1)\int_{-\infty}^{\infty}z^{k-2}\varphi(z)\,dz
=(k-1)E[Z^{k-2}].$$
The boundary term vanishes because the Gaussian exponential dominates every
polynomial. Symmetry makes every odd moment zero, while $E[Z^0]=1$ yields
$E[Z^2]=1$, $E[Z^4]=3$, $E[Z^6]=15$, and $E[Z^8]=105$.
Consequently,
$$\operatorname{Var}(Z^2)=3-1^2=2,\qquad
\operatorname{Var}(Z^4)=105-3^2=96.$$
For independent coordinates $X_j\sim N(0,1)$,
$\|X\|^2=\sum_jX_j^2$, so expectations add to $d$ and, by independence,
the variances add to $2d$. The experiment below estimates these exact moments;
the fourth-power variance converges more noisily because large observations
make a substantial contribution to the eighth moment.

##### 1.5 Explanation

At a fixed $x$, the ECDF is an average of Bernoulli variables with variance
$\Phi(x)(1-\Phi(x))/n$, hence a standard deviation of order $n^{-1/2}$.
For the maximum over $x$, the distribution-free bound
$P(\sup_x|\widehat F_n(x)-\Phi(x)|>\epsilon)\le2e^{-2n\epsilon^2}$
gives the same $n^{-1/2}$ scale; a fitted slope from one sequence of simulations
need not equal $-1/2$ exactly. The observed fitted slope is **-0.5513**.
For $p=P(Z>6)\simeq9.866\times10^{-10}$, ordinary sampling needs about
$1/p\simeq1.01\times10^9$ draws just for one expected hit, and about
$1/(p\eta^2)$ draws for relative standard error $\eta$.
Box–Muller samples the distribution correctly, but it does not preferentially
visit this rare tail; importance sampling is needed for efficient tail estimation.

#### Part 2 — Multivariate Gaussian generation

##### 2.1 `my_cholesky` - your own factorization

I fill a zero lower-triangular matrix column by column. Once columns $0,\ldots,j-1$
are known, matching $(LL^\top)_{jj}=S_{jj}$ gives
$$L_{jj}=\sqrt{S_{jj}-\sum_{k<j}L_{jk}^2},$$
and matching $(LL^\top)_{ij}=S_{ij}$ for $i>j$ gives
$$L_{ij}=\frac{S_{ij}-\sum_{k<j}L_{ik}L_{jk}}{L_{jj}}.$$
I first reject a non-square, non-finite, or nonsymmetric input and then reject
any nonpositive or numerically unresolved pivot; a singular PSD matrix has
a zero pivot and therefore fails ordinary Cholesky. The tolerance is
$8d\,\epsilon_{\rm mach}\max_{ij}|S_{ij}|$, so scaling the entire matrix
scales the tolerance consistently: a fixed absolute threshold could wrongly
reject a tiny well-conditioned covariance or overlook errors in a very large one.
Matrices too close to singularity to resolve at this tolerance are deliberately
rejected rather than assigned an unreliable factor. Reconstruction checks below
verify $LL^\top\approx S$ and that the upper triangle remains zero.

##### 2.2 `sample_mvn_chol`

##### 2.3 `sample_mvn_eig` - works for singular $S$

##### 2.4 Any square root works

Because $E[Z]=0$ and $E[ZZ^\top]=I$,
$$E[X]=\mu,
\quad\operatorname{Cov}(X)=E[(AZ)(AZ)^\top]
=A E[ZZ^\top]A^\top=AA^\top=S.$$
More than matching moments is involved: every linear functional satisfies
$t^\top X=t^\top\mu+(A^\top t)^\top Z$, which is Gaussian, and its
characteristic function is
$\exp(i t^\top\mu-\tfrac12t^\top S t)$.
Thus the entire (possibly singular) Gaussian distribution depends only on
$\mu,S$, independently of the chosen square root. Cholesky and eigenvalue
sampling have the same distribution although different transformations and
random draws produce different individual arrays.

##### 2.5 Correlation sweep

The eigenvectors of $S_\rho$ point along $(1,1)$ and $(1,-1)$, with
eigenvalues $1+\rho$ and $1-\rho$. For $0\le\rho<1$,
$$\kappa_2(S_\rho)=\frac{1+\rho}{1-\rho},\qquad
L=\begin{pmatrix}1&0\\\rho&\sqrt{1-\rho^2}\end{pmatrix}.$$
The numerical results below use 200,000 independent observations per sampler.

| rho | lambda_min | condition number | L22 | Cholesky max cov error | Eigen max cov error |
| --- | --- | --- | --- | --- | --- |
| 0.0 | 1 | 1 | 1.000000 | 0.0041672 | 0.0023541 |
| 0.5 | 0.5 | 3 | 0.866025 | 0.0053979 | 0.0061039 |
| 0.9 | 0.1 | 19 | 0.435890 | 0.0026109 | 0.0038644 |
| 0.99 | 0.01 | 199 | 0.141067 | 0.0039889 | 0.00035477 |
| 0.999 | 0.001 | 1999 | 0.044710 | 0.0035929 | 0.00043282 |

As $\rho\to1$, the variance in the $(1,-1)$ direction and the second Cholesky
diagonal both approach zero, producing increasingly thin clouds around $x_2=x_1$.
At $\rho=0.999$ the covariance remains positive definite despite its condition
number of 1999; finite-sample covariance errors need not grow monotonically
with this condition number. At $\rho=1$, the eigenvalues are 2 and 0, ordinary
Cholesky rejects the zero pivot, and the eigenvalue sampler works on a rank-one
subspace with $x_1=x_2$ to numerical precision. The two valid samplers agree
in distribution rather than sample by sample.

![Cholesky and eigenvalue sampling clouds under progressively stronger correlations.](results/cell-033-figure-01.png)

*Cholesky and eigenvalue sampling clouds under progressively stronger correlations.*


![Additional correlation-sweep comparison and covariance geometry.](results/cell-033-figure-02.png)

*Additional correlation-sweep comparison and covariance geometry.*


##### 2.6 `random_spd` - random SPD matrix with prescribed condition number

QR is unchanged if a column of $Q$ and the corresponding row of $R$ are both
multiplied by $-1$; using $D_{jj}=\operatorname{sign}(R_{jj})$ and replacing
$(Q,R)$ by $(QD,DR)$ fixes the diagonal of $R$ to be nonnegative, giving
the Haar-distributed orthogonal factor of an isotropic Gaussian matrix.
The spectrum is geometrically spaced from $1/\mathrm{cond}$ to 1, so
$S=Q\operatorname{diag}(\lambda)Q^\top$ is SPD and has the prescribed
condition number for $d\ge2$; in one dimension the condition number is necessarily 1.

#### Part 3 — Density and Mahalanobis geometry

##### 3.1 The density

For $Z\sim N(0,I_d)$, independence gives
$p_Z(z)=(2\pi)^{-d/2}e^{-z^\top z/2}$.
Since $S\succ0$, $L$ is invertible and the inverse change of variables is
$z=L^{-1}(x-\mu)$, with Jacobian $|\det L|^{-1}$.
From $S=LL^\top$ we have $\det S=(\det L)^2$; the positive diagonal of
$L$ implies $\det L=\sqrt{\det S}>0$.
Furthermore,
$$z^\top z=(x-\mu)^\top L^{-\top}L^{-1}(x-\mu)
=(x-\mu)^\top S^{-1}(x-\mu).$$
Substitution gives
$$p_X(x)=\frac{\exp[-\tfrac12(x-\mu)^\top S^{-1}(x-\mu)]}
{(2\pi)^{d/2}\det(S)^{1/2}},$$
and taking the logarithm gives
$$\log p_X(x)=-\frac12\big[d\log(2\pi)+\log\det S
+(x-\mu)^\top S^{-1}(x-\mu)\big].$$
This ordinary $d$-dimensional density requires $S\succ0$; a singular Gaussian
instead has its probability supported on a lower-dimensional affine subspace.

##### 3.2 Numerically stable `mvn_logpdf`

Forward substitution uses
$y_i=(b_i-\sum_{j<i}L_{ij}y_j)/L_{ii}$ for each right-hand side.
For every centered point $v$, solving $Ly=v$ gives the Mahalanobis square
$\|y\|^2$, while $\log\det S=2\sum_i\log L_{ii}$.
These operations avoid both an explicit inverse and a determinant product.
A determinant multiplies $d$ eigenvalues and can exceed the float64 range
even when their logarithms have an ordinary finite sum; for example,
$S=10^{-3}I_{600}$ has determinant $10^{-1800}$, below the smallest
positive float64 value. Here the finite log-density at zero is
$-300[\log(2\pi)+\log(10^{-3})]\simeq1520.963464$.
The checks below include isotropic, extreme-scale, single-point, batched,
and ill-conditioned cases, using log-spectrum and solved quadratic forms
as references rather than a determinant.

##### 3.3 The density underflows, the log-density does not

The first zero in the float64 experiment occurs at **$d=811$**,
where the log-density is **-745.259150** and remains finite.
The smallest positive subnormal is approximately $4.94\times10^{-324}$,
whose logarithm is about $-744.44$; rounding to zero occurs below roughly
half that value, with logarithm about $-745.13$.
Repeated multiplication of normalization factors smaller than one eventually
falls below this range, whereas their summed logarithms remain representable.
The plot therefore shows the nonzero density values and marks where direct
evaluation becomes zero. Calculating and comparing log-densities, as in
`mvn_logpdf`, preserves useful information even when the density itself underflows.

![Density and log-density at the Gaussian mode; floating-point density underflows while the logarithm remains finite.](results/cell-047-figure-01.png)

*Density and log-density at the Gaussian mode; floating-point density underflows while the logarithm remains finite.*


##### 3.4 Squared Mahalanobis distance is $\chi_d^2$

Write $X-\mu=LZ$. Then
$$M=(LZ)^\top(LL^\top)^{-1}(LZ)=Z^\top Z=\sum_{j=1}^d Z_j^2,$$
so $M$ is chi-square with $d$ degrees of freedom. In standardized coordinates,
the Gaussian density is constant on a sphere of radius $u$; multiplying by
the shell area $2\pi^{d/2}u^{d-1}/\Gamma(d/2)$ gives
$$f_R(u)=\frac{2^{1-d/2}}{\Gamma(d/2)}u^{d-1}e^{-u^2/2},\qquad u\ge0.$$
Using $m=u^2$ and $du/dm=1/(2\sqrt m)$ yields
$$f_M(m)=\frac{m^{d/2-1}e^{-m/2}}{2^{d/2}\Gamma(d/2)},\qquad m>0.$$
I integrate $f_R(u)$ over $[0,r]$ by composite Simpson quadrature: this
is the substitution $m=u^2$, which removes the endpoint singularity at $d=1$.
The endpoint is $f_R(0)=\sqrt{2/\pi}$ for $d=1$ and 0 otherwise.
Log-integrands, a subtracted peak, and `math.lgamma` avoid overflowing powers
and gamma functions; interval refinement checks convergence. The upper endpoint
may be capped at 12 beyond the radial mode, with negligible error at float64
precision. Extremely tiny probabilities can still round to zero in float64;
this is numerical underflow, not a truly zero Gaussian probability.

##### 3.5 The "1-sigma ellipse" is empty in high $d$

![Probability inside radius one and the 50% probability radius compared with √d.](results/cell-053-figure-01.png)

*Probability inside radius one and the 50% probability radius compared with √d.*


#### Part 4 — Gaussian conditioning

##### 4.1 The conditional distribution

Let $K=S_{AB}S_{BB}^{-1}$ and define
$Y=X_A-\mu_A-K(X_B-\mu_B)$. This is a linear transformation of the joint
Gaussian vector, so $(Y,X_B)$ is jointly Gaussian, and
$$E[Y]=0,\quad \operatorname{Cov}(Y,X_B)=S_{AB}-KS_{BB}=0,$$
$$\operatorname{Cov}(Y)=S_{AA}-KS_{BA}-S_{AB}K^\top+KS_{BB}K^\top
=S_{AA}-S_{AB}S_{BB}^{-1}S_{BA}.$$
For a jointly Gaussian vector a zero cross-covariance makes the characteristic
function factor into the two marginal characteristic functions, proving
$Y\perp X_B$; zero covariance alone would not suffice for arbitrary variables.
Conditioning on $X_B=b$ therefore leaves the law of $Y$ unchanged and gives
$$\mu_{A|B}=\mu_A+K(b-\mu_B),\qquad
S_{A|B}=S_{AA}-KS_{BA}.$$
For the marginal, selecting coordinates is itself a linear map: its mean and
covariance are simply $\mu_A,S_{AA}$, so $X_A\sim N(\mu_A,S_{AA})$,
with no Schur complement needed.

##### 4.2 `condition_gaussian` - linear solves, no inverses

##### 4.3 Brute-force conditioning by slab rejection

By continuity of the marginal density near $b$,
$$P(\|X_B-b\|_\infty<\epsilon)
=\int_{b+[-\epsilon,\epsilon]^{|B|}}p_B(u)\,du
\approx p_B(b)(2\epsilon)^{|B|}.$$
Thus making the slab narrow reduces its approximation bias but reduces the
accepted sample size by a power of $\epsilon$; sample means and covariances
then become noisy, and empty slabs give undefined empirical errors.
Here $b=\mu_B$: symmetry makes the population slab mean equal to $\mu_A$
even for a finite symmetric slab, so its measured mean error is sampling
noise rather than the main source of slab bias. The covariance generally
remains biased upward at finite width, since it also includes variation in
$KX_B$ within the slab.

| conditioned dims | eps | acceptance | kept / 2,000,000 | max mean error | max cov error |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.5 | 6.998e-01 | 1399658 | 0.0006846 | 0.03465 |
| 1 | 0.2 | 3.215e-01 | 643092 | 0.001584 | 0.006265 |
| 1 | 0.1 | 1.646e-01 | 329294 | 0.002296 | 0.003595 |
| 1 | 0.05 | 8.233e-02 | 164655 | 0.003289 | 0.003593 |
| 2 | 0.5 | 4.295e-01 | 859046 | 0.0008817 | 0.05411 |
| 2 | 0.2 | 8.815e-02 | 176290 | 0.001688 | 0.01399 |
| 2 | 0.1 | 2.296e-02 | 45920 | 0.004904 | 0.006257 |
| 2 | 0.05 | 5.806e-03 | 11612 | 0.004269 | 0.004925 |
| 3 | 0.5 | 2.815e-01 | 562968 | 0.001341 | 0.04242 |
| 3 | 0.2 | 2.610e-02 | 52202 | 0.003278 | 0.00666 |
| 3 | 0.1 | 3.403e-03 | 6806 | 0.00371 | 0.01886 |
| 3 | 0.05 | 4.275e-04 | 855 | 0.01598 | 0.03255 |
| 5 | 0.5 | 8.293e-02 | 165858 | 0.0008073 | 0.02698 |
| 5 | 0.2 | 1.584e-03 | 3167 | 0.01086 | 0.01042 |
| 5 | 0.1 | 5.400e-05 | 108 | 0.02792 | 0.08756 |
| 5 | 0.05 | 2.000e-06 | 4 | 0.2435 | 0.1552 |

Both mean and covariance errors are reported and plotted below. A smaller
$\epsilon$ need not improve either empirical error when very few samples remain.

![Acceptance probability, conditional-mean error and covariance error versus slab width and conditioned dimension.](results/cell-062-figure-01.png)

*Acceptance probability, conditional-mean error and covariance error versus slab width and conditioned dimension.*


##### 4.4 Conditioning without rejection

With $K=S_{AB}S_{BB}^{-1}$, the pathwise update is
$$X_A^*=X_A+K(b-X_B)=\underbrace{\mu_A+K(b-\mu_B)}_{\mu_{A|B}}
+\underbrace{(X_A-\mu_A)-K(X_B-\mu_B)}_Y.$$
The bracket is Gaussian with zero mean and covariance
$$S_{AA}-KS_{BA}-S_{AB}K^\top+KS_{BB}K^\top
=S_{AA}-S_{AB}S_{BB}^{-1}S_{BA}=S_{A|B}.$$
Therefore the update has exactly the required conditional Gaussian law.
It uses every joint draw, so acceptance is 100% without a finite-slab bias.
The experiment below compares both methods using the same 200,000 joint
draws: the pathwise method retains all of them while each slab keeps only
the reported fraction. The earlier 2,000,000-draw slab experiment is retained
separately, so sample sizes are compared fairly rather than implicitly equated.

##### 4.5 Conditioning never increases variance

For any vector $v$, put $w=S_{BA}v$; then
$v^\top(S_{AA}-S_{A|B})v=w^\top S_{BB}^{-1}w\ge0$ because
$S_{BB}^{-1}$ is positive definite. Thus $S_{AA}-S_{A|B}$ is PSD and
conditioning reduces the variance of every linear combination of the same
$X_A$ coordinates. Its nonnegative eigenvalues also imply a nonnegative
trace, giving $\operatorname{tr}S_{A|B}\le\operatorname{tr}S_{AA}$.
In the plot the set $A$ shrinks as $|B|$ grows, so the meaningful comparison
is the two traces at each fixed $|B|$, not a fixed-dimensional interpretation
of the entire descending trace curve.

![Marginal and conditional covariance traces as the number of conditioned coordinates grows.](results/cell-069-figure-01.png)

*Marginal and conditional covariance traces as the number of conditioned coordinates grows.*


##### 4.6 The conditioning trap (Borel-Kolmogorov)

The event $Y=X$ has probability zero, so its conditional law is not specified
by division by $P(Y=X)$ and needs a choice of limiting neighborhoods.
For $|Y-X|<\epsilon$, the small-width probability at a given $x$ is
$2\epsilon\varphi(x)$, giving the limiting density
$f_A(x)=e^{-x^2}/\sqrt\pi$ and variance $1/2$.
For $|Y/X-1|<\epsilon$, the width in $y$ becomes $2\epsilon|x|$, so
the limiting normalized density is $f_B(x)=|x|e^{-x^2}$ and its variance is
$2\int_0^\infty x^3e^{-x^2}\,dx=1$.
The following numerical table shows convergence toward these two different
variances even though both families shrink toward the same line.
There is no inconsistency: a regular conditional law for a specified
conditioning variable is defined almost everywhere, and these two limiting
procedures use different variables and geometric weights.

| eps | variance, difference slab | variance, ratio slab | kept A | kept B |
| --- | --- | --- | --- | --- |
| 0.5 | 0.52012 | 1.11600 | 1105914 | 661553 |
| 0.2 | 0.50330 | 1.01903 | 450561 | 256963 |
| 0.1 | 0.49983 | 1.00484 | 226313 | 127744 |
| 0.05 | 0.50040 | 1.00169 | 112942 | 63750 |

![Difference-slab and ratio-slab conditional variances converge to different limits, illustrating the Borel–Kolmogorov issue.](results/cell-072-figure-01.png)

*Difference-slab and ratio-slab conditional variances converge to different limits, illustrating the Borel–Kolmogorov issue.*


#### Part 5 — Affine maps and independence

##### 5.1 Affine maps of Gaussians

For $t\in\mathbb R^k$, the moment-generating function of $Y=AX+c$ is
$$E[e^{t^\top Y}]=e^{t^\top c}E[e^{(A^\top t)^\top X}]
=\exp\!\left(t^\top(A\mu+c)+\tfrac12t^\top ASA^\top t\right).$$
This is the MGF of $N(A\mu+c,ASA^\top)$, including singular cases.
For a $k\times d$ projection with $k<d$, the result is a distribution in
$\mathbb R^k$; it has an ordinary $k$-dimensional Gaussian density exactly
when $ASA^\top$ is positive definite (in particular, if $S\succ0$ and $A$
has full row rank). If its rank is less than $k$, its support is an affine
subspace and no density exists with respect to $k$-dimensional volume.
Also $\operatorname{Var}(\sum_jX_j)=\mathbf1^\top S\mathbf1
=\sum_j S_{jj}+2\sum_{i<j}S_{ij}$, so summing only the diagonal misses
covariance contributions unless those terms vanish.

##### 5.2 Linear maps and sums

##### 5.3 Whitening and colorizing

![Original correlated cloud and Cholesky/symmetric whitening coordinates.](results/cell-080-figure-01.png)

*Original correlated cloud and Cholesky/symmetric whitening coordinates.*


##### 5.4 The classic counterexample, made exact

**(a)** The transformation $T$ reflects the symmetric interval $[-c,c]$
and leaves its complement fixed; it is an odd involution with
$|T'(x)|=1$ away from finitely many boundary points. Its inverse is itself,
and $\varphi(T(y))=\varphi(y)$, so the density transformation gives
$f_Y(y)=\varphi(y)$ almost everywhere. Hence $E[X]=E[Y]=0$ and both variances are 1.

**(b)** Since $XY=X^2$ outside the interval and $XY=-X^2$ inside,
$$\operatorname{Cov}(X,Y)=1-2\int_{-c}^c x^2\varphi(x)\,dx.$$
Using $\varphi'=-x\varphi$ and integrating by parts gives
$$\int_{-c}^c x^2\varphi(x)\,dx=2\Phi(c)-1-2c\varphi(c),$$
which proves the stated formula.

**(c)** This integral is continuous, starts at zero, tends to 1, and has
derivative $2c^2\varphi(c)>0$ for $c>0$. Consequently there is a unique
positive $c^*$ making it $1/2$ and making the covariance zero.
Our own bisection gives **$c^*=1.53817225$**.

**(d)** Regardless of $c$, $Y^2=X^2$ identically, so
$E[X^2Y^2]=E[X^4]=3\ne E[X^2]E[Y^2]=1$; thus zero correlation at
$c^*$ does not imply independence. The simulation checks both facts.

**(e)** The sum $X+Y$ is zero whenever $|X|\le c^*$, an event of strictly
positive probability, but it is not always zero. A nondegenerate Gaussian
has no atom, and a degenerate Gaussian would be constant, so this sum is
not Gaussian and $(X,Y)$ cannot be jointly Gaussian. The missing hypothesis
in the independence theorem is **joint** Gaussianity, despite normal marginals.

##### 5.5 Explanation

A jointly Gaussian vector has characteristic function
$\exp(i t^\top\mu-\tfrac12t^\top S t)$. If two blocks are uncorrelated,
the cross blocks of $S$ vanish, this function factors, and the blocks are
independent. In general covariance measures only linear dependence and does
not determine the full joint distribution. In the sign-flip example both
marginals are $N(0,1)$ and the covariance at $c^*$ is zero, yet $|Y|=|X|$
with probability one and $E[X^2Y^2]=3\ne1$. This pair is not jointly
Gaussian, so it does not contradict the theorem.

For whitening, both $L^{-1}(X-\mu)$ and $S^{-1/2}(X-\mu)$ have identity
covariance and differ only by an orthogonal change of coordinates.
Indeed $O=L^{-1}Q\Lambda^{1/2}$ satisfies $OO^\top=I$ and
$z_{\rm chol}=OQ^\top z_{\rm symmetric}$ for column vectors.
The matrix $O$ itself relates Cholesky whitening to eigenbasis whitening;
the additional $Q^\top$ gives the relation to the symmetric whitening
coordinates shown in the plot. Colorizing with the matching $L$ recovers
the original samples up to rounding error.

#### Part 6 — High-dimensional geometry

##### 6.1 Norm concentration

Let $T=\|X\|^2=\sum_jX_j^2$. By Part 1.4 and independence,
$E[T]=d$, $\operatorname{Var}(T)=2d$, and
$\operatorname{sd}(T)/E[T]=\sqrt{2/d}$.
Write $T=d+\sqrt{2d}\,\xi_d$ with $E[\xi_d]=0$ and
$\operatorname{Var}(\xi_d)=1$. A first-order Taylor expansion gives
$$\sqrt T=\sqrt d+\frac{T-d}{2\sqrt d}
+O_p\!\left(\frac{(T-d)^2}{d^{3/2}}\right)
=\sqrt d+\frac{\xi_d}{\sqrt2}+o_p(1).$$
The chi-square central limit theorem gives $\xi_d\Rightarrow N(0,1)$.
For the variance conclusion, the remainder also vanishes in mean square:
on $|T-d|\le d/2$ its squared expectation is $O(1/d)$ using
$E[(T-d)^4]=12d^2+48d$, while chi-square tail bounds control the complement.
Thus $\operatorname{Var}(\sqrt T)\to1/2$ and
$\operatorname{sd}(\|X\|)\to1/\sqrt2$.
The absolute width stays about 0.707 while the mean radius grows as $\sqrt d$,
so the relative radial width decreases as $1/\sqrt{2d}$.

![Empirical radius distributions across all six dimensions.](results/cell-089-figure-01.png)

*Empirical radius distributions across all six dimensions.*


![Radius standard deviation and concentration as dimension increases.](results/cell-089-figure-02.png)

*Radius standard deviation and concentration as dimension increases.*


##### 6.2 Where does the mass live?

The numerical results are:

| d | mean gap | theory d/2 | sd gap | theory sqrt(d/2) | small-ball probability |
| --- | --- | --- | --- | --- | --- |
| 2 | 0.9902 | 1 | 0.9751 | 1.0000 | 2.2120e-01 |
| 5 | 2.5078 | 2.5 | 1.6001 | 1.5811 | 6.0008e-02 |
| 10 | 4.9852 | 5 | 2.2304 | 2.2361 | 9.1243e-03 |
| 50 | 24.9835 | 25 | 5.0209 | 5.0000 | 1.2879e-08 |
| 1000 | 500.0223 | 500 | 22.3100 | 22.3607 | 1.6082e-140 |
| 10000 | 5001.0124 | 5000 | 70.9401 | 70.7107 | underflows to 0 |

The mode is the origin, but a single point has zero probability, whereas
the radial volume factor $r^{d-1}$ puts most mass near radius $\sqrt d$.
The measured mean and standard deviation of $\log p(0)-\log p(X)$ agree
with $d/2$ and $\sqrt{d/2}$, so typical points can have exponentially
smaller density than the mode.
For example, at $d=1000$ the small-ball probability in the table is tiny,
and at $d=10000$ it underflows in float64 even though it is mathematically positive.
Thus the highest density identifies a most likely location per unit volume,
while a typical set is a region with enough volume to carry substantial total probability.

##### 6.3 Distances and angles

Independence implies $X-X'\sim N(0,2I_d)$, so
$\|X-X'\|^2/2\sim\chi_d^2$ and its radius concentrates around $\sqrt{2d}$.
For $U=X/\|X\|$, rotational symmetry gives $E[U]=0$ and
$E[UU^\top]=I/d$: the diagonal entries must be equal and sum to 1,
and reflection symmetry makes the off-diagonals zero.
For independent directions $U,V$,
$$E[\cos\theta]=E[U^\top V]=0,\qquad
E[\cos^2\theta]=E[U^\top E[VV^\top]U]=1/d.$$
Thus angles approach $90^\circ$; the $d=1$ case instead has two possible
directions and angles 0 or 180 degrees.

With $N=1000$ fixed, the observed relative distance spreads are
**d=2: 351.3087, d=5: 8.2216, d=10: 3.2971, d=50: 0.6557, d=1000: 0.1386, d=10000: 0.0363**.
For a fixed finite number of Gaussian candidates, their distances to an
independent Gaussian query all have the same leading $\sqrt{2d}$ scale,
and their relative differences vanish as $d$ increases.
Consequently the closest point becomes less distinct from the farthest,
making Euclidean rankings more sensitive to noise and scaling.
This experiment illustrates distance concentration for isotropic Gaussian
data; it does not rule out useful neighbors in data with lower intrinsic dimension.

![Cosine fluctuations and relative nearest/farthest distance spread across dimensions.](results/cell-095-figure-01.png)

*Cosine fluctuations and relative nearest/farthest distance spread across dimensions.*


##### 6.4 Volumes of balls

![Unit-ball volume as a function of dimension; maximum at d=5.](results/cell-098-figure-01.png)

*Unit-ball volume as a function of dimension; maximum at d=5.*


##### 6.5 Sampling uniformly inside a ball

For a uniform point in the unit ball, volume scaling gives
$$P(R\le r)=\frac{V_d(r)}{V_d(1)}=r^d,\qquad 0\le r\le1.$$
Hence $R=U^{1/d}$ has the required CDF. A standard Gaussian has a
rotation-invariant direction, uniform on the sphere, independent of its
length. Drawing an independent uniform $U$ and returning
$U^{1/d}Z/\|Z\|$ therefore samples uniformly in volume, rather than
only on the surface. The Gaussian construction costs $O(d)$ per sample.
Cube rejection is also uniform conditional on acceptance but accepts only
$V_d(1)/2^d$, which collapses with dimension; the implementation rejects
as soon as a partial squared norm exceeds 1 to avoid unnecessary coordinates.

The outer shell contains
$[V_d(1)-V_d(1-\epsilon)]/V_d(1)=1-(1-\epsilon)^d$.
For $\epsilon=0.01$, the first integer with at least 99% shell volume is
$\lceil\log(0.01)/\log(0.99)\rceil=459$.
The unit-ball volume peaks at $d=5$, and the ball-in-cube fraction at $d=20$
is about $2.461\times10^{-8}$, giving only 0.0246 expected hits in a
million uniform cube samples; observing zero hits is therefore likely.

##### 6.6 Spheres inside the cube ("protruding sphere")

Every corner-center has distance $\sqrt d$ from the origin, so external
tangency of radii $r$ and 1 gives $r+1=\sqrt d$, or $r(d)=\sqrt d-1$;
the central sphere first touches the faces when $r=2$, at $d=9$, and
protrudes for $d>9$.
Its full volume divided by $4^d$ first exceeds 1 at integer
**$d=1206$**, which is consistent because after protrusion
the full sphere is not contained in the cube.
High-dimensional corners lie far from the center compared with face distances,
so tangency to objects near corners does not imply containment within the faces.

![Central sphere radius √d − 1 and the cube boundary.](results/cell-105-figure-01.png)

*Central sphere radius √d − 1 and the cube boundary.*


![Ratio of central full-sphere volume to cube volume across dimension.](results/cell-105-figure-02.png)

*Ratio of central full-sphere volume to cube volume across dimension.*


#### Part 7 — Rare-event simulation

##### 7.1 Orthant sampling

![Exact and simulated orthant acceptance probabilities decay exponentially.](results/cell-109-figure-01.png)

*Exact and simulated orthant acceptance probabilities decay exponentially.*


##### 7.2 Naive Monte Carlo fails for rare events

##### 7.3 Importance sampling

**Change of measure.** If $q(x)>0$ wherever $p(x)f(x)\ne0$ and the
expectations exist, then
$$E_q[f(X)w(X)]=\int f(x)\frac{p(x)}{q(x)}q(x)\,dx
=\int f(x)p(x)\,dx=E_p[f(X)],\qquad w=p/q.$$
For $p=N(0,I_d)$ and $q=N(m,I_d)$, normalization constants cancel and
$$\log w=-\tfrac12\|x\|^2+\tfrac12\|x-m\|^2
=-m^\top x+\tfrac12\|m\|^2.$$
Writing $X=m+Z$ under $q$ gives
$\log w=-\|m\|^2/2-m^\top Z$, so the normal MGF yields
$$E_q[w^2]=e^{-\|m\|^2}E[e^{-2m^\top Z}]
=e^{-\|m\|^2}e^{2\|m\|^2}=e^{\|m\|^2}.$$

For $m=(t/\sqrt d)\mathbf1$, let $T=\mathbf1^\top X/\sqrt d$;
under $q$, $T\sim N(t,1)$, $\|m\|^2=t^2$, and
$w=e^{-tT+t^2/2}$. Completing the square inside the event integral gives
$$E_q[\mathbf1_{T>t}w^2]
=e^{t^2}P(N(-t,1)>t)=e^{t^2}\overline\Phi(2t).$$
Thus the unbiased tail estimator has
$$\operatorname{Var}(\widehat p)=\frac1n\left[
e^{t^2}\overline\Phi(2t)-\overline\Phi(t)^2\right].$$
Its relative sampling variance depends on $t$ and $n$, not on $d$;
generating full vectors still costs $O(nd)$ operations. The proposal centers
the projected score at the threshold, giving substantial event coverage
even when the target event is very rare. We exponentiate weights only on
the event, where for $t\ge0$ they cannot overflow.

| t | IS estimate | exact tail | relative error |
| --- | --- | --- | --- |
| 1 | 1.583782e-01 | 1.586553e-01 | 0.175% |
| 2 | 2.286537e-02 | 2.275013e-02 | 0.507% |
| 3 | 1.363734e-03 | 1.349898e-03 | 1.025% |
| 4 | 3.158444e-05 | 3.167124e-05 | 0.274% |
| 5 | 2.871323e-07 | 2.866516e-07 | 0.168% |
| 6 | 9.971273e-10 | 9.865876e-10 | 1.068% |

For comparison, the direct Monte Carlo results are:

| t | direct estimate | exact tail | relative error | expected hits |
| --- | --- | --- | --- | --- |
| 1 | 1.597200e-01 | 1.586553e-01 | 0.67% | 15865.5254 |
| 2 | 2.277000e-02 | 2.275013e-02 | 0.09% | 2275.0132 |
| 3 | 1.350000e-03 | 1.349898e-03 | 0.01% | 134.9898 |
| 4 | 5.000000e-05 | 3.167124e-05 | 57.87% | 3.1671 |
| 5 | 0.000000e+00 | 2.866516e-07 | 100.00% | 0.0287 |

At $t=5$, $p\simeq2.8665\times10^{-7}$, so $n\simeq3.49\times10^6$
is needed for one expected hit, about $1.05\times10^7$ for a 95% chance
of at least one hit, and about $3.49\times10^8$ for 10% relative standard
error. Exact zero estimates in the table mean no events were observed,
not that the actual probability is zero.

##### 7.4 Weight degeneracy: when importance sampling breaks

With $m=\delta\mathbf1$, under $q$ we have
$\mathbf1^\top X=d\delta+\sqrt d\,Z$, $Z\sim N(0,1)$, and hence
$$\log w=-\delta\mathbf1^\top X+d\delta^2/2
=-d\delta^2/2-\delta\sqrt d\,Z
\sim N(-d\delta^2/2,d\delta^2).$$
The lognormal MGF gives $E_q[w]=1$ and $E_q[w^2]=e^{d\delta^2}$;
for fixed $d$ and sufficiently large $n$, laws of large numbers give
$$\frac{\mathrm{ESS}}n
=\frac{(\frac1n\sum_iw_i)^2}{\frac1n\sum_iw_i^2}
\longrightarrow e^{-d\delta^2}.$$
Thus the first integer satisfying the population prediction below 1% is
$\lfloor\log(100)/\delta^2\rfloor+1$.

| delta | first predicted integer d with ESS/n < 1% | first measured grid d < 1% (n=10,000) |
| --- | --- | --- |
| 0.1 | 461 | none up to 200 |
| 0.2 | 116 | 200 |
| 0.3 | 52 | 76 |

Although each coordinate is shifted by only $\delta$, the squared separation
of the means is $d\delta^2$, which accumulates over all coordinates.
Consequently log-weights have variance $d\delta^2$ and a few rare samples
can dominate the weighted average.
The target and proposal typical sets overlap poorly in the likelihood-ratio
direction, even though each coordinate distribution looks similar.
At $n=10^4$, heavy weights can be missed entirely, so empirical ESS may
depart greatly from the asymptotic curve and is always at least $1/n$.
This explains both the exponential population collapse and the erratic
finite-sample results, and connects proposal failure to the typical-set
geometry of Part 6.

![Effective sample fraction against dimension for three proposal shifts and theoretical trends.](results/cell-120-figure-01.png)

*Effective sample fraction against dimension for three proposal shifts and theoretical trends.*


##### 7.5 Spherical tail with a scaled proposal

For $p=N(0,I_d)$ and $q=N(0,s^2I_d)$, divide the two densities:
$$w(x)=\frac{(2\pi)^{-d/2}e^{-\|x\|^2/2}}
{(2\pi s^2)^{-d/2}e^{-\|x\|^2/(2s^2)}}
=s^d\exp\!\left[-\frac12(1-s^{-2})\|x\|^2\right].$$
We accumulate $\mathbf1_{\|X\|^2>\mathrm{thr}}w(X)$ in batches using
log-weights, with $\mathrm{thr}=100+4\sqrt{200}\simeq156.57$.
The exact tail from numerical chi-square integration is **2.59196681e-04**.

| s | IS estimate (n=1,000,000) | relative error |
| --- | --- | --- |
| 1.01 | 2.43676483e-04 | 5.988% |
| 1.05 | 2.63352475e-04 | 1.603% |
| 1.1 | 2.57586641e-04 | 0.621% |
| 1.2 | 2.60205192e-04 | 0.389% |
| 1.25 | 2.58845101e-04 | 0.136% |
| 1.3 | 2.59127300e-04 | 0.027% |

If $s$ is too close to 1, few proposal draws reach the rare tail; if $s$
is too large, samples concentrate far past the important boundary and their
target weights become very small, again wasting draws and increasing variance.
The heuristic $E_q\|X\|^2=ds^2\approx\mathrm{thr}$ suggests
$s\approx\sqrt{\mathrm{thr}/d}\simeq1.251$, motivating the search around 1.25.
The table reports actual relative errors against the exact tail; choosing
an efficient scale should be based on event coverage and variance rather
than treating the smallest error from one random run as a proven optimum.

#### Part 8 — Synthesis and covariance spectra

In high dimensions, probability is the product of density and available
volume. Part 3 shows that the origin maximizes Gaussian density but a fixed
Mahalanobis-radius ball captures vanishing probability as dimension grows.
Part 6 explains this through **volume concentration**: ball volume accumulates
near the boundary, and Gaussian **typical sets** lie near radius $\sqrt d$,
with small relative radial width. Consequently the most likely point need
not resemble a typical observation.

Rejection sampling fails when its acceptance region occupies an exponentially
small fraction of the proposal volume, as with a ball inside a cube or the
positive orthant. Naive Monte Carlo needs roughly $1/p$ samples merely to
observe a rare event of probability $p$, and about $1/(p\eta^2)$ for relative
error $\eta$. The linear Gaussian tail is an important distinction: after
standardization its probability depends on the threshold, not on dimension.
Importance sampling helps when its proposal overlaps the relevant event,
but small coordinatewise mismatches accumulate and can make effective sample
fractions collapse exponentially. A proposal must therefore match the
event's geometry, not only look plausible in individual coordinates.

Finally, distances between independent Gaussian points concentrate near
$\sqrt{2d}$ and angles near 90 degrees. With a fixed candidate set, nearest
and farthest distances become relatively similar, weakening raw Euclidean
nearest-neighbor reasoning. These effects concern high-dimensional geometry
and overlap, rather than a defect of Gaussian generation itself.

##### 8.2 One summary figure, 4 panels

![Four-panel summary of ball volume fraction, relative norm concentration, orthant rejection, and angle statistics.](results/cell-127-figure-01.png)

*Four-panel summary of ball volume fraction, relative norm concentration, orthant rejection, and angle statistics.*


##### 8.3 Sample covariance eigenvalues

![Sample covariance spectra for multiple sample sizes, with Marchenko–Pastur reference bounds.](results/cell-129-figure-01.png)

*Sample covariance spectra for multiple sample sizes, with Marchenko–Pastur reference bounds.*


### Question 2 — Categorical Bayesian estimation

##### 2.1 ML and MAP

Let $N=\sum_kn_k=100$. Up to constants independent of $p$,
$\ell(p)=\sum_kn_k\log p_k$, subject to $p_k\ge0$ and $\sum_kp_k=1$.
For positive counts, a Lagrange multiplier gives $n_k/p_k=\lambda$;
normalization gives the maximum-likelihood estimate
$$\widehat p_k^{\rm ML}=\frac{n_k}{N}
=(0.54,0.26,0.11,0.07,0.02,0).$$
The zero-count category receives zero mass at the likelihood maximum: moving
mass to it would lower the probabilities of observed categories.

Conjugacy yields $p\mid n\sim\mathrm{Dirichlet}(\beta)$ with
$\beta=\alpha+n=(60,29,13,9,4,2)$ and $\beta_0=117$.
The posterior log-density is $\sum_k(\beta_k-1)\log p_k+\text{const}$,
so the interior MAP is
$$\widehat p_k^{\rm MAP}=\frac{\beta_k-1}{\beta_0-K}
=\frac{(59,28,12,8,3,1)}{111}.$$
The usual unique interior-mode formula requires **every posterior parameter
$\beta_k>1$**; if one equals or is below 1, boundary modes or nonunique
limits require separate treatment. Here all six posterior parameters exceed 1.

##### 2.2 Predicting the next incident

For one new category $C$, integrate over posterior uncertainty:
$$P(C=k\mid n)=\int p_k\,\pi(p\mid n)\,dp
=E[p_k\mid n]=\frac{n_k+\alpha_k}{N+\sum_j\alpha_j}
=\frac{(60,29,13,9,4,2)}{117}.$$

| category | ML | MAP | posterior predictive |
| --- | --- | --- | --- |
| network | 0.540000 | 0.531532 | 0.512821 |
| storage | 0.260000 | 0.252252 | 0.247863 |
| memory | 0.110000 | 0.108108 | 0.111111 |
| cpu | 0.070000 | 0.072072 | 0.076923 |
| power | 0.020000 | 0.027027 | 0.034188 |
| other | 0.000000 | 0.009009 | 0.017094 |

MAP is the single probability vector maximizing the posterior density;
the posterior-predictive distribution averages the probability of the next
observation over all posterior vectors. Thus the predictive distribution
uses the posterior mean for this one categorical observation, which is
generally different from the posterior mode. Both Bayesian calculations
allocate positive mass to `other` despite its zero training count.

![Maximum likelihood, MAP and Dirichlet posterior-predictive category probabilities.](results/cell-137-figure-01.png)

*Maximum likelihood, MAP and Dirichlet posterior-predictive category probabilities.*


##### 2.3 A category that was never seen

For held-out observations summarized by counts $m$, the summed categorical
negative log-likelihood (natural logarithms) is
$$L(p)=-\sum_{k:m_k>0}m_k\log p_k.$$
If any observed held-out category has $p_k=0$, this is $+\infty$; a
zero count contributes zero without evaluating $0\log0$.

| method | summed categorical NLL | NLL / incident | multinomial-count NLL |
| --- | --- | --- | --- |
| ML | infinity | infinity | infinity |
| MAP | 39.704313 | 1.4705301 | 7.5303508 |
| posterior predictive | 39.141803 | 1.4496964 | 6.9678408 |

There are 27 held-out observations. ML assigns `other` probability zero
although it occurs once, so its loss is infinite; MAP and the posterior
predictive remain finite. A zero observed count is insufficient evidence
that an event is impossible, and prior smoothing protects future predictions.
If treating the unordered count vector itself as a multinomial observation,
subtract the common log-coefficient
$\log(27!)-\sum_k\log(m_k!)$ from each finite loss; the code reports that
convention as well. The requested predictive-probability score uses fixed
one-step posterior-predictive probabilities for the set; integrating the
entire batch jointly would instead give a Dirichlet–multinomial predictive
law, which is a different scoring calculation.

### Question 3 — Cost-sensitive fault detection

##### 3.1 Minimum-risk decision rule

Let $f_j(x)$ be the class-conditional normal density and
$\pi_j(x)=P(C_j\mid x)$. The conditional risks are
$$R(a_0\mid x)=4\pi_1(x),\qquad R(a_1\mid x)=\pi_0(x).$$
Predict a fault ($C_1$) exactly when
$$4\pi_1(x)>\pi_0(x)
\iff\frac{f_1(x)}{f_0(x)}>\frac{0.65}{4(0.35)}=\frac{13}{28}.$$
Equality gives a tie with equal risk; either decision is optimal at a boundary.
Taking logarithms, define
$$g_{\rm risk}(x)=\log\frac{4p_1\sigma_0}{p_0\sigma_1}
+\frac{(x-\mu_0)^2}{2\sigma_0^2}
-\frac{(x-\mu_1)^2}{2\sigma_1^2}.$$
Then predict $C_1$ when $g_{\rm risk}(x)>0$. Numerically the boundary equation is
$$-0.4853920118x^2+3.125x+-1.8722370315=0.$$
The negative leading coefficient implies a fault region between two roots
when real roots exist, with normal-operation regions in both tails: the
normal class has the larger variance and dominates sufficiently extreme scores.

##### 3.2 Decision regions

![Class-conditional Gaussian densities and cost-sensitive fault-decision interval.](results/cell-145-figure-01.png)

*Class-conditional Gaussian densities and cost-sensitive fault-decision interval.*


##### 3.3 What changes if all mistakes cost the same?

With equal mistake costs, choose $C_1$ when $p_1f_1(x)>p_0f_0(x)$,
or $f_1(x)/f_0(x)>13/7$. The discriminant is
$g_{\rm MAP}(x)=g_{\rm risk}(x)-\log4$, whose boundary equation is
$$-0.4853920118x^2+3.125x-3.2585313926=0.$$

| rule | lower boundary | upper boundary |
| --- | --- | --- |
| minimum risk | 0.66853734 | 5.76955790 |
| MAP | 1.30879312 | 5.12930211 |

Both roots lie in the requested interval $[-5,8]$, and each rule predicts
$C_1$ between its roots. A missed fault costs four times a false alarm,
so the minimum-risk rule lowers the required likelihood ratio and expands
the fault region on both sides. The ordinary MAP rule minimizes the
probability of a mistake, whereas the minimum-risk rule minimizes the
specified weighted cost.

![Decision regions and boundaries under equal and unequal misclassification costs.](results/cell-148-figure-01.png)

*Decision regions and boundaries under equal and unequal misclassification costs.*


##### 3.4 A Monte Carlo check

The simulation uses 200,000 independent class labels from the given priors
and Box–Muller noise conditional on those labels, with both rules evaluated
on the same observations.

| rule | MC error | MC mean cost | exact error | exact mean cost | MC cost standard error |
| --- | --- | --- | --- | --- | --- |
| minimum risk | 0.213680 | 0.264080 | 0.214104 | 0.264529 | 0.001407 |
| MAP | 0.168570 | 0.369705 | 0.169883 | 0.373412 | 0.002278 |

The analytic comparison integrates each class-conditional density over
the decision intervals, so it also checks the simulation without relying
on Monte Carlo alone. Minimum risk has the smaller average **cost**,
while MAP has the smaller **classification error** here. This distinction
is expected: sacrificing some extra false alarms can be worthwhile when
each avoided missed fault is worth four false alarms. The two objectives
coincide only under equal mistake costs (apart from accidental agreement
of the optimal decisions).

## Reproduction

From the repository root, use Python 3 and install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebooks/completed.ipynb
```

Restart the kernel and run all cells in order. The original seeded generation protocols and saved outputs are preserved. The notebook is the primary runnable artifact. The Python export is provided for code inspection and standalone use where the notebook display helpers are supported.

The largest-dimensional and million-sample experiments can take time and memory; the solution uses chunking where specified. NumPy and Matplotlib implement the Gaussian algorithms without relying on packaged multivariate sampling or Cholesky routines for the core exercises.

## Theory and provenance

The theoretical problem set and handwritten solution are retained as PDFs. Its scope includes continuous random variables and normalization/moments, noisy communication channels and conditional probabilities, CDF/PDF/expectation relationships, transmitter decisions, noisy features, biased coin estimation, joint Gaussian models and parameter estimation. These sheets contain the original detailed derivations; the computational notebook separately addresses the simulations below.

The figures in this README are original saved simulation outputs extracted from the submitted notebook or the included results directory; no observations have been fabricated. The original assignment and submitted notebook/PDF files are retained, organized by purpose. Archive containers and operating-system metadata are omitted as redundant. Small numerical differences may occur on rerun.
