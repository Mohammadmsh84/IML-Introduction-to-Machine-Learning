# 4. Dropout and its relationship to L2 regularization

[Back to assignment](../README.md) · [Handwritten page 2](../images/handwritten/page-02.png)

For independent $r_{i,j}\sim\operatorname{Bernoulli}(p)$, inverted dropout uses $\tilde x_{i,j}=r_{i,j}x_{i,j}/p$, where $0<p\le1$. Here p is the **keep probability**. The linear model has no bias, and the objective uses mean squared error without a factor of one half.

## 4.1 Means and variances

Since $E[r]=p$ and $\operatorname{Var}(r)=p(1-p)$,

$$E[\tilde x_{i,j}]=x_{i,j},\qquad\operatorname{Var}(\tilde x_{i,j})=\frac{1-p}{p}x_{i,j}^2.$$

Linearity of expectation gives $E[w^T\tilde x_i]=w^Tx_i$. Coordinate independence eliminates cross-covariance terms, so

$$\operatorname{Var}(w^T\tilde x_i)=\frac{1-p}{p}\sum_jw_j^2x_{i,j}^2.$$

## 4.2 Exact expected squared-error objective

For a random scalar Z and fixed y, $E[(y-Z)^2]=(y-EZ)^2+\operatorname{Var}(Z)$. Apply this separately to every training example and average:

$$J(w)=\frac1n\sum_i(y_i-w^Tx_i)^2+\frac{1-p}{p}\sum_jw_j^2\left(\frac1n\sum_ix_{i,j}^2\right).$$

With diagonal $\Gamma_{jj}=n^{-1}\sum_ix_{i,j}^2$,

$$J(w)=\frac1n\sum_i(y_i-w^Tx_i)^2+\frac{1-p}{p}w^T\Gamma w.$$

Thus dropout adds a data-dependent diagonal quadratic penalty in this linear squared-loss setting. This exact equivalence does not automatically extend to arbitrary nonlinear networks and losses.

## 4.3(a) Standardized features

If each feature has unit empirical second moment, $\Gamma=I$. The objective becomes ordinary ridge regression with

$$\lambda=\frac{1-p}{p}.$$

As $p\to1$, $\lambda\to0$: dropout disappears. As $p\to0^+$, $\lambda\to\infty$: the penalty grows without bound, strongly shrinking the weights for these standardized features. Dropout itself is undefined at p=0.

## 4.3(b) Invariance to feature rescaling

Scale one coordinate by a nonzero scalar a: $x'_{i,j}=ax_{i,j}$, $w'_j=w_j/a$. The prediction is unchanged. Its contribution to the penalty is also unchanged:

$$\Gamma'_{jj}(w'_j)^2=(a^2\Gamma_{jj})(w_j^2/a^2)=\Gamma_{jj}w_j^2.$$

The feature-weighted dropout penalty adapts to this change of units. An unweighted L2 penalty instead changes that contribution from $w_j^2$ to $w_j^2/a^2$, so ordinary ridge is not invariant to arbitrary feature rescaling with a fixed penalty coefficient.

## 4.4 Standard versus inverted dropout at test time

With standard dropout, training uses $\hat x=r\odot x$ without division by p. Its mean preactivation is $p w^Tx$ (plus the unchanged bias if present). At test time, disable dropout and use $w_{test}=pw$ to match that mean.

Inverted dropout incorporates division by p during training, so the weights need no test-time rescaling. This is convenient for inference. Both statements concern the preactivation mean; passing a random quantity through a nonlinear activation need not preserve its expectation.

## 4.5 ReLU counterexample

In general, $E[\operatorname{ReLU}(Z)]\ne\operatorname{ReLU}(E[Z])$. Choose $x=(1,1)$, $w=(1,-1)$, and p=1/2. Then $Z=w^T\tilde x=2r_1-2r_2$.

| Mask (r1, r2) | Probability | Z | ReLU(Z) |
| --- | ---: | ---: | ---: |
| (0, 0) | 1/4 | 0 | 0 |
| (1, 0) | 1/4 | 2 | 2 |
| (0, 1) | 1/4 | -2 | 0 |
| (1, 1) | 1/4 | 0 | 0 |

Hence $E[Z]=0$, $\operatorname{ReLU}(E[Z])=0$, but $E[\operatorname{ReLU}(Z)]=1/2$. Convexity gives Jensen's inequality $E[\operatorname{ReLU}(Z)]\ge\operatorname{ReLU}(E[Z])$. Equality holds when the distribution stays in one affine region of ReLU, such as $Z\ge0$ almost surely or $Z\le0$ almost surely; this example crosses the kink with positive probability.
