# 7. SVM duality and KKT analysis

[Back to assignment](../README.md) · [Handwritten page 4](../images/handwritten/page-04.png)

Let $f_i=w^T\phi(x_i)+b$, $y_i\in\{-1,1\}$, and $K_{ij}=\phi(x_i)^T\phi(x_j)$. First consider the L1 soft-margin primal

$$\min_{w,b,\xi}\frac12\|w\|^2+C\sum_i\xi_i,\quad y_if_i\ge1-\xi_i,\quad\xi_i\ge0,\quad C>0.$$

## 7.1 Lagrangian, all KKT conditions, and dual

Associate $\alpha_i\ge0$ with $1-\xi_i-y_if_i\le0$ and $\mu_i\ge0$ with $-\xi_i\le0$:

$$\mathcal L=\frac12\|w\|^2+C\sum_i\xi_i+\sum_i\alpha_i(1-\xi_i-y_if_i)-\sum_i\mu_i\xi_i.$$

**Stationarity:**

$$w=\sum_i\alpha_iy_i\phi(x_i),\qquad\sum_i\alpha_iy_i=0,\qquad C-\alpha_i-\mu_i=0.$$

**Primal feasibility:** $y_if_i\ge1-\xi_i$ and $\xi_i\ge0$.

**Dual feasibility:** $\alpha_i\ge0$ and $\mu_i\ge0$, equivalently $0\le\alpha_i\le C$ after eliminating mu.

**Complementary slackness:**

$$\alpha_i(1-\xi_i-y_if_i)=0,\qquad\mu_i\xi_i=0.$$

Minimizing the Lagrangian over w,b,xi leaves the dual

$$\max_\alpha\sum_i\alpha_i-\frac12\sum_{i,j}\alpha_i\alpha_jy_iy_jK_{ij},$$
$$0\le\alpha_i\le C,\qquad\sum_i\alpha_iy_i=0.$$

The problem is convex. A strictly feasible primal point exists, for example w=0,b=0 and every $\xi_i=2$. Slater's condition therefore ensures strong duality and that these KKT conditions characterize optimality.

## 7.2(a) Position relative to the margin and recovery of b

| Optimal alpha | Optimal slack | Signed functional margin $y_if_i$ | Interpretation |
| --- | --- | --- | --- |
| $\alpha_i=0$ | $\xi_i=0$ | $y_if_i\ge1$ | Outside or possibly exactly on the margin |
| $0<\alpha_i<C$ | $\xi_i=0$ | $y_if_i=1$ | Free support vector on the margin |
| $\alpha_i=C$ | $\xi_i=1-y_if_i\ge0$ | $y_if_i\le1$ | On or inside the margin, possibly misclassified |

In the last row, $0<\xi_i<1$ is a correctly classified point inside the margin, $\xi_i=1$ is on the decision boundary, and $\xi_i>1$ is misclassified. Degenerate cases mean that $\alpha_i=C$ does not imply strictly positive slack, and $\alpha_i=0$ does not imply a strictly larger-than-one margin.

For any free support vector k with $0<\alpha_k<C$, $y_kf_k=1$ and $y_k^{-1}=y_k$, hence

$$b^*=y_k-\sum_j\alpha_j^*y_jK(x_j,x_k).$$

In numerical work, average this expression across the free support vectors. If none exists, KKT inequalities give bounds on b instead of this equality formula.

## 7.2(b) Norm identity and geometric margin

Complementary slackness gives $\alpha_i=\alpha_i y_if_i+\alpha_i\xi_i$. Summing, and using stationarity,

$$\sum_i\alpha_i y_if_i=\left(\sum_i\alpha_i y_i\phi(x_i)\right)^Tw+b\sum_i\alpha_i y_i=\|w\|^2.$$

Also $(C-\alpha_i)\xi_i=\mu_i\xi_i=0$, so $\sum_i\alpha_i\xi_i=C\sum_i\xi_i$. Thus

$$\boxed{\|w^*\|^2+C\sum_i\xi_i^*=\sum_i\alpha_i^*.}$$

In the hard-margin case, xi=0 and the canonical one-sided geometric margin is

$$\frac1{\|w^*\|}=\frac1{\sqrt{\sum_i\alpha_i^*}},\qquad w^*\ne0.$$

The full distance between the two supporting hyperplanes is twice this value.

## 7.3(a) Removing a point with zero dual coefficient

Suppose $\alpha_k^*=0$. Stationarity gives $\mu_k^*=C>0$; complementary slackness then gives $\xi_k^*=0$, and feasibility gives $y_kf_k^*\ge1$.

Remove the kth sample and keep w*,b* and all remaining xi*,alpha*,mu*. Primal and dual feasibility still hold. Stationarity for w and b is unchanged because the deleted alpha term was zero. All remaining complementary-slackness equations are unchanged. The reduced convex problem therefore satisfies the KKT conditions at this retained solution, so it remains optimal.

## 7.3(b) Leave-one-out bound

Assume, as in the question, that (w*,b*) is unique for each full or reduced training problem, and keep the same C when deleting a sample. If $\alpha_k^*=0$, the preceding argument says the reduced training problem has the same unique decision function. It still classifies the removed point correctly because $y_kf_k^*\ge1$.

Therefore a leave-one-out error can occur only for a point with positive alpha in the full-data solution. If $N_{SV}=|\{i:\alpha_i^*>0\}|$,

$$\operatorname{Err}_{LOO}\le\frac{N_{SV}}n.$$

The assumptions on uniqueness and fixed C matter to this argument; arbitrary tie-breaking between different optimal b values is not covered by it.

## 7.4(a) Squared slack and the squared hinge objective

Now use $\frac12\|w\|^2+\frac C2\sum_i\xi_i^2$ with only $\xi_i\ge1-y_if_i$ imposed. For fixed w,b, minimize each scalar $\xi_i^2$ over that half-line. The closest feasible point to zero is

$$\xi_i^*=\max(0,1-y_if_i).$$

Thus nonnegativity holds automatically at the optimum even without explicitly imposing it. Eliminating xi gives

$$\min_{w,b}\frac12\|w\|^2+\frac C2\sum_i[\max(0,1-y_i(w^T\phi(x_i)+b))]^2.$$

## 7.4(b) Squared-hinge dual and the diagonal kernel correction

Use only the margin multipliers alpha:

$$\mathcal L=\frac12\|w\|^2+\frac C2\sum_i\xi_i^2+\sum_i\alpha_i(1-\xi_i-y_if_i),\qquad\alpha_i\ge0.$$

Stationarity gives $w=\sum_i\alpha_iy_i\phi(x_i)$, $\sum_i\alpha_iy_i=0$, and $\xi_i=\alpha_i/C$. Substitute to obtain

$$\max_{\alpha\ge0,\ y^T\alpha=0}\left[\sum_i\alpha_i-\frac12\sum_{i,j}\alpha_i\alpha_jy_iy_jK_{ij}-\frac1{2C}\sum_i\alpha_i^2\right].$$

Since $y_i^2=1$, define $\tilde K_{ij}=K_{ij}+\delta_{ij}/C$. The objective becomes

$$\sum_i\alpha_i-\frac12\sum_{i,j}\alpha_i\alpha_jy_iy_j\tilde K_{ij},$$

with exactly the hard-margin dual constraints alpha>=0 and $y^T\alpha=0$. There is **no upper bound C** on alpha here. The added $I/C$ makes the finite training Gram matrix positive definite and penalizes large dual coefficients. This is an equivalence on indexed training samples. When identical input values appear at different indices, the diagonal correction should not be confused with a kernel function of input value alone; an augmented feature for each training index realizes the stated matrix.
