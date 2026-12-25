# 6. Positive semidefinite kernels and feature spaces

[Back to assignment](../README.md) · [Handwritten page 3](../images/handwritten/page-03.png)

The question calls a kernel PDS when every finite Gram matrix is positive **semidefinite**: $c^TGc\ge0$. This does not require strict positivity for every nonzero c.

## 6.1(a) Products of kernels: spectral proof

For arbitrary sample points, let A and B be the PSD Gram matrices of $K_1$ and $K_2$. Write the spectral decomposition $A=\sum_r\lambda_rv_rv_r^T$, with $\lambda_r\ge0$. Set $D_r=\operatorname{diag}(v_r)$. The Gram matrix of the pointwise product is the entrywise product

$$G=A\odot B=\sum_r\lambda_rD_rBD_r.$$

For every c,

$$c^TGc=\sum_r\lambda_r(D_rc)^TB(D_rc)\ge0.$$

Symmetry is also preserved. Since the sample points were arbitrary, $K_1(x,x')K_2(x,x')$ is a PSD kernel.

## 6.1(b) Normalization and the unit bound

Assume $K_1(x,x)>0$. For any sample define $D_{ii}=1/\sqrt{K_1(x_i,x_i)}$. The normalized Gram matrix is $G_{norm}=DAD$, and $c^TDADc=(Dc)^TA(Dc)\ge0$.

The 2×2 Gram matrix at x and x' is PSD, so its determinant is nonnegative:

$$K_1(x,x)K_1(x',x')-K_1(x,x')^2\ge0.$$

Divide by the positive product to obtain $|K_{norm}(x,x')|\le1$. Its diagonal entries equal one.

## 6.2(a) Gaussian/RBF kernel is PSD

For $\gamma>0$,

$$K_{RBF}(x,x')=e^{-\gamma\|x\|^2}e^{-\gamma\|x'\|^2}e^{2\gamma x^Tx'}$$
$$=e^{-\gamma\|x\|^2}e^{-\gamma\|x'\|^2}\sum_{m=0}^{\infty}\frac{(2\gamma)^m}{m!}(x^Tx')^m.$$

The linear kernel $x^Tx'$ is PSD. Its nonnegative integer powers are PSD by repeated products (the m=0 term is the constant kernel). Nonnegative weighted finite sums are PSD. Multiplication by $a(x)a(x')$, where $a(x)=e^{-\gamma\|x\|^2}$, preserves PSD by diagonal congruence. Finally, for each fixed finite sample and c, the convergent finite-sum quadratic forms tend to the RBF quadratic form. A limit of nonnegative real numbers is nonnegative. Hence the RBF kernel is PSD in every dimension.

## 6.2(b) Explicit feature map in one dimension

Define the sequence

$$\phi_m(x)=e^{-\gamma x^2}\sqrt{\frac{(2\gamma)^m}{m!}}x^m,\qquad m=0,1,\ldots.$$

Then

$$\sum_{m=0}^{\infty}\phi_m(x)\phi_m(x')=e^{-\gamma(x^2+x'^2)}e^{2\gamma xx'}=e^{-\gamma(x-x')^2}.$$

This is a valid map into the Hilbert space of square-summable sequences because $\sum_m\phi_m(x)^2=K(x,x)=1$.

## 6.2(c) No fixed finite-dimensional exact feature map

Take any n distinct real numbers $x_1,\ldots,x_n$. By the feature expansion,

$$c^TGc=\sum_{m=0}^{\infty}\frac{(2\gamma)^m}{m!}\left(\sum_{i=1}^nc_ie^{-\gamma x_i^2}x_i^m\right)^2.$$

If this equals zero, every squared term vanishes. In particular, for m=0,...,n-1,

$$V a=0,\qquad V_{m+1,i}=x_i^m,\quad a_i=c_ie^{-\gamma x_i^2}.$$

The Vandermonde determinant is $\prod_{i<j}(x_j-x_i)$ up to a sign convention, and is nonzero for distinct points. Hence a=0 and therefore c=0. Thus the RBF Gram matrix is strictly positive definite and has rank n on any n distinct real inputs.

If an exact map $\psi:\mathbb R\to\mathbb R^M$ existed for fixed finite M, choose n=M+1 distinct points. Their Gram matrix would equal $\Psi\Psi^T$ and have rank at most M, contradicting rank M+1. Finite feature approximations on a restricted dataset are possible; the impossibility concerns an exact fixed finite map valid for all real pairs.

## 6.3(a) min(x,x') on positive real inputs

Use the indicator feature $\phi_x(t)=\mathbf1_{[0,x]}(t)$ in $L^2([0,\infty))$:

$$\min(x,x')=\int_0^\infty\mathbf1_{[0,x]}(t)\mathbf1_{[0,x']}(t)\,dt.$$

Consequently $c^TGc=\int_0^\infty(\sum_ic_i\mathbf1_{[0,x_i]}(t))^2dt\ge0$. This is a PSD kernel.

## 6.3(b) max(x,x') on positive real inputs

Take $x_1=1,x_2=2$. Then

$$G=\begin{pmatrix}1&2\\2&2\end{pmatrix},\qquad\det G=-2<0.$$

Equivalently, c=(2,-1) gives $c^TGc=-2$. Therefore max is not a PSD kernel on the stated domain.

## 6.3(c) Reciprocal kernel on the open unit ball

If $\|x\|_2,\|x'\|_2<1$, Cauchy-Schwarz gives $|x^Tx'|<1$, so

$$\frac1{1-x^Tx'}=\sum_{m=0}^{\infty}(x^Tx')^m.$$

Every finite partial sum is a nonnegative sum of PSD polynomial kernels. Entrywise convergence on each finite sample preserves nonnegative quadratic forms. Therefore this is a PSD kernel on the open unit ball. The domain condition is essential for the convergent geometric-series argument.
