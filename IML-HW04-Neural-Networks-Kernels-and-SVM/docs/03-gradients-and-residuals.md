# 3. Vanishing gradients and residual connections

[Back to assignment](../README.md) · [Handwritten page 2](../images/handwritten/page-02.png)

For $h_0=x$, $z_l=W_lh_{l-1}+b_l$, $h_l=\phi(z_l)$, define $D_l=\operatorname{diag}(\phi'(z_l))$. All hidden vectors have dimension d, and gradients are columns.

## 3.1 Layer Jacobian and backpropagation

Using the question's convention $(\partial u/\partial v)_{ij}=\partial u_i/\partial v_j$,

$$\frac{\partial h_l}{\partial h_{l-1}}=D_lW_l.$$

The transpose Jacobian propagates a loss gradient backward:

$$\nabla_{h_{l-1}}L=W_l^TD_l\nabla_{h_l}L.$$

Repeated substitution yields the ordered product

$$\nabla_{h_k}L=W_{k+1}^TD_{k+1}W_{k+2}^TD_{k+2}\cdots W_L^TD_L\nabla_{h_L}L.$$

Matrix order matters; these factors generally do not commute.

## 3.2(a) Sigmoid derivative bound

For $\sigma(u)=1/(1+e^{-u})$,

$$\sigma'(u)=\sigma(u)(1-\sigma(u))=\frac14-(\sigma(u)-\tfrac12)^2.$$

Because $0<\sigma(u)<1$ for finite u, $0<\sigma'(u)\le1/4$. Thus $\|D_l\|_2\le1/4$.

## 3.2(b) Gradient norm bound

Assume $\|W_l\|_2\le M$ for every layer. Apply the induced-norm inequality to each factor and use $\|W_l^T\|_2=\|W_l\|_2$:

$$\|\nabla_{h_k}L\|_2\le\prod_{l=k+1}^L\bigl(\|W_l\|_2\|D_l\|_2\bigr)\|\nabla_{h_L}L\|_2\le(M/4)^{L-k}\|\nabla_{h_L}L\|_2.$$

## 3.2(c) Training consequence

For fixed $M<4$, the multiplicative upper bound decays exponentially with the number of layers traversed. For a fixed or bounded output gradient, early layers receive very small gradients and learn slowly. Saturated sigmoid units can make the actual derivatives smaller still. If $M\ge4$, this particular bound does not establish that gradients vanish; it also does not by itself establish that they explode.

## 3.3(a) Residual-network gradient

For $h_l=h_{l-1}+F_l(h_{l-1})$, telescope the forward equations:

$$h_L=h_k+\sum_{l=k+1}^L F_l(h_{l-1}).$$

Differentiate with respect to $h_k$, including the dependence of every later $h_{l-1}$ on $h_k$:

$$\frac{\partial h_L}{\partial h_k}=I+\sum_{l=k+1}^L\frac{\partial F_l(h_{l-1})}{\partial h_k}.$$

Therefore

$$\nabla_{h_k}L=\nabla_{h_L}L+\sum_{l=k+1}^L\left(\frac{\partial F_l(h_{l-1})}{\partial h_k}\right)^T\nabla_{h_L}L.$$

The derivatives in the sum are total Jacobians through all intervening layers.

## 3.3(b) Why the skip path helps

The identity term provides a path that does not multiply the gradient by every activation derivative. Locally the backward factor is $I+J_{F_l}^T$, which is close to identity when the residual Jacobian is small. This reduces the structural tendency toward vanishing gradients in a plain sigmoid chain. It is not an unconditional guarantee: residual terms can cancel the identity contribution, for example when $J_{F_l}=-I$.

## 3.4 Two-layer residual block

Let $u=h_{l-1}$, $a=W_{l,1}u+b_{l,1}$, $q=\phi(a)$, and

$$h_l=u+W_{l,2}q+b_{l,2},\qquad g=\nabla_{h_l}L.$$

Set $t=(W_{l,2}^Tg)\odot\phi'(a)$. Then

$$\nabla_{W_{l,2}}L=gq^T,\qquad\nabla_{W_{l,1}}L=tu^T,$$
$$\nabla_{h_{l-1}}L=g+W_{l,1}^Tt.$$

For completeness, the bias gradients are $\nabla_{b_{l,2}}L=g$ and $\nabla_{b_{l,1}}L=t$. The first term g in the input gradient comes directly from the skip connection. Each weight gradient is a d×d outer product; the other gradients are d-vectors.
