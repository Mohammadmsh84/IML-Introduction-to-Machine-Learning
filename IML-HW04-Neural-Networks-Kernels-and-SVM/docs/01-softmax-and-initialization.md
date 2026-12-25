# 1. Softmax, temperature, and initialization

[Back to assignment](../README.md) · [Handwritten page 1](../images/handwritten/page-01.png)

Let $z_1=W_1x+b_1$, $h=\phi(z_1)$, $z_2=W_2h+b_2$, and $\hat y_k=\exp(z_{2,k}/\tau)/\sum_j\exp(z_{2,j}/\tau)$, with $\tau>0$. Labels are one-hot and $L=-\sum_k y_k\log\hat y_k$. Gradients are column vectors.

## 1.1 Shift invariance and stable evaluation

Adding the same scalar $c$ to every logit multiplies the numerator and denominator by the same positive factor:

$$
\frac{e^{(z_{2,k}+c)/\tau}}{\sum_j e^{(z_{2,j}+c)/\tau}}
=\frac{e^{c/\tau}e^{z_{2,k}/\tau}}{e^{c/\tau}\sum_j e^{z_{2,j}/\tau}}=\hat y_k.
$$

Set $m=\max_j z_{2,j}$ and evaluate $\exp((z_{2,k}-m)/\tau)$. Every exponential is at most one, and at least one is one, so exponential overflow and an all-zero denominator are avoided for finite logits. Very small terms may underflow harmlessly. For cross-entropy, compute log probabilities directly using log-sum-exp rather than taking the logarithm of an underflowed probability:

$$L=-\frac{y^T(z_2-m\mathbf1)}{\tau}+\log\sum_j e^{(z_{2,j}-m)/\tau}.$$

## 1.2 Temperature limits

Suppose $k^*$ is the unique maximizer. Divide by $e^{z_{2,k^*}/\tau}$. For $k\ne k^*$, $e^{(z_{2,k}-z_{2,k^*})/\tau}\to0$ as $\tau\to0^+$. Therefore

$$\lim_{\tau\to0^+}\hat y=e_{k^*}.$$

As $\tau\to\infty$, every exponential tends to one, so $\hat y\to\mathbf1/K$. Low temperature sharpens the distribution; high temperature flattens it. With several tied maxima, the zero-temperature limit is uniform over the maximizers.

## 1.3 Cross-entropy gradient

The softmax Jacobian is

$$\frac{\partial\hat y_i}{\partial z_{2,j}}=\frac1\tau\hat y_i(\delta_{ij}-\hat y_j).$$

Since $\sum_i y_i=1$,

$$\frac{\partial L}{\partial z_{2,j}}=-\sum_i\frac{y_i}{\hat y_i}\frac{\partial\hat y_i}{\partial z_{2,j}}=\frac{\hat y_j-y_j}{\tau}.$$

Write $\delta_2=(\hat y-y)/\tau$. The complete one-example backpropagation equations are

$$\nabla_{W_2}L=\delta_2h^T,\quad \nabla_{b_2}L=\delta_2,$$
$$\delta_1=(W_2^T\delta_2)\odot\phi'(z_1),\quad \nabla_{W_1}L=\delta_1x^T,\quad\nabla_{b_1}L=\delta_1.$$

Batch gradients are the averages of these expressions.

## 1.4(a) All-zero initialization with tanh

At initialization, $h=\tanh(0)=0$ and $W_2=0$. Hence $\nabla_{W_2}L=0$ and $\delta_1=0$, so $W_1$, $b_1$, and $W_2$ do not change. Only $b_2$ may update. If those three arrays are zero at any step, the same argument applies regardless of $b_2$. Induction proves they remain zero at every step, for individual examples or batches. The model can learn only input-independent class scores through $b_2$.

## 1.4(b) All-zero initialization with sigmoid

Initially $h=\frac12\mathbf1_H$, $\hat y=\mathbf1_K/K$, and $\delta_1=0$. After the first simultaneous gradient step,

$$W_2^{(1)}=-\frac\eta2\delta_2\mathbf1_H^T,\qquad b_2^{(1)}=-\eta\delta_2,$$
$$W_1^{(1)}=0,\qquad b_1^{(1)}=0.$$

Thus all columns of $W_2$ are equal. More generally, suppose $W_1$ has identical rows, $b_1$ has identical entries, and $W_2$ has identical columns. Then all hidden activations equal a scalar $a$. Consequently $\delta_2h^T$ has identical columns. Also $W_2^T\delta_2$ has identical entries, as does $\phi'(z_1)$, so $\delta_1$ has identical entries. The updates to $W_1$ have identical rows and the updates to $b_1$ have identical entries. This symmetry is preserved at every subsequent step, including under batch averaging.

All H hidden neurons therefore compute the same feature. For any fixed parameter state, the hidden representation is effectively one-dimensional rather than H independent features. Independent random weight initialization breaks this symmetry. Xavier initialization is a common variance-scaled choice for tanh/sigmoid layers; equal zero biases do not themselves cause a problem when the weights differ.
