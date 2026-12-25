# 5. Backpropagation through convolution and pooling

[Back to assignment](../README.md) · [Handwritten page 3](../images/handwritten/page-03.png)

Use the operator defined by the question:

$$z_i=b+\sum_{k=0}^{K-1}w_kx_{i+k},\qquad i=0,\ldots,M-1,\quad M=N-K+1.$$

This is the unflipped **cross-correlation** convention commonly called convolution in neural-network libraries. Define $\delta_i=\partial L/\partial z_i$.

## 5.1 Bias and filter gradients

Because $\partial z_i/\partial b=1$ and $\partial z_i/\partial w_k=x_{i+k}$,

$$\frac{\partial L}{\partial b}=\sum_{i=0}^{M-1}\delta_i,\qquad\frac{\partial L}{\partial w_k}=\sum_{i=0}^{M-1}\delta_ix_{i+k}.$$

Apply the same valid cross-correlation operator to x using delta as a length-M filter. Its output length is $N-M+1=K$, and output k is exactly the filter gradient above.

## 5.2 Input gradient and the reversed filter

Input $x_n$ contributes to output i precisely when $0\le n-i\le K-1$. Thus

$$\frac{\partial L}{\partial x_n}=\sum_{i=\max(0,n-K+1)}^{\min(M-1,n)}\delta_iw_{n-i}.$$

Equivalently, extend delta by zero outside its valid index range and write $\partial L/\partial x_n=\sum_{k=0}^{K-1}w_k\delta_{n-k}$.

The question's padded vector has length $M+2(K-1)=N+K-1$ and entries $\tilde\delta_j=\delta_{j-K+1}$ for $K-1\le j\le N-1$, zero otherwise. For $\bar w_r=w_{K-1-r}$, substitute $k=K-1-r$:

$$\sum_{r=0}^{K-1}\bar w_r\tilde\delta_{n+r}=\sum_{r=0}^{K-1}w_{K-1-r}\delta_{n+r-K+1}=\sum_{k=0}^{K-1}w_k\delta_{n-k}=\frac{\partial L}{\partial x_n}.$$

So the input gradient is a valid cross-correlation of the padded delta with the reversed filter. The zero padding accounts for edge inputs that participate in fewer windows.

## 5.3 Pooling gradients

There are nonoverlapping windows of length P and stride P; M is divisible by P. Let $g_m=\partial L/\partial y_m$ and $j=0,\ldots,P-1$.

**(a) Average pooling.** If $y_m=P^{-1}\sum_jz_{mP+j}$, then

$$\delta_{mP+j}=g_m/P.$$

Every entry in the window receives an equal share of the upstream gradient.

**(b) Max pooling.** With a unique maximizing index $j_m^*$,

$$\delta_{mP+j}=\begin{cases}g_m&j=j_m^*,\\0&j\ne j_m^*.\end{cases}$$

The forward pass must retain the winning index. Max pooling routes the full gradient only through the winning entry, giving a sparse gradient. Average pooling distributes it densely. If windows overlapped, contributions would have to be added; they do not overlap here. The uniqueness assumption avoids a subgradient convention at ties.

## 5.4(a) Standard receptive-field recurrence

Let $R_0=S_0=1$, where R is receptive-field **span** and S is the spacing between adjacent layer positions measured in original input coordinates. A stride $s_l$ multiplies that spacing:

$$S_l=S_{l-1}s_l.$$

For dilation one, a width-$k_l$ filter spans $k_l-1$ gaps between positions of the preceding layer. Each gap is $S_{l-1}$ original input positions, so

$$R_l=R_{l-1}+(k_l-1)S_{l-1}.$$

## 5.4(b) Dilation and the numerical example

Dilation $d_l$ separates the filter taps by $d_l$ preceding-layer positions. Replace $k_l-1$ by $(k_l-1)d_l$:

$$R_l=R_{l-1}+(k_l-1)d_lS_{l-1},\qquad S_l=S_{l-1}s_l.$$

| Layer | (kernel, stride, dilation) | Receptive-field span R | Effective stride S |
| --- | --- | ---: | ---: |
| Input | - | 1 | 1 |
| 1 | (3, 1, 1) | 1 + 2·1·1 = 3 | 1 |
| 2 | (2, 2, 1) | 3 + 1·1·1 = 4 | 2 |
| 3 | (3, 1, 2) | 4 + 2·2·2 = **12** | **2** |

Padding changes the location and boundary truncation of the field, not these nominal span/stride recurrences. For general dilated networks the span can contain gaps; the recurrence tracks its extent rather than counting distinct active input positions.
