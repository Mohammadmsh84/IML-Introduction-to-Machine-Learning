# 2. CNN dimensions, parameter counts, and receptive fields

[Back to assignment](../README.md) · [Handwritten page 1](../images/handwritten/page-01.png)

## 2.1 Output dimensions

For a spatial input size N, kernel k, padding p, and stride s (dilation one),

$$N_{out}=\left\lfloor\frac{N+2p-k}{s}\right\rfloor+1.$$

Start from an input of $32\times32\times3$. Channel counts equal the number of convolution filters. Pooling preserves the channel count.

| Layer | Kernel / stride / padding | Output H × W × C |
| --- | --- | --- |
| Conv1 | 3×3 / 1 / 1, 16 filters | 32 × 32 × 16 |
| MaxPool1 | 2×2 / 2 / 0 | 16 × 16 × 16 |
| Conv2 | 5×5 / 1 / 2, 32 filters | 16 × 16 × 32 |
| Conv3 | 1×1 / 1 / 0, 64 filters | 16 × 16 × 64 |

## 2.2 Trainable parameters

Weight sharing means that spatial output size does not multiply the parameter count. Each filter has $k^2C_{in}$ weights and one bias:

$$N_{params}=(k^2C_{in}+1)C_{out}.$$

| Layer | Calculation | Parameters |
| --- | --- | ---: |
| Conv1 | (3·3·3 + 1)·16 | 448 |
| MaxPool1 | No trainable weights or biases | 0 |
| Conv2 | (5·5·16 + 1)·32 | 12,832 |
| Conv3 | (1·1·32 + 1)·64 | 2,112 |
| **Total** | **448 + 12,832 + 2,112** | **15,392** |

This is the checked arithmetic total; the handwritten image is retained as originally supplied.

## 2.3 What a 1×1 convolution does

At spatial position $(i,j)$, output channel k is

$$y_{i,j,k}=\sum_{c=1}^{C_{in}}W_{k,c}x_{i,j,c}+b_k.$$

The same affine channel transformation is applied independently at every spatial position. With stride one and zero padding, H and W stay unchanged, while the number of filters sets the output channel count. It can reduce channels (a bottleneck), expand them, or mix them before an activation. It does not by itself combine neighboring spatial positions. Here it maps 32 channels to 64 at each of the 16×16 positions.

## 2.4 One 5×5 layer versus two 3×3 layers

Both designs use C input/output channels, unit strides, and padding that preserves spatial size. Starting with receptive-field span one, a 5×5 layer gives span five. Two 3×3 layers give $1+2+2=5$, so both cover a 5×5 input region for an interior output.

Ignoring biases as requested:

$$N_{5\times5}=25C^2,\qquad N_{3\times3+3\times3}=18C^2.$$

The reduction is $(25-18)/25=28\%$. Two layers can include an extra nonlinear activation, allowing a different function class. Equal receptive-field span does not mean that their learned transformations are identical; even without the intermediate nonlinearity, the composed kernels have a factorized structure.
