# HW04: Neural Networks, Kernels, and Support Vector Machines

**Introduction to Machine Learning · Sharif University of Technology**  
**Original handwritten work: Mohammad Mahdi Shamsaei**

This assignment connects neural-network differentiation with convolution, dropout, positive semidefinite kernels, and SVM duality. The original four-page handwritten submission is preserved together with the six-page question sheet. The English companion below derives every requested result and explains the steps behind the handwritten formulas.

## Computational assignment: executed notebook and experiments

The computational companion is organized under [computational/](computational/README.md). It preserves all 49 original notebook cells and their IDs and completes the four questions in order: NumPy MLP/backpropagation, vanishing gradients, NumPy convolution/pooling with independent audits, and paired MLP/CNN translation robustness.

**Student:** Mohammad Mahdi Shamsaei · **ID:** 402101996

- [Completed original notebook with saved outputs](computational/IML_CHW4.ipynb)
- [Comprehensive English methods, results, and all 14 figures](computational/README.md)
- [English report, PDF](computational/report/IML_HW4_Report_402101996.pdf) · [LaTeX source with Arad](computational/report/IML_HW4_Report_402101996.tex)
- [Unchanged datasets](computational/datasets/) · [Selected checkpoints](computational/checkpoints/)
- [Numerical outputs](computational/results/numerical-outputs.md) · [Machine-readable results](computational/results/metrics.json) · [Verification](computational/verification.json)

The manual MLP gradient audits have maximum tensor relative error below 1.3e-10. Complete convolution and pooling outputs/gradients agree with PyTorch float64 within 5.4e-15. In the fixed translation experiment, the augmented CNN reaches 70.21% mean accuracy at distance four versus 13.54% for the centered-trained CNN. All checkpoint selection uses clean validation accuracy alone.

![Held-out translation robustness](computational/results/q4d_robustness.png)

## Read the theoretical solutions

| Question | English explanation | Original handwritten page |
| --- | --- | --- |
| 1. Softmax, temperature, and zero initialization | [Full derivation](docs/01-softmax-and-initialization.md) | [Page 1](images/handwritten/page-01.png) |
| 2. CNN shapes, parameters, and receptive fields | [Full derivation](docs/02-cnn-calculations.md) | [Page 1](images/handwritten/page-01.png) |
| 3. Vanishing gradients and residual connections | [Full derivation](docs/03-gradients-and-residuals.md) | [Page 2](images/handwritten/page-02.png) |
| 4. Dropout and L2 regularization | [Full derivation](docs/04-dropout.md) | [Page 2](images/handwritten/page-02.png) |
| 5. Convolution/pooling backpropagation | [Full derivation](docs/05-convolution-backpropagation.md) | [Page 3](images/handwritten/page-03.png) |
| 6. Positive semidefinite kernels and feature maps | [Full derivation](docs/06-kernels.md) | [Page 3](images/handwritten/page-03.png) |
| 7. SVM duality and KKT conditions | [Full derivation](docs/07-svm-and-kkt.md) | [Page 4](images/handwritten/page-04.png) |

[Question sheet (original Persian PDF)](reports/theory-assignment.pdf) · [Original handwritten submission (PDF)](reports/handwritten-solutions.pdf) · [All handwritten pages with reading notes](docs/handwritten-gallery.md) · [Verification results](docs/verification.md)

## Key results

* Softmax cross-entropy has logit gradient `(prediction - target) / temperature`.
* The CNN has **15,392 trainable parameters**, including biases. Two 3×3 convolutions replace 25C² weights with 18C² while keeping a 5×5 receptive-field span.
* For sigmoid layers with spectral weight norm at most M, the gradient norm is bounded by `(M/4)^(L-k)` times the output-gradient norm. Residual connections provide an identity gradient path; cancellation can still occur.
* Inverted dropout in linear squared-error regression adds an exact feature-weighted quadratic penalty. With unit second moments it is ridge regularization with `lambda = (1-p)/p`.
* The three-layer dilated example has receptive-field span **12** and effective stride **2**.
* The Gaussian kernel has an infinite-dimensional feature map; no fixed finite-dimensional exact map works on all real inputs.
* L1 soft-margin SVM has `0 <= alpha_i <= C`. The squared-hinge dual has `alpha_i >= 0` and a diagonal kernel correction `I/C`.

The original scan is kept unchanged. The typed explanations independently check arithmetic and expand compressed arguments. In particular, use the layer-by-layer sum **448 + 12,832 + 2,112 = 15,392** for Question 2 rather than relying on the handwritten total.

## Reproduce the numerical checks

The theoretical section uses the following small NumPy program to check its formulas. Training experiments for the separate computational assignment are provided under [computational/](computational/README.md).

```bash
python -m pip install -r requirements.txt
python src/verify_results.py
```

It checks finite-difference gradients for softmax, a two-layer residual block, and 1-D convolution; enumerates dropout masks; checks kernel examples; and verifies a solvable SVM example. The JSON output records the actual errors and values. Original scans are documentary evidence, and the numerical checks support the English derivations.

## Handwritten preview

![Original handwritten page 1: softmax and CNN calculations](images/handwritten/page-01.png)

See the [complete four-page gallery](docs/handwritten-gallery.md) for the remaining pages. All explanatory text in this folder is English; the original documents retain their original language and handwriting.

