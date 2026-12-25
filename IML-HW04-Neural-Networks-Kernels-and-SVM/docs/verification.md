# Numerical verification

[Back to assignment](../README.md)

All checks below were executed with NumPy using the fixed seed in the supplied script. These checks complement the algebraic proofs; a finite sample does not prove a general theorem.

| Check | Result |
| --- | --- |
| softmax gradient error | 1.952977779495768e-10 |
| softmax shift error | 3.5793590313915047e-13 |
| softmax large logits finite | True |
| cnn parameter counts | [448, 0, 12832, 2112] |
| cnn total parameters | 15392 |
| residual input gradient error | 5.560318871999925e-11 |
| residual w1 gradient error | 9.009913648494461e-11 |
| residual w2 gradient error | 3.3538283261691504e-11 |
| dropout exact expectation error | 4.440892098500626e-16 |
| dropout scale invariance error | 0.0 |
| relu expected output | 0.5 |
| convolution weight gradient error | 2.6160629218452414e-10 |
| convolution input gradient error | 3.659001990286015e-10 |
| convolution bias gradient error | 5.830347316049256e-11 |
| average pool gradient error | 3.350669741664092e-11 |
| max pool gradient error | 3.5382141660988964e-11 |
| receptive field span | 12 |
| effective stride | 2 |
| rbf 50 feature approximation error | 1.1102230246251565e-16 |
| rbf example minimum eigenvalue | 0.06758853199794715 |
| max kernel counterexample quadratic form | -2.0 |
| svm C 0.2 norm identity error | 0.0 |
| svm C 0.2 duality gap | 0.0 |
| svm C 2 norm identity error | 0.0 |
| svm C 2 duality gap | 0.0 |
| squared hinge duality gap | 0.0 |
| status | passed |

Finite-difference and algebraic equality checks must be below 1e-6 to pass. The largest observed finite-difference error was below 4e-10. Dropout is checked by exact enumeration of masks rather than Monte Carlo sampling. The SVM checks use an analytically solvable two-point dataset for both small and large C; they do not depend on a numerical optimizer.

[Machine-readable results](../verification-results.json) · [Executable checks](../src/verify_results.py)
