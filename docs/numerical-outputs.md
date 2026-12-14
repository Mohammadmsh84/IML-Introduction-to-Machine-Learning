# Complete saved numerical outputs

These are the outputs stored in the submitted notebook (not a new execution). Full precision and all plots are retained in the notebook.

## Notebook cell 3 (zero-based)


```text
Part C seeds: (1902720545, 3593935475, 3301711330)
Python 3.12.16 | NumPy 2.3.5 | SciPy 1.17.0 | scikit-learn 1.8.0
Full run | CPU | seed 42
```

## Notebook cell 7 (zero-based)


```text
Least-squares and gradient checks passed.
```

## Notebook cell 10 (zero-based)


| Design | Condition number | Step size | Predicted updates | Observed updates | Final relative gap | Final gap | Final gradient norm | Final coefficient distance | Prediction RMSE vs. OLS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Raw x | 1.18 | 0.427 | 4 | 4 | 0.00% | 0 | 2.68e-16 | 4.97e-16 | 6.71e-16 |
| Standardized x | 1 | 0.5 | 4 | 4 | 0.00% | 0 | 1.86e-16 | 0 | 0 |
| 100x | 1.17e+04 | 4.28e-05 | 38916 | >30000 | 2.14% | 0.0771 | 0.393 | 0.393 | 0.393 |
| x + 10 | 9.03e+03 | 0.00487 | 36934 | >30000 | 2.16% | 0.0775 | 0.042 | 3.69 | 0.394 |

## Notebook cell 13 (zero-based)


```text
WLS precision check passed.
```

| Fit | Intercept | Slope | Training RMSE | True-mean RMSE |
| --- | --- | --- | --- | --- |
| OLS | 1.418 | 2.075 | 1.212 | 0.114 |
| WLS | 1.379 | 1.957 | 1.219 | 0.131 |

## Notebook cell 14 (zero-based)


| Method | Mean true-mean RMSE | Wins | Seed 0 true-mean RMSE | Seed 0 training RMSE |
| --- | --- | --- | --- | --- |
| OLS | 0.1711 | 7 | 0.2920 | 1.2203 |
| WLS | 0.1236 | 13 | 0.2080 | 1.2238 |

```text
Ties: 0 | OLS training RMSE no higher in 20 of 20 draws
```

## Notebook cell 17 (zero-based)


```text
1077 training / 360 validation / 360 test images
```

## Notebook cell 19 (zero-based)


| Noise SD | λ | Train RMSE | Val RMSE | Val R² | Slope norm |
| --- | --- | --- | --- | --- | --- |
| 0.0 | 0 | 0.1268 | 1.7319 | -20.202 | 510 |
| 0.0 | 3.16228 | 0.2054 | 0.2492 | 0.561 | 1.94 |
| 0.0 | 10000 | 0.2822 | 0.2789 | 0.450 | 0.00219 |
| 0.15 | 0 | 0.1117 | 0.4525 | -0.448 | 11 |
| 0.15 | 10 | 0.2208 | 0.2564 | 0.535 | 1.16 |
| 0.15 | 10000 | 0.2822 | 0.2789 | 0.450 | 0.00237 |

| Noise SD | Eigenvalues ≤ 1e-12 | Smallest positive eigenvalue | Largest eigenvalue | Val RMSE at smallest positive λ |
| --- | --- | --- | --- | --- |
| 0.0 | 4 | 3.949e-06 | 20.29 | 0.3698 |
| 0.15 | 0 | 0.05978 | 22.25 | 0.4317 |

| Noise SD | λ | Digit 3 hidden-pixel RMSE | Digit 8 hidden-pixel RMSE |
| --- | --- | --- | --- |
| 0.0 | 0 | 0.9210 | 0.2777 |
| 0.0 | 3.16228 | 0.2152 | 0.2352 |
| 0.0 | 10000 | 0.2468 | 0.2611 |
| 0.15 | 0 | 0.3089 | 0.4657 |
| 0.15 | 10 | 0.2028 | 0.2621 |
| 0.15 | 10000 | 0.2468 | 0.2611 |

```text
Selected clean-input penalty: 3.16228
```

## Notebook cell 23 (zero-based)


```text
Shrinkage checks passed.
```

| Penalty | λ | Image RMSE | Zero coefficients |
| --- | --- | --- | --- |
| ridge | 0.02 | 0.1176 | 0.0% |
| ridge | 0.2 | 0.1053 | 0.0% |
| ridge | 0.8 | 0.1103 | 0.0% |
| ridge | 5.0 | 0.1653 | 0.0% |
| lasso | 0.02 | 0.1138 | 5.7% |
| lasso | 0.2 | 0.0830 | 50.6% |
| lasso | 0.8 | 0.1033 | 97.6% |
| lasso | 5.0 | 0.1699 | 99.9% |

```text
Noisy image RMSE 0.1199
```

| Method on clean photo | λ | RMSE |
| --- | --- | --- |
| ridge | 0.0 | 0.0000 |
| ridge | 0.2 | 0.0328 |
| lasso | 0.0 | 0.0000 |
| lasso | 0.2 | 0.0647 |

## Notebook cell 26 (zero-based)


```text
Binary loss, gradient and Hessian checks passed.
```

## Notebook cell 27 (zero-based)


| Features | Solver | Updates | Val NLL | Val accuracy | Stop reason |
| --- | --- | --- | --- | --- | --- |
| raw | gd | 101 | 0.695 | 48.0% | gradient tolerance |
| raw | newton | 2 | 0.695 | 48.0% | gradient tolerance |
| quadratic | gd | 600 | 0.173 | 94.0% | update budget |
| quadratic | newton | 6 | 0.173 | 94.0% | gradient tolerance |

| Setting | Stop reason | Updates | Train accuracy | Train NLL | Slope norm | Gradient norm |
| --- | --- | --- | --- | --- | --- | --- |
| λ=0, tol=0.001 | gradient tolerance | 6 | 100.0% | 0.000745 | 7.202 | 0.000745 |
| λ=0, tol=1e-06 | gradient tolerance | 13 | 100.0% | 6.85e-07 | 14.19 | 6.85e-07 |
| λ=0, tol=1e-09 | gradient tolerance | 29 | 100.0% | 9.37e-10 | 20.79 | 9.37e-10 |
| λ=0.01, tol=1e-09 | gradient tolerance | 6 | 100.0% | 0.0342 | 3.359 | 2.48e-13 |

## Notebook cell 30 (zero-based)


```text
Softmax objective and gradient checks passed.
Softmax stability check passed.
```

## Notebook cell 31 (zero-based)


| λ | Val accuracy | Val NLL | Weight norm | Updates | Gradient norm | Converged |
| --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 94.4% | 0.907 | 373.81 | 39 | 4.2e-07 | True |
| 0.0001 | 95.8% | 0.119 | 29.21 | 269 | 1.5e-05 | True |
| 0.01 | 94.4% | 0.438 | 7.96 | 104 | 4.8e-06 | True |
| 0.1 | 90.3% | 1.271 | 2.85 | 35 | 4.1e-06 | True |

| Run | Updates | Val accuracy | Val NLL | Slope norm | Min train margin | Stop |
| --- | --- | --- | --- | --- | --- | --- |
| 10 updates, λ=1e-4 | 10 | 94.7% | 0.158 | 23.10 | -6.25 | STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT |
| 350-update budget, λ=1e-4 | 269 | 95.8% | 0.119 | 29.21 | 0.356 | CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH |
| Unregularized | 39 | 94.4% | 0.907 | 373.81 | 9.73 | CONVERGENCE: NORM OF PROJECTED GRADIENT <= PGTOL |

```text
Selected clean classifier λ 0.0001
```

## Notebook cell 34 (zero-based)


```text
Noisy validation selection: λ=0.0001, NLL=0.386
```

| Quantity | Before | After |
| --- | --- | --- |
| Val NLL | 0.11887846 | 0.11887846 |
| Squared slope norm | 853.17 | 1257.18 |
| Penalty cost | 0.04266 | 0.06286 |

```text
Maximum probability change 1.33e-15
```

| λ | Noise SD | Validation accuracy | Validation NLL |
| --- | --- | --- | --- |
| 0.0 | 0.0 | 94.4% | 0.907 |
| 0.0 | 0.1 | 93.1% | 1.122 |
| 0.0 | 0.25 | 85.6% | 3.713 |
| 0.0 | 0.4 | 70.0% | 12.014 |
| 0.0001 | 0.0 | 95.8% | 0.119 |
| 0.0001 | 0.1 | 95.6% | 0.147 |
| 0.0001 | 0.25 | 86.9% | 0.386 |
| 0.0001 | 0.4 | 73.9% | 1.024 |
| 0.01 | 0.0 | 94.4% | 0.438 |
| 0.01 | 0.1 | 94.2% | 0.443 |
| 0.01 | 0.25 | 90.3% | 0.507 |
| 0.01 | 0.4 | 81.4% | 0.643 |
| 0.1 | 0.0 | 90.3% | 1.271 |
| 0.1 | 0.1 | 89.2% | 1.267 |
| 0.1 | 0.25 | 87.8% | 1.276 |
| 0.1 | 0.4 | 80.0% | 1.300 |

| Validation condition | Accuracy | NLL |
| --- | --- | --- |
| clean | 95.8% | 0.119 |
| noise | 86.9% | 0.386 |
| center | 79.2% | 0.663 |
| corner | 95.8% | 0.124 |

| Validation item | Pixel (row, column; 1-based) | Contribution to logit 9 − logit 3 |
| --- | --- | --- |
| 257 | (4, 7) | +1.791 |
| 257 | (4, 4) | +1.674 |
| 257 | (3, 6) | +1.277 |

```text
Logit 9 − logit 3 for item 257: -2.064 clean, +5.412 noisy.
```

## Notebook cell 38 (zero-based)


| Seed | Training noise SD | Clean accuracy | Clean NLL | Noisy accuracy | Noisy NLL |
| --- | --- | --- | --- | --- | --- |
| 1902720545 | 0 | 93.33% | 0.4498 | 89.72% | 0.5193 |
| 1902720545 | 0.25 | 91.67% | 0.5141 | 88.33% | 0.5871 |
| 3593935475 | 0 | 94.44% | 0.4576 | 90.00% | 0.5258 |
| 3593935475 | 0.25 | 92.50% | 0.5219 | 87.22% | 0.5862 |
| 3301711330 | 0 | 94.44% | 0.4512 | 90.00% | 0.5196 |
| 3301711330 | 0.25 | 92.22% | 0.5008 | 87.50% | 0.5814 |

| Set | Mean paired ΔNLL | Range of ΔNLL | Across-seed NLL range, SD 0 | Across-seed NLL range, SD 0.25 | Mean paired Δaccuracy |
| --- | --- | --- | --- | --- | --- |
| Clean validation | +0.0594 | +0.0496 to +0.0643 | 0.0077 | 0.0210 | -1.94 pp |
| Noisy validation | +0.0633 | +0.0604 to +0.0678 | 0.0064 | 0.0057 | -2.22 pp |

```text
Examples from seed 1902720545: 4 corrected and 9 regressed out of 360 noisy validation digits.
```

## Notebook cell 42 (zero-based)


| Completion model | Validation RMSE | Test RMSE |
| --- | --- | --- |
| Selected fit (λ=3.16228) | 0.2492 | 0.2488 |
| Mean image | 0.2790 | 0.2802 |

| λ | Test condition | Val accuracy | Test accuracy | Val NLL | Test NLL |
| --- | --- | --- | --- | --- | --- |
| 0.0001 | clean | 95.83% | 95.28% | 0.1189 | 0.1333 |
| 0.0001 | noise | 86.94% | 86.94% | 0.3859 | 0.4077 |
| 0.0001 | center | 79.17% | 76.94% | 0.6630 | 0.6771 |

```text
Most frequent directed confusions, count 3: [[8, 1]] (true, predicted)
```

## Notebook cell 46 (zero-based)


| Prior precision | Posterior slope | Latent mean at x=4 | Latent SD at x=4 | Future SD at x=4 |
| --- | --- | --- | --- | --- |
| 1.0 | 1.593 | 7.195 | 1.030 | 2.206 |
| 100.0 | 0.370 | 0.354 | 0.511 | 2.016 |

```text
Observed x range: [-1.971, 1.902]
```

| Location | x1 | MAP probability | Monte Carlo probability | Absolute difference |
| --- | --- | --- | --- | --- |
| Left edge | -3.000 | 0.0000 | 0.0000 | 0.0000 |
| Near origin | 0.015 | 0.9885 | 0.9756 | 0.0128 |
| Largest difference | 1.040 | 0.0645 | 0.1856 | 0.1211 |
| Right edge | 3.000 | 0.0000 | 0.0050 | 0.0050 |

```text
Posterior checks passed.
```
