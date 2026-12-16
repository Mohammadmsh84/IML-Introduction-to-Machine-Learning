# Complete saved numerical outputs

These are the outputs stored in the submitted notebook (not a new execution). Full precision and all plots are retained in the notebook.

## Notebook cell 56 (zero-based)


```text
Question 1 completed; outputs saved in /mnt/data/HW2_completed/results
```

## Notebook cell 58 (zero-based)


```text
(b) Posterior summaries for D10
```

```text
prior  a_post  b_post  mle       map      mean  variance
0  Beta(1,1)     2.0    10.0  0.1  0.100000  0.166667  0.010684
1  Beta(2,2)     3.0    11.0  0.1  0.166667  0.214286  0.011224
2  Beta(8,2)     9.0    11.0  0.1  0.444444  0.450000  0.011786
```

```text
(b) All-heads boundary comparison
```

```text
prior  a_post  ...  future_tail_map_plugin  future_tail_integrated
0  Beta(1,1)    11.0  ...                0.000000                0.083333
1  Beta(2,2)    12.0  ...                0.083333                0.142857

[2 rows x 8 columns]
```

```text
(c1) Nested-sample posterior table
```

```text
N    H      prior    mle  ...      mean  variance  ci95_low  ci95_high
0    10    1  Beta(1,1)  0.100  ...  0.166667  0.010684  0.022831   0.412780
1    10    1  Beta(2,2)  0.100  ...  0.214286  0.011224  0.050381   0.454471
2    10    1  Beta(8,2)  0.100  ...  0.450000  0.011786  0.244475   0.665002
3   100   27  Beta(1,1)  0.270  ...  0.274510  0.001934  0.192769   0.364624
4   100   27  Beta(2,2)  0.270  ...  0.278846  0.001915  0.197347   0.368400
5   100   27  Beta(8,2)  0.270  ...  0.318182  0.001954  0.234875   0.407751
6  1000  303  Beta(1,1)  0.303  ...  0.303393  0.000211  0.275322   0.332208
7  1000  303  Beta(2,2)  0.303  ...  0.303785  0.000210  0.275730   0.332580
8  1000  303  Beta(8,2)  0.303  ...  0.307921  0.000211  0.279833   0.336729

[9 rows x 9 columns]
```

```text
(c2) Repeated-sampling bias, variance, MSE, and theory
```

```text
N                 estimator  ...  theory_variance  theory_MSE
0   10                       MLE  ...         0.021000    0.021000
1   10  Posterior mean Beta(2,2)  ...         0.010714    0.013980
2   10  Posterior mean Beta(8,2)  ...         0.005250    0.067750
3  100                       MLE  ...         0.002100    0.002100
4  100  Posterior mean Beta(2,2)  ...         0.001942    0.002001
5  100  Posterior mean Beta(8,2)  ...         0.001736    0.003802

[6 rows x 10 columns]
```

```text
(d) Grid approximation errors
```

```text
K      mean  variance  abs_mean_error  abs_variance_error  mass_sum
0    100  0.214286  0.011225    1.963917e-07        4.840754e-08       1.0
1   1000  0.214286  0.011224    1.966222e-11        4.851680e-12       1.0
2  10000  0.214286  0.011224    1.942890e-15        4.874573e-16       1.0
```

```text
(e) Predictive moments
```

```text
posterior_mean  ...                                      simulated_pmf
0        0.214286  ...  [0.1628, 0.24375, 0.22475, 0.1746, 0.102, 0.05...

[1 rows x 14 columns]
```

```text
(f) Model comparison
```

```text
N  ...  log_posterior_probability_m0
0    10  ...                     -2.099347
1  1000  ...                    -76.685752

[2 rows x 6 columns]
```

```text
q1a_nll.png
```

```text
q1c1_posterior_densities.png
```

```text
q1c2_mse.png
```

```text
q1d_grid_density.png
```

```text
q1e_predictive_pmf.png
```

## Notebook cell 61 (zero-based)


```text
Question 2 completed; outputs saved in /mnt/data/HW2_completed/results
```

## Notebook cell 63 (zero-based)


```text
(a) Sample/population moments
```

```text
sample_mean  ... trace_identity_residual
0  [3.009296190439036, 5.57636458272774]  ...                     0.0

[1 rows x 5 columns]
```

```text
(b) Eigen diagnostics
```

```text
eigenvalues  ...  det_U
0  [11.606535516463254, 2.740879111833592]  ...    1.0

[1 rows x 8 columns]
```

```text
(c) Whitening and distance diagnostics
```

```text
whitened_mean  ...  rotated_covariance_residual_I
0  [-1.6264767310758544e-16, -2.3980817331903383e...  ...                   1.674413e-15

[1 rows x 8 columns]
```

```text
(d) Conditioning diagnostics
```

```text
epsilon  ...                                  unregularized_fit
0  1.000000  ...  {'accepted': True, 'residual_I': 1.44773297044...
1  0.010000  ...  {'accepted': True, 'residual_I': 1.63606159207...
2  0.000100  ...  {'accepted': True, 'residual_I': 5.87957588367...
3  0.000001  ...            {'accepted': False, 'residual_I': None}
4  0.000000  ...            {'accepted': False, 'residual_I': None}

[5 rows x 7 columns]
```

```text
(d) Regularization diagnostics
```

```text
epsilon     alpha  ...  covariance_residual_I W_spectral_norm
0  0.000001  0.000001  ...               1.000000      738.836414
1  0.000001  0.001000  ...               1.000000       23.364061
2  0.000001  0.100000  ...               1.004124        2.336406
3  0.000000  0.000001  ...               1.000000      738.836486
4  0.000000  0.001000  ...               1.000000       23.364061
5  0.000000  0.100000  ...               1.004124        2.336406

[6 rows x 7 columns]
```

```text
(e) New-sample diagnostics
```

```text
new_mean  ... population_covariance_residual_I
0  [0.009565847677057008, -0.02063032870633116]  ...                         0.262786

[1 rows x 6 columns]
```

```text
q2b_eigenvectors.png
```

```text
q2b_eigen_coordinates.png
```

```text
q2c_transform_comparison.png
```

```text
q2d_conditioning.png
```

## Notebook cell 66 (zero-based)


```text
Question 3 completed; outputs saved in /mnt/data/HW2_completed/results
```

## Notebook cell 68 (zero-based)


```text
(a) Central-difference derivative checks
```

```text
instance  point  relative_gradient_error  relative_hessian_error
0      d=2   zero             5.913740e-11            1.058342e-10
1      d=2  probe             5.402346e-11            1.056334e-10
2     d=10   zero             1.339544e-10            3.783268e-10
3     d=10  probe             1.268378e-10            3.674427e-10
```

```text
(b) Gradient-descent work counters
```

```text
run  ... linear_solves
0   d=2,rho=0.25  ...             0
1    d=2,rho=0.5  ...             0
2    d=2,rho=0.8  ...             0
3  d=10,rho=0.25  ...             0
4   d=10,rho=0.5  ...             0
5   d=10,rho=0.8  ...             0

[6 rows x 11 columns]
```

```text
(c) Newton work counters
```

```text
instance  ... linear_solves
0      d=2  ...             3
1     d=10  ...             5

[2 rows x 11 columns]
```

```text
(d) Final momentum gaps
```

```text
kappa    beta=0  beta=0.5      beta=0.9
0     1  0.000000   0.00000  5.877510e-14
1   100  0.005378   0.00001  5.681487e-13
```

```text
(d) Plain-GD step stability
```

```text
eta     final_gap
0  0.005  8.205457e-01
1   0.01  2.995888e-01
2  0.021  4.321119e+09
```

```text
(e) Paired SGD summaries
```

```text
kappa    schedule  final_mean_gap  final_std_gap
0     1    constant        0.036357       0.027575
1     1  decreasing        0.004171       0.002788
2   100    constant        1.232955       1.336941
3   100  decreasing        0.319669       0.327056
```

```text
Per-sample/full-gradient mean residual: 2.7056661287843684e-14
q3b_gd_d2.png
```

```text
q3b_gd_d10.png
```

```text
q3c_contours_paths.png
```

```text
q3c_gd_newton_d2.png
```

```text
q3c_gd_newton_d10.png
```

```text
q3d_momentum_k1.png
```

```text
q3d_momentum_k100.png
```

```text
q3d_momentum_trajectories.png
```

```text
q3d_gd_stability.png
```

```text
q3e_sgd_k1.png
```

```text
q3e_sgd_k100.png
```

## Notebook cell 71 (zero-based)


```text
Question 4 completed. All four questions are complete.
Final machine-readable results: /mnt/data/HW2_completed/results/results.json
```

## Notebook cell 73 (zero-based)


```text
(b) Analytical/numerical comparison and KKT residuals
```

```text
c                  analytic_x  ... residual_dual  residual_complementarity
0  0.2                  [0.5, 0.5]  ...          -0.0                       0.0
1  0.5                  [0.5, 0.5]  ...          -0.0                       0.0
2  0.8  [0.8, 0.19999999999999996]  ...           0.0                       0.0

[3 rows x 17 columns]
```

```text
(d) Sensitivity finite-difference checks
```

```text
c  central_difference_Vprime  multiplier_mu  absolute_error
0  0.2                        0.0            0.0    0.000000e+00
1  0.8                        0.6            0.6    5.999645e-13
```

```text
(c) Binding transition
```

```text
c           x  lambda   mu  value
0  0.5  [0.5, 0.5]    -0.5  0.0   0.25
```
