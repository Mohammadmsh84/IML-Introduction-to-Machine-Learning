# Complete saved numerical outputs

These are the outputs stored in the submitted notebook (not a new execution). Full precision and all plots are retained in the notebook.

## Notebook cell 3 (zero-based)


```text
SEED = 1782470948027971129
{'dims': [2, 5, 10, 50, 1000, 10000], 'rho_list': [0.0, 0.5, 0.9, 0.99, 0.999]}
```

## Notebook cell 9 (zero-based)


```text
mean 0.004 (0)  var 1.002 (1)
P(|z|<1)=0.6825 (0.6827)  <2 0.9540 (0.9545)  <3 0.9972 (0.9973)
```

## Notebook cell 12 (zero-based)


```text
fitted log-log slope = -0.551  (theory: about -0.5)
```

## Notebook cell 15 (zero-based)


```text
E[Z^2] = 0.9995 (1)   Var(Z^2) = 1.9962 (2)
E[Z^4] = 2.9952 (3)   Var(Z^4) = 95.0846 (96)
```

## Notebook cell 22 (zero-based)


```text
OK, rejected: S is not numerically positive definite at pivot 1
OK, rejected: S is not numerically positive definite at pivot 1
OK, rejected: S is not symmetric within rounding tolerance
ill-conditioned test:
  reconstruction rel. error = 1.41e-16
```

## Notebook cell 25 (zero-based)


```text
sample_mvn_chol mean/covariance test passed
```

## Notebook cell 28 (zero-based)


```text
empirical cov rank: 2 (expect 2)
max |emp cov - S| = 1.24e-02
max violation of nullspace constraint = 2.193e-07
genuinely negative spectrum rejected
```

## Notebook cell 33 (zero-based)


```text
- rho = 0.0  cond(S) = 1  lambda_min = 1
  Cholesky L = [[1.0, 0.0], [0.0, 1.0]]
  chol: max |emp cov - S| = 4.17e-03
  eig: max |emp cov - S| = 2.35e-03
- rho = 0.5  cond(S) = 3  lambda_min = 0.5
  Cholesky L = [[1.0, 0.0], [0.5, 0.866]]
  chol: max |emp cov - S| = 5.40e-03
  eig: max |emp cov - S| = 6.10e-03
- rho = 0.9  cond(S) = 19  lambda_min = 0.1
  Cholesky L = [[1.0, 0.0], [0.9, 0.4359]]
  chol: max |emp cov - S| = 2.61e-03
  eig: max |emp cov - S| = 3.86e-03
- rho = 0.99  cond(S) = 199  lambda_min = 0.01
  Cholesky L = [[1.0, 0.0], [0.99, 0.1411]]
  chol: max |emp cov - S| = 3.99e-03
  eig: max |emp cov - S| = 3.55e-04
- rho = 0.999  cond(S) = 1999  lambda_min = 0.001
  Cholesky L = [[1.0, 0.0], [0.999, 0.0447]]
  chol: max |emp cov - S| = 3.59e-03
  eig: max |emp cov - S| = 4.33e-04
```

```text
rho=1 cholesky: S is not numerically positive definite at pivot 1
```

## Notebook cell 37 (zero-based)


```text
eigenvalue range: [1.000e-04, 1.000]  cond = 1.000e+04
max |Q.T Q - I| = 6.66e-16
```

## Notebook cell 44 (zero-based)


```text
isotropic cases OK
mvn_logpdf(0) = 1520.9634637718377  (finite; naive det-based code would give inf)
single-point and ill-conditioned log-spectrum checks OK
```

## Notebook cell 47 (zero-based)


```text
p(0) first underflows to 0.0 at d = 811
log p(0) at that d = -745.259150 (finite)
log smallest subnormal = -744.440072; log half of it = -745.133219
```

## Notebook cell 51 (zero-based)


```text
d=1, r=1: 0.68269 (0.68269 = 2*Phi(1)-1)
d=2, r=1: 0.39347 (0.39347 = 1 - e^{-1/2})
d=3, r=1: 0.19875 (0.19875)
MC cross-check passed for all (d, r)
```

## Notebook cell 53 (zero-based)


```text
r*(d)/sqrt(d) at d=100: 0.9966650853520373
```

## Notebook cell 59 (zero-based)


```text
OK: noncentral |B|=1 and empty-B checks match the formulas
```

## Notebook cell 62 (zero-based)


```text
|B|=1 eps=0.50 acceptance=6.998e-01 kept=1399658 mean_err=0.0006846 cov_err=0.03465 local approx=8.270e-01
|B|=1 eps=0.20 acceptance=3.215e-01 kept=643092 mean_err=0.001584 cov_err=0.006265 local approx=3.308e-01
|B|=1 eps=0.10 acceptance=1.646e-01 kept=329294 mean_err=0.002296 cov_err=0.003595 local approx=1.654e-01
|B|=1 eps=0.05 acceptance=8.233e-02 kept=164655 mean_err=0.003289 cov_err=0.003593 local approx=8.270e-02
|B|=2 eps=0.50 acceptance=4.295e-01 kept=859046 mean_err=0.0008817 cov_err=0.05411 local approx=5.810e-01
|B|=2 eps=0.20 acceptance=8.815e-02 kept=176290 mean_err=0.001688 cov_err=0.01399 local approx=9.297e-02
|B|=2 eps=0.10 acceptance=2.296e-02 kept=45920 mean_err=0.004904 cov_err=0.006257 local approx=2.324e-02
|B|=2 eps=0.05 acceptance=5.806e-03 kept=11612 mean_err=0.004269 cov_err=0.004925 local approx=5.810e-03
|B|=3 eps=0.50 acceptance=2.815e-01 kept=562968 mean_err=0.001341 cov_err=0.04242 local approx=4.399e-01
|B|=3 eps=0.20 acceptance=2.610e-02 kept=52202 mean_err=0.003278 cov_err=0.00666 local approx=2.816e-02
|B|=3 eps=0.10 acceptance=3.403e-03 kept=6806 mean_err=0.00371 cov_err=0.01886 local approx=3.519e-03
|B|=3 eps=0.05 acceptance=4.275e-04 kept=855 mean_err=0.01598 cov_err=0.03255 local approx=4.399e-04
|B|=5 eps=0.50 acceptance=8.293e-02 kept=165858 mean_err=0.0008073 cov_err=0.02698 local approx=1.741e-01
|B|=5 eps=0.20 acceptance=1.584e-03 kept=3167 mean_err=0.01086 cov_err=0.01042 local approx=1.783e-03
|B|=5 eps=0.10 acceptance=5.400e-05 kept=108 mean_err=0.02792 cov_err=0.08756 local approx=5.571e-05
|B|=5 eps=0.05 acceptance=2.000e-06 kept=4 mean_err=0.2435 cov_err=0.1552 local approx=1.741e-06
```

## Notebook cell 66 (zero-based)


```text
Equal joint budget: 200000 draws
pathwise: acceptance=1 mean_err=0.001778 cov_err=0.001306
slab eps=0.50: acceptance=0.4435 kept=88709 mean_err=0.0031 cov_err=0.03919
slab eps=0.20: acceptance=0.09065 kept=18129 mean_err=0.004851 cov_err=0.009505
slab eps=0.10: acceptance=0.02361 kept=4722 mean_err=0.01209 cov_err=0.02053
slab eps=0.05: acceptance=0.00607 kept=1214 mean_err=0.02383 cov_err=0.03162
```

## Notebook cell 72 (zero-based)


```text
| eps | Var(difference slab) -> 0.5 | Var(ratio slab) -> 1 | kept A / B |
| 0.50 | 0.52012 | 1.11600 | 1105914 / 661553 |
| 0.20 | 0.50330 | 1.01903 | 450561 / 256963 |
| 0.10 | 0.49983 | 1.00484 | 226313 / 127744 |
| 0.05 | 0.50040 | 1.00169 | 112942 / 63750 |
```

## Notebook cell 77 (zero-based)


```text
max |emp Cov(Y) - A S A^T| = 1.20e-03
Var(1^T X):  theory 1.390 | simulation 1.391 | sum-of-all-entries 1.390
=> variances add only when the covariances vanish; here S has off-diagonal mass.
```

## Notebook cell 80 (zero-based)


```text
Cov(Z) = [[0.999503, -0.000681], [-0.000681, 1.01095]] (expect ~ I)
round-trip max err = 2.22e-16
O = L^{-1} Q lam^{1/2};  O O^T - I max err = 3.33e-16  (O is orthogonal => rotation)
```

```text
Cholesky and symmetric whitenings differ by an orthogonal transform: verified
```

## Notebook cell 83 (zero-based)


```text
c* = 1.5382   Cov(c*) = -2.22e-16
corr(X, Y)  = 0.0001  (0)
E[X^2 Y^2]  = 3.007  (E[X^2]E[Y^2] = 1)  -> dependent
P(X + Y = 0) = 0.876  -> the sum has an ATOM, so (X,Y) is not jointly Gaussian
```

## Notebook cell 89 (zero-based)


```text
d=    2 mean radius=1.25202 radial sd=0.65564
d=    5 mean radius=2.13151 radial sd=0.68699
d=   10 mean radius=3.07375 radial sd=0.69720
d=   50 mean radius=7.04394 radial sd=0.70501
d= 1000 mean radius=31.61731 radial sd=0.71011
d=10000 mean radius=99.99085 radial sd=0.70926
```

## Notebook cell 92 (zero-based)


```text
 d | mean log-density gap (d/2) | sd (sqrt(d/2)) | P(||X||<=sqrt(d)/2)
    2 | 0.9902 (1.0) | 0.9751 (1.0000) | 2.2120e-01
    5 | 2.5078 (2.5) | 1.6001 (1.5811) | 6.0008e-02
   10 | 4.9852 (5.0) | 2.2304 (2.2361) | 9.1243e-03
   50 | 24.9835 (25.0) | 5.0209 (5.0000) | 1.2879e-08
 1000 | 500.0223 (500.0) | 22.3100 (22.3607) | 1.6082e-140
10000 | 5001.0124 (5000.0) | 70.9401 (70.7107) | 0.0000e+00 [float64 underflow]
```

## Notebook cell 95 (zero-based)


```text
d=    2 E[cos]=+0.0120 sd[cos]=0.7051 (theory 0.7071)
         relative nearest/farthest spread = 351.30873
d=    5 E[cos]=+0.0111 sd[cos]=0.4443 (theory 0.4472)
         relative nearest/farthest spread = 8.22163
d=   10 E[cos]=+0.0009 sd[cos]=0.3132 (theory 0.3162)
         relative nearest/farthest spread = 3.29712
d=   50 E[cos]=+0.0013 sd[cos]=0.1423 (theory 0.1414)
         relative nearest/farthest spread = 0.65573
d= 1000 E[cos]=+0.0001 sd[cos]=0.0320 (theory 0.0316)
         relative nearest/farthest spread = 0.13860
d=10000 E[cos]=-0.0001 sd[cos]=0.0099 (theory 0.0100)
         relative nearest/farthest spread = 0.03626
```

## Notebook cell 98 (zero-based)


```text
unit-ball volume max at d = 5, V = 5.2638 (V_5 = 8pi^2/15 = 5.2638)
```

```text
  d |  exact V_d/2^d   |  MC estimate (n=1e6)
   2 |     7.854e-01      |   0.784847   (784847 hits)
   5 |     1.645e-01      |   0.164422   (164422 hits)
  10 |     2.490e-03      |   0.002527   (2527 hits)
  12 |     3.260e-04      |   0.000310   (310 hits)
  15 |     1.164e-05      |   0.000013   (13 hits)
  20 |     2.461e-08      |   0.000000   (0 hits)
exact at d=20: 2.461e-08
99% of the volume lies in the outer 1% shell for d = 459  [1-(1-eps)^d >= 0.99]
  shell fraction 1-(1-0.01)^10 = 0.0956
  shell fraction 1-(1-0.01)^100 = 0.6340
  shell fraction 1-(1-0.01)^1000 = 1.0000
```

## Notebook cell 102 (zero-based)


```text
rejection acceptance rate (exact V_d / 2^d) and time per accepted sample:
 d= 1  acc=1.000e+00 (exact 1.000e+00)  time/accepted = 5.69e-08 s
 d= 2  acc=7.797e-01 (exact 7.854e-01)  time/accepted = 6.26e-08 s
 d= 5  acc=1.702e-01 (exact 1.645e-01)  time/accepted = 3.70e-07 s
 d= 8  acc=1.550e-02 (exact 1.585e-02)  time/accepted = 5.10e-06 s
 d=12  acc=3.262e-04 (exact 3.260e-04)  time/accepted = 1.95e-04 s
 d=15  acc=1.189e-05 (exact 1.164e-05)  time/accepted = 5.75e-03 s
d=2: Cov(directions)~I/d err 1.51e-03 ; CDF check P(R<=0.5)=0.2517 (0.5^d=0.2500)
d=10: Cov(directions)~I/d err 8.22e-04 ; CDF check P(R<=0.5)=0.0010 (0.5^d=0.0010)
```

## Notebook cell 105 (zero-based)


```text
r(9)=2; protrusion starts at d=10
Full-sphere/cube volume first exceeds 1 at integer d=1206
```

## Notebook cell 109 (zero-based)


```text
d= 30: expected draws for 100 accepted = 1.074e+11
d= 50: expected draws for 100 accepted = 1.126e+17
d=100: expected draws for 100 accepted = 1.268e+32
rejection d=3: 1000/7951 = 0.1258 (exact 0.125)
exact half-normal sampler: acceptance=1 by construction; E|Z|=sqrt(2/pi)
```

## Notebook cell 112 (zero-based)


```text
t | estimate | exact | relative error | expected hits
1 | 1.597200e-01 | 1.586553e-01 | 0.0067 | 15865.5254
2 | 2.277000e-02 | 2.275013e-02 | 0.0009 | 2275.0132
3 | 1.350000e-03 | 1.349898e-03 | 0.0001 | 134.9898
4 | 5.000000e-05 | 3.167124e-05 | 0.5787 | 3.1671
5 | 0.000000e+00 | 2.866516e-07 | 1.0000 | 0.0287
Zero estimates occurred at: [5]
t=5: one expected hit needs 3.489e+06 draws
t=5: 95% probability of >=1 hit needs 1.045e+07 draws
t=5: 10% relative standard error needs 3.489e+08 draws
```

## Notebook cell 116 (zero-based)


```text
t | IS estimate | exact | relative error
1 | 1.583782e-01 | 1.586553e-01 | 0.0017
2 | 2.286537e-02 | 2.275013e-02 | 0.0051
3 | 1.363734e-03 | 1.349898e-03 | 0.0102
4 | 3.158444e-05 | 3.167124e-05 | 0.0027
5 | 2.871323e-07 | 2.866516e-07 | 0.0017
6 | 9.971273e-10 | 9.865876e-10 | 0.0107
The projected-score distribution and relative variance do not depend on d.
```

## Notebook cell 120 (zero-based)


```text
delta=0.1: predicted first d=461; first measured grid point <1%: none up to 200
delta=0.2: predicted first d=116; first measured grid point <1%: 200
delta=0.3: predicted first d=52; first measured grid point <1%: 76
```

## Notebook cell 123 (zero-based)


```text
exact P(chi2_100 > 156.56854) = 2.59196681e-04
s=1.01 estimate=2.43676483e-04 relative error=0.0599
s=1.05 estimate=2.63352475e-04 relative error=0.0160
s=1.10 estimate=2.57586641e-04 relative error=0.0062
s=1.20 estimate=2.60205192e-04 relative error=0.0039
s=1.25 estimate=2.58845101e-04 relative error=0.0014
s=1.30 estimate=2.59127300e-04 relative error=0.0003
boundary-matching scale sqrt(thr/d) = 1.25127
```

## Notebook cell 129 (zero-based)


```text
n=100000: min=0.939427 max=1.063297 reference=(0.937754, 1.064246)
n=  1000: min=0.485017 max=1.694293 reference=(0.467544, 1.732456)
n=   300: min=0.207307 max=2.500238 reference=(0.178633, 2.488034)
n=   100: min=0.000014 max=3.686728 reference=(0.000000, 4.000000)
```

## Notebook cell 134 (zero-based)


```text
ML:  [0.54 0.26 0.11 0.07 0.02 0.  ]
MAP: [0.53153153 0.25225225 0.10810811 0.07207207 0.02702703 0.00900901]
```

## Notebook cell 137 (zero-based)


```text
network  ML=0.540000 MAP=0.531532 posterior-predictive=0.512821
storage  ML=0.260000 MAP=0.252252 posterior-predictive=0.247863
memory   ML=0.110000 MAP=0.108108 posterior-predictive=0.111111
cpu      ML=0.070000 MAP=0.072072 posterior-predictive=0.076923
power    ML=0.020000 MAP=0.027027 posterior-predictive=0.034188
other    ML=0.000000 MAP=0.009009 posterior-predictive=0.017094
```

## Notebook cell 140 (zero-based)


```text
ML                   total NLL=inf per incident=inf multinomial-count NLL=inf
MAP                  total NLL=39.704313 per incident=1.470530 multinomial-count NLL=7.530351
posterior predictive total NLL=39.141803 per incident=1.449696 multinomial-count NLL=6.967841
common log multinomial coefficient = 32.173962
```

## Notebook cell 145 (zero-based)


```text
Minimum-risk coefficients: [-0.48539201  3.125      -1.87223703]
Minimum-risk boundaries: [0.66853734 5.7695579 ]
```

## Notebook cell 148 (zero-based)


```text
MAP coefficients: [-0.48539201  3.125      -3.25853139]
MAP boundaries: [1.30879312 5.12930211]
Minimum-risk boundaries: [0.66853734 5.7695579 ]
```

## Notebook cell 150 (zero-based)


```text
rule | MC error | MC cost | exact error | exact cost | cost MC SE
minimum risk | 0.213680 | 0.264080 | 0.214104 | 0.264529 | 0.001407
MAP          | 0.168570 | 0.369705 | 0.169883 | 0.373412 | 0.002278
```
