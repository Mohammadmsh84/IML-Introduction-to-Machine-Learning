# Introduction to Machine Learning — Homework 03
## Linear and Logistic Regression, Regularization, and Robustness

This assignment studies regression and classification through synthetic sensor measurements, 8 × 8 handwritten digits, and a photograph denoising experiment. It examines numerical conditioning, regularization, optimization, probabilistic classification, robustness, and Bayesian uncertainty.

**Course:** Introduction to Machine Learning · Department of Electrical Engineering · Sharif University of Technology · Fall 2026.

## Contents

- [Completed notebook (all code, derivations and saved outputs)](notebooks/completed.ipynb)
- [Assignment notebook template](notebooks/assignment_template.ipynb)
- [Complete numerical output transcript](docs/numerical-outputs.md)
- [Python source export](src/solution.py)
- [Theoretical assignment and submitted solution](docs/theoretical-work.md)
- [Original theory problem set](reports/theory-assignment.pdf)
- [Original theory solution](reports/theory-solution.pdf)

## Key results

| Verification | Saved result |
|---|---:|
| Mean latent-line RMSE: OLS / WLS (20 draws) | 0.1711 / 0.1236 |
| Clean digit-completion validation RMSE: OLS / selected ridge | 1.7319 / 0.2492 |
| Photo RMSE: noisy / ridge λ=0.2 / Lasso λ=0.2 | 0.1199 / 0.1053 / 0.0830 |
| Ring validation accuracy: raw / quadratic features | 48.0% / 94.0% |
| Clean digit validation NLL, λ=0.0001 | 0.119 |
| Noisy digit validation NLL, λ=0.0001, SD=0.25 | 0.386 |
| Held-out completion RMSE: selected ridge / mean image | 0.2488 / 0.2802 |
| Held-out clean / noisy / center-masked accuracy | 95.28% / 86.94% / 76.94% |

## Experimental methods and results


### A — Linear regression

#### A1 — Baseline linear regression

![Synthetic heteroskedastic sensor measurements with one-standard-deviation error bars and the true mean line.](results/cell-008-figure-01.png)

*Synthetic heteroskedastic sensor measurements with one-standard-deviation error bars and the true mean line.*


**Prediction and step size**

I use `GD_FACTOR = 0.5`, so each step size is $\eta=0.5/\mu_{\max}$ for $H=X^TX/N$. Let $(\mu_i,v_i)$ be its eigenpairs and $a_i=v_i^Tw_{\mathrm{OLS}}$. Starting from zero gives $v_i^T(w_t-w_{\mathrm{OLS}})=-(1-\eta\mu_i)^ta_i$. The predicted relative objective gap is

$$
\frac{J(w_t)-J(w_{\mathrm{OLS}})}{J(0)-J(w_{\mathrm{OLS}})}
=\frac{\sum_i\mu_i a_i^2(1-\eta\mu_i)^{2t}}{\sum_i\mu_i a_i^2}.
$$

The first crossing of 0.01 is predicted at 4 updates for both raw and standardized $x$, 38,916 for $100x$, and 36,934 for $x+10$. The last two predictions exceed the 30,000-update budget.

#### A1 — Gradient descent and feature scaling

![Convergence diagnostics for raw, scaled, shifted and standardized feature coordinate systems.](results/cell-010-figure-01.png)

*Convergence diagnostics for raw, scaled, shifted and standardized feature coordinate systems.*


**1. Weighted ridge normal equations**

With $P=\operatorname{diag}(0,1,\ldots,1)$, the gradient with respect to $W$ is $2X^TD_q(XW-Y)+2\lambda PW$. Setting it to zero gives

$$
(X^TD_qX+\lambda P)W=X^TD_qY.
$$

For $\lambda=0$, a rank-deficient design gives a singular Gram matrix. Even with full rank, forming the Gram matrix squares the 2-norm condition number of $D_q^{1/2}X$, and explicitly inverting it can amplify rounding errors. In the augmented least-squares system, the extra rows are $\sqrt{\lambda}\,I_{1:,:}$ with zero responses. This leaves the intercept unpenalized and lets `lstsq` handle dependent columns and multiple outputs.

**2. Convergence in the four coordinate systems**

The raw and standardized designs hit the target in four updates and finish at the OLS predictions to numerical precision. After 30,000 updates, $100x$ and $x+10$ retain 2.14% and 2.16% of their initial gaps. Their final absolute gaps are 0.0771 and 0.0775. The corresponding gradient norms are 0.393 and 0.042, and their distances to OLS in coefficient space are 0.393 and 3.69. Both prediction RMSEs relative to OLS are about 0.394.

All four designs span the same prediction space. The shift $x+10$ makes its slope column nearly parallel to the intercept column, and $100x$ puts the two columns on very different scales. If $e=w_t-w_{\mathrm{OLS}}$ lies along an eigenvector with eigenvalue $\mu$, the gradient magnitude is $\mu\lVert e\rVert$ and the prediction RMSE is $\sqrt{\mu}\lVert e\rVert$. Small curvature explains the comparatively small gradient for $x+10$ even though its predictions still differ from OLS. The coefficient distances use the units of their own design, so the prediction RMSE is the common comparison.

#### A2 — Weighted least squares

![Heteroskedastic measurements, fitted lines and weighted-versus-ordinary residual comparison.](results/cell-013-figure-01.png)

*Heteroskedastic measurements, fitted lines and weighted-versus-ordinary residual comparison.*


#### A2 — Repeated-sampling WLS experiment

![True-mean recovery error across twenty paired simulated draws.](results/cell-014-figure-01.png)

*True-mean recovery error across twenty paired simulated draws.*


**3. Correct observation weights**

Independent Gaussian errors with standard deviations $\sigma_i$ give squared-residual weights $q_i=1/\sigma_i^2$. The responses 0 and 10 receive weights 1 and 0.01, respectively. Their fitted intercept is $(0+0.01\cdot10)/(1+0.01)=10/101\approx0.0990$, close to the more precise first measurement.

**4. Training error and recovery of the true mean**

I expected OLS to minimize ordinary training RMSE and WLS to estimate the true mean more accurately on average. Across seeds 0–19 the mean true-mean RMSE was **0.1711 for OLS** and **0.1236 for WLS**, with 7 and 13 wins and no ties. OLS had the smaller training RMSE in all 20 draws. In the first sweep draw, seed 0, training RMSE slightly favored OLS (1.2203 versus 1.2238), while true-mean RMSE favored WLS (0.2080 versus 0.2920). The introductory sensor draw is an example of a WLS loss (0.131 versus 0.114 for OLS).

The plot shows the lines crossing across seeds. OLS fits the observed noisy responses under uniform weighting. WLS gives greater leverage to measurements with smaller known variance, improving the average recovery of the latent line here. The comparison uses 20 simulated draws at one set of inputs with the true variances supplied to WLS.

#### A3 — Digit dataset

![Representative images from the ten handwritten-digit classes.](results/cell-017-figure-01.png)

*Representative images from the ten handwritten-digit classes.*


**5. Prediction**

Adding independent noise should give energy to pixel directions with little or no clean variation, raising the smallest centered Gram eigenvalues. This can stabilize OLS on this small training set. I still expect the best noisy-input fit to have higher validation RMSE than the best clean-input fit, since the four visible rows contain less reliable information about the missing pixels. Moderate ridge should help both fits and very large ridge should make their outputs approach the same training mean image.

#### A3 — Digit completion and ridge

![Centered Gram spectra and validation RMSE curves for clean and noisy inputs.](results/cell-019-figure-01.png)

*Centered Gram spectra and validation RMSE curves for clean and noisy inputs.*


![Clean-input completion without regularization (λ=0): original, observed half, prediction and hidden-pixel error.](results/cell-019-figure-02.png)

*Clean-input completion without regularization (λ=0): original, observed half, prediction and hidden-pixel error.*


![Clean-input completion with validation-selected ridge (λ=3.16228).](results/cell-019-figure-03.png)

*Clean-input completion with validation-selected ridge (λ=3.16228).*


![Clean-input completion with large ridge (λ=10000), approaching the mean image.](results/cell-019-figure-04.png)

*Clean-input completion with large ridge (λ=10000), approaching the mean image.*


![Noisy-input completion (SD=0.15) without regularization (λ=0).](results/cell-019-figure-05.png)

*Noisy-input completion (SD=0.15) without regularization (λ=0).*


![Noisy-input completion (SD=0.15) with validation-selected ridge (λ=10).](results/cell-019-figure-06.png)

*Noisy-input completion (SD=0.15) with validation-selected ridge (λ=10).*


![Noisy-input completion (SD=0.15) with large ridge (λ=10000).](results/cell-019-figure-07.png)

*Noisy-input completion (SD=0.15) with large ridge (λ=10000).*


**5. Spectra, validation curves and reconstructions**

The clean centered Gram matrix has four eigenvalues below $10^{-12}$, and its smallest positive eigenvalue is $3.95\times10^{-6}$. At noise SD 0.15 all 32 eigenvalues exceed that threshold, with minimum 0.0598. The largest eigenvalues are 20.29 and 22.25, respectively. Clean OLS amplifies variation along the very weak positive directions, giving validation RMSE 1.7319. The noisy design is better conditioned and its OLS RMSE is 0.4525. The interior ridge minima are **0.2492 at $\lambda=3.1623$** for clean inputs and **0.2564 at $\lambda=10$** for noisy inputs.

For a centered design, ridge multiplies the OLS coefficient along a positive-eigenvalue direction by $\mu/(\mu+\lambda)$. Near the noisy minimum the RMSE changes only from 0.2575 to 0.2564 between $\lambda=3.1623$ and 10. Several weak directions have already been suppressed, and shrinking stronger directions trades lower estimation variance for more bias. Above $\lambda=1000$, even the largest eigenvalues are small relative to $\lambda$. Both curves flatten near 0.279 as almost all slope contributions vanish and the predictions approach the average bottom half of the training images.

For the same validation **3** and **8**, clean ridge lowers the hidden-pixel RMSEs from 0.9210 and 0.2777 to 0.2152 and 0.2352. It suppresses the bright false stroke in the bottom of the OLS **3**, while the lower loop of the **8** remains blurred. Noisy ridge lowers the corresponding errors from 0.3089 and 0.4657 to 0.2028 and 0.2621. At $\lambda=10^4$, the two lower-half predictions look nearly identical across these digits. The minimum and the example reconstructions depend on a single 40-image training subset and one noise realization.

#### A4 — Photograph denoising input

![Original downsampled image, grayscale reference and noisy observation.](results/cell-022-figure-01.png)

*Original downsampled image, grayscale reference and noisy observation.*


#### A4 — Ridge versus Lasso DCT shrinkage

![Reconstructed images across four penalty strengths and both shrinkage rules.](results/cell-023-figure-01.png)

*Reconstructed images across four penalty strengths and both shrinkage rules.*


**6. Ridge and lasso in the cosine basis**

Orthonormality gives $\lVert y-Qw\rVert^2=\lVert z-w\rVert^2$. For each AC coefficient, differentiating $(z_j-w_j)^2+\lambda w_j^2$ yields $2(w_j-z_j)+2\lambda w_j=0$. Thus $w_j=z_j/(1+\lambda)$. For lasso, $0\in2(w_j-z_j)+\lambda\partial|w_j|$. A positive solution subtracts $\lambda/2$ from $z_j$, a negative solution adds $\lambda/2$, and the zero solution applies for $|z_j|\le\lambda/2$. Together these cases give

$$
w_j=\operatorname{sign}(z_j)\max\{|z_j|-\lambda/2,0\}.
$$

Both methods keep $w_{00}=z_{00}$, preserving the mean brightness before display clipping. At $\lambda=0.2$ on the noisy photo, lasso sets 50.6% of the coefficients to zero and reaches RMSE **0.0830** versus **0.1053** for ridge. Its background has less speckle and the ring around the center of the flower is still visible. At $\lambda=5$, lasso nearly erases that ring and has higher RMSE than ridge (0.1699 versus 0.1653). The clean-photo check also favors ridge at $\lambda=0.2$ (0.0328 versus 0.0647), and both methods reconstruct the clean photo to numerical precision at $\lambda=0$.

### B — Logistic regression

#### B1 — Binary logistic regression

![Raw and quadratic ring decision surfaces and optimizer convergence.](results/cell-027-figure-01.png)

*Raw and quadratic ring decision surfaces and optimizer convergence.*


![Separable-data loss and coefficient norms under decreasing tolerance and regularization.](results/cell-027-figure-02.png)

*Separable-data loss and coefficient norms under decreasing tolerance and regularization.*


**7. Binary logistic curvature and the ring boundaries**

Let $p=\operatorname{sigmoid}(Xw)$ and $P=\operatorname{diag}(0,1,\ldots,1)$. The gradient is $X^T(p-y)/N+\lambda Pw$. Since $dp_i/d(x_i^Tw)=p_i(1-p_i)$, the Hessian is

$$
H=\frac{1}{N}X^T\operatorname{diag}\bigl(p_i(1-p_i)\bigr)X+\lambda P.
$$

At finite weights, each exact $p_i(1-p_i)$ is positive. For $\lambda=0$, $v^THv>0$ for every nonzero $v$ exactly when $X$ has full column rank. The raw features give a straight boundary that cuts across both rings. Quadratic features include $x_1^2$ and $x_2^2$, which can encode the radius, and the fitted 0.5 contour encloses the inner ring. Newton's validation accuracy rises from 48.0% to 94.0%, with NLL dropping from 0.695 to 0.173. The noisy rings still overlap around the contour.

**8. Tighter tolerances on separable rings**

I expected the unregularized slope to keep increasing as the tolerance tightened, since scaling a separating direction keeps the labels correct and makes the probabilities more extreme. At tolerances $10^{-3}$, $10^{-6}$ and $10^{-9}$, the slope norms are 7.202, 14.19 and 20.79. Training NLL drops from $7.45\times10^{-4}$ to $6.85\times10^{-7}$ and $9.37\times10^{-10}$. Accuracy is 100% in all three runs. Newton stops by gradient tolerance after 6, 13 and 29 updates, respectively. With $\lambda=0.01$ and tolerance $10^{-9}$, the slope norm is 3.359 and training NLL is 0.0342, with 100% accuracy and a gradient-tolerance stop after six updates.

Along a separator, every signed margin can grow without bound. The unregularized NLL and its gradient approach zero, while a finite logit gives strictly positive NLL. A finite iterate can therefore satisfy a numerical tolerance even though the likelihood has no finite maximizer. In the regularized curve the quadratic cost grows along this direction and gives a finite optimum. The experiment deliberately uses noiseless rings with two distinct radial levels, so its perfect separation is stronger than in the noisy example.

#### B2 — Multiclass softmax

![Penalized training objective over L-BFGS updates and validation NLL across regularization levels.](results/cell-031-figure-01.png)

*Penalized training objective over L-BFGS updates and validation NLL across regularization levels.*


![Class coefficient images for three penalties after removing shared components.](results/cell-031-figure-02.png)

*Class coefficient images for three penalties after removing shared components.*


**9. Stable softmax and shared weights**

For each row, subtract its largest logit before exponentiation. The numerator and denominator of each softmax probability acquire the same factor $e^{-\max_j z_j}$, and at least one exponent is 1. The check with row shifts of $+1000$ and $-1000$ passes. Adding a vector $a$ to every column of $W$ shifts all logits in sample $i$ by $x_i^Ta$, so the probabilities stay the same. In the shared-weight check the largest change is $1.33\times10^{-15}$ and validation NLL stays at 0.11887846, while the penalty increases from 0.04266 to 0.06286.

For completeness, if $T$ is the one-hot target matrix and $S$ contains the probabilities, the mean softmax objective has gradient $X^T(S-T)/N+\lambda P W$. Without the penalty any common vector is ambiguous. With $\lambda>0$, centering the slope vectors across classes minimizes their norm for fixed logit differences. A common shift of all intercepts is still free because $P$ has a zero in its intercept entry.

**10. Optimizer budget and the penalty**

I expected further updates at $\lambda=10^{-4}$ to improve the 10-update fit and the unregularized run to have a larger slope norm. The weakly regularized fit improves from 94.7% to 95.8% validation accuracy and from 0.158 to 0.119 validation NLL. Its slope norm goes from 23.10 to 29.21 and its smallest training margin goes from −6.25 to 0.356. The 10-update run hits the iteration limit. The full run stops after 269 of the allowed 350 updates by the relative objective reduction criterion.

At zero penalty, L-BFGS stops after 39 updates by its projected-gradient criterion. The slope norm reaches 373.81 and the minimum training margin 9.73, while validation accuracy is 94.4% and NLL rises to 0.907. A positive minimum margin means the training predictions are all correct. Scaling the separator further can make the training gradient small, and a wrongly classified validation sample with a large margin adds heavily to NLL. The large change in NLL alongside a small accuracy change is consistent with sharply overconfident errors.

#### B3 — Corruptions and confident errors

![Accuracy and NLL across noise levels for all classifiers.](results/cell-034-figure-01.png)

*Accuracy and NLL across noise levels for all classifiers.*


![Comparison of clean, noisy, center-masked and corner-masked digits with predictions.](results/cell-034-figure-02.png)

*Comparison of clean, noisy, center-masked and corner-masked digits with predictions.*


![Clean versus evaluated images illustrating confident classification errors.](results/cell-034-figure-03.png)

*Clean versus evaluated images illustrating confident classification errors.*


**10. Noise, masks and a confident mistake**

For $\lambda=10^{-4}$, increasing noise SD from 0 to 0.25 lowers validation accuracy from 95.8% to 86.9% and increases NLL from 0.119 to 0.386. The $\lambda=0.01$ run has better accuracy (90.3%) at SD 0.25, but its NLL is higher (0.507), so the validation NLL criterion selects $\lambda=10^{-4}$ for noisy testing. Across the noise curves, the unregularized NLL rises much faster, reaching 12.014 at SD 0.4.

Both masks zero four pixels. The center mask cuts into strokes and junctions in the example digits. It gives 79.2% accuracy and NLL 0.663, versus 95.8% and 0.124 for the corner mask, which mostly covers background. In the confident-error gallery, validation item **257** is a **3** that the model recognizes on clean input with probability 0.885. Its corrupted upper curve has extra bright pixels around the opening, making it look more like a closed loop. On the noisy copy the same classifier assigns **9** with probability 0.981. The 9-minus-3 logit gap flips from −2.064 to +5.412. Pixel (4, 4), near that opening, contributes +1.674 to the change in the gap.

### C — Paired robustness experiment

**11. Hypothesis and paired design**

I expected training noise SD 0.25 to lower NLL on validation images corrupted at SD 0.25, with a possible cost on clean validation. I compare training SDs 0 and 0.25 at fixed $\lambda=0.01$, using 400 stratified training digits and the full L-BFGS update budget. Within each of the three ID-derived seeds the two fits share the same 400 digits. All six fits see the same clean validation set and the same noisy copy of that set. The primary metric is noisy validation NLL. I also record accuracy and both clean validation metrics.

#### C — Paired robustness experiment

![Paired validation metric changes over three training seeds.](results/cell-038-figure-01.png)

*Paired validation metric changes over three training seeds.*


![Representative corrected and newly misclassified digits under training noise.](results/cell-038-figure-02.png)

*Representative corrected and newly misclassified digits under training noise.*


**11. Paired results and interpretation**

Training with SD 0.25 raised noisy validation NLL for all three seeds. The mean paired increase was **0.0633**, with a range of **0.0604–0.0678**. Those increases are much larger than the across-seed NLL ranges within each condition (0.0064 at training SD 0 and 0.0057 at SD 0.25). Clean NLL rose by 0.0594 on average, with changes from 0.0496 to 0.0643, and the across-seed ranges were 0.0077 and 0.0210. Mean accuracy fell by 2.22 percentage points on noisy validation and 1.94 points on clean validation.

For the first seed, the paired gallery shows a corrected **0** (6 to 0) and a newly missed **8** (8 to 5) under the same validation noise. This seed has four corrections and nine regressions. The consistently higher NLL on both validation sets contradicts the expected gain. In this setup each training item supplies one view, and replacing clean pixels with a single noisy observation can weaken the relationship between the pixels and class labels in a 400-image fit with L2 regularization already applied. The comparison covers three seeds, one nonzero noise level and one noisy validation realization, so its conclusion is specific to those settings.

### D — Final test

**Frozen choices**

The following settings were selected on the validation split before evaluating the test split.

| Task | Selected $\lambda$ | Validation criterion | Validation score |
| --- | ---: | --- | --- |
| Clean-input digit completion | 3.16227766 | Minimum hidden-pixel RMSE, including OLS | RMSE 0.2492 |
| Clean digit classifier | 0.0001 | Minimum clean NLL | NLL 0.1189, accuracy 95.83% |
| Noisy digit classifier at SD 0.25 | 0.0001 | Minimum noisy NLL | NLL 0.3859, accuracy 86.94% |

The center-masked evaluation uses the clean classifier. Its validation NLL is 0.6630 and validation accuracy is 79.17%.

#### D — Held-out test

![Digit-completion examples using the frozen validation-selected model.](results/cell-042-figure-01.png)

*Digit-completion examples using the frozen validation-selected model.*


![Clean held-out confusion matrix.](results/cell-042-figure-02.png)

*Clean held-out confusion matrix.*


![Examples of held-out misclassifications with true and predicted labels and confidence.](results/cell-042-figure-03.png)

*Examples of held-out misclassifications with true and predicted labels and confidence.*


**12. Held-out test results**

Clean-input completion gives test RMSE **0.2488**, close to the validation RMSE of 0.2492. The mean-image baseline uses the average hidden half from the same 40 training images and scores 0.2790 on validation and 0.2802 on test. Conditioning the prediction on the observed half lowers test RMSE by 0.0314, about 11.2% relative to the baseline.

Clean accuracy moves from 95.83% on validation to **95.28%** on test, and NLL rises from 0.1189 to **0.1333**. At noise SD 0.25, accuracy stays at **86.94%** and NLL rises from 0.3859 to **0.4077** on the independently corrupted test split. Under the center mask, accuracy moves from 79.17% to **76.94%** and NLL from 0.6630 to **0.6771**. Missing center pixels are the hardest evaluated condition for this classifier on both splits.

The most frequent directed error on clean test images is **8 → 1**, occurring in 3 of the 35 true eights. The reverse occurs twice. The linear score assigns fixed weights at each pixel location, so its evidence for the two loops of an eight depends on their position and brightness. It can miss that structure when the visible strokes concentrate near the central vertical region shared with many ones.

### E — Bayesian challenge

#### E — Bayesian prediction

![Gaussian posterior predictive intervals and MAP-versus-Laplace probabilities.](results/cell-046-figure-01.png)

*Gaussian posterior predictive intervals and MAP-versus-Laplace probabilities.*


**E1. Gaussian posterior and prediction intervals**

With $D_q=\operatorname{diag}(1/\sigma_i^2)$ and prior precision $P_0=\operatorname{diag}(10^{-4},\tau)$, completing the square gives posterior covariance $\Sigma=(X^TD_qX+P_0)^{-1}$ and mean $m=\Sigma X^TD_qy$. For $x_*=(1,x)^T$, the latent-mean variance is $x_*^T\Sigma x_*$ and the future-measurement variance adds $\sigma_*^2$ to it. The additional noise explains why the future interval is wider at a given input.

Using the same 12 measurements, increasing $\tau$ from 1 to 100 shrinks the slope from 1.593 to 0.370. At $x=4$, the latent mean moves from 7.195 to 0.354 and its SD decreases from 1.030 to 0.511. The future-measurement SDs are 2.206 and 2.016. The observed inputs span approximately $[-1.971,1.902]$. Away from these inputs, slope uncertainty enters the latent variance through a term proportional to $x^2$, and the stronger prior reduces this growth. Beyond the sensor range the future-noise rule uses its nearest endpoint, so additional extrapolation mainly changes the latent part of the interval.

**E2. Laplace predictions along the query line**

The Gaussian approximation at the MAP uses covariance $(N H_{\mathrm{mean}})^{-1}$. This scaling accounts for the summed objective and the slope prior with precision $N\lambda$. The MAP curve evaluates $\sigma(x_*^Tw_{\mathrm{MAP}})$, while the Monte Carlo curve averages $\sigma(x_*^Tw)$ over 400 posterior coefficient draws. Along $x_2=0$, their largest difference on the grid is 0.1211 at $x_1\approx1.040$, where MAP gives 0.0645 and Monte Carlo gives 0.1856. Coefficient uncertainty near this side of the decision boundary gives some draws much higher probabilities, and the nonlinear sigmoid transfers that variation to the predictive mean.

At $x_1=3$, the predictive probability is still close to zero (0.0050 by Monte Carlo). The quadratic logit can grow in magnitude as it extrapolates, so the class probability can become extreme even if uncertainty about the latent logit grows. The Gaussian approximation uses only local curvature at the MAP and can miss skewness or tail behavior with 32 training observations.

### Dataset and image attribution

Digits: scikit-learn bundled 8×8 digits dataset. Synthetic sensor and ring data are generated by fixed seeds. Flower source: Flickr user **vultilion**, [original photo](https://www.flickr.com/photos/vultilion/6056698931/), [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/); downsampled, grayscale and noisy versions are used in the experiment.

## Reproduction

From the repository root, use Python 3 and install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebooks/completed.ipynb
```

Restart the kernel and run all cells in order. The original seeded generation protocols and saved outputs are preserved. The notebook is the primary runnable artifact. The Python export is provided for code inspection and standalone use where the notebook display helpers are supported.

The recorded full run uses seed 42, three fixed Part C seeds, CPU execution, Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0 and scikit-learn 1.8.0. Keep the full-run flags enabled for the final held-out test and Bayesian section.

## Theory and provenance

The theoretical problem set and submitted handwritten solution are retained as PDFs. Topics include separation and finite-optimum issues in logistic regression, Gaussian discriminant analysis (including LDA), naive Bayes for mixed features, weighted regression, regularization and Lasso sparsity. The computational work below tests the corresponding regression, classification and Bayesian methods.

The figures in this README are original saved simulation outputs extracted from the submitted notebook or the included results directory; no observations have been fabricated. The original assignment and submitted notebook/PDF files are retained, organized by purpose. Archive containers and operating-system metadata are omitted as redundant. Small numerical differences may occur on rerun.
