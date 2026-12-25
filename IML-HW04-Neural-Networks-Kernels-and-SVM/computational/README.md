# Homework 4: Neural Networks - Computational Assignment

**Mohammad Mahdi Shamsaei | Student ID 402101996**  
Introduction to Machine Learning, Department of Electrical Engineering, Sharif University of Technology.

The original notebook has been completed in place. Its **49 cells, cell IDs, cell types, question order, prescribed function signatures, data splits, and random seeds are preserved**. All 18 code cells were executed; plots and numerical outputs are saved in place. Answers are inside their original notebook cells; this guide explains the experiments and links every saved figure.

## Files and entry points

| Item | Purpose |
| --- | --- |
| [Completed notebook](IML_CHW4.ipynb) | All implementations, numerical audits, plots, and English answers |
| [English report, PDF](report/IML_HW4_Report_402101996.pdf) | Methods, equations, measured results, and discussion |
| [English report, LaTeX](report/IML_HW4_Report_402101996.tex) | Editable report source using the bundled Arad font |
| [Dataset directory](datasets/) | The three original NPZ files, unchanged |
| [Machine-readable results](results/metrics.json) | Metrics, histories, audit errors, and software versions |
| [Output transcript](results/numerical-outputs.md) | Saved notebook tables and printed numerical output |
| [Python export](src/solution.py) | The notebook code in the original order |
| [Execution helper](src/run_notebook.py) | Execute the same cells and save real outputs without a separate kernel server |
| [Checkpoints](checkpoints/) | Four selected PyTorch state dictionaries |
| [Validation receipt](verification.json) | Structural, execution, dataset-identity, and numerical checks |

## Experimental protocol

The spiral splits are 720/240/240. The UCI 8x8 digits splits are 1078/359/360, and pixel intensities are in 0..16. Q2 uses division by 16 and training-mean centering only. Q4 uses uncentered intensities divided by 16 on black 16x16 canvases. No split is regenerated. Q1-Q3 assessed algorithms use NumPy float64; PyTorch is used only for the independent operator oracle in Q3(c) and for the four Q4 image classifiers. All training is on CPU.

## Q1 - A manually differentiated MLP

### Geometry, initialization, and stable cross-entropy

The network uses independent local Gaussian initialization with standard deviation `scale/sqrt(fan_in)` and zero biases. The [2,64,64,3] network has 4,547 parameters. Softmax CE is evaluated through shifted log-sum-exp, without taking a logarithm of a rounded probability. The extreme-logit test returns finite CE **1000.6566308438**, zero-sum output gradients to floating-point tolerance, and unchanged results after separate rowwise shifts. Sigmoid uses separate positive and negative branches to avoid overflow.

![Spiral training data](results/q1a_spiral.png)

### Manual backpropagation and gradient audits

Reverse-mode differentiation computes `dW = input.T @ delta + lambda*W` and `db = sum(delta)`. Only weights are regularized. Every scalar in the seed-7 [2,4,3] network is audited for tanh/ReLU and lambda 0/0.1 with centered differences at step 1e-5. The largest weight/bias tensor relative errors are **1.261e-10 / 4.868e-11**, below 1e-6. The nonzero minimum hidden-preactivation magnitude confirms that the ReLU fixture avoids a kink.

### Fixed-protocol optimization and interpretation

Both models use 250 epochs, batch size 64, learning rate 0.12, lambda 1e-4, and seed 42. The final epoch is used for reporting; no test-based checkpoint selection is performed. Histories contain unregularized CE.

| Model | Train CE | Validation CE | Validation accuracy | Test accuracy |
| --- | --- | --- | --- | --- |
| Linear | 0.842593 | 0.874446 | 47.08% | 42.50% |
| ReLU MLP | 0.005322 | 0.008490 | 99.58% | 100.00% |

![Spiral learning curves](results/q1d_learning_curves.png)

![Decision regions on the same grid with validation samples](results/q1d_decision_regions.png)

The linear softmax model assigns a class by comparing affine scores. Each pairwise boundary is a line, so it cannot follow the alternating curved spiral arms. Hidden ReLUs bend the decision regions into piecewise-linear curves. Replacing all hidden activations by identity would collapse the composition back to a single affine map and retain the same limitation.

The validation-region error table above identifies where the nonlinear model still struggles. Nearby points on different arms can overlap because the angles are noisy; errors at these close boundaries do not imply an incorrect backward pass. A small finite-difference error verifies local derivatives on the audited fixture. It does not measure held-out accuracy, rule out overfitting, or guarantee successful optimization.

**Measured evidence:** final validation/test accuracy is 47.08%/42.50% for the linear classifier and 99.58%/100.00% for the ReLU MLP. The highest validation error rate among the three reported radial regions is in **Inner r < 0.35**, with 1 errors among 72 points (1.39%).

## Q2 - Vanishing gradients and actual learning

### Inputs and initial gradient profiles

Images are normalized and flattened, then all splits subtract the training feature mean. Depths 2 and 6 use width 48, scales fixed at 1, and seeds 11, 22, 33. Every profile uses the same first 64 training examples. RMS gradients divide the Frobenius norm by the square root of the weight count, so different-sized layers can be compared on a per-weight basis.

![Raw digit examples](results/q2a_digits.png)

![Median RMS gradients at initialization](results/q2b_gradient_profiles.png)

| Hidden depth | Activation | Median first/last RMS |
| --- | --- | --- |
| 2 | sigmoid | 1.650646e-02 |
| 2 | tanh | 4.603415e-01 |
| 2 | relu | 5.190608e-01 |
| 6 | sigmoid | 3.647135e-05 |
| 6 | tanh | 4.308515e-01 |
| 6 | relu | 5.709624e-01 |

All 18 per-seed ratios are included in [gradient_ratios.csv](results/gradient_ratios.csv). The median is taken over seedwise ratios.

### Scale, saturation, and the controlled training comparison

The heatmaps use the same 0..1 color range. Each entry counts hidden preactivations with absolute derivative below 0.05. ReLU zeros indicate example-specific inactivity, not proof of permanently dead units. The first/last RMS ratio is also printed for all nine activation-scale combinations.

![Derivative-threshold fractions at scales 0.25, 1, and 3](results/q2c_derivative_heatmaps.png)

All three six-hidden-layer models use seed 11, scale 1, 50 epochs, learning rate 0.08, batch 64, and no regularization. Initialization draws and minibatch order are controlled. Q2 does not evaluate test accuracy.

| Activation | Train CE | Validation CE | Train accuracy | Validation accuracy |
| --- | --- | --- | --- | --- |
| sigmoid | 2.303803 | 2.303630 | 9.93% | 10.03% |
| tanh | 0.024007 | 0.131080 | 99.91% | 95.82% |
| relu | 0.003641 | 0.144904 | 100.00% | 96.10% |

![Controlled deep-network learning curves](results/q2d_deep_learning.png)

The depth-2 and depth-6 ratios above measure how strongly a training signal reaches the first layer relative to the output layer. The sigmoid derivative is at most 1/4. Multiplying several such derivatives and weight Jacobians can suppress the early-layer signal even when most preactivations lie near zero, where sigmoid is not saturated. At scale 0.25, small weights add further attenuation. At scale 3, larger weights can enlarge Jacobians but also push sigmoid and tanh into saturation; the layerwise heatmaps show the resulting balance.

ReLU has derivative one on its positive branch and zero on its inactive branch. It avoids sigmoid's uniform 1/4 upper bound, but repeated weights, inactive paths, and unfavorable singular values can still produce vanishing or exploding gradients. The measured training curves connect these initialization diagnostics to actual optimization. A single seed, fixed scale, learning rate, width, depth, dataset, and 50-epoch budget cannot establish a universally best activation. No test-set performance is used in this diagnostic study.

**Measured evidence:** sigmoid: median first/last RMS is 1.651e-02 at depth 2 and 3.647e-05 at depth 6; tanh: median first/last RMS is 4.603e-01 at depth 2 and 4.309e-01 at depth 6; relu: median first/last RMS is 5.191e-01 at depth 2 and 5.710e-01 at depth 6. Final validation accuracies after the prescribed 50 epochs are sigmoid 10.03%, tanh 95.82%, relu 96.10%.

At scales 0.25 and 1, every sigmoid derivative-threshold fraction is zero, yet the depth-6 first/last ratio is tiny; this directly demonstrates attenuation without threshold-defined saturation. At scale 3, saturation grows in sigmoid and especially tanh. The ReLU heatmaps are identical across positive scales because, with zero biases, scaling every layer preserves activation signs at initialization.

## Q3 - Convolution, pooling, and numerical correctness

The NumPy convolution is multi-channel cross-correlation with symmetric zero padding and a general positive integer stride. It loops over output positions and vectorizes over examples and filters. Its backward pass adds overlapping input contributions before cropping away padding. The hand test gives `[[12,16],[24,28]]`, and the rectangular stride-2, pad-1 fixture has shape `(2,3,3,4)`.

The nine prescribed finite-difference checks for X, K, and b pass atol 1e-7 / rtol 1e-5; the largest absolute discrepancy is **4.431e-10**. PyTorch float64 independently verifies complete convolution outputs and all gradients for (stride,pad) (1,0), (1,1), and (2,1), plus max/average pooling at strides 1 and 2. All comparisons pass atol=rtol=1e-9; the largest discrepancy is **5.329e-15**. Max ties route to the first row-major maximum; average pooling distributes the derivative by the window area. Overlapping pooling gradients accumulate.

![Digit, signed filter responses, and pooled responses before and after a shift](results/q3d_equivariance_maps.png)

![Impulse within and across pooling windows](results/q3d_pooling_impulses.png)

The same filter is applied at every spatial position. Thus the fixture needs 3*2*3*2 + 3 = **39** trainable parameters. Its per-image input has 2*5*7 = 70 entries and its stride-2 padded output has 3*3*4 = 36 entries, so a fully connected affine map needs 70*36 + 36 = **2,556** parameters. Convolution reuses each filter coefficient across locations. Backpropagation must sum every output's contribution to an input pixel because neighboring receptive fields overlap; overwriting would lose terms in the chain rule.

The aligned digit feature maps agree to numerical precision in their shared region: shifting the input shifts the convolution response. This is equivariance, subject to boundary treatment. The impulse stays in the same pooled cell after a within-window shift, but moves to another cell after crossing a window boundary. This illustrates local pooling invariance and its limit. Stride-2 pooling does not guarantee invariance to every one-pixel translation; sampling phase and window boundaries matter.

## Q4 - Architecture, augmentation, and translation robustness

### Controlled rendering and comparable parameter budgets

Raw 8x8 digits are inserted at `(4+dy,4+dx)` in 16x16 canvases. Slice assignment preserves exact pixels and total intensity, including at the four-pixel corners. No circular shift, interpolation, or cropping is used. Evaluation uses the four cardinal directions at distances 1..4 and a single centered rendering at distance 0.

![Centered and translated training images](results/q4a_translation_benchmark.png)

The prescribed MLP has **6,418** parameters and CNN has **5,698**. The difference is 11.22% of the larger model, below 15%. Both emit ten raw logits. The CNN is Conv(1,8,3)-ReLU-Conv(8,16,3)-ReLU-MaxPool(2)-Conv(16,24,3)-ReLU-AdaptiveAvgPool(2x2)-Flatten-Linear(96,10); every convolution has padding 1.

### Factorial training and checkpoint selection

The four conditions use Adam lr 0.003, batch size 64, 20 epochs, and seed 42. Separate local NumPy generators control order (`seed+100`) and augmentation (`seed+200`). The two augmented models receive the same IDs in the same order with the same shifts, independently uniform in [-3,3] along each axis. Checkpoints maximize clean validation accuracy, with the earliest epoch retained on ties; restored weights are frozen before testing. The histories show clean train and clean validation performance even for models trained with augmentation.

| Condition | Seconds | Selected epoch | Clean validation accuracy |
| --- | --- | --- | --- |
| MLP centered | 1.10 | 20 | 94.71% |
| MLP augmented | 0.48 | 18 | 39.00% |
| CNN centered | 3.21 | 20 | 89.97% |
| CNN augmented | 3.38 | 20 | 83.29% |

![Clean histories with selected checkpoints marked](results/q4c_factorial_learning.png)

### Paired held-out robustness evaluation

Mean accuracy averages correctness over digits and directions. Robust accuracy counts a digit only if it is correct in every tested direction at a given distance. Prediction consistency is agreement with that same model's centered prediction; it does not imply correctness. All conditions use the same 360 original test digits and the same translations.

| Condition | Clean accuracy | Distance-4 mean | Distance-4 robust | Distance-4 consistency |
| --- | --- | --- | --- | --- |
| MLP centered | 94.72% | 10.62% | 0.00% | 11.04% |
| MLP augmented | 37.50% | 11.88% | 0.00% | 10.14% |
| CNN centered | 86.67% | 13.54% | 0.00% | 12.85% |
| CNN augmented | 83.61% | 70.21% | 30.83% | 72.22% |

![Mean and all-direction robust accuracy](results/q4d_robustness.png)

![Confusion matrix for centered-trained CNN on right-by-4 test digits](results/q4d_confusion_right4.png)

There are **210** right-by-4 test digits for which the centered MLP fails and the augmented CNN succeeds. The first three in fixed test order are shown below, with the true and both predicted labels.

![Paired failure examples](results/q4d_paired_failures.png)

The frozen-checkpoint table and robustness curves separate architecture from augmentation: compare CNN with MLP within a training regime, and compare augmented with centered training within an architecture. The selected clean-validation checkpoint is restored before any test images are evaluated. Clean accuracy and shifted accuracy measure different conditions; a model can perform well on centered digits while failing after translation.

Mean accuracy averages over images and directions. Robust accuracy requires each digit to be correct in every tested direction, so a single directional failure makes that digit non-robust. Consistency only measures agreement with the centered prediction and can reward a consistently wrong classifier. The CNN's shared filters support spatial feature reuse, but stride-2 max pooling, zero padding, finite image boundaries, and the 2x2 adaptive pooling grid retain position dependence. Augmentation teaches the model to tolerate the sampled translations rather than enforcing exact invariance.

Distance 4 is outside the training augmentation range [-3,3] on each axis. Success there is limited extrapolation on these unoccluded, integer-translated digits; it does not demonstrate robustness to arbitrary shifts, rotations, clipping, changes of scale, or real-world backgrounds. One limitation is that this is a single-seed study on a small low-resolution dataset, without repeated-run uncertainty estimates.

**Measured factorial effects:** within centered training, CNN minus MLP distance-4 mean accuracy is +2.92 percentage points; within augmented training, CNN minus MLP distance-4 mean accuracy is +58.33 percentage points; augmentation changes MLP distance-4 mean accuracy by +1.25 percentage points; augmentation changes CNN distance-4 mean accuracy by +56.67 percentage points. These are descriptive differences from the fixed single-seed protocol, not uncertainty-adjusted causal estimates across datasets or training seeds.

The clean-test tradeoff is also visible: augmentation changes MLP clean accuracy from 94.72% to 37.50% and CNN clean accuracy from 86.67% to 83.61%. Under this limited 20-epoch budget, the augmented MLP underfits the expanded position range, while the augmented CNN preserves much more clean accuracy and gains substantial shifted accuracy. These measured results do not justify assuming that augmentation always improves both clean and shifted performance.

## Reproduce

From this directory, install Python dependencies. The exact versions used are pinned in `requirements.txt`; the recorded environment is Python 3.12.16, NumPy 2.3.5, PyTorch 2.7.1+cpu. For a CPU-only PyTorch installation, install the matching wheel from the PyTorch CPU index first. This assignment needs no GPU or external dataset download.

```bash
python -m pip install -r requirements.txt
python src/run_notebook.py
```

Alternatively open `IML_CHW4.ipynb` in Jupyter and run all cells from this directory. The helper uses a single IPython namespace and captures real rich outputs directly; it does not need a TCP kernel server. `src/solution.py` is an additional code export and should also be run with this directory as its working directory. Re-running recreates figures, metrics, and selected checkpoints; wall-clock times are machine-dependent. Numerical floating-point differences may occur on other software versions or CPU libraries.

To rebuild the English report, use the helper in the report directory. It uses Tectonic when available or runs XeLaTeX twice, then embeds the complete Arad fonts. Full embedding respects the fonts' no-subsetting flag, and the bundled SIL Open Font License permits redistribution. The fonts are loaded by relative path.

```bash
cd report
python build_report.py
```

The NPZ files and original question text come from the supplied homework ZIP. This computational section complements the theoretical derivations in the parent directory.
