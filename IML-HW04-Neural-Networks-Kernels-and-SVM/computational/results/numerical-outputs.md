# Numerical outputs from the completed notebook

## Original cell 1 (execution 1)

```text
Python 3.12.16 | NumPy 2.3.5 | PyTorch 2.7.1+cpu | cpu
```

## Original cell 4 (execution 2)

## Original cell 7 (execution 3)

```text
Spiral train / validation / test: 720 240 240
Training class counts: [240 240 240]
Parameters in [2,64,64,3]: 4547
```

## Original cell 9 (execution 4)

```text
Safe sigmoid at -1000, 0, 1000: [0.  0.5 1. ]
Extreme-logit CE: 1000.6566308437591
Gradient row sums: [0. 0.]
Row-shift invariance: passed
```

## Original cell 11 (execution 5)

```text
All 27 scalar parameters checked per configuration; no ReLU kink perturbation needed.
```

| Activation | lambda | Max W relative error | Max b relative error | Min |hidden preactivation| |
| --- | --- | --- | --- | --- |
| tanh | 0.0 | 1.1568385909625905e-10 | 3.8110163801947715e-11 | 0.0024122497854865347 |
| tanh | 0.1 | 8.364984362305205e-11 | 3.8110163801947715e-11 | 0.0024122497854865347 |
| relu | 0.0 | 1.2607597421374407e-10 | 4.8680665026599146e-11 | 0.0024122497854865347 |
| relu | 0.1 | 8.879605506346122e-11 | 4.8680665026599146e-11 | 0.0024122497854865347 |

## Original cell 13 (execution 6)

| Model | Final train CE | Final val CE | Final val accuracy | Final test accuracy |
| --- | --- | --- | --- | --- |
| Linear | 0.8425929034616805 | 0.8744456048632495 | 0.4708333333333333 | 0.425 |
| ReLU MLP | 0.005322259315538247 | 0.008489636713077875 | 0.9958333333333333 | 1.0 |

| Validation region | Examples | Errors | Error rate |
| --- | --- | --- | --- |
| Inner r < 0.35 | 72 | 1 | 0.013888888888888888 |
| Middle 0.35 <= r < 0.7 | 86 | 0 | 0.0 |
| Outer r >= 0.7 | 82 | 0 | 0.0 |

## Original cell 18 (execution 7)

```text
Digits train / validation / test: 1078 359 360
Training class counts: [107 109 106 110 109 109 109 107 104 108]
Validation class counts: [36 36 36 36 36 36 36 36 35 36]
Test class counts: [35 37 35 37 36 37 36 36 35 36]
```

## Original cell 20 (execution 8)

| Depth | Activation | Seed | First / last RMS |
| --- | --- | --- | --- |
| 2 | sigmoid | 11 | 0.021100966268743866 |
| 2 | sigmoid | 22 | 0.016506464657276954 |
| 2 | sigmoid | 33 | 0.01248625126253251 |
| 2 | tanh | 11 | 0.47176262000795277 |
| 2 | tanh | 22 | 0.4603414777114442 |
| 2 | tanh | 33 | 0.42704716722531444 |
| 2 | relu | 11 | 0.5813070947876844 |
| 2 | relu | 22 | 0.48545751777847057 |
| 2 | relu | 33 | 0.5190607705801423 |
| 6 | sigmoid | 11 | 3.647135085773459e-05 |
| 6 | sigmoid | 22 | 3.094708854335911e-05 |
| 6 | sigmoid | 33 | 0.00010029286580504872 |
| 6 | tanh | 11 | 0.43085153946978905 |
| 6 | tanh | 22 | 0.3930104422175443 |
| 6 | tanh | 33 | 0.44163736046597163 |
| 6 | relu | 11 | 0.5709624017051252 |
| 6 | relu | 22 | 0.47372600918055663 |
| 6 | relu | 33 | 0.6238642000399097 |

| Depth | Activation | Median first / last RMS |
| --- | --- | --- |
| 2 | sigmoid | 0.016506464657276954 |
| 2 | tanh | 0.4603414777114442 |
| 2 | relu | 0.5190607705801423 |
| 6 | sigmoid | 3.647135085773459e-05 |
| 6 | tanh | 0.43085153946978905 |
| 6 | relu | 0.5709624017051252 |

## Original cell 22 (execution 9)

| Activation | Scale | First / last RMS gradient |
| --- | --- | --- |
| sigmoid | 0.25 | 2.614902004346977e-08 |
| sigmoid | 1.0 | 3.647135085773459e-05 |
| sigmoid | 3.0 | 0.00294901332148996 |
| tanh | 0.25 | 0.4235142045448921 |
| tanh | 1.0 | 0.43085153946978905 |
| tanh | 3.0 | 1.2330219727778144 |
| relu | 0.25 | 0.5896399530813944 |
| relu | 1.0 | 0.5709624017051252 |
| relu | 3.0 | 0.268095920175342 |

## Original cell 24 (execution 10)

| Activation | Final train CE | Final val CE | Final train accuracy | Final val accuracy |
| --- | --- | --- | --- | --- |
| sigmoid | 2.303803049309925 | 2.3036301909111696 | 0.09925788497217068 | 0.10027855153203342 |
| tanh | 0.024007101332843096 | 0.13108021762606992 | 0.9990723562152134 | 0.958217270194986 |
| relu | 0.0036414392608913287 | 0.14490387142560485 | 1.0 | 0.9610027855153204 |

## Original cell 29 (execution 11)

```text
Hand example: [[12. 16.]
 [24. 28.]]
Rectangular fixture output shape: (2, 3, 3, 4)
```

## Original cell 31 (execution 12)

| Tensor | Flat index | Analytic | Finite difference | Absolute error |
| --- | --- | --- | --- | --- |
| X | 0 | 4.977787475330028 | 4.9777874757239715 | 3.9394354445221325e-10 |
| X | 70 | -4.771217189672407 | -4.771217189869503 | 1.970965612940745e-10 |
| X | 139 | 1.74111924742444 | 1.741119247355982 | 6.845790601062163e-11 |
| K | 0 | -2.5721092306470634 | -2.572109230669639 | 2.2575719071937783e-11 |
| K | 18 | -3.282615166782075 | -3.282615166710911 | 7.116396361084298e-11 |
| K | 35 | -0.18551194254337666 | -0.18551194251870126 | 2.4675400611684495e-11 |
| b | 0 | -7.937834107084717 | -7.937834106641616 | 4.431006672689364e-10 |
| b | 1 | 3.428962117776546 | 3.428962117624223 | 1.5232304306778133e-10 |
| b | 2 | 1.0967235687122638 | 1.0967235688497112 | 1.3744738680543378e-10 |

## Original cell 33 (execution 13)

```text
max tie-case input gradient: [[1. 0.]
 [0. 0.]]
avg tie-case input gradient: [[0.25 0.25]
 [0.25 0.25]]
```

| Operator | Stride | Padding | Largest absolute output/gradient error |
| --- | --- | --- | --- |
| conv | 1 | 0 | 3.552713678800501e-15 |
| conv | 1 | 1 | 5.329070518200751e-15 |
| conv | 2 | 1 | 3.552713678800501e-15 |
| max pool | 1 | 0 | 0.0 |
| avg pool | 1 | 0 | 0.0 |
| max pool | 2 | 0 | 0.0 |
| avg pool | 2 | 0 | 0.0 |

## Original cell 35 (execution 14)

```text
Aligned convolution maximum error: 0.0
Within-window unchanged: True
Crossing-window unchanged: False
Convolution parameters: 39 | Dense parameters: 2556
```

## Original cell 40 (execution 15)

```text
Exact placement and total intensity checks passed.
Cardinal evaluation shifts: {0: [(0, 0)], 1: [(-1, 0), (1, 0), (0, -1), (0, 1)], 2: [(-2, 0), (2, 0), (0, -2), (0, 2)], 3: [(-3, 0), (3, 0), (0, -3), (0, 3)], 4: [(-4, 0), (4, 0), (0, -4), (0, 4)]}
```

## Original cell 42 (execution 16)

```text
Trainable parameters: {'MLP': 6418, 'CNN': 5698}
Relative count difference: 0.11218448114677469
```

## Original cell 44 (execution 17)

```text
MLP centered: completed 20 epochs; selected epoch 20, val accuracy 0.947075, 1.10s
MLP augmented: completed 20 epochs; selected epoch 18, val accuracy 0.389972, 0.48s
CNN centered: completed 20 epochs; selected epoch 20, val accuracy 0.899721, 3.21s
CNN augmented: completed 20 epochs; selected epoch 20, val accuracy 0.832869, 3.38s
```

| Condition | Training seconds | Best validation epoch | Best clean validation accuracy |
| --- | --- | --- | --- |
| MLP centered | 1.1047360659999867 | 20 | 0.947075208913649 |
| MLP augmented | 0.4847494389998701 | 18 | 0.38997214484679665 |
| CNN centered | 3.2107319389999702 | 20 | 0.8997214484679665 |
| CNN augmented | 3.3829086279999956 | 20 | 0.8328690807799443 |

## Original cell 46 (execution 18)

```text
Available paired failures (centered MLP wrong, augmented CNN correct): 210
All requested experiments completed; measured results saved to results/metrics.json.
```

| Condition | Clean accuracy | Distance-4 mean accuracy | Distance-4 robust accuracy | Distance-4 consistency |
| --- | --- | --- | --- | --- |
| MLP centered | 0.9472222222222222 | 0.10625 | 0.0 | 0.11041666666666666 |
| MLP augmented | 0.375 | 0.11875 | 0.0 | 0.10138888888888889 |
| CNN centered | 0.8666666666666667 | 0.13541666666666666 | 0.0 | 0.1284722222222222 |
| CNN augmented | 0.8361111111111111 | 0.7020833333333333 | 0.30833333333333335 | 0.7222222222222222 |
