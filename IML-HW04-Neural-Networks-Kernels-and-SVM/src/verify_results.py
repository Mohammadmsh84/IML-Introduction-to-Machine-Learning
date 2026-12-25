"""Numerical checks for the HW04 derivations; run from the assignment folder."""

import itertools
import json
from pathlib import Path

import numpy as np


def finite_difference(function, value, step=1e-6):
    value = np.asarray(value, dtype=float)
    gradient = np.zeros_like(value)
    for index in np.ndindex(value.shape):
        plus, minus = value.copy(), value.copy()
        plus[index] += step
        minus[index] -= step
        gradient[index] = (function(plus) - function(minus)) / (2 * step)
    return gradient


def max_error(actual, expected):
    return float(np.max(np.abs(np.asarray(actual) - np.asarray(expected))))


def softmax(z, temperature):
    shifted = (z - z.max()) / temperature
    exponential = np.exp(shifted)
    return exponential / exponential.sum()


def main():
    rng = np.random.default_rng(42)
    checks = {}
    z = np.array([1.2, -0.5, 0.3])
    target, temperature = 1, 0.7

    def cross_entropy(logits):
        shifted = (logits - logits.max()) / temperature
        return -shifted[target] + np.log(np.exp(shifted).sum())

    y = np.eye(3)[target]
    checks['softmax_gradient_error'] = max_error(
        finite_difference(cross_entropy, z), (softmax(z, temperature) - y) / temperature
    )
    checks['softmax_shift_error'] = max_error(softmax(z, temperature), softmax(z + 10000, temperature))
    checks['softmax_large_logits_finite'] = bool(np.isfinite(softmax(np.array([10000., 9999., -10000.]), 0.1)).all())
    checks['cnn_parameter_counts'] = [448, 0, 12832, 2112]
    checks['cnn_total_parameters'] = sum(checks['cnn_parameter_counts'])
    assert checks['cnn_total_parameters'] == 15392

    u, w1, w2, b1, b2, g = (rng.normal(size=s) for s in [(3,), (3, 3), (3, 3), (3,), (3,), (3,)])

    def residual_loss(input_value, first_weight, second_weight):
        return float(g @ (input_value + second_weight @ np.tanh(first_weight @ input_value + b1) + b2))

    hidden = np.tanh(w1 @ u + b1)
    t = (w2.T @ g) * (1 - hidden ** 2)
    checks['residual_input_gradient_error'] = max_error(
        finite_difference(lambda value: residual_loss(value, w1, w2), u), g + w1.T @ t
    )
    checks['residual_w1_gradient_error'] = max_error(
        finite_difference(lambda value: residual_loss(u, value, w2), w1), np.outer(t, u)
    )
    checks['residual_w2_gradient_error'] = max_error(
        finite_difference(lambda value: residual_loss(u, w1, value), w2), np.outer(g, hidden)
    )

    data = rng.normal(size=(4, 3))
    labels, weights, p = rng.normal(size=4), rng.normal(size=3), 0.6
    enumerated = 0.
    for row, label in zip(data, labels):
        for mask in itertools.product([0, 1], repeat=3):
            mask = np.array(mask)
            probability = p ** mask.sum() * (1 - p) ** (3 - mask.sum())
            enumerated += probability * (label - weights @ (row * mask / p)) ** 2 / len(data)
    expected = np.mean((labels - data @ weights) ** 2) + (1 - p) / p * np.sum(weights ** 2 * np.mean(data ** 2, axis=0))
    checks['dropout_exact_expectation_error'] = abs(float(enumerated - expected))
    scaled_data, scaled_weights = data.copy(), weights.copy()
    scaled_data[:, 1] *= -3.
    scaled_weights[1] /= -3.
    penalty = lambda matrix, coefficient: float(np.sum(coefficient ** 2 * np.mean(matrix ** 2, axis=0)))
    checks['dropout_scale_invariance_error'] = abs(penalty(data, weights) - penalty(scaled_data, scaled_weights))
    relu_values = [max(0., 2 * a - 2 * b) for a, b in itertools.product([0, 1], repeat=2)]
    checks['relu_expected_output'] = float(np.mean(relu_values))
    assert checks['relu_expected_output'] == 0.5

    x, w, bias, delta = rng.normal(size=7), rng.normal(size=3), 0.2, rng.normal(size=5)

    def conv_loss(input_value, filter_value, bias_value):
        return float(delta @ (np.correlate(input_value, filter_value, mode='valid') + bias_value))

    dw = np.correlate(x, delta, mode='valid')
    dx = np.correlate(np.pad(delta, (len(w) - 1, len(w) - 1)), w[::-1], mode='valid')
    checks['convolution_weight_gradient_error'] = max_error(finite_difference(lambda value: conv_loss(x, value, bias), w), dw)
    checks['convolution_input_gradient_error'] = max_error(finite_difference(lambda value: conv_loss(value, w, bias), x), dx)
    checks['convolution_bias_gradient_error'] = max_error(finite_difference(lambda value: conv_loss(x, w, value), np.array(bias)), delta.sum())

    pool_input, upstream = np.array([1., 3., -2., 4., 0., -1.]), np.array([0.3, -0.4, 0.7])
    pool_avg = np.repeat(upstream / 2, 2)
    pool_max = np.zeros(6)
    for index, window in enumerate(pool_input.reshape(-1, 2)):
        pool_max[2 * index + np.argmax(window)] = upstream[index]
    checks['average_pool_gradient_error'] = max_error(finite_difference(lambda value: upstream @ value.reshape(-1, 2).mean(axis=1), pool_input), pool_avg)
    checks['max_pool_gradient_error'] = max_error(finite_difference(lambda value: upstream @ value.reshape(-1, 2).max(axis=1), pool_input), pool_max)
    r, stride = 1, 1
    for kernel, step, dilation in [(3, 1, 1), (2, 2, 1), (3, 1, 2)]:
        r += (kernel - 1) * dilation * stride
        stride *= step
    checks['receptive_field_span'], checks['effective_stride'] = r, stride
    assert (r, stride) == (12, 2)

    points, gamma = np.array([-1.2, -0.4, 0.2, 0.9]), 0.8
    gram = np.exp(-gamma * (points[:, None] - points[None, :]) ** 2)
    feature_columns = []
    coefficient = 1.
    for m in range(50):
        if m:
            coefficient *= np.sqrt(2 * gamma / m)
        feature_columns.append(np.exp(-gamma * points ** 2) * coefficient * points ** m)
    features = np.array(feature_columns).T
    checks['rbf_50_feature_approximation_error'] = max_error(features @ features.T, gram)
    checks['rbf_example_minimum_eigenvalue'] = float(np.linalg.eigvalsh(gram).min())
    checks['max_kernel_counterexample_quadratic_form'] = float(np.array([2., -1.]) @ np.array([[1., 2.], [2., 2.]]) @ np.array([2., -1.]))
    assert checks['max_kernel_counterexample_quadratic_form'] == -2.

    # Analytically solvable two-sample linear SVM: x=(-1,+1), y=(-1,+1).
    # For L1 slack, alpha_1=alpha_2=min(C,1/2), b=0, w=2*alpha_1.
    for c in [0.2, 2.0]:
        alpha = min(c, 0.5)
        normal = 2 * alpha
        slack = max(0., 1 - normal)
        checks[f'svm_C_{c:g}_norm_identity_error'] = abs(normal ** 2 + 2 * c * slack - 2 * alpha)
        primal = normal ** 2 / 2 + 2 * c * slack
        dual = 2 * alpha - normal ** 2 / 2
        checks[f'svm_C_{c:g}_duality_gap'] = abs(primal - dual)
    # Squared slack has alpha=C/(1+2*C), w=2*alpha and xi=alpha/C.
    c = 0.8
    alpha = c / (1 + 2 * c)
    normal, slack = 2 * alpha, alpha / c
    primal = normal ** 2 / 2 + c * slack ** 2
    dual = 2 * alpha - normal ** 2 / 2 - alpha ** 2 / c
    checks['squared_hinge_duality_gap'] = abs(primal - dual)

    for key, value in checks.items():
        if key.endswith('_error') or key.endswith('_gap'):
            assert value < 1e-6, (key, value)
    checks['status'] = 'passed'
    output = Path(__file__).resolve().parents[1] / 'verification-results.json'
    output.write_text(json.dumps(checks, indent=2) + '\n')
    print(json.dumps(checks, indent=2))


if __name__ == '__main__':
    main()
