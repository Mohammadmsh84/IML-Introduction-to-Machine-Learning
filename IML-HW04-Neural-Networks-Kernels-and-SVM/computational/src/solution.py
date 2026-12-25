# All imports (CPU only).
import os
os.environ['OPENBLAS_NUM_THREADS'] = '2'
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'
from pathlib import Path
import time
import platform
import numpy as np
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from IPython.display import display, Markdown
from threadpoolctl import threadpool_limits

threadpool_limits(limits=2)
torch.set_num_threads(2)
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
DEVICE = torch.device('cpu')
DATA = Path('datasets')
plt.rcParams.update({'figure.dpi': 100, 'axes.spines.top': False, 'axes.spines.right': False})
print(f'Python {platform.python_version()} | NumPy {np.__version__} | PyTorch {torch.__version__} | {DEVICE}')
assert all((DATA / f).exists() for f in ['spiral.npz', 'digits.npz', 'operator_fixture.npz'])
import json
torch.use_deterministic_algorithms(True)
RESULTS = Path('results')
RESULTS.mkdir(exist_ok=True)
METRICS = {}

def finish_figure(name):
    plt.savefig(RESULTS / (name + '.png'), dpi=160, bbox_inches='tight')
    plt.show()
    plt.close()

def split_data(filename):
    with np.load(DATA / filename, allow_pickle=False) as d:
        x, y = d['X'], d['y']
        indices = [d[k] for k in ('train', 'val', 'test')]
    assert len(np.unique(np.concatenate(indices))) == len(x)
    return tuple((x[i], y[i]) for i in indices)


def score(logits, y):
    return float(np.mean(np.argmax(logits, axis=1) == y))


def show_table(headers, rows):
    lines = ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---']*len(headers)) + ' |']
    lines += ['| ' + ' | '.join(map(str, r)) + ' |' for r in rows]
    display(Markdown('\n'.join(lines)))


def relative_error(a, b):
    return np.linalg.norm(a-b) / max(1e-12, np.linalg.norm(a)+np.linalg.norm(b))

start_time = time.perf_counter()

(xs_tr, ys_tr), (xs_va, ys_va), (xs_te, ys_te) = split_data('spiral.npz')

def init_mlp(widths, seed=42, scale=1.0):
    rng = np.random.default_rng(seed)
    return [(rng.normal(0.0, scale / np.sqrt(a), size=(a, b)).astype(np.float64),
             np.zeros(b, dtype=np.float64)) for a, b in zip(widths[:-1], widths[1:])]

print('Spiral train / validation / test:', len(xs_tr), len(xs_va), len(xs_te))
print('Training class counts:', np.bincount(ys_tr))
spiral_parameter_count = sum(W.size + b.size for W, b in init_mlp([2, 64, 64, 3]))
print('Parameters in [2,64,64,3]:', spiral_parameter_count)
plt.figure(figsize=(5.4, 5))
plt.scatter(xs_tr[:, 0], xs_tr[:, 1], c=ys_tr, cmap='viridis', s=12, alpha=.8)
plt.xlabel('Feature 1'); plt.ylabel('Feature 2'); plt.title('Spiral training set')
plt.axis('equal'); plt.tight_layout()
finish_figure('q1a_spiral')

def activation(a, act):
    a = np.asarray(a, dtype=np.float64)
    if act == 'sigmoid':
        out = np.empty_like(a)
        positive = a >= 0
        out[positive] = 1.0 / (1.0 + np.exp(-a[positive]))
        e = np.exp(a[~positive])
        out[~positive] = e / (1.0 + e)
        return out
    if act == 'tanh':
        return np.tanh(a)
    if act == 'relu':
        return np.maximum(a, 0.0)
    raise ValueError(act)

def activation_grad(a, act):
    if act == 'sigmoid':
        s = activation(a, act)
        return s * (1.0 - s)
    if act == 'tanh':
        return 1.0 - np.tanh(a) ** 2
    if act == 'relu':
        return (a > 0).astype(np.float64)
    raise ValueError(act)

def forward(X, params, act):
    cache = []
    z = X
    for i, (W, b) in enumerate(params):
        a = z @ W + b
        cache.append((z, a))
        z = activation(a, act) if i < len(params) - 1 else a
    return z, cache

def loss_and_delta(logits, y):
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    sums = exponentials.sum(axis=1, keepdims=True)
    loss = np.mean(np.log(sums[:, 0]) - shifted[np.arange(len(y)), y])
    delta = exponentials / sums
    delta[np.arange(len(y)), y] -= 1.0
    return float(loss), delta / len(y)

extreme = np.array([[1000., 1001., -1000.], [-1000., 1000., 0.]])
extreme_y = np.array([2, 1])
extreme_loss, extreme_delta = loss_and_delta(extreme, extreme_y)
shifted_loss, shifted_delta = loss_and_delta(extreme + np.array([[12345.], [-54321.]]), extreme_y)
assert np.isfinite(extreme_loss) and np.isfinite(extreme_delta).all()
np.testing.assert_allclose(extreme_delta.sum(axis=1), 0., atol=1e-15)
np.testing.assert_allclose([extreme_loss], [shifted_loss], atol=1e-12, rtol=0)
np.testing.assert_allclose(extreme_delta, shifted_delta, atol=1e-15, rtol=0)
with np.errstate(over='raise', invalid='raise'):
    print('Safe sigmoid at -1000, 0, 1000:', activation(np.array([-1000., 0., 1000.]), 'sigmoid'))
print('Extreme-logit CE:', extreme_loss)
print('Gradient row sums:', extreme_delta.sum(axis=1))
print('Row-shift invariance: passed')
METRICS['extreme_ce'] = extreme_loss

def value_grad(X, y, params, act, lam=0.0):
    logits, cache = forward(X, params, act)
    loss, delta = loss_and_delta(logits, y)
    loss += .5 * lam * sum(np.sum(W * W) for W, b in params)
    grads = [None] * len(params)
    for i in range(len(params) - 1, -1, -1):
        layer_input, a = cache[i]
        W, b = params[i]
        grads[i] = (layer_input.T @ delta + lam * W, delta.sum(axis=0))
        if i:
            delta = (delta @ W.T) * activation_grad(cache[i - 1][1], act)
    return float(loss), grads

def numerical_grads(X, y, params, act, lam, eps=1e-5):
    grads = []
    for pair in params:
        estimates = []
        for tensor in pair:
            estimate = np.zeros_like(tensor)
            for idx in np.ndindex(tensor.shape):
                original = tensor[idx]
                tensor[idx] = original + eps
                plus = value_grad(X, y, params, act, lam)[0]
                tensor[idx] = original - eps
                minus = value_grad(X, y, params, act, lam)[0]
                tensor[idx] = original
                estimate[idx] = (plus - minus) / (2 * eps)
            estimates.append(estimate)
        grads.append(tuple(estimates))
    return grads

gradient_audits = []
for act in ('tanh', 'relu'):
    for lam in (0., .1):
        params = init_mlp([2, 4, 3], seed=7)
        _, cache = forward(xs_tr[:6], params, act)
        min_preactivation = float(np.min(np.abs(cache[0][1])))
        _, analytic = value_grad(xs_tr[:6], ys_tr[:6], params, act, lam)
        numeric = numerical_grads(xs_tr[:6], ys_tr[:6], params, act, lam)
        w_error = max(relative_error(a[0], b[0]) for a, b in zip(analytic, numeric))
        b_error = max(relative_error(a[1], b[1]) for a, b in zip(analytic, numeric))
        assert w_error < 1e-6 and b_error < 1e-6
        gradient_audits.append([act, lam, w_error, b_error, min_preactivation])
show_table(['Activation', 'lambda', 'Max W relative error', 'Max b relative error', 'Min |hidden preactivation|'], gradient_audits)
print('All 27 scalar parameters checked per configuration; no ReLU kink perturbation needed.')
METRICS['gradient_audits'] = gradient_audits

def fit_mlp(X,y,Xv,yv,widths,act,epochs,lr,batch=64,lam=0.,seed=42,scale=1.):
    params = init_mlp(widths, seed, scale)
    history = {k: [] for k in ('train_loss','val_loss','train_acc','val_acc')}
    rng = np.random.default_rng(seed+100)
    for epoch in range(epochs):
        order = rng.permutation(len(X))
        for begin in range(0, len(X), batch):
            ids = order[begin:begin + batch]
            _, grads = value_grad(X[ids], y[ids], params, act, lam)
            params = [(W - lr * dW, b - lr * db) for (W, b), (dW, db) in zip(params, grads)]
        for label, inputs, targets in [('train', X, y), ('val', Xv, yv)]:
            logits, _ = forward(inputs, params, act)
            history[label + '_loss'].append(loss_and_delta(logits, targets)[0])
            history[label + '_acc'].append(score(logits, targets))
    return params, history

spiral_runs = {}
spiral_rows = []
for name, widths in [('Linear', [2, 3]), ('ReLU MLP', [2, 64, 64, 3])]:
    params, history = fit_mlp(xs_tr, ys_tr, xs_va, ys_va, widths, 'relu', 250, .12, 64, 1e-4, 42)
    test_logits, _ = forward(xs_te, params, 'relu')
    spiral_runs[name] = (params, history)
    spiral_rows.append([name, history['train_loss'][-1], history['val_loss'][-1], history['val_acc'][-1], score(test_logits, ys_te)])
show_table(['Model', 'Final train CE', 'Final val CE', 'Final val accuracy', 'Final test accuracy'], spiral_rows)
METRICS['spiral'] = spiral_rows
fig, ax = plt.subplots(figsize=(7, 4))
for name, (_, history) in spiral_runs.items():
    line, = ax.plot(np.arange(1, 251), history['train_loss'], label=name + ' train')
    ax.plot(np.arange(1, 251), history['val_loss'], '--', color=line.get_color(), label=name + ' validation')
ax.set(xlabel='Epoch', ylabel='Cross-entropy', title='Spiral learning curves')
ax.legend(); fig.tight_layout(); finish_figure('q1d_learning_curves')
axis_values = np.linspace(-1.15, 1.15, 260)
gx, gy = np.meshgrid(axis_values, axis_values)
grid = np.c_[gx.ravel(), gy.ravel()]
fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharex=True, sharey=True)
for ax, (name, (params, _)) in zip(axes, spiral_runs.items()):
    predicted = np.argmax(forward(grid, params, 'relu')[0], axis=1).reshape(gx.shape)
    ax.contourf(gx, gy, predicted, levels=[-.5, .5, 1.5, 2.5], cmap='viridis', alpha=.3)
    ax.scatter(xs_va[:, 0], xs_va[:, 1], c=ys_va, cmap='viridis', s=13, edgecolors='k', linewidths=.2)
    ax.set(title=name, xlabel='Feature 1', ylabel='Feature 2', aspect='equal')
fig.tight_layout(); finish_figure('q1d_decision_regions')
nonlinear_prediction = forward(xs_va, spiral_runs['ReLU MLP'][0], 'relu')[0].argmax(axis=1)
wrong = nonlinear_prediction != ys_va
radii = np.linalg.norm(xs_va, axis=1)
region_rows = []
for name, region in [('Inner r < 0.35', radii < .35), ('Middle 0.35 <= r < 0.7', (radii >= .35) & (radii < .7)), ('Outer r >= 0.7', radii >= .7)]:
    region_rows.append([name, int(region.sum()), int((wrong & region).sum()), float(wrong[region].mean())])
show_table(['Validation region', 'Examples', 'Errors', 'Error rate'], region_rows)
METRICS['spiral_regions'] = region_rows

(im_tr, yd_tr), (im_va, yd_va), (im_te, yd_te) = split_data('digits.npz')
digit_mean = (im_tr.astype(np.float64) / 16).reshape(len(im_tr), 64).mean(axis=0)
xd_tr, xd_va, xd_te = [(im.astype(np.float64) / 16).reshape(len(im), 64) - digit_mean for im in (im_tr, im_va, im_te)]
print('Digits train / validation / test:', len(im_tr), len(im_va), len(im_te))
print('Training class counts:', np.bincount(yd_tr))
print('Validation class counts:', np.bincount(yd_va))
print('Test class counts:', np.bincount(yd_te))
assert np.max(np.abs(xd_tr.mean(axis=0))) < 1e-14
fig, axes = plt.subplots(2, 5, figsize=(8, 3.6))
for digit, ax in enumerate(axes.flat):
    ax.imshow(im_tr[np.flatnonzero(yd_tr == digit)[0]], cmap='gray', vmin=0, vmax=16)
    ax.set_title(str(digit)); ax.axis('off')
fig.suptitle('Raw training digits, one per class'); fig.tight_layout()
finish_figure('q2a_digits')

gradient_profiles = {}
gradient_ratio_rows = []
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, depth in zip(axes, (2, 6)):
    for act in ('sigmoid', 'tanh', 'relu'):
        profiles = []
        for seed in (11, 22, 33):
            params = init_mlp([64] + [48] * depth + [10], seed, 1.)
            _, grads = value_grad(xd_tr[:64], yd_tr[:64], params, act, 0.)
            rms = np.array([np.linalg.norm(dW) / np.sqrt(dW.size) for dW, db in grads])
            profiles.append(rms)
            gradient_ratio_rows.append([depth, act, seed, float(rms[0] / rms[-1])])
        gradient_profiles[(depth, act)] = np.stack(profiles)
        ax.semilogy(np.arange(1, depth + 2), np.median(profiles, axis=0), '-o', label=act)
    ax.set(xlabel='Weight layer (last = output)', ylabel='Median RMS weight gradient', title=f'{depth} hidden layers')
    ax.legend(); ax.grid(alpha=.2)
fig.tight_layout(); finish_figure('q2b_gradient_profiles')
show_table(['Depth', 'Activation', 'Seed', 'First / last RMS'], gradient_ratio_rows)
median_ratios = [[depth, act, float(np.median(profile[:, 0] / profile[:, -1]))] for (depth, act), profile in gradient_profiles.items()]
show_table(['Depth', 'Activation', 'Median first / last RMS'], median_ratios)
METRICS['gradient_ratios_by_seed'] = gradient_ratio_rows
METRICS['gradient_ratios_median'] = median_ratios

saturation_fractions = {}
scale_ratios = []
fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), constrained_layout=True)
for ax, act in zip(axes, ('sigmoid', 'tanh', 'relu')):
    fractions = []
    for scale in (.25, 1., 3.):
        params = init_mlp([64] + [48] * 6 + [10], seed=11, scale=scale)
        _, cache = forward(xd_tr[:64], params, act)
        fractions.append([float(np.mean(np.abs(activation_grad(a, act)) < .05)) for z, a in cache[:-1]])
        _, grads = value_grad(xd_tr[:64], yd_tr[:64], params, act, 0.)
        rms = [np.linalg.norm(dW) / np.sqrt(dW.size) for dW, db in grads]
        scale_ratios.append([act, scale, float(rms[0] / rms[-1])])
    fractions = np.asarray(fractions)
    saturation_fractions[act] = fractions
    heatmap = ax.imshow(fractions, vmin=0, vmax=1, cmap='magma', aspect='auto')
    for row in range(3):
        for col in range(6):
            ax.text(col, row, f'{fractions[row,col]:.2f}', ha='center', va='center', color='white' if fractions[row,col] < .6 else 'black', fontsize=8)
    ax.set(xticks=range(6), xticklabels=range(1, 7), yticks=range(3), yticklabels=['0.25', '1', '3'], xlabel='Hidden layer', ylabel='Initialization scale', title=act)
fig.colorbar(heatmap, ax=axes, label='Fraction with |activation derivative| < 0.05', shrink=.85)
finish_figure('q2c_derivative_heatmaps')
show_table(['Activation', 'Scale', 'First / last RMS gradient'], scale_ratios)
METRICS['scale_ratios'] = scale_ratios
METRICS['derivative_fractions'] = {k: v.tolist() for k, v in saturation_fractions.items()}

deep_runs = {}
deep_rows = []
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
for ax, act in zip(axes, ('sigmoid', 'tanh', 'relu')):
    params, history = fit_mlp(xd_tr, yd_tr, xd_va, yd_va, [64] + [48] * 6 + [10], act, 50, .08, 64, 0., 11, 1.)
    deep_runs[act] = (params, history)
    deep_rows.append([act, history['train_loss'][-1], history['val_loss'][-1], history['train_acc'][-1], history['val_acc'][-1]])
    ax.plot(range(1, 51), history['train_loss'], label='Clean train')
    ax.plot(range(1, 51), history['val_loss'], '--', label='Validation')
    ax.set(xlabel='Epoch', ylabel='Cross-entropy', title=act); ax.legend()
fig.tight_layout(); finish_figure('q2d_deep_learning')
show_table(['Activation', 'Final train CE', 'Final val CE', 'Final train accuracy', 'Final val accuracy'], deep_rows)
METRICS['deep_training'] = deep_rows

with np.load(DATA/'operator_fixture.npz',allow_pickle=False) as d:
    cx, ck, cb, px = [d[k] for k in ('X','W','b','pool')]

def conv_forward(X,K,b,stride=1,pad=0):
    if not isinstance(stride, (int, np.integer)) or stride <= 0 or not isinstance(pad, (int, np.integer)) or pad < 0:
        raise ValueError('Stride must be positive and padding nonnegative integers.')
    N, C, H, W = X.shape
    D, channels, kh, kw = K.shape
    if C != channels or b.shape != (D,):
        raise ValueError('Incompatible channels or biases.')
    ho = (H + 2 * pad - kh) // stride + 1
    wo = (W + 2 * pad - kw) // stride + 1
    if min(ho, wo) <= 0:
        raise ValueError('Kernel exceeds padded image.')
    padded = np.pad(X, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    output = np.empty((N, D, ho, wo), dtype=np.result_type(X, K, b))
    for i in range(ho):
        for j in range(wo):
            patch = padded[:, :, i*stride:i*stride+kh, j*stride:j*stride+kw]
            output[:, :, i, j] = np.einsum('nchw,dchw->nd', patch, K) + b
    return output, (X, K, b, stride, pad, padded)

hand_input = np.arange(1., 10.).reshape(1, 1, 3, 3)
hand_output, _ = conv_forward(hand_input, np.ones((1, 1, 2, 2)), np.zeros(1))
np.testing.assert_array_equal(hand_output[0, 0], [[12., 16.], [24., 28.]])
fixture_output, fixture_cache = conv_forward(cx, ck, cb, stride=2, pad=1)
assert fixture_output.shape == (2, 3, 3, 4)
print('Hand example:', hand_output[0, 0])
print('Rectangular fixture output shape:', fixture_output.shape)

def conv_backward(dout,cache):
    X, K, b, stride, pad, padded = cache
    d_padded = np.zeros_like(padded)
    dK = np.zeros_like(K)
    db = dout.sum(axis=(0, 2, 3))
    kh, kw = K.shape[-2:]
    for i in range(dout.shape[2]):
        for j in range(dout.shape[3]):
            rows, cols = slice(i*stride, i*stride+kh), slice(j*stride, j*stride+kw)
            patch = padded[:, :, rows, cols]
            upstream = dout[:, :, i, j]
            dK += np.einsum('nd,nchw->dchw', upstream, patch)
            d_padded[:, :, rows, cols] += np.einsum('nd,dchw->nchw', upstream, K)
    dX = d_padded[:, :, pad:-pad, pad:-pad] if pad else d_padded
    return dX, dK, db

U = np.random.default_rng(8).normal(size=fixture_output.shape)
conv_analytic = conv_backward(U, fixture_cache)
conv_fd_rows = []
for name, tensor, grad in zip(('X', 'K', 'b'), (cx, ck, cb), conv_analytic):
    for index in (0, tensor.size // 2, tensor.size - 1):
        original = tensor.flat[index]
        tensor.flat[index] = original + 1e-5
        plus = np.sum(conv_forward(cx, ck, cb, 2, 1)[0] * U)
        tensor.flat[index] = original - 1e-5
        minus = np.sum(conv_forward(cx, ck, cb, 2, 1)[0] * U)
        tensor.flat[index] = original
        numeric = (plus - minus) / 2e-5
        analytic = grad.flat[index]
        np.testing.assert_allclose(analytic, numeric, atol=1e-7, rtol=1e-5)
        conv_fd_rows.append([name, index, float(analytic), float(numeric), float(abs(analytic-numeric))])
show_table(['Tensor', 'Flat index', 'Analytic', 'Finite difference', 'Absolute error'], conv_fd_rows)
METRICS['convolution_finite_differences'] = conv_fd_rows

def pool_forward(X,k=2,stride=2,mode='max'):
    if mode not in ('max', 'avg') or not isinstance(k, (int, np.integer)) or k <= 0 or not isinstance(stride, (int, np.integer)) or stride <= 0:
        raise ValueError('Invalid pooling configuration.')
    N, C, H, W = X.shape
    ho, wo = (H - k) // stride + 1, (W - k) // stride + 1
    if min(ho, wo) <= 0:
        raise ValueError('Window exceeds image.')
    output = np.empty((N, C, ho, wo), dtype=X.dtype)
    locations = np.empty((N, C, ho, wo), dtype=np.int64) if mode == 'max' else None
    for i in range(ho):
        for j in range(wo):
            patch = X[:, :, i*stride:i*stride+k, j*stride:j*stride+k].reshape(N, C, k*k)
            if mode == 'max':
                locations[:, :, i, j] = patch.argmax(axis=-1)
                output[:, :, i, j] = patch.max(axis=-1)
            else:
                output[:, :, i, j] = patch.mean(axis=-1)
    return output, (X.shape, k, stride, mode, locations)

def pool_backward(dout,cache):
    shape, k, stride, mode, locations = cache
    dX = np.zeros(shape, dtype=dout.dtype)
    n, c = np.arange(shape[0])[:, None], np.arange(shape[1])[None, :]
    for i in range(dout.shape[2]):
        for j in range(dout.shape[3]):
            if mode == 'max':
                loc = locations[:, :, i, j]
                dX[n, c, i*stride + loc//k, j*stride + loc%k] += dout[:, :, i, j]
            else:
                dX[:, :, i*stride:i*stride+k, j*stride:j*stride+k] += dout[:, :, i, j, None, None] / (k*k)
    return dX

oracle_rows = []
oracle_rng = np.random.default_rng(8)
for stride, pad in ((1, 0), (1, 1), (2, 1)):
    output, cache = conv_forward(cx, ck, cb, stride, pad)
    upstream = oracle_rng.normal(size=output.shape)
    gradients = conv_backward(upstream, cache)
    tx, tk, tb = [torch.tensor(a, dtype=torch.float64, requires_grad=True) for a in (cx, ck, cb)]
    reference = F.conv2d(tx, tk, tb, stride=stride, padding=pad)
    reference.backward(torch.tensor(upstream, dtype=torch.float64))
    errors = []
    for actual, expected in zip((output,) + gradients, (reference.detach().numpy(), tx.grad.numpy(), tk.grad.numpy(), tb.grad.numpy())):
        np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=1e-9)
        errors.append(float(np.max(np.abs(actual - expected))))
    oracle_rows.append(['conv', stride, pad, max(errors)])
for stride in (1, 2):
    for mode in ('max', 'avg'):
        output, cache = pool_forward(px, 2, stride, mode)
        upstream = oracle_rng.normal(size=output.shape)
        gradient = pool_backward(upstream, cache)
        tx = torch.tensor(px, dtype=torch.float64, requires_grad=True)
        reference = F.max_pool2d(tx, 2, stride) if mode == 'max' else F.avg_pool2d(tx, 2, stride)
        reference.backward(torch.tensor(upstream, dtype=torch.float64))
        np.testing.assert_allclose(output, reference.detach().numpy(), atol=1e-9, rtol=1e-9)
        np.testing.assert_allclose(gradient, tx.grad.numpy(), atol=1e-9, rtol=1e-9)
        oracle_rows.append([mode + ' pool', stride, 0, float(max(np.max(np.abs(output - reference.detach().numpy())), np.max(np.abs(gradient - tx.grad.numpy()))))])
tied = np.ones((1, 1, 2, 2), dtype=np.float64)
for mode in ('max', 'avg'):
    output, cache = pool_forward(tied, 2, 2, mode)
    gradient = pool_backward(np.ones_like(output), cache)
    tx = torch.tensor(tied, dtype=torch.float64, requires_grad=True)
    reference = F.max_pool2d(tx, 2, 2) if mode == 'max' else F.avg_pool2d(tx, 2, 2)
    reference.sum().backward()
    expected = np.array([[[[1., 0.], [0., 0.]]]]) if mode == 'max' else np.full_like(tied, .25)
    np.testing.assert_array_equal(gradient, expected)
    np.testing.assert_allclose(gradient, tx.grad.numpy(), atol=1e-9, rtol=1e-9)
    print(mode, 'tie-case input gradient:', gradient[0, 0])
show_table(['Operator', 'Stride', 'Padding', 'Largest absolute output/gradient error'], oracle_rows)
METRICS['operator_oracle_tests'] = oracle_rows

filters=np.array([[[[-1.,0,1],[-2,0,2],[-1,0,1]]],[[[-1.,-2,-1],[0,0,0],[1,2,1]]]])
digit_three = im_tr[np.flatnonzero(yd_tr == 3)[0]].astype(np.float64) / 16
canvas = np.zeros((1, 1, 16, 16), dtype=np.float64)
canvas[:, :, 4:12, 4:12] = digit_three
shifted_canvas = np.zeros_like(canvas)
shifted_canvas[:, :, 4:12, 5:13] = digit_three
original_maps, _ = conv_forward(canvas, filters, np.zeros(2), 1, 1)
shifted_maps, _ = conv_forward(shifted_canvas, filters, np.zeros(2), 1, 1)
original_pool, _ = pool_forward(original_maps, 2, 2, 'max')
shifted_pool, _ = pool_forward(shifted_maps, 2, 2, 'max')
equivariance_error = float(np.max(np.abs(shifted_maps[..., 1:] - original_maps[..., :-1])))
np.testing.assert_allclose(equivariance_error, 0., atol=1e-12)
limit = float(max(np.max(np.abs(original_maps)), np.max(np.abs(shifted_maps))))
fig, axes = plt.subplots(2, 5, figsize=(12, 5), constrained_layout=True)
for row, (image, maps, pools, label) in enumerate([(canvas, original_maps, original_pool, 'Original'), (shifted_canvas, shifted_maps, shifted_pool, 'Right by 1')]):
    axes[row, 0].imshow(image[0, 0], cmap='gray', vmin=0, vmax=1)
    axes[row, 0].set_title(label)
    for channel, name in enumerate(('Horizontal', 'Vertical')):
        axes[row, channel+1].imshow(maps[0, channel], cmap='coolwarm', vmin=-limit, vmax=limit)
        axes[row, channel+1].set_title(name + ' response')
        signed = axes[row, channel+3].imshow(pools[0, channel], cmap='coolwarm', vmin=-limit, vmax=limit)
        axes[row, channel+3].set_title(name + ' pooled')
    for ax in axes[row]: ax.axis('off')
fig.colorbar(signed, ax=axes[:, 1:].ravel().tolist(), label='Signed filter response', shrink=.8)
finish_figure('q3d_equivariance_maps')
print('Aligned convolution maximum error:', equivariance_error)
impulses = np.zeros((3, 1, 4, 4), dtype=np.float64)
impulses[0, 0, 0, 0] = 1.
impulses[1, 0, 0, 1] = 1.
impulses[2, 0, 0, 2] = 1.
impulse_pools, _ = pool_forward(impulses, 2, 2, 'max')
assert np.array_equal(impulse_pools[0], impulse_pools[1])
assert not np.array_equal(impulse_pools[1], impulse_pools[2])
fig, axes = plt.subplots(2, 3, figsize=(7, 4.5))
for j, label in enumerate(('Original', 'Within-window shift', 'Boundary-crossing shift')):
    axes[0, j].imshow(impulses[j, 0], cmap='gray', vmin=0, vmax=1); axes[0, j].set_title(label, fontsize=9)
    axes[1, j].imshow(impulse_pools[j, 0], cmap='gray', vmin=0, vmax=1)
    axes[1, j].set_title('2 x 2 max pool', fontsize=9)
    for i in range(2): axes[i, j].axis('off')
fig.tight_layout(); finish_figure('q3d_pooling_impulses')
print('Within-window unchanged:', np.array_equal(impulse_pools[0], impulse_pools[1]))
print('Crossing-window unchanged:', np.array_equal(impulse_pools[1], impulse_pools[2]))
conv_parameters = ck.size + cb.size
dense_parameters = int(np.prod(cx.shape[1:]) * np.prod(fixture_output.shape[1:]) + np.prod(fixture_output.shape[1:]))
print('Convolution parameters:', conv_parameters, '| Dense parameters:', dense_parameters)
METRICS['equivariance_error'] = equivariance_error
METRICS['operator_parameter_counts'] = [conv_parameters, dense_parameters]

def render_digits(images,shifts):
    pixels = torch.as_tensor(np.asarray(images, dtype=np.float32) / 16, dtype=torch.float32, device='cpu')
    shifts = np.asarray(shifts)
    if pixels.ndim != 3 or tuple(pixels.shape[1:]) != (8, 8) or shifts.shape != (len(pixels), 2):
        raise ValueError('Expected images (N,8,8) and shifts (N,2).')
    if not np.issubdtype(shifts.dtype, np.integer) or np.any(np.abs(shifts) > 4):
        raise ValueError('Shifts must be integers in [-4,4].')
    output = torch.zeros((len(pixels), 1, 16, 16), dtype=torch.float32, device='cpu')
    for n, (dy, dx) in enumerate(shifts):
        output[n, 0, 4+dy:12+dy, 4+dx:12+dx] = pixels[n]
    return output

def directions(distance):
    return [(0, 0)] if distance == 0 else [(-distance, 0), (distance, 0), (0, -distance), (0, distance)]

known_shifts = np.tile(np.array([[3, -4]]), (4, 1))
centered_examples = render_digits(im_tr[:4], np.zeros((4, 2), dtype=np.int64))
shifted_examples = render_digits(im_tr[:4], known_shifts)
torch.testing.assert_close(shifted_examples[:, 0, 7:15, 0:8], torch.tensor(im_tr[:4].astype(np.float32)/16), rtol=0, atol=0)
for shift in [(0, 0), (-4, -4), (4, 4), (3, -4)]:
    rendered = render_digits(im_tr, np.tile(np.array([shift]), (len(im_tr), 1)))
    torch.testing.assert_close(rendered.sum(dim=(1, 2, 3)), torch.tensor(im_tr.astype(np.float32).sum(axis=(1, 2))/16), rtol=0, atol=0)
assert centered_examples.dtype == torch.float32 and centered_examples.device.type == 'cpu'
fig, axes = plt.subplots(2, 4, figsize=(8, 4.3))
for j in range(4):
    for i, images in enumerate((centered_examples, shifted_examples)):
        axes[i, j].imshow(images[j, 0], cmap='gray', vmin=0, vmax=1)
        axes[i, j].set_title(f'True {yd_tr[j]} | ' + ('centered' if i == 0 else 'shift (3,-4)'), fontsize=9)
        axes[i, j].axis('off')
fig.tight_layout(); finish_figure('q4a_translation_benchmark')
print('Exact placement and total intensity checks passed.')
print('Cardinal evaluation shifts:', {d: directions(d) for d in range(5)})

def make_model(kind):
    if kind == 'MLP':
        return nn.Sequential(nn.Flatten(), nn.Linear(256, 24), nn.ReLU(), nn.Linear(24, 10))
    if kind == 'CNN':
        return nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(),
                             nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                             nn.Conv2d(16, 24, 3, padding=1), nn.ReLU(),
                             nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(), nn.Linear(96, 10))
    raise ValueError(kind)

def evaluate_torch(model,X,y):
    model.eval()
    targets = torch.as_tensor(y, dtype=torch.long, device='cpu')
    total_loss, predictions = 0., []
    with torch.no_grad():
        for begin in range(0, len(X), 64):
            logits = model(X[begin:begin+64].to(DEVICE))
            total_loss += F.cross_entropy(logits, targets[begin:begin+64].to(DEVICE), reduction='sum').item()
            predictions.append(logits.argmax(dim=1).cpu().numpy())
    return total_loss / len(X), np.concatenate(predictions)

def train_torch(kind,augment,seed=42,epochs=20):
    torch.manual_seed(seed)
    order_rng=np.random.default_rng(seed+100)
    shift_rng=np.random.default_rng(seed+200)
    model=make_model(kind).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=.003)
    clean_train = render_digits(im_tr, np.zeros((len(im_tr), 2), dtype=np.int64))
    clean_val = render_digits(im_va, np.zeros((len(im_va), 2), dtype=np.int64))
    targets = torch.tensor(yd_tr, dtype=torch.long, device=DEVICE)
    history = {key: [] for key in ('train_loss', 'val_loss', 'train_acc', 'val_acc')}
    best_accuracy, best_state, best_epoch = -1., None, 0
    for epoch in range(epochs):
        model.train()
        order = order_rng.permutation(len(im_tr))
        for begin in range(0, len(im_tr), 64):
            ids = order[begin:begin+64]
            if augment:
                shifts = shift_rng.integers(-3, 4, size=(len(ids), 2))
                inputs = render_digits(im_tr[ids], shifts)
            else:
                inputs = clean_train[ids]
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(inputs.to(DEVICE)), targets[ids])
            loss.backward()
            optimizer.step()
        train_loss, train_pred = evaluate_torch(model, clean_train, yd_tr)
        val_loss, val_pred = evaluate_torch(model, clean_val, yd_va)
        train_acc = float(np.mean(train_pred == yd_tr))
        val_acc = float(np.mean(val_pred == yd_va))
        for key, value in zip(history, (train_loss, val_loss, train_acc, val_acc)):
            history[key].append(value)
        if val_acc > best_accuracy:
            best_accuracy, best_epoch = val_acc, epoch + 1
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    return model, history, best_epoch

parameter_counts = {}
for kind in ('MLP', 'CNN'):
    model = make_model(kind)
    parameter_counts[kind] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    with torch.no_grad():
        assert model(centered_examples).shape == (4, 10)
print('Trainable parameters:', parameter_counts)
parameter_difference = abs(parameter_counts['MLP']-parameter_counts['CNN']) / max(parameter_counts.values())
assert parameter_difference < .15
print('Relative count difference:', parameter_difference)
METRICS['torch_parameter_counts'] = parameter_counts

image_runs = {}
checkpoint_rows = []
Path('checkpoints').mkdir(exist_ok=True)
for kind in ('MLP', 'CNN'):
    for augment in (False, True):
        condition = kind + (' augmented' if augment else ' centered')
        begin = time.perf_counter()
        model, history, best_epoch = train_torch(kind, augment, seed=42, epochs=20)
        elapsed = time.perf_counter() - begin
        image_runs[condition] = {'model': model, 'history': history, 'best_epoch': best_epoch, 'seconds': elapsed}
        best_accuracy = history['val_acc'][best_epoch - 1]
        assert best_epoch == int(np.argmax(history['val_acc'])) + 1
        checkpoint_rows.append([condition, elapsed, best_epoch, best_accuracy])
        torch.save(model.state_dict(), Path('checkpoints') / (condition.replace(' ', '_').lower() + '.pt'))
        print(f'{condition}: completed 20 epochs; selected epoch {best_epoch}, val accuracy {best_accuracy:.6f}, {elapsed:.2f}s')
show_table(['Condition', 'Training seconds', 'Best validation epoch', 'Best clean validation accuracy'], checkpoint_rows)
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for condition, run in image_runs.items():
    h, best = run['history'], run['best_epoch']
    line, = axes[0].plot(range(1, 21), h['train_loss'], label=condition)
    color = line.get_color()
    axes[1].plot(range(1, 21), h['val_loss'], color=color, label=condition)
    axes[2].plot(range(1, 21), h['val_acc'], color=color, label=condition)
    for ax, values in zip(axes, (h['train_loss'], h['val_loss'], h['val_acc'])):
        ax.scatter(best, values[best-1], marker='*', s=95, color=color, edgecolors='black', linewidths=.4, zorder=5)
for ax, title, ylabel in zip(axes, ('Clean training CE', 'Clean validation CE', 'Clean validation accuracy'), ('Cross-entropy', 'Cross-entropy', 'Accuracy')):
    ax.set(title=title, xlabel='Epoch', ylabel=ylabel)
axes[0].legend(fontsize=8); fig.tight_layout(); finish_figure('q4c_factorial_learning')
METRICS['checkpoints'] = checkpoint_rows

robust_results = {}
robust_rows = []
all_distance_rows = []
centered_test = render_digits(im_te, np.zeros((len(im_te), 2), dtype=np.int64))
for condition, run in image_runs.items():
    model = run['model']
    _, centered_pred = evaluate_torch(model, centered_test, yd_te)
    clean_accuracy = float(np.mean(centered_pred == yd_te))
    measures = {key: [] for key in ('mean_accuracy', 'robust_accuracy', 'consistency')}
    predictions_by_distance = {}
    for distance in range(5):
        predictions = []
        for shift in directions(distance):
            inputs = render_digits(im_te, np.tile(np.array([shift]), (len(im_te), 1)))
            _, pred = evaluate_torch(model, inputs, yd_te)
            predictions.append(pred)
        predictions = np.stack(predictions)
        predictions_by_distance[distance] = predictions
        correct = predictions == yd_te[None, :]
        measures['mean_accuracy'].append(float(correct.mean()))
        measures['robust_accuracy'].append(float(correct.all(axis=0).mean()))
        measures['consistency'].append(float((predictions == centered_pred[None, :]).mean()))
        assert measures['robust_accuracy'][-1] <= measures['mean_accuracy'][-1] + 1e-15
        all_distance_rows.append([condition, distance] + [measures[key][-1] for key in measures])
    robust_results[condition] = dict(measures, predictions=predictions_by_distance, centered_predictions=centered_pred)
    robust_rows.append([condition, clean_accuracy, measures['mean_accuracy'][4], measures['robust_accuracy'][4], measures['consistency'][4]])
show_table(['Condition', 'Clean accuracy', 'Distance-4 mean accuracy', 'Distance-4 robust accuracy', 'Distance-4 consistency'], robust_rows)
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
for condition, result in robust_results.items():
    for ax, key in zip(axes, ('mean_accuracy', 'robust_accuracy')):
        ax.plot(range(5), result[key], '-o', label=condition)
for ax, title in zip(axes, ('Mean accuracy over directions', 'Correct in every direction')):
    ax.set(xlabel='Translation distance (pixels)', ylabel='Accuracy', title=title, xticks=range(5), ylim=(0, 1.03))
    ax.grid(alpha=.2)
axes[0].legend(fontsize=8); fig.tight_layout(); finish_figure('q4d_robustness')
right_index = directions(4).index((0, 4))
cnn_right = robust_results['CNN centered']['predictions'][4][right_index]
matrix = confusion_matrix(yd_te, cnn_right, labels=np.arange(10))
fig, ax = plt.subplots(figsize=(6, 5.4))
ConfusionMatrixDisplay(matrix, display_labels=np.arange(10)).plot(ax=ax, cmap='Blues', colorbar=False)
ax.set_title('Centered CNN: test digits shifted right by 4')
fig.tight_layout(); finish_figure('q4d_confusion_right4')
mlp_right = robust_results['MLP centered']['predictions'][4][right_index]
aug_cnn_right = robust_results['CNN augmented']['predictions'][4][right_index]
failure_ids = np.flatnonzero((mlp_right != yd_te) & (aug_cnn_right == yd_te))
print('Available paired failures (centered MLP wrong, augmented CNN correct):', len(failure_ids))
chosen_ids = failure_ids[:3]
if len(chosen_ids):
    examples = render_digits(im_te[chosen_ids], np.tile(np.array([[0, 4]]), (len(chosen_ids), 1)))
    fig, axes = plt.subplots(1, len(chosen_ids), figsize=(3.1*len(chosen_ids), 3), squeeze=False)
    for ax, example, idx in zip(axes.flat, examples, chosen_ids):
        ax.imshow(example[0], cmap='gray', vmin=0, vmax=1)
        ax.set_title(f'Test index {idx} | true {yd_te[idx]}\nMLP {mlp_right[idx]} | augmented CNN {aug_cnn_right[idx]}', fontsize=10)
        ax.axis('off')
    fig.tight_layout(); finish_figure('q4d_paired_failures')
METRICS['robustness_summary'] = robust_rows
METRICS['robustness_all_distances'] = all_distance_rows
METRICS['right4_confusion'] = matrix.tolist()
METRICS['paired_failure_count'] = int(len(failure_ids))
METRICS['paired_failure_examples'] = [[int(i), int(yd_te[i]), int(mlp_right[i]), int(aug_cnn_right[i])] for i in chosen_ids]
METRICS['histories'] = {'spiral': {k: v[1] for k, v in spiral_runs.items()}, 'deep': {k: v[1] for k, v in deep_runs.items()}, 'image': {k: v['history'] for k, v in image_runs.items()}}
METRICS['versions'] = {'python': platform.python_version(), 'numpy': np.__version__, 'torch': torch.__version__}
METRICS['total_seconds'] = time.perf_counter() - start_time
(RESULTS / 'metrics.json').write_text(json.dumps(METRICS, indent=2))
print('All requested experiments completed; measured results saved to results/metrics.json.')
