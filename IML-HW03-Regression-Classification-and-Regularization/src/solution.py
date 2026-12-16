# Export of completed notebook code cells, in original execution order.
# Run from repository root. See README for dependencies.

# %% Notebook cell 2
import os

os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

# %% Notebook cell 3
from hashlib import blake2s

# Notebook-only matplotlib inline magic omitted in Python export.

import platform
import time
import numpy as np
import scipy
import sklearn
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from scipy.fft import dctn, idctn
from scipy.optimize import minimize
from scipy.special import expit, softmax, logsumexp
from sklearn.datasets import load_digits, load_sample_image, make_circles
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures

SEED = 42
STUDENT_ID = "402101996"
student_id = STUDENT_ID.strip()
if not student_id:
    raise ValueError("Enter your student ID in STUDENT_ID, then rerun this cell.")
student_seed = int.from_bytes(blake2s(student_id.encode(), digest_size=4).digest(), "little")
EXPERIMENT_SEEDS = tuple(map(int, np.random.SeedSequence(student_seed).generate_state(3)))
print("Part C seeds:", EXPERIMENT_SEEDS)
QUICK_CHECK = False
GD_STEPS = 2000 if QUICK_CHECK else 30000
LOGIT_STEPS = 60 if QUICK_CHECK else 600
SOFTMAX_STEPS = 25 if QUICK_CHECK else 350

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})
print(f"Python {platform.python_version()} | NumPy {np.__version__} | "
      f"SciPy {scipy.__version__} | scikit-learn {sklearn.__version__}")
print(f"{'Quick check' if QUICK_CHECK else 'Full run'} | CPU | seed {SEED}")

# %% Notebook cell 4
class ExerciseIncomplete(NotImplementedError):
    pass


def run_check(check):
    try:
        check()
    except ExerciseIncomplete as error:
        print(f"Waiting for {error}")
        return False
    return True


def table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |",
             "| " + " | ".join(["---"] * len(headers)) + " |"]
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
    display(Markdown("\n".join(lines)))


def add_bias(X):
    return np.column_stack((np.ones(len(X)), X))


def rmse(y, pred):
    return float(np.sqrt(np.mean((y - pred) ** 2)))


def r_squared(y, pred):
    return float(1 - np.sum((y - pred) ** 2) / np.sum((y - np.mean(y)) ** 2))


def check_derivative(value_grad, w, atol=1e-6):
    loss, analytic = value_grad(w)
    numeric = np.empty_like(w)
    eps = 1e-5
    for index in np.ndindex(w.shape):
        plus, minus = w.copy(), w.copy()
        plus[index] += eps
        minus[index] -= eps
        numeric[index] = (value_grad(plus)[0] - value_grad(minus)[0]) / (2 * eps)
    np.testing.assert_allclose(analytic, numeric, rtol=1e-4, atol=atol)

# %% Notebook cell 6
def least_squares(X, Y, lam=0.0, weights=None):
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    if weights is not None:
        root_weights = np.sqrt(np.asarray(weights, dtype=float))
        X = X * root_weights[:, None]
        Y = Y * (root_weights if Y.ndim == 1 else root_weights[:, None])
    if lam > 0:
        n_features = X.shape[1]
        ridge_rows = np.sqrt(lam) * np.eye(n_features)[1:]
        X = np.vstack((X, ridge_rows))
        Y = np.concatenate((Y, np.zeros((n_features - 1, *Y.shape[1:]))), axis=0)
    W, _, _, _ = np.linalg.lstsq(X, Y, rcond=None)
    return W


def squared_terms(X, y, w):
    residual = X @ w - y
    return float(0.5 * np.sum(residual**2) / len(X)), X.T @ residual / len(X)


def gradient_step(w, grad, lr):
    return w - lr * grad

# %% Notebook cell 7
def check_linear():
    X = np.array([[1., -2], [1., -1], [1., 0], [1., 1], [1., 2]])
    y = 3 + 2 * X[:, 1]
    np.testing.assert_allclose(least_squares(X, y), [3, 2], atol=1e-10)
    np.testing.assert_allclose(least_squares(X, y, lam=10), [3, 1], atol=1e-10)
    np.testing.assert_allclose(least_squares(X, 4 * np.ones(5), lam=100), [4, 0], atol=1e-10)
    Y = np.column_stack((y, y**2))
    q = np.array([1., 4, 2, 3, 1])
    got = least_squares(X, Y, lam=0.7, weights=q)
    expected = np.linalg.solve(X.T @ (q[:, None] * X) + np.diag([0., 0.7]),
                               X.T @ (q[:, None] * Y))
    np.testing.assert_allclose(got, expected, atol=1e-10)
    singular = np.column_stack((X, X[:, 1]))
    fitted = least_squares(singular, y)
    np.testing.assert_allclose(singular @ fitted, y, atol=1e-10)
    check_derivative(lambda w: squared_terms(X, y, w), np.array([0.3, -0.2]))
    w = np.array([1., 2.])
    np.testing.assert_allclose(gradient_step(w, np.array([2., -1.]), 0.1), [0.8, 2.1])
    np.testing.assert_array_equal(w, [1, 2])
    print("Least-squares and gradient checks passed.")


linear_ready = run_check(check_linear)

# %% Notebook cell 8
rng = np.random.default_rng(SEED)
sensor_x = np.sort(rng.uniform(-2, 2, 80))
sensor_sigma = 0.15 + 0.45 * (sensor_x + 2)
sensor_mean = 1.5 + 2 * sensor_x
sensor_y = sensor_mean + sensor_sigma * rng.normal(size=len(sensor_x))
sensor_X = add_bias(sensor_x)
sensor_grid = np.linspace(-2.5, 2.5, 200)
sensor_grid_X = add_bias(sensor_grid)

fig, ax = plt.subplots(figsize=(7, 3.5), constrained_layout=True)
ax.errorbar(sensor_x, sensor_y, yerr=sensor_sigma, fmt=".", alpha=0.6, label="Measurements ± 1 SD")
ax.plot(sensor_grid, 1.5 + 2 * sensor_grid, "k--", label="True mean")
ax.set(xlabel="Input", ylabel="Measured response")
ax.legend()
plt.show()


def fit_linear_gd(X, y, lr, steps):
    w = np.zeros(X.shape[1])
    history = []
    for step in range(steps + 1):
        loss, grad = squared_terms(X, y, w)
        history.append({"step": step, "loss": loss, "w": w.copy()})
        if step == steps or loss > 1e10 or not np.isfinite(loss):
            break
        w = gradient_step(w, grad, lr)
    return history

# %% Notebook cell 10
GD_FACTOR = 0.5

if linear_ready and GD_FACTOR is not None:
    assert np.isfinite(GD_FACTOR) and 0 < GD_FACTOR < 2
    standardized = (sensor_x - sensor_x.mean()) / sensor_x.std()
    designs = {"Raw x": sensor_X, "Standardized x": add_bias(standardized),
               "100x": add_bias(100 * sensor_x), "x + 10": add_bias(sensor_x + 10)}
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), constrained_layout=True)
    rows = []
    for name, X in designs.items():
        eig, directions = np.linalg.eigh(X.T @ X / len(X))
        lr = GD_FACTOR / eig[-1]
        optimum = least_squares(X, sensor_y)
        energy = eig * (directions.T @ optimum)**2
        scaled_eig = GD_FACTOR * (eig / eig[-1])
        with np.errstate(divide="ignore"):
            log_contraction = 2 * np.log1p(-np.minimum(scaled_eig, 2 - scaled_eig))
        fractions = energy / energy.sum()
        lower = 0
        upper = max(1, int(np.ceil(np.log(0.01) / log_contraction.max())))
        while upper - lower > 1:
            mid = (lower + upper) // 2
            if fractions @ np.exp(mid * log_contraction) <= 0.01:
                upper = mid
            else:
                lower = mid
        predicted_steps = upper
        floor = squared_terms(X, sensor_y, optimum)[0]
        history = fit_linear_gd(X, sensor_y, lr, GD_STEPS)
        updates = [entry["step"] for entry in history]
        weights = np.array([entry["w"] for entry in history])
        gap = np.maximum([entry["loss"] - floor for entry in history], 0)
        relative_gap = gap / gap[0]
        gradient = [np.linalg.norm(squared_terms(X, sensor_y, w)[1]) for w in weights]
        distance = np.linalg.norm(weights - optimum, axis=1)
        for ax, values in zip(axes, (relative_gap, gradient, distance)):
            ax.semilogy(updates, np.maximum(values, 1e-15), label=name)
            ax.set_xscale("symlog", linthresh=10)
        hit = np.flatnonzero(relative_gap <= 0.01)
        prediction_gap = rmse(X @ optimum, X @ weights[-1])
        rows.append((name, f"{eig[-1] / eig[0]:.3g}", f"{lr:.3g}",
                     predicted_steps, updates[hit[0]] if len(hit) else f">{GD_STEPS}",
                     f"{relative_gap[-1]:.2%}", f"{gap[-1]:.3g}",
                     f"{gradient[-1]:.3g}", f"{distance[-1]:.3g}",
                     f"{prediction_gap:.3g}"))
    axes[0].axhline(0.01, color="gray", ls="--")
    for ax, label in zip(axes, ("Relative objective gap", "Gradient norm", "Distance to OLS")):
        ax.set(xlabel="Updates", ylabel=label)
    axes[0].legend(fontsize=7)
    plt.show()
    table(("Design", "Condition number", "Step size", "Predicted updates", "Observed updates",
           "Final relative gap", "Final gap", "Final gradient norm", "Final coefficient distance",
           "Prediction RMSE vs. OLS"), rows)
else:
    print("A1: finish the checks and enter GD_FACTOR.")

# %% Notebook cell 13
def sensor_wls(X, y, sigma):
    return least_squares(X, y, weights=1 / sigma**2)


def check_sensor_wls():
    fitted = sensor_wls(np.ones((2, 1)), np.array([0., 10.]), np.array([1., 10.]))
    passed = np.allclose(fitted, [10 / 101])
    if passed:
        print("WLS precision check passed.")
    else:
        print("WLS precision check failed. Inspect the two-point fit:", fitted)
    return passed


wls_ready = linear_ready and check_sensor_wls()
if wls_ready:
    sensor_fits = {
        "OLS": least_squares(sensor_X, sensor_y),
        "WLS": sensor_wls(sensor_X, sensor_y, sensor_sigma),
    }
    table(("Fit", "Intercept", "Slope", "Training RMSE", "True-mean RMSE"),
          [(name, f"{w[0]:.3f}", f"{w[1]:.3f}", f"{rmse(sensor_y, sensor_X @ w):.3f}",
            f"{rmse(sensor_mean, sensor_X @ w):.3f}") for name, w in sensor_fits.items()])
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2), constrained_layout=True)
    axes[0].scatter(sensor_x, sensor_y, s=14, alpha=0.5)
    axes[0].plot(sensor_grid, 1.5 + 2 * sensor_grid, "k--", label="True mean")
    for name, w in sensor_fits.items():
        axes[0].plot(sensor_grid, sensor_grid_X @ w, label=name)
    residual = sensor_y - sensor_X @ sensor_fits["WLS"]
    axes[1].scatter(sensor_x, residual, s=16)
    axes[2].scatter(sensor_x, residual / sensor_sigma, s=16)
    for ax, title in zip(axes, ("Fits", "WLS residual", "Residual / noise SD")):
        ax.set(title=title, xlabel="Input")
    axes[0].legend(fontsize=8)
    axes[1].axhline(0, color="black", lw=0.7)
    axes[2].axhline(0, color="black", lw=0.7)
    plt.show()
elif not linear_ready:
    print("A2: complete least_squares first.")

# %% Notebook cell 14
sensor_seeds = np.arange(20)
sensor_methods = ("OLS", "WLS")
sensor_errors = np.empty((len(sensor_seeds), len(sensor_methods)))
sensor_training_errors = np.empty_like(sensor_errors)

for i, seed in enumerate(sensor_seeds):
    response = sensor_mean + sensor_sigma * np.random.default_rng(seed).normal(size=len(sensor_x))
    fits = (least_squares(sensor_X, response), sensor_wls(sensor_X, response, sensor_sigma))
    for j, weights in enumerate(fits):
        predicted = sensor_X @ weights
        sensor_errors[i, j] = rmse(sensor_mean, predicted)
        sensor_training_errors[i, j] = rmse(response, predicted)

ties = np.isclose(sensor_errors[:, 0], sensor_errors[:, 1], rtol=0, atol=1e-12)
fig, ax = plt.subplots(figsize=(8, 3.5), constrained_layout=True)
for j, method in enumerate(sensor_methods):
    ax.plot(sensor_seeds, sensor_errors[:, j], "o-", label=method)
ax.set(xlabel="Noise seed", ylabel="True-mean RMSE", xticks=sensor_seeds)
ax.legend()
plt.show()
table(("Method", "Mean true-mean RMSE", "Wins", "Seed 0 true-mean RMSE", "Seed 0 training RMSE"),
      [(method, f"{sensor_errors[:, j].mean():.4f}",
        int(np.sum((sensor_errors[:, j] < sensor_errors[:, 1 - j]) & ~ties)),
        f"{sensor_errors[0, j]:.4f}", f"{sensor_training_errors[0, j]:.4f}")
       for j, method in enumerate(sensor_methods)])
print(f"Ties: {ties.sum()} | OLS training RMSE no higher in "
      f"{np.sum(sensor_training_errors[:, 0] <= sensor_training_errors[:, 1] + 1e-12)} of 20 draws")

# %% Notebook cell 17
digits = load_digits()
digit_images = digits.images / 16.0
digit_labels = digits.target
all_indices = np.arange(len(digit_labels))
train_ids, heldout_ids = train_test_split(
    all_indices, test_size=720, stratify=digit_labels, random_state=SEED)
val_ids, test_ids = train_test_split(
    heldout_ids, test_size=360, stratify=digit_labels[heldout_ids], random_state=SEED)

VISIBLE_ROWS = 4
INPUT_NOISE = 0.15
RIDGE_GRID = np.logspace(-2, 4, 13)
completion_train, _ = train_test_split(
    train_ids, train_size=40, stratify=digit_labels[train_ids], random_state=SEED)

fig, axes = plt.subplots(1, 10, figsize=(10, 1.5), constrained_layout=True)
for digit, ax in enumerate(axes):
    index = train_ids[np.flatnonzero(digit_labels[train_ids] == digit)[0]]
    ax.imshow(digit_images[index], cmap="gray", vmin=0, vmax=1)
    ax.set_title(str(digit))
    ax.axis("off")
plt.show()
print(f"{len(train_ids)} training / {len(val_ids)} validation / {len(test_ids)} test images")


def completion_data(visible_rows, noise, seed=SEED):
    assert visible_rows in (2, 3, 4, 5, 6)
    rng = np.random.default_rng(seed)
    observed = digit_images[:, :visible_rows] + noise * rng.normal(
        size=digit_images[:, :visible_rows].shape)
    return add_bias(observed.reshape(len(observed), -1)), digit_images[:, visible_rows:].reshape(len(observed), -1)


def plot_completions(run, ids):
    rows = run["visible_rows"]
    X, Y = run["X"], run["Y"]
    prediction = (X[ids] @ run["W"]).reshape(-1, 8 - rows, 8)
    fig, axes = plt.subplots(len(ids), 4, figsize=(7.5, 2 * len(ids)),
                             squeeze=False, constrained_layout=True)
    fig.suptitle(f"Ridge λ={run['lam']:g} · {rows} observed rows · input noise SD {run['noise']}", fontsize=10)
    for k, (axrow, index) in enumerate(zip(axes, ids)):
        observed = np.full((8, 8), np.nan)
        observed[:rows] = X[index, 1:].reshape(rows, 8)
        completed = observed.copy()
        completed[rows:] = prediction[k]
        error = np.full((8, 8), np.nan)
        error[rows:] = np.abs(prediction[k] - digit_images[index, rows:])
        for ax, image, title in zip(axrow, (digit_images[index], observed, completed, error),
                                    ("Original", "Observed", "Completed", "Hidden-pixel error")):
            ax.imshow(image, cmap="magma" if title.endswith("error") else "gray", vmin=0, vmax=1)
            ax.set_title(title, fontsize=9)
            ax.axis("off")
    plt.show()

# %% Notebook cell 19
def completion_sweep(noise):
    X, Y = completion_data(VISIBLE_ROWS, noise)
    A, B = X[completion_train], Y[completion_train]
    centered = A[:, 1:] - A[:, 1:].mean(axis=0)
    spectrum = np.linalg.eigvalsh(centered.T @ centered).clip(min=0)
    grid = list(RIDGE_GRID)
    runs = {}

    def fit_one(lam):
        W = least_squares(A, B, lam=lam)
        runs[lam] = dict(W=W, X=X, Y=Y, lam=lam, noise=noise, visible_rows=VISIBLE_ROWS,
                         train=rmse(B, A @ W), val=rmse(Y[val_ids], X[val_ids] @ W))

    for lam in [0.0, *grid]:
        fit_one(lam)
    for _ in range(4):
        best = min(grid, key=lambda lam: runs[lam]["val"])
        if best == grid[0]:
            grid.insert(0, best / 10)
            fit_one(grid[0])
        elif best == grid[-1]:
            grid.append(best * 10)
            fit_one(grid[-1])
        else:
            break
    if min(grid, key=lambda lam: runs[lam]["val"]) in (grid[0], grid[-1]):
        print(f"Noise SD {noise:g}. Positive-grid minimum remains at an endpoint.")
    return runs, grid, min(runs, key=lambda lam: runs[lam]["val"]), spectrum


best_completion = None
if linear_ready:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), constrained_layout=True)
    picks = [val_ids[np.flatnonzero(digit_labels[val_ids] == d)[0]] for d in (3, 8)]
    rows = []
    galleries, spectrum_rows = [], []
    for noise in dict.fromkeys((0.0, INPUT_NOISE)):
        runs, grid, best, spectrum = completion_sweep(noise)
        line, = axes[0].semilogx(grid, [runs[lam]["val"] for lam in grid],
                                 ".-", label=f"Noise SD {noise:g}")
        axes[0].axhline(runs[0.0]["val"], ls=":", color=line.get_color())
        axes[1].semilogy(np.maximum(spectrum, 1e-12), ".-", label=f"Noise SD {noise:g}")
        positive = spectrum[spectrum > 1e-12]
        spectrum_rows.append((noise, len(spectrum) - len(positive), f"{positive[0]:.4g}",
                              f"{spectrum[-1]:.4g}", f'{runs[grid[0]]["val"]:.4f}'))
        for lam in dict.fromkeys((0.0, best, grid[-1])):
            run = runs[lam]
            val_prediction = run["X"][val_ids] @ run["W"]
            rows.append((noise, f"{lam:g}", f'{run["train"]:.4f}', f'{run["val"]:.4f}',
                         f'{r_squared(run["Y"][val_ids], val_prediction):.3f}',
                         f'{np.linalg.norm(run["W"][1:]):.3g}'))
            galleries.append(run)
        if noise == 0:
            completion_runs, best_completion = runs, best
    axes[0].set(xlabel="Ridge λ", ylabel="Validation RMSE", title="Dotted lines show OLS")
    axes[1].set(xlabel="Eigenvalue index", ylabel="Centered Gram eigenvalue",
                title="Eigenvalues below 1e-12 shown at 1e-12")
    for ax in axes:
        ax.legend()
    plt.show()
    table(("Noise SD", "λ", "Train RMSE", "Val RMSE", "Val R²", "Slope norm"), rows)
    table(("Noise SD", "Eigenvalues ≤ 1e-12", "Smallest positive eigenvalue",
           "Largest eigenvalue", "Val RMSE at smallest positive λ"), spectrum_rows)
    table(("Noise SD", "λ", "Digit 3 hidden-pixel RMSE", "Digit 8 hidden-pixel RMSE"),
          [(run["noise"], f'{run["lam"]:g}',
            *[f'{rmse(run["Y"][index], run["X"][index] @ run["W"]):.4f}' for index in picks])
           for run in galleries])
    for run in galleries:
        plot_completions(run, picks)
    print(f"Selected clean-input penalty: {best_completion:g}")
else:
    print("A3: complete least_squares first.")

# %% Notebook cell 22
PHOTO_SIGMA = 0.12
photo_rgb = load_sample_image("flower.jpg")[::8, ::8] / 255.0
photo = photo_rgb @ np.array([0.2126, 0.7152, 0.0722])
photo_noisy = photo + PHOTO_SIGMA * np.random.default_rng(SEED).normal(size=photo.shape)
photo_coeff = dctn(photo_noisy, norm="ortho")

fig, axes = plt.subplots(1, 3, figsize=(10, 3), constrained_layout=True)
for ax, image, title in zip(axes, (photo_rgb, photo, photo_noisy), ("Photograph", "Grayscale", "Noisy")):
    ax.imshow(np.clip(image, 0, 1), cmap="gray", vmin=0, vmax=1)
    ax.set_title(title)
    ax.axis("off")
plt.show()


def shrink_coefficients(z, lam, penalty):
    if penalty == "ridge":
        coefficients = z / (1 + lam)
    elif penalty == "lasso":
        coefficients = np.sign(z) * np.maximum(np.abs(z) - lam / 2, 0)
    else:
        raise ValueError(f"Unknown penalty: {penalty}")
    coefficients[0, 0] = z[0, 0]
    return coefficients

# %% Notebook cell 23
def check_shrinkage():
    z = np.array([[8., 0.2, -0.8], [0., 1.5, -2.]])
    np.testing.assert_allclose(shrink_coefficients(z, 1, "ridge"),
                               [[8, 0.1, -0.4], [0, 0.75, -1]])
    np.testing.assert_allclose(shrink_coefficients(z, 1, "lasso"),
                               [[8, 0, -0.3], [0, 1, -1.5]])
    np.testing.assert_array_equal(z, [[8, 0.2, -0.8], [0, 1.5, -2]])
    np.testing.assert_allclose(idctn(dctn(photo, norm="ortho"), norm="ortho"), photo, atol=1e-12)
    print("Shrinkage checks passed.")


shrink_ready = run_check(check_shrinkage)
if shrink_ready:
    lambdas = (0.02, 0.2, 0.8, 5.0)
    fig, axes = plt.subplots(2, len(lambdas), figsize=(12, 5.5), constrained_layout=True)
    rows = []
    for axrow, penalty in zip(axes, ("ridge", "lasso")):
        for ax, lam in zip(axrow, lambdas):
            coefficients = shrink_coefficients(photo_coeff, lam, penalty)
            restored = idctn(coefficients, norm="ortho")
            error = rmse(photo, restored)
            rows.append((penalty, lam, f"{error:.4f}", f"{np.mean(coefficients == 0):.1%}"))
            ax.imshow(np.clip(restored, 0, 1), cmap="gray", vmin=0, vmax=1)
            ax.set_title(f"{penalty}, λ={lam} | RMSE {error:.3f}", fontsize=9)
            ax.axis("off")
    plt.show()
    table(("Penalty", "λ", "Image RMSE", "Zero coefficients"), rows)
    print(f"Noisy image RMSE {rmse(photo, photo_noisy):.4f}")
    clean_z = dctn(photo, norm="ortho")
    rows = []
    for penalty in ("ridge", "lasso"):
        for lam in (0.0, 0.2):
            recovered = idctn(shrink_coefficients(clean_z, lam, penalty), norm="ortho")
            rows.append((penalty, lam, f"{rmse(photo, recovered):.4f}"))
    table(("Method on clean photo", "λ", "RMSE"), rows)

# %% Notebook cell 26
def binary_terms(X, y, w, lam):
    logits = X @ w
    p = expit(logits)
    complement = expit(-logits)
    residual = (1 - y) * p - y * complement
    data_loss = np.mean(y * np.logaddexp(0, -logits) + (1 - y) * np.logaddexp(0, logits))
    slopes = w.copy()
    slopes[0] = 0
    penalty_diagonal = np.ones(w.size)
    penalty_diagonal[0] = 0
    loss = data_loss + 0.5 * lam * (slopes @ slopes)
    grad = X.T @ residual / len(X) + lam * slopes
    H = X.T @ ((p * complement)[:, None] * X) / len(X) + lam * np.diag(penalty_diagonal)
    return float(loss), grad, H


def check_binary():
    X = np.array([[1., -2], [1., -1], [1., 1], [1., 2]])
    y = np.array([0., 0, 1, 1])
    w = np.array([0.2, -0.4])
    lam = 0.1
    check_derivative(lambda p: binary_terms(X, y, p, lam)[:2], w)
    loss, grad, H = binary_terms(X, y, w, lam)
    eps = 1e-5
    numeric_H = np.column_stack([
        (binary_terms(X, y, w + eps * np.eye(2)[i], lam)[1]
         - binary_terms(X, y, w - eps * np.eye(2)[i], lam)[1]) / (2 * eps)
        for i in range(2)])
    np.testing.assert_allclose(H, numeric_H, rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(H, H.T)
    assert np.linalg.eigvalsh(H).min() > 0
    loss, grad, H = binary_terms(np.array([[1., -1000], [1., 1000]]),
                                 np.array([1., 0.]), np.array([0., 1.]), 0.0)
    np.testing.assert_allclose(loss, 1000)
    assert np.isfinite(grad).all() and np.isfinite(H).all()
    print("Binary loss, gradient and Hessian checks passed.")


binary_ready = run_check(check_binary)

# %% Notebook cell 27
ring_X, ring_y = make_circles(n_samples=640, factor=0.45, noise=0.16, random_state=SEED)
ring_train, ring_val = train_test_split(np.arange(len(ring_y)), test_size=200,
                                      stratify=ring_y, random_state=SEED)
quadratic = PolynomialFeatures(degree=2, include_bias=False)
ring_features = {}


def ring_design(X, kind):
    raw = X if kind == "raw" else quadratic.fit_transform(X)
    mean, scale = ring_features[kind]
    return add_bias((raw - mean) / scale)


for kind in ("raw", "quadratic"):
    features = ring_X if kind == "raw" else quadratic.fit_transform(ring_X)
    ring_features[kind] = (features[ring_train].mean(axis=0), features[ring_train].std(axis=0))


def binary_fit(X, y, lam, method="newton", lr=0.5, steps=LOGIT_STEPS, tol=1e-8):
    w = np.zeros(X.shape[1])
    history = []
    last_finite_w = w.copy()
    stop = "update budget"
    start = time.perf_counter()
    for iteration in range(steps + 1):
        with np.errstate(over="ignore", invalid="ignore"):
            loss, grad, H = binary_terms(X, y, w, lam)
        if not np.isfinite(loss) or not np.isfinite(grad).all() or not np.isfinite(H).all():
            stop = "nonfinite iterate"
            break
        if history and loss > 1e6 * max(1.0, history[0][1]):
            stop = "objective exceeded divergence limit"
            break
        last_finite_w = w.copy()
        history.append((iteration, loss, np.linalg.norm(grad), np.linalg.norm(w[1:])))
        if history[-1][2] < tol:
            stop = "gradient tolerance"
            break
        if iteration == steps:
            break
        if method == "gd":
            with np.errstate(over="ignore", invalid="ignore"):
                w = w - lr * grad
        else:
            direction = np.linalg.solve(H + 1e-8 * np.eye(len(w)), grad)
            rate = 1.0
            while rate > 1e-10:
                candidate = w - rate * direction
                candidate_loss = binary_terms(X, y, candidate, lam)[0]
                if candidate_loss <= loss - 1e-4 * rate * (grad @ direction):
                    break
                rate *= 0.5
            if rate <= 1e-10:
                stop = "line search"
                break
            w = candidate
    return {"w": last_finite_w, "stop": stop, "history": np.array(history), "seconds": time.perf_counter() - start}


BINARY_LR = 0.5
BINARY_LAMBDA = 0.01
binary_runs = {}
if binary_ready:
    assert np.isfinite(BINARY_LR) and BINARY_LR > 0
    assert np.isfinite(BINARY_LAMBDA) and BINARY_LAMBDA >= 0
    rows = []
    for kind in ("raw", "quadratic"):
        X = ring_design(ring_X, kind)
        for method in ("gd", "newton"):
            run = binary_fit(X[ring_train], ring_y[ring_train], BINARY_LAMBDA, method, BINARY_LR)
            run.update(kind=kind, lam=BINARY_LAMBDA)
            binary_runs[kind, method] = run
            val_logits = X[ring_val] @ run["w"]
            nll = np.mean(np.logaddexp(0, val_logits) - ring_y[ring_val] * val_logits)
            rows.append((kind, method, len(run["history"]) - 1, f"{nll:.3f}",
                         f"{np.mean((val_logits >= 0) == ring_y[ring_val]):.1%}",
                         run["stop"]))
    table(("Features", "Solver", "Updates", "Val NLL", "Val accuracy", "Stop reason"), rows)
    axis = np.linspace(-1.6, 1.6, 140)
    gx, gy = np.meshgrid(axis, axis)
    grid = np.column_stack((gx.ravel(), gy.ravel()))
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3), constrained_layout=True)
    for ax, kind in zip(axes[:2], ("raw", "quadratic")):
        probability = expit(ring_design(grid, kind) @ binary_runs[kind, "newton"]["w"]).reshape(gx.shape)
        ax.contourf(gx, gy, probability, levels=np.linspace(0, 1, 11), cmap="coolwarm", vmin=0, vmax=1)
        if probability.min() < 0.5 < probability.max():
            ax.contour(gx, gy, probability, levels=[0.5], colors="black")
        ax.scatter(*ring_X[ring_val].T, c=ring_y[ring_val], cmap="coolwarm", s=10, edgecolors="white")
        ax.set(title=f"{kind} features", aspect="equal", xlabel="x1", ylabel="x2")
    for (kind, method), run in binary_runs.items():
        axes[2].plot(run["history"][:, 0], run["history"][:, 1], label=f"{kind} / {method}")
    axes[2].set(xlabel="Updates", ylabel="Penalized training objective")
    axes[2].legend(fontsize=7)
    plt.show()
else:
    print("B1: complete the binary checks.")

if binary_ready:
    points, labels = make_circles(n_samples=240, factor=0.45, noise=0, random_state=SEED)
    radius_sq = (points**2).sum(axis=1)
    radial_design = add_bias((radius_sq - radius_sq.mean()) / radius_sq.std())
    fig, axes = plt.subplots(1, 2, figsize=(8, 3), constrained_layout=True)
    rows = []
    for lam, tol in ((0.0, 1e-3), (0.0, 1e-6), (0.0, 1e-9), (0.01, 1e-9)):
        run = binary_fit(radial_design, labels, lam, tol=tol)
        history = run["history"]
        label = f"λ={lam:g}, tol={tol:g}"
        logits = radial_design @ run["w"]
        nll = np.mean(np.logaddexp(0, logits) - labels * logits)
        rows.append((label, run["stop"], len(history) - 1, f"{np.mean((logits >= 0) == labels):.1%}",
                     f"{nll:.3g}", f"{history[-1, 3]:.4g}", f"{history[-1, 2]:.3g}"))
        axes[0].semilogy(history[:, 0], history[:, 1], label=label)
        axes[1].plot(history[:, 0], history[:, 3], label=label)
    for ax, metric in zip(axes, ("Training objective", "Slope norm")):
        ax.set(xlabel="Newton updates", ylabel=metric)
    axes[1].legend(fontsize=7)
    plt.show()
    table(("Setting", "Stop reason", "Updates", "Train accuracy", "Train NLL", "Slope norm", "Gradient norm"), rows)

# %% Notebook cell 30
def softmax_terms(X, y, W, lam):
    logits = X @ W
    logits -= logits.max(axis=1, keepdims=True)
    indices = np.arange(len(y))
    data_loss = np.mean(logsumexp(logits, axis=1) - logits[indices, y])
    residual = softmax(logits, axis=1)
    residual[indices, y] -= 1
    slopes = W.copy()
    slopes[0] = 0
    loss = data_loss + 0.5 * lam * np.sum(slopes**2)
    grad = X.T @ residual / len(X) + lam * slopes
    return float(loss), grad


def check_softmax():
    X = np.array([[1., 1, -1], [1., 0, 2], [1., -1, 0.5]])
    y = np.array([0, 1, 2])
    W = np.array([[0.2, 0.3, -0.1], [0.4, -0.2, 0.1], [0.1, 0.5, -0.3]])
    check_derivative(lambda p: softmax_terms(X, y, p, 0.07), W)
    loss, grad = softmax_terms(X, y, np.zeros((3, 3)), 0.0)
    np.testing.assert_allclose(loss, np.log(3))
    target = np.eye(3)[y]
    np.testing.assert_allclose(grad, X.T @ (np.ones((3, 3)) / 3 - target) / 3)
    huge = W.copy()
    huge[0] += 5000
    a, ga = softmax_terms(X, y, W, 0.0)
    b, gb = softmax_terms(X, y, huge, 0.0)
    np.testing.assert_allclose(a, b)
    np.testing.assert_allclose(ga, gb, atol=1e-12)
    print("Softmax objective and gradient checks passed.")


softmax_ready = run_check(check_softmax)

def trial_probabilities(logits):
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    values = np.exp(shifted)
    return values / values.sum(axis=1, keepdims=True)


trial_logits = np.array([[2., 1., -1.], [-3., 0., 1.]])
with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
    trial = trial_probabilities(trial_logits + [[1000.], [-1000.]])
if np.allclose(trial, softmax(trial_logits, axis=1)):
    print("Softmax stability check passed.")
else:
    print("Softmax stability check failed on shifted logits.")

# %% Notebook cell 31
digit_X = add_bias(digit_images.reshape(len(digit_images), -1))


def classification_metrics(y, logits):
    return {"acc": float(np.mean(logits.argmax(axis=1) == y)),
            "nll": float(np.mean(logsumexp(logits, axis=1) - logits[np.arange(len(y)), y]))}


def fit_digits(lam, train_noise=0.0, n_train=None, seed=SEED, max_updates=SOFTMAX_STEPS):
    ids = train_ids
    if n_train is not None and n_train < len(ids):
        ids, _ = train_test_split(ids, train_size=n_train, stratify=digit_labels[ids], random_state=seed)
    rng = np.random.default_rng(seed)
    noisy = digit_images[ids] + train_noise * rng.normal(size=digit_images[ids].shape)
    X = add_bias(noisy.reshape(len(ids), -1))
    y = digit_labels[ids]
    start_W = np.zeros((65, 10))
    history = []

    def objective(flat):
        loss, grad = softmax_terms(X, y, flat.reshape(65, 10), lam)
        return loss, grad.ravel()

    def record(flat):
        history.append(objective(flat)[0])

    start = time.perf_counter()
    result = minimize(objective, start_W.ravel(), method="L-BFGS-B", jac=True, callback=record,
                      options={"maxiter": max_updates, "gtol": 1e-7, "ftol": 1e-10})
    W = result.x.reshape(65, 10)
    logits = X @ W
    actual = logits[np.arange(len(y)), y].copy()
    logits[np.arange(len(y)), y] = -np.inf
    margin = np.min(actual - logits.max(axis=1))
    return {"W": W, "min_margin": margin, "lam": lam, "train_noise": train_noise, "seed": seed, "n_train": len(ids),
            "history": history, "success": result.success, "message": str(result.message),
            "updates": result.nit, "grad_norm": np.linalg.norm(result.jac),
            "seconds": time.perf_counter() - start,
            "val": classification_metrics(digit_labels[val_ids], digit_X[val_ids] @ W)}


def plot_coefficient_images(runs):
    fig, axes = plt.subplots(len(runs), 10, figsize=(12, 1.7 * len(runs)),
                             squeeze=False, constrained_layout=True)
    weights = [run["W"][1:] - run["W"][1:].mean(axis=1, keepdims=True) for run in runs.values()]
    for axrow, (name, run), w in zip(axes, runs.items(), weights):
        limit = np.abs(w).max()
        for digit, ax in enumerate(axrow):
            ax.imshow(w[:, digit].reshape(8, 8), cmap="RdBu_r", vmin=-limit, vmax=limit)
            ax.set_title(str(digit), fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
        axrow[0].set_ylabel(f"{name}\nscale ±{limit:.2f}", fontsize=8)
    fig.suptitle("Class coefficients after removing their shared component\nEach row uses its labeled symmetric color scale", fontsize=10)
    plt.show()


LOGISTIC_GRID = (0.0, 1e-4, 0.01, 0.1)
classifier_runs = {}
best_classifier = None
if softmax_ready:
    classifier_runs = {lam: fit_digits(lam) for lam in LOGISTIC_GRID}
    best_classifier = min(classifier_runs, key=lambda lam: classifier_runs[lam]["val"]["nll"])
    table(("λ", "Val accuracy", "Val NLL", "Weight norm", "Updates", "Gradient norm", "Converged"),
          [(lam, f'{r["val"]["acc"]:.1%}', f'{r["val"]["nll"]:.3f}',
            f'{np.linalg.norm(r["W"][1:]):.2f}', r["updates"], f'{r["grad_norm"]:.2g}', r["success"])
           for lam, r in classifier_runs.items()])
    for lam, run in classifier_runs.items():
        if not run["success"]:
            print(f"λ={lam:g}: {run['message']}")
    diagnostic = {"10 updates, λ=1e-4": fit_digits(1e-4, max_updates=10),
                  f"{SOFTMAX_STEPS}-update budget, λ=1e-4": classifier_runs[1e-4],
                  "Unregularized": classifier_runs[0.0]}
    table(("Run", "Updates", "Val accuracy", "Val NLL", "Slope norm", "Min train margin", "Stop"),
          [(name, r["updates"], f'{r["val"]["acc"]:.1%}', f'{r["val"]["nll"]:.3f}',
            f'{np.linalg.norm(r["W"][1:]):.2f}', f'{r["min_margin"]:.3g}', r["message"])
           for name, r in diagnostic.items()])
    print(f"Selected clean classifier λ {best_classifier}")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), constrained_layout=True)
    for lam, run in classifier_runs.items():
        axes[0].plot(range(1, len(run["history"]) + 1), run["history"], label=f"λ={lam:g}")
    axes[0].set(xlabel="L-BFGS updates", ylabel="Penalized training objective", yscale="log")
    axes[0].legend(fontsize=8)
    axes[1].plot(range(len(LOGISTIC_GRID)), [r["val"]["nll"] for r in classifier_runs.values()], "o-")
    axes[1].set_xticks(range(len(LOGISTIC_GRID)), labels=[str(l) for l in LOGISTIC_GRID])
    axes[1].set(xlabel="λ", ylabel="Validation NLL")
    plt.show()
    plot_coefficient_images({f"λ={lam:g}": classifier_runs[lam] for lam in (0.0, 0.01, 0.1)})
else:
    print("B2: complete softmax_terms first.")

# %% Notebook cell 34
def corrupt_images(images, mode, strength=0.25, seed=SEED):
    out = images.copy()
    if mode == "noise":
        out += strength * np.random.default_rng(seed).normal(size=out.shape)
    elif mode == "center":
        out[:, 3:5, 3:5] = 0
    elif mode == "corner":
        out[:, :2, :2] = 0
    return out


def gallery_errors(W, images, labels, n=4, clean_images=None):
    probabilities = softmax(add_bias(images.reshape(len(images), -1)) @ W, axis=1)
    pred = probabilities.argmax(axis=1)
    wrong = np.flatnonzero(pred != labels)
    chosen = wrong[np.argsort(-probabilities[wrong].max(axis=1))[:n]]
    if len(chosen) == 0:
        print("No errors in this set.")
        return chosen
    layers = [(images, probabilities, "Evaluated image")]
    if clean_images is not None:
        clean_X = add_bias(clean_images.reshape(len(clean_images), -1))
        layers.insert(0, (clean_images, softmax(clean_X @ W, axis=1), "Clean image"))
    fig, axes = plt.subplots(len(layers), len(chosen), figsize=(2.3 * len(chosen), 2.2 * len(layers)),
                             squeeze=False, constrained_layout=True)
    for axrow, (layer, probs, title) in zip(axes, layers):
        for ax, idx in zip(axrow, chosen):
            predicted = int(probs[idx].argmax())
            ax.imshow(np.clip(layer[idx], 0, 1), cmap="gray", vmin=0, vmax=1)
            ax.set_title(f"{title} {idx} · true {labels[idx]}\npred {predicted}, p={probs[idx, predicted]:.3f}", fontsize=9)
            ax.axis("off")
    plt.show()
    return chosen


best_noisy_classifier = None
if classifier_runs:
    noisy = corrupt_images(digit_images[val_ids], "noise")
    X_noisy = add_bias(noisy.reshape(len(val_ids), -1))
    noisy_scores = {lam: classification_metrics(digit_labels[val_ids], X_noisy @ r["W"])
                    for lam, r in classifier_runs.items()}
    best_noisy_classifier = min(noisy_scores, key=lambda lam: noisy_scores[lam]["nll"])
    print(f"Noisy validation selection: λ={best_noisy_classifier:g}, "
          f"NLL={noisy_scores[best_noisy_classifier]['nll']:.3f}")
    W = classifier_runs[best_classifier]["W"]
    shared = np.random.default_rng(SEED).normal(size=(65, 1))
    shifted_W = W + shared
    base_p = softmax(digit_X[val_ids] @ W, axis=1)
    shifted_p = softmax(digit_X[val_ids] @ shifted_W, axis=1)
    original = classification_metrics(digit_labels[val_ids], digit_X[val_ids] @ W)
    changed = classification_metrics(digit_labels[val_ids], digit_X[val_ids] @ shifted_W)
    table(("Quantity", "Before", "After"),
          [("Val NLL", f'{original["nll"]:.8f}', f'{changed["nll"]:.8f}'),
           ("Squared slope norm", f"{np.sum(W[1:]**2):.2f}", f"{np.sum(shifted_W[1:]**2):.2f}"),
           ("Penalty cost", f"{best_classifier * np.sum(W[1:]**2) / 2:.5f}",
            f"{best_classifier * np.sum(shifted_W[1:]**2) / 2:.5f}")])
    print(f"Maximum probability change {np.max(np.abs(base_p - shifted_p)):.2e}")
    noise_levels = (0.0, 0.1, 0.25, 0.4)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), constrained_layout=True)
    rows = []
    noise_rows = []
    for lam, run in classifier_runs.items():
        scores = []
        for sigma in noise_levels:
            images = corrupt_images(digit_images[val_ids], "noise", sigma)
            scores.append(classification_metrics(digit_labels[val_ids],
                          add_bias(images.reshape(len(images), -1)) @ run["W"]))
        axes[0].plot(noise_levels, [s["acc"] for s in scores], "o-", label=f"λ={lam:g}")
        axes[1].plot(noise_levels, [s["nll"] for s in scores], "o-", label=f"λ={lam:g}")
        for sigma, score in zip(noise_levels, scores):
            noise_rows.append((lam, sigma, f'{score["acc"]:.1%}', f'{score["nll"]:.3f}'))
    axes[0].set(xlabel="Noise SD", ylabel="Validation accuracy")
    axes[1].set(xlabel="Noise SD", ylabel="Validation NLL")
    axes[0].legend(fontsize=8)
    plt.show()
    table(("λ", "Noise SD", "Validation accuracy", "Validation NLL"), noise_rows)
    modes = ("clean", "noise", "center", "corner")
    mask_scores = {}
    picks = [np.flatnonzero(digit_labels[val_ids] == d)[0] for d in (2, 3, 8)]
    fig, axes = plt.subplots(3, 4, figsize=(7, 5.7), constrained_layout=True)
    for col, mode in enumerate(modes):
        images = corrupt_images(digit_images[val_ids], mode)
        logits = add_bias(images.reshape(len(images), -1)) @ W
        metric = classification_metrics(digit_labels[val_ids], logits)
        mask_scores[mode] = metric
        rows.append((mode, f'{metric["acc"]:.1%}', f'{metric["nll"]:.3f}'))
        for row, idx in enumerate(picks):
            axes[row, col].imshow(np.clip(images[idx], 0, 1), cmap="gray", vmin=0, vmax=1)
            axes[row, col].set_title(f"{mode}\npred {logits[idx].argmax()}", fontsize=8)
            axes[row, col].axis("off")
    plt.show()
    table(("Validation condition", "Accuracy", "NLL"), rows)
    valid_labels = digit_labels[val_ids]
    chosen_errors = gallery_errors(W, noisy, valid_labels, clean_images=digit_images[val_ids])
    clean_logits = digit_X[val_ids] @ W
    noisy_logits = X_noisy @ W
    new_errors = chosen_errors[clean_logits[chosen_errors].argmax(axis=1) == valid_labels[chosen_errors]]
    if len(new_errors):
        index = new_errors[0]
        true = valid_labels[index]
        pred = noisy_logits[index].argmax()
        change = (X_noisy[index, 1:] - digit_X[val_ids[index], 1:]) * (W[1:, pred] - W[1:, true])
        influential = np.argsort(change)[-3:][::-1]
        table(("Validation item", "Pixel (row, column; 1-based)", f"Contribution to logit {pred} − logit {true}"),
              [(index, tuple(i + 1 for i in divmod(int(pixel), 8)), f"{change[pixel]:+.3f}")
               for pixel in influential])
        print(f"Logit {pred} − logit {true} for item {index}: "
              f"{clean_logits[index, pred] - clean_logits[index, true]:+.3f} clean, "
              f"{noisy_logits[index, pred] - noisy_logits[index, true]:+.3f} noisy.")
else:
    print("B3: finish the classifier runs.")

# %% Notebook cell 38
EXPERIMENT_LAMBDA = 0.01
EXPERIMENT_TRAIN_NOISE = (0.0, 0.25)
experiment_clean = digit_images[val_ids]
experiment_noisy = corrupt_images(experiment_clean, "noise", strength=0.25)
experiment_labels = digit_labels[val_ids]
experiment_inputs = {"Clean validation": digit_X[val_ids],
                     "Noisy validation": add_bias(experiment_noisy.reshape(len(val_ids), -1))}
experiment_models = {}
experiment_scores = {}
experiment_rows = []

for seed in EXPERIMENT_SEEDS:
    for train_sigma in EXPERIMENT_TRAIN_NOISE:
        run = fit_digits(EXPERIMENT_LAMBDA, train_noise=train_sigma, n_train=400, seed=seed)
        experiment_models[seed, train_sigma] = run
        row = [seed, f"{train_sigma:g}"]
        for condition, X_eval in experiment_inputs.items():
            score = classification_metrics(experiment_labels, X_eval @ run["W"])
            experiment_scores[condition, seed, train_sigma] = score
            row.extend((f'{score["acc"]:.2%}', f'{score["nll"]:.4f}'))
        experiment_rows.append(row)

table(("Seed", "Training noise SD", "Clean accuracy", "Clean NLL", "Noisy accuracy", "Noisy NLL"),
      experiment_rows)
fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), constrained_layout=True)
summary_rows = []
for ax, condition in zip(axes, experiment_inputs):
    nll = np.array([[experiment_scores[condition, seed, sigma]["nll"]
                     for sigma in EXPERIMENT_TRAIN_NOISE] for seed in EXPERIMENT_SEEDS])
    changes = nll[:, 1] - nll[:, 0]
    for seed, pair in zip(EXPERIMENT_SEEDS, nll):
        ax.plot(EXPERIMENT_TRAIN_NOISE, pair, "o-", label=str(seed))
    ax.set(title=condition, xlabel="Training noise SD", ylabel="Validation NLL",
           xticks=EXPERIMENT_TRAIN_NOISE)
    gains = np.array([experiment_scores[condition, seed, EXPERIMENT_TRAIN_NOISE[1]]["acc"]
                      - experiment_scores[condition, seed, EXPERIMENT_TRAIN_NOISE[0]]["acc"]
                      for seed in EXPERIMENT_SEEDS])
    summary_rows.append((condition, f"{changes.mean():+.4f}",
                         f"{changes.min():+.4f} to {changes.max():+.4f}",
                         f"{np.ptp(nll[:, 0]):.4f}", f"{np.ptp(nll[:, 1]):.4f}",
                         f"{100 * gains.mean():+.2f} pp"))
axes[0].legend(title="Seed", fontsize=8)
plt.show()
table(("Set", "Mean paired ΔNLL", "Range of ΔNLL", "Across-seed NLL range, SD 0",
       "Across-seed NLL range, SD 0.25", "Mean paired Δaccuracy"), summary_rows)

example_seed = EXPERIMENT_SEEDS[0]
noisy_predictions = np.array([(experiment_inputs["Noisy validation"] @
                              experiment_models[example_seed, sigma]["W"]).argmax(axis=1)
                              for sigma in EXPERIMENT_TRAIN_NOISE])
baseline_correct, augmented_correct = noisy_predictions == experiment_labels
corrected = np.flatnonzero(~baseline_correct & augmented_correct)
regressed = np.flatnonzero(baseline_correct & ~augmented_correct)
examples = [indices[0] for indices in (corrected, regressed) if indices.size]
for index in range(len(experiment_labels)):
    if len(examples) == 2:
        break
    if index not in examples:
        examples.append(index)

fig, axes = plt.subplots(2, 2, figsize=(6.3, 5), constrained_layout=True)
for row, index in enumerate(examples):
    for col, (title, images, X_eval) in enumerate(zip(("Clean", "Noisy"),
                (experiment_clean, experiment_noisy), experiment_inputs.values())):
        guesses = []
        for sigma in EXPERIMENT_TRAIN_NOISE:
            prob = softmax(X_eval[index] @ experiment_models[example_seed, sigma]["W"])
            guesses.append(f"{prob.argmax()} (p={prob.max():.2f})")
        ax = axes[row, col]
        ax.imshow(np.clip(images[index], 0, 1), cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"{title} item {index} · true {experiment_labels[index]}\n"
                     f"Train SD 0: {guesses[0]}\nTrain SD 0.25: {guesses[1]}", fontsize=9)
        ax.axis("off")
plt.show()
print(f"Examples from seed {example_seed}: {len(corrected)} corrected and {len(regressed)} regressed "
      f"out of {len(experiment_labels)} noisy validation digits.")

# %% Notebook cell 42
RUN_FINAL_TEST = True

if not RUN_FINAL_TEST:
    print("D: enable RUN_FINAL_TEST after freezing the validation choices.")
elif QUICK_CHECK:
    print("D: set QUICK_CHECK = False and rerun from the top first.")
elif best_completion is None or best_classifier is None or best_noisy_classifier is None:
    print("D: finish A3, B2 and B3 first.")
else:
    run = completion_runs[best_completion]
    baseline = run["Y"][completion_train].mean(axis=0)
    test_pixels = run["Y"][test_ids]
    val_pixels = run["Y"][val_ids]
    predicted = run["X"][test_ids] @ run["W"]
    table(("Completion model", "Validation RMSE", "Test RMSE"),
          [(f"Selected fit (λ={best_completion:g})", f'{run["val"]:.4f}',
            f'{rmse(test_pixels, predicted):.4f}'),
           ("Mean image", f'{rmse(val_pixels, baseline):.4f}', f'{rmse(test_pixels, baseline):.4f}')])
    plot_completions(run, test_ids[:2])
    rows = []
    choices = {"clean": best_classifier, "noise": best_noisy_classifier, "center": best_classifier}
    val_reference = {"clean": classifier_runs[best_classifier]["val"],
                     "noise": noisy_scores[best_noisy_classifier], "center": mask_scores["center"]}
    for mode, lam in choices.items():
        W = classifier_runs[lam]["W"]
        images = corrupt_images(digit_images[test_ids], mode, seed=SEED + 1)
        score = classification_metrics(digit_labels[test_ids],
                                       add_bias(images.reshape(len(images), -1)) @ W)
        val_score = val_reference[mode]
        rows.append((lam, mode, f'{val_score["acc"]:.2%}', f'{score["acc"]:.2%}',
                     f'{val_score["nll"]:.4f}', f'{score["nll"]:.4f}'))
    table(("λ", "Test condition", "Val accuracy", "Test accuracy", "Val NLL", "Test NLL"), rows)
    W = classifier_runs[best_classifier]["W"]
    prediction = (digit_X[test_ids] @ W).argmax(axis=1)
    counts = confusion_matrix(digit_labels[test_ids], prediction, labels=np.arange(10))
    fig, ax = plt.subplots(figsize=(5.6, 4.8), constrained_layout=True)
    ConfusionMatrixDisplay(counts, display_labels=np.arange(10)).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Clean test · selected classifier")
    plt.show()
    off_diagonal = counts.copy()
    np.fill_diagonal(off_diagonal, 0)
    maximum = off_diagonal.max()
    if maximum:
        pairs = np.argwhere(off_diagonal == maximum)
        print(f"Most frequent directed confusions, count {maximum}: {pairs.tolist()} (true, predicted)")
    else:
        print("All clean test images were classified correctly.")
    gallery_errors(W, digit_images[test_ids], digit_labels[test_ids])

# %% Notebook cell 45
def linear_posterior(X, y, variance, tau):
    weights = 1 / np.asarray(variance, dtype=float)
    prior = np.diag([1e-4, tau])
    precision = X.T @ (weights[:, None] * X) + prior
    mean = np.linalg.solve(precision, X.T @ (weights * y))
    covariance = np.linalg.solve(precision, np.eye(X.shape[1]))
    return mean, covariance


def laplace_covariance(X, y, w, lam):
    hessian = binary_terms(X, y, w, lam)[2]
    return np.linalg.solve(len(X) * hessian, np.eye(X.shape[1]))

# %% Notebook cell 46
RUN_BAYES = True
TAU_WEAK, TAU_STRONG = 1.0, 100.0

if RUN_BAYES:
    def bayesian_plots():
        ids = np.linspace(0, len(sensor_x) - 1, 12, dtype=int)
        X, y, variance = sensor_X[ids], sensor_y[ids], sensor_sigma[ids]**2
        mean, covariance = linear_posterior(X, y, variance, TAU_WEAK)
        strong_mean, strong_cov = linear_posterior(X, y, variance, TAU_STRONG)
        q = 1 / variance
        precision = X.T @ (q[:, None] * X) + np.diag([1e-4, TAU_WEAK])
        np.testing.assert_allclose(precision @ covariance, np.eye(2), atol=1e-8)
        np.testing.assert_allclose(precision @ mean, X.T @ (q * y))
        Xg = add_bias(np.linspace(-4, 4, 250))
        latent_sd = np.sqrt(np.sum((Xg @ covariance) * Xg, axis=1))
        future_sigma = 0.15 + 0.45 * (np.clip(Xg[:, 1], -2, 2) + 2)
        future_sd = np.sqrt(latent_sd**2 + future_sigma**2)
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), constrained_layout=True)
        for sd, alpha, label in ((future_sd, 0.15, "Future measurement ± 1.96 SD"),
                                  (latent_sd, 0.4, "Latent mean ± 1.96 SD")):
            axes[0].fill_between(Xg[:, 1], Xg @ mean - 1.96 * sd, Xg @ mean + 1.96 * sd,
                                 alpha=alpha, label=label)
        axes[0].scatter(X[:, 1], y, s=10)
        axes[0].plot(Xg[:, 1], Xg @ mean, label=f"Weak τ={TAU_WEAK:g}")
        strong_sd = np.sqrt(np.sum((Xg @ strong_cov) * Xg, axis=1))
        center = Xg @ strong_mean
        axes[0].plot(Xg[:, 1], center, "--", label=f"Strong τ={TAU_STRONG:g}")
        axes[0].fill_between(Xg[:, 1], center - 1.96 * strong_sd, center + 1.96 * strong_sd,
                             alpha=0.15, label="Strong prior latent interval")
        at_four = np.array([1., 4.])
        table(("Prior precision", "Posterior slope", "Latent mean at x=4", "Latent SD at x=4", "Future SD at x=4"),
              [(tau, f"{m[1]:.3f}", f"{at_four @ m:.3f}", f"{np.sqrt(at_four @ cov @ at_four):.3f}",
                f"{np.sqrt(at_four @ cov @ at_four + future_sigma[-1]**2):.3f}")
               for tau, m, cov in ((TAU_WEAK, mean, covariance), (TAU_STRONG, strong_mean, strong_cov))])
        print(f"Observed x range: [{X[:, 1].min():.3f}, {X[:, 1].max():.3f}]")
        axes[0].set(xlabel="Input", ylabel="Response")
        axes[0].legend(fontsize=7)

        subset, _ = train_test_split(ring_train, train_size=32,
                                     stratify=ring_y[ring_train], random_state=SEED)
        X = ring_design(ring_X[subset], "quadratic")
        run = binary_fit(X, ring_y[subset], lam=0.01)
        run["lam"] = 0.01
        covariance = laplace_covariance(X, ring_y[subset], run["w"], run["lam"])
        H = binary_terms(X, ring_y[subset], run["w"], run["lam"])[2]
        np.testing.assert_allclose((len(X) * H) @ covariance, np.eye(X.shape[1]), atol=1e-7)
        samples = np.random.default_rng(SEED).multivariate_normal(run["w"], covariance, size=400)
        axis = np.linspace(-3, 3, 200)
        query = ring_design(np.column_stack((axis, np.zeros_like(axis))), "quadratic")
        map_p = expit(query @ run["w"])
        mc_p = expit(query @ samples.T).mean(axis=1)
        difference = np.abs(map_p - mc_p)
        max_index = int(difference.argmax())
        axes[1].plot(axis, map_p, label="MAP")
        axes[1].plot(axis, mc_p, label="Laplace Monte Carlo")
        axes[1].scatter(axis[max_index], mc_p[max_index], s=18, zorder=3)
        table(("Location", "x1", "MAP probability", "Monte Carlo probability", "Absolute difference"),
              [(label, f"{axis[i]:.3f}", f"{map_p[i]:.4f}", f"{mc_p[i]:.4f}", f"{difference[i]:.4f}")
               for label, i in (("Left edge", 0), ("Near origin", len(axis) // 2),
                                ("Largest difference", max_index), ("Right edge", len(axis) - 1))])
        axes[1].set(xlabel="x1 along x2 = 0", ylabel="P(class 1)", ylim=(0, 1))
        axes[1].legend(fontsize=8)
        plt.show()
        print("Posterior checks passed.")

    if binary_runs:
        run_check(bayesian_plots)
    else:
        print("E: finish B1 first.")
