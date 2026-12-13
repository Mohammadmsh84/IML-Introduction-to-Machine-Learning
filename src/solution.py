# Export of completed notebook code cells, in original execution order.
# Run from repository root. See README for dependencies.

# %% Notebook cell 3
import numpy as np
import matplotlib.pyplot as plt
import math
import time

STUDENT_ID = "402101996"

def hash_to_int(s: str) -> int:
    """Deterministic 63-bit hash of a string (FNV-1a)."""
    h = 14695981039346656037
    for ch in str(s):
        h ^= ord(ch)
        h = (h * 1099511628211) % (2**63)
    return h

SEED = hash_to_int(STUDENT_ID)
print('SEED =', SEED)

def student_params():
    """Per-student parameters used across the notebook (derived from SEED)."""
    r = np.random.default_rng(SEED)
    p = {}
    p['dims']      = sorted(r.choice([1, 2, 5, 10, 50, 100, 1000, 10000], size=6, replace=False).tolist())
    p['rho_list']  = [0.0, 0.5, 0.9, 0.99, 0.999]
    return p

PARAMS = student_params()
print(PARAMS)


# %% Notebook cell 8
def box_muller(n, rng):
    """Return n independent N(0,1) values using only rng.random."""
    if int(n) != n or n < 0:
        raise ValueError("n must be a nonnegative integer")
    n = int(n)
    pairs = (n + 1) // 2
    u1 = 1.0 - rng.random(pairs)
    u2 = rng.random(pairs)
    radius = np.sqrt(-2.0 * np.log(u1))
    angle = 2.0 * math.pi * u2
    z = np.empty(2 * pairs)
    z[0::2] = radius * np.cos(angle)
    z[1::2] = radius * np.sin(angle)
    return z[:n]

# %% Notebook cell 9
# Visible tests for 1.2
rng = np.random.default_rng(SEED + 1)
z = box_muller(100_000, rng)
assert z.shape == (100_000,)
assert box_muller(7, np.random.default_rng(0)).shape == (7,)   # odd n
print('mean %.3f (0)  var %.3f (1)' % (z.mean(), z.var()))
print('P(|z|<1)=%.4f (0.6827)  <2 %.4f (0.9545)  <3 %.4f (0.9973)'
      % ((abs(z) < 1).mean(), (abs(z) < 2).mean(), (abs(z) < 3).mean()))

# %% Notebook cell 11
def std_normal_cdf(x):
    """Standard-normal CDF for a scalar or array, using math.erf."""
    a = np.asarray(x, dtype=float)
    out = np.array([0.5 * (1.0 + math.erf(float(v) / math.sqrt(2)))
                    for v in a.ravel()]).reshape(a.shape)
    return float(out) if a.ndim == 0 else out

# %% Notebook cell 12
# Visible test + experiment: ECDF gap vs n  (report the log-log slope)
rng = np.random.default_rng(SEED + 2)
grid = np.linspace(-3, 3, 601)
for x in (-1.5, 0.0, 2.0):
    assert abs(std_normal_cdf(x) - 0.5*(1+math.erf(x/math.sqrt(2)))) < 1e-12

ns = np.logspace(2, 6, 9).astype(int)
gaps = []
for n in ns:
    z = box_muller(n, rng)                      # allowed: Part 1 sampler
    F = np.searchsorted(np.sort(z), grid) / n   # empirical CDF on the grid
    gaps.append(np.max(np.abs(F - std_normal_cdf(grid))))
gaps = np.array(gaps)
slope = np.polyfit(np.log(ns), np.log(gaps), 1)[0]
print('fitted log-log slope = %.3f  (theory: about -0.5)' % slope)

plt.figure(figsize=(5, 3.5))
plt.loglog(ns, gaps, 'o-', label='max |ECDF - Phi| on grid')
plt.loglog(ns, gaps[0]*(ns/ns[0])**-0.5, 'k-', label='1/sqrt(n) reference')
plt.xlabel('n'); plt.ylabel('max gap'); plt.title('ECDF vs true CDF gap')
plt.legend(); plt.show()

# %% Notebook cell 15
rng = np.random.default_rng(SEED + 3)
z = box_muller(2_000_000, rng)          # Part 1 sampler only
z2, z4 = z**2, z**4
print('E[Z^2] = %.4f (1)   Var(Z^2) = %.4f (2)' % (z2.mean(), z2.var()))
print('E[Z^4] = %.4f (3)   Var(Z^4) = %.4f (96)' % (z4.mean(), z4.var()))

# %% Notebook cell 21
def my_cholesky(S):
    """Factor a numerically symmetric SPD matrix by explicit loops only.

    Reject nonpositive and numerically unresolved pivots using a tolerance
    relative to the largest input entry, its dimension, and machine precision.
    """
    S = np.asarray(S, dtype=float)
    if S.ndim != 2 or S.shape[0] != S.shape[1] or S.shape[0] == 0:
        raise ValueError("S must be a nonempty square matrix")
    if not np.all(np.isfinite(S)):
        raise ValueError("S must have finite entries")
    d = S.shape[0]
    scale = float(np.max(np.abs(S)))
    if scale == 0:
        raise ValueError("S is singular: zero covariance matrix")
    tol = 8.0 * d * np.finfo(float).eps * scale
    if np.max(np.abs(S - S.T)) > tol:
        raise ValueError("S is not symmetric within rounding tolerance")
    S = 0.5 * (S + S.T)
    L = np.zeros_like(S)
    for j in range(d):
        pivot = S[j, j]
        for k in range(j):
            pivot -= L[j, k] * L[j, k]
        if pivot <= tol:
            raise ValueError("S is not numerically positive definite at pivot %d" % j)
        L[j, j] = math.sqrt(pivot)
        for i in range(j + 1, d):
            value = S[i, j]
            for k in range(j):
                value -= L[i, k] * L[j, k]
            L[i, j] = value / L[j, j]
    return L

# %% Notebook cell 22
# Visible tests for 2.1
def _spd(d, rng, cond=100.0):
    """Visible-test helper generating a positive-definite matrix."""
    A = rng.standard_normal((d, d))
    S = A @ A.T + d * np.eye(d) / cond
    return (S + S.T) / 2

rng = np.random.default_rng(SEED + 4)
for d in (2, 10, 30):
    S = _spd(d, rng)
    L = my_cholesky(S)
    assert np.allclose(L @ L.T, S, atol=1e-8 * np.abs(S).max())
    assert np.allclose(L, np.tril(L))
for bad in [np.array([[1.0, 2.0], [2.0, 1.0]]),                # indefinite
            np.array([[1.0, 1.0], [1.0, 1.0]]),                # singular PSD
            np.array([[2.0, 1.0], [0.0, 2.0]])]:               # not symmetric
    try:
        my_cholesky(bad); print('MISSED a bad matrix:', bad.tolist())
    except ValueError as e:
        print('OK, rejected:', e)
print('ill-conditioned test:')
S = _spd(20, rng, cond=1e8)
print('  reconstruction rel. error = %.2e' % (np.linalg.norm(my_cholesky(S) @ my_cholesky(S).T - S) / np.linalg.norm(S)))

# %% Notebook cell 24
def sample_mvn_chol(mu, S, n, rng):
    """Draw n Gaussian rows with my_cholesky and Box-Muller normals."""
    if int(n) != n or n < 0:
        raise ValueError("n must be a nonnegative integer")
    n = int(n)
    mu = np.asarray(mu, dtype=float)
    L = my_cholesky(S)
    if mu.shape != (L.shape[0],):
        raise ValueError("mu and S have incompatible shapes")
    Z = box_muller(n * mu.size, rng).reshape(n, mu.size)
    return mu + Z @ L.T


# %% Notebook cell 25
# Visible test for 2.2
rng = np.random.default_rng(SEED + 4)
mu_test = np.array([1.0, -2.0])
S_test = np.array([[1.0, 0.6], [0.6, 2.0]])
X_test = sample_mvn_chol(mu_test, S_test, 100_000, rng)
assert X_test.shape == (100_000, 2)
assert np.allclose(X_test.mean(axis=0), mu_test, atol=0.02)
assert np.allclose(np.cov(X_test.T), S_test, atol=0.03)
print('sample_mvn_chol mean/covariance test passed')


# %% Notebook cell 27
def sample_mvn_eig(mu, S, n, rng):
    """Draw Gaussian rows for a PSD covariance; reject negative spectra."""
    if int(n) != n or n < 0:
        raise ValueError("n must be a nonnegative integer")
    n = int(n)
    mu, S = np.asarray(mu, float), np.asarray(S, float)
    if mu.ndim != 1 or S.shape != (mu.size, mu.size):
        raise ValueError("mu and S have incompatible shapes")
    if not np.all(np.isfinite(S)):
        raise ValueError("S must be finite")
    S = 0.5 * (S + S.T)
    lam, Q = np.linalg.eigh(S)
    scale = max(float(np.max(lam)), 0.0)
    tol = 1e-10 * scale
    if lam.min() < -tol:
        raise ValueError("S has a significantly negative eigenvalue")
    A = Q * np.sqrt(np.maximum(lam, 0.0))
    Z = box_muller(n * mu.size, rng).reshape(n, mu.size)
    return mu + Z @ A.T


# %% Notebook cell 28
# Visible test: rank-deficient S
rng = np.random.default_rng(SEED + 5)
B = rng.standard_normal((3, 2))          # rank 2 in 3D
S = B @ B.T
X = sample_mvn_eig(np.zeros(3), S, 200_000, rng)
print('empirical cov rank:', np.linalg.matrix_rank(np.cov(X.T)), '(expect 2)')
print('max |emp cov - S| = %.2e' % np.abs(np.cov(X.T) - S).max())
lam_singular, Q_singular = np.linalg.eigh(S)
null_direction = Q_singular[:,0]
residual = float(np.max(np.abs(X@null_direction)))
print('max violation of nullspace constraint = %.3e' % residual)
assert np.linalg.matrix_rank(np.cov(X.T))==2
assert residual<1e-6
try:
    sample_mvn_eig(np.zeros(2), np.diag([1.0,-0.1]),10,rng)
except ValueError:
    print('genuinely negative spectrum rejected')
else:
    raise AssertionError('indefinite covariance was not rejected')


# %% Notebook cell 33
rng = np.random.default_rng(SEED + 6)
n = 200_000
clouds = []
for rho in PARAMS['rho_list']:
    S = np.array([[1.0, rho], [rho, 1.0]])
    print(f'- rho = {rho}  cond(S) = {(1+rho)/(1-rho):.0f}  lambda_min = {1-rho:g}')
    try:
        L = my_cholesky(S)
        print('  Cholesky L =', np.round(L, 4).tolist())
    except ValueError as e:
        print('  my_cholesky FAILED:', e)
    Xc = sample_mvn_chol(np.zeros(2), S, n, rng) if rho < 1 else None
    Xe = sample_mvn_eig(np.zeros(2), S, n, rng)
    clouds.append((rho, Xc, Xe))
    for name, X in (('chol', Xc), ('eig', Xe)):
        if X is None: continue
        err = np.abs(np.cov(X.T) - S).max()
        print(f'  {name}: max |emp cov - S| = {err:.2e}')
fig, axes = plt.subplots(2, len(PARAMS['rho_list']), figsize=(15, 6), squeeze=False)
for j, (rho, Xc, Xe) in enumerate(clouds):
    for row, (name, X) in enumerate((('Cholesky', Xc), ('eigenvalue', Xe))):
        axes[row, j].plot(X[::20, 0], X[::20, 1], '.', ms=1.5, label=name)
        axes[row, j].set_title(f'{name}, rho={rho}')
        axes[row, j].set_xlabel('x1')
        axes[row, j].set_ylabel('x2')
        axes[row, j].legend()
fig.suptitle('Gaussian clouds across the correlation sweep')
plt.tight_layout()
plt.show()

S1 = np.ones((2, 2))
try: my_cholesky(S1)
except ValueError as e: print('rho=1 cholesky:', e)
X = sample_mvn_eig(np.zeros(2), S1, 5000, rng)
plt.figure(figsize=(4, 4))
plt.plot(X[:, 0], X[:, 1], '.', ms=2, label='eigenvalue sampler')
plt.title('rho = 1: degenerate samples')
plt.xlabel('x1'); plt.ylabel('x2'); plt.legend(); plt.show()

# %% Notebook cell 36
def haar_orthogonal(d, rng):
    """Generate a Haar orthogonal basis by sign-corrected Gaussian QR."""
    if int(d) != d or d < 1:
        raise ValueError("d must be a positive integer")
    d = int(d)
    G = box_muller(d * d, rng).reshape(d, d)
    Q, R = np.linalg.qr(G)
    signs = np.where(np.diag(R) < 0.0, -1.0, 1.0)
    return Q * signs


def random_spd(d, cond, rng):
    """SPD matrix with Haar eigenvectors and spectrum from 1/cond to 1.

    For d=1 the sole eigenvalue is 1 and the condition number is always 1.
    All Gaussian values in this Part come from box_muller.
    """
    if int(d) != d or d < 1:
        raise ValueError("d must be a positive integer")
    if not np.isfinite(cond) or cond < 1:
        raise ValueError("cond must be finite and at least 1")
    d = int(d)
    Q = haar_orthogonal(d, rng)
    eigenvalues = np.geomspace(1.0, 1.0 / cond, d)
    S = (Q * eigenvalues) @ Q.T
    return 0.5 * (S + S.T)


# %% Notebook cell 37
rng = np.random.default_rng(SEED + 7)
S = random_spd(6, 1e4, rng)
lam = np.linalg.eigvalsh(S)
print('eigenvalue range: [%.3e, %.3f]  cond = %.3e'
      % (lam.min(), lam.max(), lam.max() / lam.min()))
assert np.allclose(S, S.T) and lam.min() > 0
assert np.allclose([lam.min(), lam.max()], [1e-4, 1.0], rtol=1e-9)
assert abs(lam.max() / lam.min() / 1e4 - 1) < 1e-8
L = my_cholesky(S)
assert np.allclose(L @ L.T, S)
Q_check = haar_orthogonal(6, np.random.default_rng(SEED + 7))
print('max |Q.T Q - I| = %.2e' % np.max(np.abs(Q_check.T @ Q_check - np.eye(6))))
assert np.allclose(Q_check.T @ Q_check, np.eye(6))


# %% Notebook cell 43
def forward_solve(L, b):
    """Solve L y = b by forward substitution for b of shape (d,) or (d,k)."""
    L, b = np.asarray(L, dtype=float), np.asarray(b, dtype=float)
    if L.ndim != 2 or L.shape[0] != L.shape[1]:
        raise ValueError("L must be square")
    if b.ndim not in (1, 2) or b.shape[0] != L.shape[0]:
        raise ValueError("b must have shape (d,) or (d,k)")
    if not np.all(np.isfinite(L)) or not np.all(np.isfinite(b)):
        raise ValueError("L and b must be finite")
    if np.any(np.diag(L) == 0):
        raise ValueError("L has a zero diagonal entry")
    if np.any(np.triu(L, 1) != 0):
        raise ValueError("L must be lower triangular")
    B = b[:, None] if b.ndim == 1 else b
    y = np.empty_like(B)
    for i in range(L.shape[0]):
        residual = B[i].copy()
        for j in range(i):
            residual -= L[i, j] * y[j]
        y[i] = residual / L[i, i]
    return y[:, 0] if b.ndim == 1 else y


def mvn_logpdf(x, mu, S):
    """Stable Gaussian log-density; a point returns a scalar, rows an array.

    Uses my_cholesky, forward substitution, and logarithms of the diagonal;
    no inverse or determinant routine is used.
    """
    x, mu, S = np.asarray(x, float), np.asarray(mu, float), np.asarray(S, float)
    if mu.ndim != 1 or S.shape != (mu.size, mu.size):
        raise ValueError("mu and S have incompatible shapes")
    if x.ndim not in (1, 2) or x.shape[-1] != mu.size:
        raise ValueError("x must have shape (d,) or (n,d)")
    L = my_cholesky(S)
    points = x[None, :] if x.ndim == 1 else x
    y = forward_solve(L, (points - mu).T)
    logdet = 2.0 * np.log(np.diag(L)).sum()
    result = -0.5 * (mu.size * math.log(2 * math.pi) + logdet + (y*y).sum(axis=0))
    return float(result[0]) if x.ndim == 1 else result


# %% Notebook cell 44
# Visible tests for 3.2
rng = np.random.default_rng(SEED + 8)
for d in (1, 2, 10, 100):
    S = np.eye(d); mu = np.zeros(d)
    x = rng.standard_normal((5, d))
    lp = mvn_logpdf(x, mu, S)
    ref = -0.5 * (d * math.log(2*math.pi) + (x**2).sum(1))
    assert np.allclose(lp, ref), (d, lp, ref)
print('isotropic cases OK')
d = 600
S = np.eye(d) * 1e-3                      
x = np.zeros((1, d))
print('mvn_logpdf(0) =', mvn_logpdf(x, np.zeros(d), S)[0],
      ' (finite; naive det-based code would give inf)')
logpdf_underflow_result = float(mvn_logpdf(np.zeros(d), np.zeros(d), S))
S_hard = random_spd(12, 1e8, rng)
points = rng.standard_normal((5, 12))
lambda_hard = np.linalg.eigvalsh(S_hard)
ref_hard = -0.5 * (12 * math.log(2 * math.pi) + np.log(lambda_hard).sum()
                   + np.sum(points * np.linalg.solve(S_hard, points.T).T, axis=1))
assert np.allclose(mvn_logpdf(points, np.zeros(12), S_hard), ref_hard, rtol=1e-7)
assert np.isclose(mvn_logpdf(points[0], np.zeros(12), S_hard), ref_hard[0], rtol=1e-7)
print('single-point and ill-conditioned log-spectrum checks OK')


# %% Notebook cell 47
ds = np.arange(1, 1000)
vals = (2 * math.pi) ** (-ds / 2.0)
zero_indices = np.flatnonzero(vals == 0.0)
assert zero_indices.size > 0
d_under = int(ds[zero_indices[0]])
log_at_underflow = -d_under / 2 * math.log(2 * math.pi)
log_min_subnormal = math.log(float(np.nextafter(0.0, 1.0)))
print('p(0) first underflows to 0.0 at d =', d_under)
print('log p(0) at that d = %.6f (finite)' % log_at_underflow)
print('log smallest subnormal = %.6f; log half of it = %.6f'
      % (log_min_subnormal, log_min_subnormal - math.log(2)))
assert vals[d_under - 2] > 0 and vals[d_under - 1] == 0
plt.figure(figsize=(5.5, 3.5))
plt.semilogy(ds[vals > 0], vals[vals > 0], label='p(0) = (2pi)^{-d/2}')
plt.axvline(d_under, color='r', label=f'float64 underflow at d={d_under}')
plt.xlabel('dimension d'); plt.ylabel('density p(0)')
plt.title('Gaussian density at the mode vs dimension')
plt.legend(); plt.tight_layout(); plt.show()


# %% Notebook cell 50
def ellipse_mass(d, r):
    """Integrate P(chi-square(d) <= r**2) by radial Simpson quadrature.

    The m=u**2 substitution removes the d=1 endpoint singularity.
    Log-space scaling and refinement stabilize small and large dimensions.
    Values beyond 12 units past the radial mode have negligible omitted mass.
    """
    if int(d) != d or d < 1:
        raise ValueError("d must be a positive integer")
    if np.isnan(r) or r < 0:
        raise ValueError("r must be nonnegative")
    if r == 0:
        return 0.0
    if math.isinf(r):
        return 1.0
    d = int(d)
    mode = math.sqrt(max(d - 1, 0))
    upper = min(float(r), mode + 12.0)
    constant = (1 - d / 2) * math.log(2.0) - math.lgamma(d / 2)
    peak = min(mode, upper)
    log_peak = constant if d == 1 else constant + (d-1)*math.log(peak) - peak*peak/2
    intervals = max(256, 2 * int(math.ceil(32 * upper)))
    previous = None
    for _ in range(8):
        u = np.linspace(0.0, upper, intervals + 1)
        f = np.empty_like(u)
        logf = constant + (d - 1) * np.log(u[1:]) - 0.5 * u[1:]**2
        f[1:] = np.exp(logf - log_peak)
        f[0] = math.exp(constant - log_peak) if d == 1 else 0.0
        integral = (upper / intervals / 3) * (
            f[0] + f[-1] + 4*f[1:-1:2].sum() + 2*f[2:-1:2].sum())
        if previous is not None and abs(integral - previous) <= 1e-10 * max(integral, 1e-300):
            break
        previous = integral
        intervals *= 2
    mass = math.exp(log_peak) * integral
    return float(np.clip(mass, 0.0, 1.0))


# %% Notebook cell 51
# Visible tests: closed-form sanity values
print('d=1, r=1: %.5f (0.68269 = 2*Phi(1)-1)' % ellipse_mass(1, 1))
print('d=2, r=1: %.5f (%.5f = 1 - e^{-1/2})' % (ellipse_mass(2, 1), 1 - math.exp(-0.5)))
print('d=3, r=1: %.5f (0.19875)' % ellipse_mass(3, 1))
# Monte Carlo cross-check
rng = np.random.default_rng(SEED + 9)
for d in (1, 2, 3, 10, 50):
    z = box_muller(3_000_000, rng) if d == 1 else rng.standard_normal((200_000, d))
    m = (z**2).sum(1) if d > 1 else z**2
    for r in (1, 2, 3):
        mc = (m <= r*r).mean(); ex = ellipse_mass(d, r)
        assert abs(mc - ex) < max(4 * math.sqrt(ex*(1-ex)/len(m)), 1e-3), (d, r, mc, ex)
print('MC cross-check passed for all (d, r)')

# %% Notebook cell 53
ds = np.arange(1, 101)
mass1 = np.array([ellipse_mass(d, 1.0) for d in ds])
r50 = []
for d in ds:
    lo, hi = 0.0, 1.0
    while ellipse_mass(d, hi) < 0.5: hi *= 2
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if ellipse_mass(d, mid) < 0.5: lo = mid
        else: hi = mid
    r50.append(0.5 * (lo + hi))
r50 = np.array(r50)

fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
ax[0].plot(ds, mass1); ax[0].set_yscale('log')
ax[0].set_title('mass inside the 1-sigma ellipse'); ax[0].set_xlabel('d')
ax[1].plot(ds, r50, label='r*(d), 50% mass')
ax[1].plot(ds, np.sqrt(ds), '-', label='sqrt(d)')
ax[1].set_title('50%-mass radius vs sqrt(d)'); ax[1].set_xlabel('d'); ax[1].legend()
for a in ax: a.set_ylabel('radius' if a is ax[1] else 'P(M<=1)')
plt.show()
print('r*(d)/sqrt(d) at d=100:', r50[-1] / 10)


# %% Notebook cell 58
def condition_gaussian(mu, S, idx_A, idx_B, b):
    """Conditional mean/covariance for X_A | X_B=b, using solves only.

    Indices must be distinct and disjoint; B may be empty. Coordinates may
    be omitted from both blocks, since they are then marginalized out.
    """
    mu, S, b = np.asarray(mu, float), np.asarray(S, float), np.asarray(b, float)
    A, B = np.asarray(idx_A, dtype=int), np.asarray(idx_B, dtype=int)
    if mu.ndim != 1 or S.shape != (mu.size, mu.size):
        raise ValueError("mu and S have incompatible shapes")
    if A.ndim != 1 or B.ndim != 1 or b.shape != (B.size,):
        raise ValueError("invalid index arrays or observation shape")
    joined = np.concatenate((A, B))
    if np.any(joined < 0) or np.any(joined >= mu.size) or np.unique(joined).size != joined.size:
        raise ValueError("indices must be in range, distinct and disjoint")
    S_AA = S[np.ix_(A, A)]
    if B.size == 0:
        return mu[A].copy(), S_AA.copy()
    S_AB, S_BB, S_BA = S[np.ix_(A, B)], S[np.ix_(B, B)], S[np.ix_(B, A)]
    mu_cond = mu[A] + S_AB @ np.linalg.solve(S_BB, b - mu[B])
    S_cond = S_AA - S_AB @ np.linalg.solve(S_BB, S_BA)
    return mu_cond, 0.5 * (S_cond + S_cond.T)


# %% Notebook cell 59
rng = np.random.default_rng(SEED + 11)
d = 8
S = random_spd(d, 50.0, rng); mu = rng.standard_normal(d)
idx = rng.permutation(d)
idx_A, idx_B = idx[:5], idx[5:]
mu_c, S_c = condition_gaussian(mu, S, idx_A, idx_B, rng.standard_normal(len(idx_B)))
assert S_c.shape == (5, 5) and np.allclose(S_c, S_c.T)
assert np.linalg.eigvalsh(S_c).min() > -1e-10
iA, iB = [0, 1], [2]
b_check = mu[iB] + 0.7
mu_c1, S_c1 = condition_gaussian(mu, S, iA, iB, b_check)
K = S[np.ix_(iA, iB)][:, 0] / S[2, 2]
assert np.allclose(mu_c1, mu[iA] + K * (b_check[0] - mu[2]))
assert np.allclose(S_c1, S[np.ix_(iA, iA)] - np.outer(K, S[2, iA]))
empty_mu, empty_S = condition_gaussian(mu, S, iA, [], np.empty(0))
assert np.allclose(empty_mu, mu[iA]) and np.allclose(empty_S, S[np.ix_(iA, iA)])
print('OK: noncentral |B|=1 and empty-B checks match the formulas')


# %% Notebook cell 62
rng = np.random.default_rng(SEED + 12)
d = 10
S = random_spd(d, 20.0, rng); mu = np.zeros(d)
L_slab = my_cholesky(S)
results, slab_rows = {}, []
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for kB in (1, 2, 3, 5):
    idx = rng.permutation(d); idx_B, idx_A = idx[:kB], idx[kB:]
    b = mu[idx_B]
    mu_c, S_c = condition_gaussian(mu, S, idx_A, idx_B, b)
    eps_list, acc_list, mean_errors, cov_errors = [], [], [], []
    N = 2_000_000
    for eps in (0.5, 0.2, 0.1, 0.05):
        kept = 0
        sum_A = np.zeros(len(idx_A)); sum_AA = np.zeros((len(idx_A), len(idx_A)))
        for start in range(0, N, 50_000):
            X = mu + rng.standard_normal((min(50_000, N-start), d)) @ L_slab.T
            mask = np.max(np.abs(X[:, idx_B] - b), axis=1) < eps
            XA = X[mask][:, idx_A] - mu_c
            kept += len(XA); sum_A += XA.sum(0); sum_AA += XA.T @ XA
        acc = kept / N
        mean_err = float(np.max(np.abs(sum_A / kept))) if kept else np.nan
        if kept > 1:
            cov_emp = (sum_AA - np.outer(sum_A, sum_A)/kept)/(kept-1)
            cov_err = float(np.max(np.abs(cov_emp - S_c)))
        else:
            cov_err = np.nan
        local_pred = math.exp(mvn_logpdf(b, mu[idx_B], S[np.ix_(idx_B, idx_B)])) * (2*eps)**kB
        eps_list.append(eps); acc_list.append(acc)
        mean_errors.append(mean_err); cov_errors.append(cov_err)
        slab_rows.append([kB, eps, acc, kept, mean_err, cov_err])
        print('|B|=%d eps=%.2f acceptance=%.3e kept=%d mean_err=%.4g cov_err=%.4g local approx=%.3e'
              % (kB, eps, acc, kept, mean_err, cov_err, local_pred))
    results[kB] = (eps_list, acc_list, mean_errors, cov_errors)
    ax[0].plot(eps_list, np.where(np.array(acc_list)>0, acc_list, np.nan), 'o-', label=f'|B|={kB}')
    ax[1].plot(eps_list, mean_errors, 'o-', label=f'|B|={kB}')
    ax[2].plot(eps_list, cov_errors, 'o-', label=f'|B|={kB}')
for a, title, ylabel in zip(ax, ('Slab acceptance', 'Conditional mean error', 'Conditional covariance error'),
                            ('accepted / proposed', 'max absolute mean error', 'max entrywise covariance error')):
    a.set_title(title); a.set_xlabel('slab half-width eps'); a.set_ylabel(ylabel); a.legend()
ax[0].set_yscale('log')
plt.tight_layout(); plt.show()


# %% Notebook cell 65
def sample_conditional(mu, S, idx_A, idx_B, b, n, rng):
    """Draw n exact conditional rows by a pathwise correction of joint draws."""
    mu, S = np.asarray(mu, float), np.asarray(S, float)
    A, B, b = np.asarray(idx_A, int), np.asarray(idx_B, int), np.asarray(b, float)
    condition_gaussian(mu, S, A, B, b) 
    X = sample_mvn_chol(mu, S, n, rng)
    if B.size == 0:
        return X[:, A]
    K = np.linalg.solve(S[np.ix_(B, B)], S[np.ix_(B, A)]).T
    return X[:, A] + (b - X[:, B]) @ K.T


# %% Notebook cell 66
rng = np.random.default_rng(SEED + 13)
d = 10; kB = 2; n_equal = 200_000
S = random_spd(d, 20.0, rng); mu = np.zeros(d)
idx = rng.permutation(d); idx_B, idx_A = idx[:kB], idx[kB:]
b = mu[idx_B]
mu_c, S_c = condition_gaussian(mu, S, idx_A, idx_B, b)
joint_seed = SEED + 1300
Xs = sample_conditional(mu, S, idx_A, idx_B, b, n_equal, np.random.default_rng(joint_seed))
Xjoint = sample_mvn_chol(mu, S, n_equal, np.random.default_rng(joint_seed))
print('Equal joint budget: %d draws' % n_equal)
print('pathwise: acceptance=1 mean_err=%.4g cov_err=%.4g'
      % (np.abs(Xs.mean(0)-mu_c).max(), np.abs(np.cov(Xs.T)-S_c).max()))
assert Xs.shape == (n_equal, len(idx_A))
for eps in (0.5, 0.2, 0.1, 0.05):
    mask = np.max(np.abs(Xjoint[:, idx_B]-b), axis=1) < eps
    XA = Xjoint[mask][:, idx_A]
    em = np.abs(XA.mean(0)-mu_c).max() if len(XA) else np.nan
    ec = np.abs(np.cov(XA.T)-S_c).max() if len(XA)>1 else np.nan
    print('slab eps=%.2f: acceptance=%.4g kept=%d mean_err=%.4g cov_err=%.4g'
          % (eps, mask.mean(), len(XA), em, ec))


# %% Notebook cell 69
rng = np.random.default_rng(SEED + 14)
d = 12
S = random_spd(d, 30.0, rng); mu = np.zeros(d)
tr_marg = np.trace(S[np.ix_(range(d), range(d))])
xs, tr_c, tr_a = [], [], []
idx = rng.permutation(d)
for kB in range(0, d):
    idx_B, idx_A = idx[:kB], idx[kB:]
    if kB == 0:
        S_c = S[np.ix_(idx_A, idx_A)] if len(idx_A) else np.zeros((0, 0))
        tr_c.append(np.trace(S)); tr_a.append(np.trace(S))
    else:
        _, S_c = condition_gaussian(mu, S, list(idx_A), list(idx_B), mu[idx_B])
        tr_c.append(np.trace(S_c)); tr_a.append(np.trace(S[np.ix_(idx_A, idx_A)]))
    xs.append(kB)
plt.figure(figsize=(5, 3.5))
plt.plot(xs, tr_c, 'o-', label='trace S_{A|B}')
plt.plot(xs, tr_a, 's-', label='trace S_AA (same indices)')
plt.xlabel('|B|'); plt.ylabel('trace'); plt.title('Conditioning shrinks variance')
plt.legend(); plt.show()

# %% Notebook cell 72
rng = np.random.default_rng(SEED + 15)
n = 4_000_000
X = rng.standard_normal(n); Y = rng.standard_normal(n)
trap_rows = []
print('| eps | Var(difference slab) -> 0.5 | Var(ratio slab) -> 1 | kept A / B |')
for eps in (0.5, 0.2, 0.1, 0.05):
    mA = np.abs(Y - X) < eps
    mB = np.abs(Y - X) < eps * np.abs(X)
    va, vb = float(X[mA].var()), float(X[mB].var())
    trap_rows.append([eps, va, vb, int(mA.sum()), int(mB.sum())])
    print('| %.2f | %.5f | %.5f | %d / %d |' % (eps, va, vb, mA.sum(), mB.sum()))
x_grid = np.linspace(-3, 3, 601)
plt.figure(figsize=(8, 4))
plt.hist(X[mA], bins=70, density=True, histtype='step', label='difference slab, eps=0.05')
plt.hist(X[mB], bins=70, density=True, histtype='step', label='ratio slab, eps=0.05')
plt.plot(x_grid, np.exp(-x_grid**2)/math.sqrt(math.pi), label='limit A: exp(-x^2)/sqrt(pi)')
plt.plot(x_grid, np.abs(x_grid)*np.exp(-x_grid**2), '--', label='limit B: |x| exp(-x^2)')
plt.title('Different limits for conditioning toward Y=X')
plt.xlabel('X'); plt.ylabel('conditional density'); plt.legend(); plt.tight_layout(); plt.show()


# %% Notebook cell 77
rng = np.random.default_rng(SEED + 16)
d, k, n = 5, 3, 2_000_000
S = random_spd(d, 10.0, rng); mu = np.zeros(d)
A = rng.standard_normal((k, d))
X = mu + rng.standard_normal((n, d)) @ my_cholesky(S).T
Y = X @ A.T
print('max |emp Cov(Y) - A S A^T| = %.2e' % np.abs(np.cov(Y.T) - A @ S @ A.T).max())
one = np.ones(d)
print('Var(1^T X):  theory %.3f | simulation %.3f | sum-of-all-entries %.3f'
      % (one @ S @ one, X.sum(1).var(), S.sum()))
print('=> variances add only when the covariances vanish; here S has off-diagonal mass.')

# %% Notebook cell 79
def whiten(X, mu, S):
    """Cholesky-whiten a point or row batch, preserving its shape."""
    X, mu = np.asarray(X, float), np.asarray(mu, float)
    L = my_cholesky(S)
    if mu.shape != (L.shape[0],) or X.ndim not in (1, 2) or X.shape[-1] != mu.size:
        raise ValueError("X, mu and S have incompatible shapes")
    return forward_solve(L, (X - mu).T).T


def colorize(Z, mu, S):
    """Invert Cholesky whitening for a point or row batch."""
    Z, mu = np.asarray(Z, float), np.asarray(mu, float)
    L = my_cholesky(S)
    if mu.shape != (L.shape[0],) or Z.ndim not in (1, 2) or Z.shape[-1] != mu.size:
        raise ValueError("Z, mu and S have incompatible shapes")
    return mu + Z @ L.T


# %% Notebook cell 80
rng = np.random.default_rng(SEED + 17)
S2 = np.array([[1.0, 0.9], [0.9, 1.0]]); mu2 = np.zeros(2)
L2 = my_cholesky(S2)
X = mu2 + rng.standard_normal((20_000, 2)) @ L2.T
Z = whiten(X, mu2, S2)
X2 = colorize(Z, mu2, S2)
print('Cov(Z) =', np.round(np.cov(Z.T), 6).tolist(), '(expect ~ I)')
print('round-trip max err = %.2e' % np.abs(X2 - X).max())
lam, Q = np.linalg.eigh(S2)
Zs = (X - mu2) @ Q @ np.diag(1 / np.sqrt(lam)) @ Q.T
O = forward_solve(L2, Q * np.sqrt(lam))
print('O = L^{-1} Q lam^{1/2};  O O^T - I max err = %.2e  (O is orthogonal => rotation)'
      % np.abs(O @ O.T - np.eye(2)).max())
fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
for a, D, t in zip(ax, (X, Z, Zs), ('correlated cloud', 'whitened (Cholesky)', 'whitened (symmetric)')):
    a.plot(D[:, 0], D[:, 1], '.', ms=1.5, label=t); a.set_title(t); a.set_xlabel('coordinate 1'); a.set_ylabel('coordinate 2'); a.set_aspect('equal'); a.legend()
plt.show()
rotation_to_symmetric = forward_solve(L2, (Q * np.sqrt(lam)) @ Q.T)
assert np.allclose(Z, Zs @ rotation_to_symmetric.T)
assert np.max(np.abs(X2-X)) < 1e-12
print('Cholesky and symmetric whitenings differ by an orthogonal transform: verified')


# %% Notebook cell 83
def cov_xy(c):
    """Cov(X, Y) of the sign-flip construction, from the closed form in (b)."""
    phi_c = math.exp(-c * c / 2) / math.sqrt(2 * math.pi)
    return 1 - 2 * ((2 * std_normal_cdf(c) - 1) - 2 * c * phi_c)

lo, hi = 0.0, 4.0        
for _ in range(100):
    mid = 0.5 * (lo + hi)
    if cov_xy(mid) > 0: lo = mid
    else: hi = mid
cstar = 0.5 * (lo + hi)
print('c* = %.4f   Cov(c*) = %.2e' % (cstar, cov_xy(cstar)))

rng = np.random.default_rng(SEED + 18)
x = box_muller(2_000_000, rng)
y = np.where(np.abs(x) > cstar, x, -x)
print('corr(X, Y)  = %.4f  (0)' % np.corrcoef(x, y)[0, 1])
print('E[X^2 Y^2]  = %.3f  (E[X^2]E[Y^2] = 1)  -> dependent' % (x * x * y * y).mean())
print('P(X + Y = 0) = %.3f  -> the sum has an ATOM, so (X,Y) is not jointly Gaussian'
      % ((np.abs(x + y) < 1e-12).mean()))

# %% Notebook cell 89
rng = np.random.default_rng(SEED + 19)
dims = PARAMS['dims']
means, sds, norm_rows = [], [], []
fig, ax = plt.subplots(2, (len(dims) + 1)//2, figsize=(14, 6))
for a, d in zip(ax.ravel(), dims):
    n_norm = 20_000
    vals = np.empty(n_norm)
    chunk = max(1, min(n_norm, 1_000_000//d))
    for start in range(0, n_norm, chunk):
        stop = min(start+chunk, n_norm)
        block = rng.standard_normal((stop-start, d))
        vals[start:stop] = np.sqrt(np.einsum('ij,ij->i', block, block))
    m, sd = float(vals.mean()), float(vals.std())
    means.append(m); sds.append(sd); norm_rows.append([d, m, sd])
    a.hist(vals, bins=60, density=True, label=f'n={n_norm:,}')
    a.set_title(f'd={d}'); a.set_xlabel('||X||'); a.set_ylabel('density'); a.legend()
for a in ax.ravel()[len(dims):]:
    a.set_visible(False)
fig.suptitle('Norm distributions for X ~ N(0,I_d)')
plt.tight_layout(); plt.show()
plt.figure(figsize=(6, 4))
plt.plot(dims, means, 'o-', label='empirical E||X||')
plt.plot(dims, np.sqrt(dims), '-', label='sqrt(d)')
plt.plot(dims, sds, 's-', label='empirical sd(||X||)')
plt.axhline(1/math.sqrt(2), color='k', ls=':', label='1/sqrt(2)')
plt.xscale('log'); plt.xlabel('dimension d'); plt.ylabel('radius / radial standard deviation')
plt.title('Norm concentration'); plt.legend(); plt.tight_layout(); plt.show()
for row in norm_rows:
    print('d=%5d mean radius=%.5f radial sd=%.5f' % tuple(row))


# %% Notebook cell 92
rng = np.random.default_rng(SEED + 20)
gap_rows = []
print(' d | mean log-density gap (d/2) | sd (sqrt(d/2)) | P(||X||<=sqrt(d)/2)')
for d in PARAMS['dims']:
    n_gap = 20_000 
    gap = np.empty(n_gap)
    chunk = max(1, min(n_gap, 1_000_000//d))
    for start in range(0, n_gap, chunk):
        stop = min(start+chunk, n_gap)
        block = rng.standard_normal((stop-start, d))
        gap[start:stop] = 0.5*np.einsum('ij,ij->i', block, block)
    tail = ellipse_mass(d, math.sqrt(d)/2)
    gap_rows.append([d, float(gap.mean()), float(gap.std()), tail])
    print('%5d | %.4f (%.1f) | %.4f (%.4f) | %.4e%s'
          % (d, gap.mean(), d/2, gap.std(), math.sqrt(d/2), tail,
             ' [float64 underflow]' if tail == 0 else ''))


# %% Notebook cell 95
rng = np.random.default_rng(SEED + 21)
dims = PARAMS['dims']
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
spread, angle_rows = [], []
for d in dims:
    n_angles = 4000
    cosv = np.empty(n_angles)
    chunk = max(1, min(n_angles, 500_000//d))
    for start in range(0, n_angles, chunk):
        stop = min(start+chunk, n_angles)
        Xa = rng.standard_normal((stop-start, d)); Xb = rng.standard_normal((stop-start, d))
        cosv[start:stop] = np.einsum('ij,ij->i', Xa, Xb) / np.sqrt(
            np.einsum('ij,ij->i', Xa, Xa)*np.einsum('ij,ij->i', Xb, Xb))
    ang = np.degrees(np.arccos(np.clip(cosv, -1, 1)))
    ax[0].hist(ang, bins=60, density=True, histtype='step', label=f'd={d}')
    angle_rows.append([d, float(cosv.mean()), float(cosv.std())])
    print('d=%5d E[cos]=%+.4f sd[cos]=%.4f (theory %.4f)'
          % (d, cosv.mean(), cosv.std(), 1/math.sqrt(d)))
    P = rng.standard_normal((1000, d)); q = rng.standard_normal(d)
    diff = P-q
    dist = np.sqrt(np.einsum('ij,ij->i', diff, diff))
    spread.append(float((dist.max()-dist.min())/dist.min()))
    print('         relative nearest/farthest spread = %.5f' % spread[-1])
ax[0].set_title('Angles between independent Gaussian vectors')
ax[0].set_xlabel('theta (degrees)'); ax[0].set_ylabel('density'); ax[0].legend()
ax[1].plot(dims, spread, 'o-', label='(max distance-min distance)/min distance')
ax[1].set_xscale('log'); ax[1].set_title('Distance contrast, N=1000')
ax[1].set_xlabel('dimension d'); ax[1].set_ylabel('relative spread'); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.show()


# %% Notebook cell 97
def ball_volume(d, r=1.0):
    """Ball volume via its log formula; true float64 under/overflow is allowed."""
    if int(d) != d or d < 1 or not np.isfinite(r) or r < 0:
        raise ValueError("d must be positive integer and r finite/nonnegative")
    if r == 0:
        return 0.0
    logv = (d/2)*math.log(math.pi) + d*math.log(r) - math.lgamma(d/2+1)
    return math.exp(logv) if logv <= math.log(np.finfo(float).max) else float('inf')


def ball_in_cube_fraction(d):
    """Unit-ball fraction of [-1,1]^d, evaluated directly in log space."""
    if int(d) != d or d < 1:
        raise ValueError("d must be a positive integer")
    logf = (d/2)*math.log(math.pi) - math.lgamma(d/2+1) - d*math.log(2)
    return math.exp(logf)


# %% Notebook cell 98
ds = np.arange(1, 101)
vols = [ball_volume(d) for d in ds]
d_best = ds[int(np.argmax(vols))]
print('unit-ball volume max at d = %d, V = %.4f (V_5 = 8pi^2/15 = %.4f)'
      % (d_best, max(vols), 8 * math.pi**2 / 15))
plt.figure(figsize=(5, 3))
plt.plot(ds, vols); plt.scatter([d_best], [max(vols)], c='r', zorder=3, label=f'peak d={d_best}')
plt.xlabel('d'); plt.ylabel('V_d(1)'); plt.title('Unit ball volume vs dimension'); plt.legend()
plt.show()

rng = np.random.default_rng(SEED + 22)
n = 1_000_000
print('  d |  exact V_d/2^d   |  MC estimate (n=1e6)')
for d in (2, 5, 10, 12, 15, 20):
    hits = ((rng.random((n, d))**2).sum(1) <= 1.0).sum()
    print(' %3d |     %.3e      |   %.6f   (%d hits)' % (d, ball_in_cube_fraction(d), hits / n, hits))
print('exact at d=20: %.3e' % ball_in_cube_fraction(20))
eps = 0.01
d99 = math.ceil(math.log(0.01) / math.log(1 - eps))
print('99%% of the volume lies in the outer %.0f%% shell for d = %d  [1-(1-eps)^d >= 0.99]'
      % (100 * eps, d99))
for d in (10, 100, 1000):
    print('  shell fraction 1-(1-0.01)^%d = %.4f' % (d, 1 - (1 - eps)**d))

# %% Notebook cell 101
def sample_ball_rejection(d, n, rng):
    """Uniform ball samples by cube rejection, with early coordinate rejection.

    Returns samples (n,d), n/proposals_used, and elapsed_time/n.
    Unused proposals beyond the nth acceptance in the final batch are ignored.
    """
    if int(d) != d or d < 1 or int(n) != n or n < 0:
        raise ValueError("d must be positive integer and n nonnegative integer")
    d, n = int(d), int(n)
    if n == 0:
        return np.empty((0, d)), 0.0, 0.0
    probability = ball_in_cube_fraction(d)
    if probability == 0:
        raise ValueError("acceptance underflows; use sample_ball_gaussian instead")
    started = time.perf_counter()
    out = np.empty((n, d)); filled = draws = 0
    while filled < n:
        remaining = n-filled
        batch = min(200_000, max(256, int(min(200_000, math.ceil(1.1*remaining/probability)))))
        candidates = np.empty((batch, d))
        norm2 = np.zeros(batch)
        live = np.arange(batch)
        for j in range(d):
            if not live.size:
                break
            coord = 2*rng.random(live.size)-1
            candidates[live, j] = coord
            norm2[live] += coord*coord
            live = live[norm2[live] <= 1.0]
        take = min(remaining, live.size)
        if take:
            out[filled:filled+take] = candidates[live[:take]]
            filled += take
        draws += int(live[take-1])+1 if filled == n else batch
    return out, n/draws, (time.perf_counter()-started)/n


def sample_ball_gaussian(d, n, rng):
    """Uniform ball rows from independent Gaussian direction and U**(1/d)."""
    if int(d) != d or d < 1 or int(n) != n or n < 0:
        raise ValueError("d must be positive integer and n nonnegative integer")
    d, n = int(d), int(n)
    out = np.empty((n, d))
    chunk = max(1, min(n or 1, 1_000_000//d))
    for start in range(0, n, chunk):
        stop = min(n, start+chunk)
        Z = box_muller((stop-start)*d, rng).reshape(stop-start, d)
        norm = np.sqrt(np.einsum('ij,ij->i', Z, Z))
        while np.any(norm == 0):
            zero = norm == 0
            Z[zero] = box_muller(int(zero.sum())*d, rng).reshape(-1, d)
            norm[zero] = np.linalg.norm(Z[zero], axis=1)
        radius = rng.random(stop-start)**(1.0/d)
        out[start:stop] = Z*(radius/norm)[:, None]
    return out


# %% Notebook cell 102
rng = np.random.default_rng(SEED + 23)
print('rejection acceptance rate (exact V_d / 2^d) and time per accepted sample:')
for d in (1, 2, 5, 8, 12, 15):
    t0 = time.perf_counter()
    Y, acc, tpa = sample_ball_rejection(d, 2000, rng)
    dt = time.perf_counter() - t0
    print(' d=%2d  acc=%.3e (exact %.3e)  time/accepted = %.2e s'
          % (d, acc, ball_in_cube_fraction(d), tpa if tpa == tpa else dt))
# checks for the Gaussian sampler
for d in (2, 10):
    Y = sample_ball_gaussian(d, 100_000, rng)
    U = Y / np.linalg.norm(Y, axis=1, keepdims=True)
    r = np.linalg.norm(Y, axis=1)
    assert np.all(np.linalg.norm(Y, axis=1) <= 1.0 + 1e-12)
    print('d=%d: Cov(directions)~I/d err %.2e ; CDF check P(R<=0.5)=%.4f (0.5^d=%.4f)'
          % (d, np.abs(np.cov(U.T) - np.eye(d) / d).max(),
             (r <= 0.5).mean(), 0.5**d))

# %% Notebook cell 105
dd = np.arange(1, 41)
r = np.sqrt(dd)-1
plt.figure(figsize=(6, 3.5))
plt.plot(dd, r, label='r(d)=sqrt(d)-1')
plt.axhline(2, color='r', label='cube half-side=2')
plt.scatter([9], [2], c='k', zorder=3, label='touches faces at d=9')
plt.xlabel('dimension d'); plt.ylabel('central-sphere radius')
plt.title('Central sphere protrudes beyond cube faces for d>9')
plt.legend(); plt.tight_layout(); plt.show()
ds2 = np.arange(2, 2501)
log_frac = np.array([d*math.log(math.sqrt(d)-1)+(d/2)*math.log(math.pi)
                     -math.lgamma(d/2+1)-d*math.log(4) for d in ds2])
d_over = int(ds2[np.flatnonzero(log_frac > 0)[0]])
plt.figure(figsize=(7, 4))
plt.semilogy(ds2, np.exp(log_frac), label='full sphere volume / cube volume')
plt.axhline(1, color='r', label='equal volumes')
plt.axvline(d_over, color='g', ls=':', label=f'first exceeds 1: d={d_over}')
plt.xlabel('dimension d'); plt.ylabel('V_d(sqrt(d)-1) / 4^d')
plt.title('Ratio can exceed 1: the sphere is outside the cube for d>9')
plt.legend(); plt.tight_layout(); plt.show()
print('r(9)=2; protrusion starts at d=10')
print('Full-sphere/cube volume first exceeds 1 at integer d=%d' % d_over)


# %% Notebook cell 108
def sample_orthant_rejection(d, n, rng):
    """n positive-orthant Gaussian rows by rejection; return rows and draws used.

    A proposal is rejected as soon as one coordinate is nonpositive.
    Proposals after the final acceptance in the last batch are unused.
    """
    if int(d) != d or d < 1 or int(n) != n or n < 0:
        raise ValueError("d must be positive integer and n nonnegative integer")
    d, n = int(d), int(n)
    out = np.empty((n, d)); filled = draws = 0
    while filled < n:
        batch = min(200_000, max(256, (n-filled)*2**min(d, 20)))
        candidates = np.empty((batch, d)); live = np.arange(batch)
        for j in range(d):
            if not live.size:
                break
            coord = box_muller(live.size, rng)
            candidates[live, j] = coord
            live = live[coord > 0]
        take = min(n-filled, live.size)
        if take:
            out[filled:filled+take] = candidates[live[:take]]
            filled += take
        draws += int(live[take-1])+1 if filled == n else batch
    return out, draws


def sample_orthant_exact(d, n, rng):
    """Independent half-normal coordinates, with acceptance 1 by construction."""
    if int(d) != d or d < 1 or int(n) != n or n < 0:
        raise ValueError("d must be positive integer and n nonnegative integer")
    d, n = int(d), int(n)
    out = np.abs(box_muller(n*d, rng)).reshape(n, d)
    while np.any(out == 0):
        zero = out == 0
        out[zero] = np.abs(box_muller(int(zero.sum()), rng))
    return out


# %% Notebook cell 109
rng = np.random.default_rng(SEED + 24)
ds = np.arange(1, 21)
meas, exact, orthant_rows = [], [], []
n_orthant_trials = 400_000
for d in ds:
    hits = 0
    for start in range(0, n_orthant_trials, 10_000):
        Z = box_muller(min(10_000, n_orthant_trials-start)*d, rng).reshape(-1, d)
        hits += int((Z > 0).all(axis=1).sum())
    meas.append(hits/n_orthant_trials); exact.append(2.0**(-int(d)))
    orthant_rows.append([int(d), hits, hits/n_orthant_trials, exact[-1]])
plt.figure(figsize=(7, 4))
meas_array = np.array(meas)
plt.semilogy(ds[meas_array>0], meas_array[meas_array>0], 'o', label='measured, 400,000 proposals')
plt.semilogy(ds, exact, '-', label='exact 2^{-d}')
zero = meas_array == 0
if zero.any():
    plt.scatter(ds[zero], np.full(zero.sum(), 0.5/n_orthant_trials), marker='v',
                label='zero hits (shown at 0.5/n for visibility)')
plt.xlabel('dimension d'); plt.ylabel('orthant acceptance probability')
plt.title('Orthant rejection acceptance decays exponentially')
plt.legend(); plt.tight_layout(); plt.show()
for d in (30, 50, 100):
    print('d=%3d: expected draws for 100 accepted = %.3e' % (d, 100*2.0**d))
Yr, draws = sample_orthant_rejection(3, 1000, rng)
Y = sample_orthant_exact(5, 1000, rng)
assert Yr.shape == (1000, 3) and (Yr>0).all() and draws >= 1000
assert Y.shape == (1000, 5) and (Y>0).all()
print('rejection d=3: 1000/%d = %.4f (exact 0.125)' % (draws, 1000/draws))
print('exact half-normal sampler: acceptance=1 by construction; E|Z|=sqrt(2/pi)')


# %% Notebook cell 111
def naive_mc_tail(d, t, n, rng):
    """Directly estimate P(sum X_j > t*sqrt(d)) with n Gaussian vectors."""
    if int(d) != d or d < 1 or int(n) != n or n < 1:
        raise ValueError("d and n must be positive integers")
    d, n = int(d), int(n)
    chunk = max(1, min(n, 1_000_000//d)); hits = 0
    for start in range(0, n, chunk):
        count = min(chunk, n-start)
        X = rng.standard_normal((count, d))
        hits += int((X.sum(axis=1) > t*math.sqrt(d)).sum())
    return hits/n


# %% Notebook cell 112
rng = np.random.default_rng(SEED + 25)
n = 100_000
naive_rows = []
print('t | estimate | exact | relative error | expected hits')
for t in (1, 2, 3, 4, 5):
    est = naive_mc_tail(50, t, n, rng)
    ex = 0.5*math.erfc(t/math.sqrt(2))
    rel = abs(est-ex)/ex
    naive_rows.append([t, est, ex, rel, n*ex])
    print('%d | %.6e | %.6e | %.4f | %.4f' % (t, est, ex, rel, n*ex))
p5 = 0.5*math.erfc(5/math.sqrt(2))
print('Zero estimates occurred at:', [row[0] for row in naive_rows if row[1] == 0])
print('t=5: one expected hit needs %.3e draws' % (1/p5))
print('t=5: 95%% probability of >=1 hit needs %.3e draws' % (math.log(0.05)/math.log1p(-p5)))
print('t=5: 10%% relative standard error needs %.3e draws' % ((1-p5)/(p5*0.1**2)))


# %% Notebook cell 115
def is_tail(d, t, n, rng):
    """Mean-shift IS for the standardized sum tail; return its unbiased estimate."""
    if int(d) != d or d < 1 or int(n) != n or n < 1:
        raise ValueError("d and n must be positive integers")
    d, n = int(d), int(n)
    shift = t/math.sqrt(d); total = 0.0
    chunk = max(1, min(n, 1_000_000//d))
    for start in range(0, n, chunk):
        count = min(chunk, n-start)
        X = rng.standard_normal((count, d)) + shift
        sums = X.sum(axis=1)
        event = sums > t*math.sqrt(d)
        logw = -shift*sums[event] + 0.5*t*t
        total += np.exp(logw).sum()
    return float(total/n)


# %% Notebook cell 116
rng = np.random.default_rng(SEED + 26)
n = 100_000
importance_rows = []
print('t | IS estimate | exact | relative error')
for t in (1, 2, 3, 4, 5, 6):
    est = is_tail(50, t, n, rng)
    ex = 0.5*math.erfc(t/math.sqrt(2))
    rel = abs(est-ex)/ex
    importance_rows.append([t, est, ex, rel])
    print('%d | %.6e | %.6e | %.4f' % (t, est, ex, rel))
print('The projected-score distribution and relative variance do not depend on d.')


# %% Notebook cell 119
def ess_fraction(x_q, delta):
    """Stable empirical ESS/n for N(0,I) versus N(delta*1,I)."""
    x_q = np.asarray(x_q, float)
    if x_q.ndim != 2 or x_q.shape[0] == 0 or not np.isfinite(x_q).all():
        raise ValueError("x_q must be a nonempty finite row batch")
    n, d = x_q.shape
    logw = -delta*x_q.sum(axis=1) + 0.5*d*delta*delta
    weights = np.exp(logw-logw.max())
    return float(weights.sum()**2 / (n*np.dot(weights, weights)))


# %% Notebook cell 120
rng = np.random.default_rng(SEED + 27)
deltas = (0.1, 0.2, 0.3)
ds = np.unique(np.logspace(0, np.log10(200), 12).astype(int))
ess_results, ess_summary = {}, []
plt.figure(figsize=(7, 4.5))
for delta in deltas:
    measured = []
    for d in ds:
        xq = rng.standard_normal((10_000, d)) + delta
        measured.append(ess_fraction(xq, delta))
    ess_results[delta] = measured
    line, = plt.plot(ds, measured, 'o', label=f'measured delta={delta}')
    plt.plot(ds, np.exp(-ds*delta**2), '-', color=line.get_color(), label=f'population exp(-d*{delta}^2)')
    population_first = math.floor(math.log(100)/delta**2)+1
    below = [int(d) for d, f in zip(ds, measured) if f<0.01]
    first_grid = below[0] if below else None
    ess_summary.append([delta, population_first, first_grid])
    print('delta=%.1f: predicted first d=%d; first measured grid point <1%%: %s'
          % (delta, population_first, str(first_grid) if first_grid is not None else 'none up to 200'))
plt.axhline(0.01, color='k', ls=':', label='1% effective fraction')
plt.axhline(1e-4, color='gray', ls='--', label='finite-sample lower bound 1/n')
plt.yscale('log'); plt.xlabel('dimension d'); plt.ylabel('ESS / n')
plt.title('Importance weight collapse: finite sample vs population')
plt.legend(fontsize=7); plt.tight_layout(); plt.show()


# %% Notebook cell 123
d, k = 100, 4
thr = d + k*math.sqrt(2*d)
exact_tail = 1-ellipse_mass(d, math.sqrt(thr))
print('exact P(chi2_%d > %.5f) = %.8e' % (d, thr, exact_tail))


def is_sphere_tail(d, s, n, rng):
    """IS for P(||X||^2>thr) using N(0,s^2 I), with thr specified above."""
    if int(d) != d or d < 1 or int(n) != n or n < 1 or not np.isfinite(s) or s <= 0:
        raise ValueError("d,n must be positive integers and s finite/positive")
    d, n = int(d), int(n)
    total = 0.0; chunk = max(1, min(n, 1_000_000//d))
    for start in range(0, n, chunk):
        count = min(chunk, n-start)
        X = s*rng.standard_normal((count, d))
        norm2 = np.einsum('ij,ij->i', X, X)
        event = norm2 > thr
        logw = d*math.log(s)-0.5*(1-1/s**2)*norm2[event]
        total += np.exp(logw).sum()
    return float(total/n)


rng = np.random.default_rng(SEED + 28)
n = 1_000_000
sphere_rows = []
for s in (1.01, 1.05, 1.1, 1.2, 1.25, 1.3):
    est = is_sphere_tail(d, s, n, rng)
    relative_error = abs(est-exact_tail)/exact_tail
    sphere_rows.append([s, est, relative_error])
    print('s=%.2f estimate=%.8e relative error=%.4f' % (s, est, relative_error))
print('boundary-matching scale sqrt(thr/d) = %.5f' % math.sqrt(thr/d))
assert any(row[2] < 0.05 for row in sphere_rows)


# %% Notebook cell 127
rng = np.random.default_rng(SEED + 29)
delta = 0.2
ds = np.unique(np.logspace(0, 2, 10).astype(int))
fig, ax = plt.subplots(2, 2, figsize=(12, 8))
da = np.arange(1, 41)
ax[0,0].semilogy(da, [ball_in_cube_fraction(int(d)) for d in da], label='V_d(1)/2^d')
ax[0,0].set_title('(a) Inscribed-ball volume fraction'); ax[0,0].set_ylabel('ball / cube volume')
ax[0,0].text(0.05, 0.08, r'$\pi^{d/2}/[2^d\Gamma(d/2+1)]$', transform=ax[0,0].transAxes)
relative_spread = []
for d in ds:
    radii = np.linalg.norm(rng.standard_normal((20_000, d)), axis=1)
    relative_spread.append(radii.std()/radii.mean())
ax[0,1].loglog(ds, relative_spread, 'o', label='measured sd(R)/E(R)')
ax[0,1].loglog(ds, np.sqrt(1/(2*ds)), '-', label='asymptotic sqrt(1/(2d))')
ax[0,1].set_title('(b) Relative radial spread'); ax[0,1].set_ylabel('sd(R) / E(R)')
ax[0,1].text(0.5, 0.85, r'$\sim1/\sqrt{2d}$', transform=ax[0,1].transAxes)
ax[1,0].semilogy(da, 2.0**(-da), label='exact 2^{-d}')
ax[1,0].set_title('(c) Orthant rejection'); ax[1,0].set_ylabel('acceptance probability')
ax[1,0].text(0.65, 0.8, r'$2^{-d}$', transform=ax[1,0].transAxes)
measured = [ess_fraction(rng.standard_normal((10_000, d))+delta, delta) for d in ds]
ax[1,1].semilogy(ds, measured, 'o', label=f'empirical delta={delta}')
ax[1,1].semilogy(ds, np.exp(-ds*delta**2), '-', label='population exp(-d*delta^2)')
ax[1,1].set_title('(d) Importance-sampling efficiency'); ax[1,1].set_ylabel('ESS / n')
ax[1,1].text(0.6, 0.8, r'$e^{-d\delta^2}$', transform=ax[1,1].transAxes)
for a in ax.ravel():
    a.set_xlabel('dimension d'); a.legend(fontsize=8)
fig.suptitle('Four manifestations of high-dimensional concentration')
plt.tight_layout(); plt.show()


# %% Notebook cell 129
rng = np.random.default_rng(SEED + 30)
d = 100
covariance_rows = []
fig, ax = plt.subplots(2, 2, figsize=(11, 7))
for a, n in zip(ax.ravel(), (100_000, 1000, 300, 100)):
    C = np.zeros((d,d))
    for start in range(0, n, 10_000):
        Xb = rng.standard_normal((min(10_000, n-start), d))
        C += Xb.T @ Xb
    C /= n
    lam = np.linalg.eigvalsh(C)
    lower = (1-math.sqrt(d/n))**2 if n>=d else 0.0
    upper = (1+math.sqrt(d/n))**2
    covariance_rows.append([n, float(lam.min()), float(lam.max()), lower, upper])
    print('n=%6d: min=%.6f max=%.6f reference=(%.6f, %.6f)'
          % (n, lam.min(), lam.max(), lower, upper))
    a.hist(lam, bins=30, density=True, histtype='step', label=f'eigenvalues, n={n}')
    a.axvline(lower, color='r', ls='--', label='reference lower edge')
    a.axvline(upper, color='g', ls='--', label='reference upper edge')
    a.set_title(f'Sample covariance, d=100, n={n}')
    a.set_xlabel('eigenvalue'); a.set_ylabel('density'); a.legend(fontsize=8)
plt.tight_layout(); plt.show()


# %% Notebook cell 134
categories = ['network', 'storage', 'memory', 'cpu', 'power', 'other']
train_counts = np.array([54, 26, 11, 7, 2, 0], dtype=float)
alpha = np.array([6, 3, 2, 2, 2, 2], dtype=float)
N = train_counts.sum(); K_categories = len(categories)
posterior_alpha = train_counts+alpha
ml_estimate = train_counts/N
assert np.all(posterior_alpha > 1)
map_estimate = (posterior_alpha-1)/(posterior_alpha.sum()-K_categories)
assert np.isclose(ml_estimate.sum(), 1) and np.isclose(map_estimate.sum(), 1)
print('ML: ', np.round(ml_estimate, 8))
print('MAP:', np.round(map_estimate, 8))


# %% Notebook cell 137
posterior_predictive = posterior_alpha/posterior_alpha.sum()
assert np.isclose(posterior_predictive.sum(), 1) and np.all(posterior_predictive>0)
category_rows = []
for category, p_ml, p_map, p_pp in zip(categories, ml_estimate, map_estimate, posterior_predictive):
    category_rows.append([category, float(p_ml), float(p_map), float(p_pp)])
    print('%-8s ML=%.6f MAP=%.6f posterior-predictive=%.6f' % (category, p_ml, p_map, p_pp))
x_category = np.arange(len(categories)); width=0.26
plt.figure(figsize=(9, 4))
plt.bar(x_category-width, ml_estimate, width, label='ML')
plt.bar(x_category, map_estimate, width, label='MAP')
plt.bar(x_category+width, posterior_predictive, width, label='posterior predictive')
plt.xticks(x_category, categories); plt.xlabel('incident category'); plt.ylabel('probability')
plt.title('Incident probabilities: ML, MAP and posterior predictive')
plt.legend(); plt.tight_layout(); plt.show()


# %% Notebook cell 140
test_counts = np.array([12, 7, 4, 2, 1, 1], dtype=float)


def categorical_nll(counts, probabilities):
    """Summed categorical NLL, respecting true zeros rather than clipping them."""
    counts, probabilities = np.asarray(counts, float), np.asarray(probabilities, float)
    if counts.shape != probabilities.shape or np.any(counts<0) or np.any(probabilities<0):
        raise ValueError('incompatible shapes or negative counts/probabilities')
    if not np.isclose(probabilities.sum(), 1):
        raise ValueError('probabilities must sum to one')
    observed = counts>0
    if np.any(probabilities[observed] == 0):
        return float('inf')
    return float(-np.dot(counts[observed], np.log(probabilities[observed])))


log_multinomial_coefficient = math.lgamma(test_counts.sum()+1) - sum(math.lgamma(v+1) for v in test_counts)
nll_rows = []
for name, p_hat in [('ML', ml_estimate), ('MAP', map_estimate), ('posterior predictive', posterior_predictive)]:
    loss = categorical_nll(test_counts, p_hat)
    nll_rows.append([name, loss, loss/test_counts.sum(), loss-log_multinomial_coefficient])
    print('%-20s total NLL=%s per incident=%s multinomial-count NLL=%s'
          % (name, f'{loss:.6f}', f'{loss/test_counts.sum():.6f}', f'{loss-log_multinomial_coefficient:.6f}'))
assert math.isinf(nll_rows[0][1]) and all(np.isfinite(row[1]) for row in nll_rows[1:])
print('common log multinomial coefficient = %.6f' % log_multinomial_coefficient)


# %% Notebook cell 145
p0, p1 = 0.65, 0.35
mu0, sigma0 = 0.0, 1.3
mu1, sigma1 = 2.0, 0.8
false_alarm_cost, missed_fault_cost = 1.0, 4.0


def normal_pdf(x, mu, sigma):
    """Univariate normal density evaluated at a scalar or array."""
    return np.exp(-0.5*((np.asarray(x)-mu)/sigma)**2)/(sigma*math.sqrt(2*math.pi))


def decision_coefficients(false_cost, miss_cost):
    """Quadratic coefficients for log(miss*p1*f1/(false*p0*f0))."""
    a = 1/(2*sigma0**2)-1/(2*sigma1**2)
    b = mu1/sigma1**2-mu0/sigma0**2
    c = mu0**2/(2*sigma0**2)-mu1**2/(2*sigma1**2)+math.log(miss_cost*p1*sigma0/(false_cost*p0*sigma1))
    return np.array([a,b,c])


def decision_boundaries(false_cost, miss_cost, interval=(-5,8)):
    """Find every real quadratic boundary inside the requested interval."""
    coefficients = decision_coefficients(false_cost, miss_cost)
    roots = np.roots(coefficients)
    real_roots = sorted(float(z.real) for z in roots
                        if abs(z.imag)<1e-10 and interval[0]<=z.real<=interval[1])
    return np.array(real_roots)


def predict_fault(x, false_cost=1.0, miss_cost=4.0):
    """Choose C1 where its conditional risk is lower, using log densities."""
    a,b,c = decision_coefficients(false_cost, miss_cost)
    return (a*np.asarray(x)+b)*np.asarray(x)+c>0


risk_boundaries = decision_boundaries(false_alarm_cost, missed_fault_cost)
risk_coefficients = decision_coefficients(false_alarm_cost, missed_fault_cost)
print('Minimum-risk coefficients:', risk_coefficients)
print('Minimum-risk boundaries:', risk_boundaries)
assert len(risk_boundaries)==2
assert np.allclose(np.polyval(risk_coefficients, risk_boundaries), 0, atol=1e-10)
grid_detector = np.linspace(-5,8,2601)
fig, a = plt.subplots(figsize=(10,4))
a.plot(grid_detector, normal_pdf(grid_detector, mu0, sigma0), label='f0: normal operation')
a.plot(grid_detector, normal_pdf(grid_detector, mu1, sigma1), label='f1: fault')
lower_risk, upper_risk = risk_boundaries
a.axvspan(-5,lower_risk, color='C0', alpha=0.09, label='predict C0')
a.axvspan(lower_risk,upper_risk, color='C1', alpha=0.12, label='predict C1')
a.axvspan(upper_risk,8, color='C0', alpha=0.09)
for root in risk_boundaries:
    a.axvline(root, color='k', ls='--')
a.set_title('Minimum-risk fault regions (miss cost 4, false alarm cost 1)')
a.set_xlabel('sensor score x'); a.set_ylabel('class-conditional density')
a.legend(fontsize=8); plt.tight_layout(); plt.show()


# %% Notebook cell 148
map_boundaries = decision_boundaries(1.0,1.0)
map_coefficients = decision_coefficients(1.0,1.0)
print('MAP coefficients:', map_coefficients)
print('MAP boundaries:', map_boundaries)
print('Minimum-risk boundaries:', risk_boundaries)
assert len(map_boundaries)==2
assert risk_boundaries[0]<map_boundaries[0]<map_boundaries[1]<risk_boundaries[1]
fig, axes = plt.subplots(2,1,figsize=(10,6),sharex=True)
for a, bounds, title in zip(axes, (risk_boundaries,map_boundaries), ('minimum risk, unequal costs','MAP, equal mistake costs')):
    a.plot(grid_detector, p0*normal_pdf(grid_detector,mu0,sigma0), label='p0*f0')
    a.plot(grid_detector, p1*normal_pdf(grid_detector,mu1,sigma1), label='p1*f1')
    left,right = bounds
    a.axvspan(-5,left,color='C0',alpha=0.09,label='predict C0')
    a.axvspan(left,right,color='C1',alpha=0.12,label='predict C1')
    a.axvspan(right,8,color='C0',alpha=0.09)
    for root in bounds:
        a.axvline(root,color='k',ls='--',label=f'boundary={root:.4f}')
    a.set_title(title); a.set_xlabel('sensor score x'); a.set_ylabel('prior-weighted density'); a.legend(fontsize=8)
plt.tight_layout(); plt.show()


# %% Notebook cell 150
rng = np.random.default_rng(SEED + 40)
n_mc = 200_000
is_fault = rng.random(n_mc)<p1
noise = box_muller(n_mc,rng)
scores = np.where(is_fault,mu1+sigma1*noise,mu0+sigma0*noise)


def analytic_detector_metrics(boundaries):
    """Integrate false alarms, missed faults, error and the specified risk."""
    left,right = boundaries
    false_positive = std_normal_cdf((right-mu0)/sigma0)-std_normal_cdf((left-mu0)/sigma0)
    true_positive = std_normal_cdf((right-mu1)/sigma1)-std_normal_cdf((left-mu1)/sigma1)
    false_negative = 1-true_positive
    error = p0*false_positive+p1*false_negative
    cost = false_alarm_cost*p0*false_positive+missed_fault_cost*p1*false_negative
    return float(error),float(cost)


detector_rows = []
print('rule | MC error | MC cost | exact error | exact cost | cost MC SE')
for name, miss_cost, boundaries in [('minimum risk',4.0,risk_boundaries),('MAP',1.0,map_boundaries)]:
    decisions = predict_fault(scores,1.0,miss_cost)
    false_alarm = decisions & ~is_fault
    missed_fault = ~decisions & is_fault
    costs = false_alarm_cost*false_alarm + missed_fault_cost*missed_fault
    error = float((decisions!=is_fault).mean()); cost = float(costs.mean())
    cost_se = float(costs.std(ddof=1)/math.sqrt(n_mc))
    exact_error,exact_cost = analytic_detector_metrics(boundaries)
    detector_rows.append([name,error,cost,exact_error,exact_cost,cost_se])
    print('%-12s | %.6f | %.6f | %.6f | %.6f | %.6f'
          % (name,error,cost,exact_error,exact_cost,cost_se))
    assert abs(cost-exact_cost)<5*cost_se
    assert abs(error-exact_error)<5*math.sqrt(exact_error*(1-exact_error)/n_mc)
assert detector_rows[0][4]<detector_rows[1][4]
assert detector_rows[1][3]<detector_rows[0][3]

