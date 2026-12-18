"""Bayesian brain tissue segmentation: Gaussian likelihood + Potts prior.

Mean-field VI vs. red-black Gibbs sampling on 2D slices, plus exact
enumeration on tiny grids for validation. NumPy only.

Label convention used everywhere: 0 = CSF, 1 = GM, 2 = WM.
"""
from __future__ import annotations

import bz2
import gzip
import itertools
from pathlib import Path

import numpy as np

# ----------------------------------------------------------------------------
# Data loading (BrainWeb raw format: no header, x fastest, z slowest)
# ----------------------------------------------------------------------------
BRAINWEB_SHAPE = (181, 217, 181)  # (z, y, x) for the 1 mm normal phantom
N_VOX = int(np.prod(BRAINWEB_SHAPE))

CSF, GM, WM = 0, 1, 2
CLASS_NAMES = ["CSF", "GM", "WM"]

# BrainWeb discrete-model labels (normal brain)
BW_LABELS = {0: "Background", 1: "CSF", 2: "Grey Matter", 3: "White Matter",
             4: "Fat", 5: "Muscle/Skin", 6: "Skin", 7: "Skull",
             8: "Glial Matter", 9: "Connective"}


def _read_bytes(path: str | Path) -> bytes:
    path = Path(path)
    name = path.name.lower()
    if name.endswith(".gz"):
        with gzip.open(path, "rb") as f:
            return f.read()
    if name.endswith(".bz2"):
        with bz2.open(path, "rb") as f:
            return f.read()
    return path.read_bytes()


def load_brainweb(path: str | Path, shape=BRAINWEB_SHAPE) -> np.ndarray:
    """Load a BrainWeb raw volume (optionally .gz/.bz2) as a (z, y, x) array.

    The storage type is inferred from the file size: 1 byte/voxel = raw byte,
    2 bytes/voxel = raw short (12-bit, big-endian).
    """
    buf = _read_bytes(path)
    n = int(np.prod(shape))
    if len(buf) == n:
        arr = np.frombuffer(buf, dtype=np.uint8)
    elif len(buf) == 2 * n:
        # 12-bit data (0..4095) stored in 2 bytes. BrainWeb documents big-endian,
        # but check: the wrong byte order gives values far above 4095.
        big, little = np.frombuffer(buf, dtype=">u2"), np.frombuffer(buf, dtype="<u2")
        arr = big if big.max() <= 4095 or big.max() < little.max() else little
    else:
        raise ValueError(f"{Path(path).name}: {len(buf)} bytes does not match "
                         f"{n} voxels at 1 or 2 bytes/voxel")
    return arr.reshape(shape).astype(np.float64 if arr.dtype != np.uint8 else np.uint8)


def fuzzy_to_fraction(vol: np.ndarray) -> np.ndarray:
    """Convert a fuzzy membership volume to tissue fractions in [0, 1]."""
    vmax = 255.0 if vol.max() <= 255 else 4095.0
    return vol.astype(np.float64) / vmax


def brain_mask_from_labels(labels: np.ndarray) -> np.ndarray:
    """Oracle brain mask: CSF, GM, WM, and glial matter (labels 1, 2, 3, 8)."""
    return np.isin(labels, [1, 2, 3, 8])


def labels_to_3class(labels: np.ndarray) -> np.ndarray:
    """Map BrainWeb labels to 0=CSF, 1=GM, 2=WM (glial merged into WM).

    Voxels outside the brain mask get -1.
    """
    out = np.full(labels.shape, -1, dtype=np.int64)
    out[labels == 1] = CSF
    out[labels == 2] = GM
    out[(labels == 3) | (labels == 8)] = WM
    return out


# ----------------------------------------------------------------------------
# Likelihood and GMM-EM (nonspatial, fit once per image)
# ----------------------------------------------------------------------------
def gaussian_loglik(y: np.ndarray, mu: np.ndarray, var: np.ndarray) -> np.ndarray:
    """log N(y | mu_k, var_k) for every element of y and class k -> y.shape + (K,)."""
    y = np.asarray(y, dtype=np.float64)[..., None]
    return -0.5 * (np.log(2 * np.pi * var) + (y - mu) ** 2 / var)


def _logsumexp(a: np.ndarray, axis=-1, keepdims=False) -> np.ndarray:
    m = np.max(a, axis=axis, keepdims=True)
    out = m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))
    return out if keepdims else np.squeeze(out, axis=axis)


def softmax(a: np.ndarray, axis=-1) -> np.ndarray:
    return np.exp(a - _logsumexp(a, axis=axis, keepdims=True))


def kmeans_1d(y: np.ndarray, K: int = 3, n_iter: int = 100, seed: int = 0) -> np.ndarray:
    """1D k-means with k-means++ seeding; returns sorted centers."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y, dtype=np.float64).ravel()
    c = [rng.choice(y)]
    for _ in range(K - 1):
        d2 = np.min((y[:, None] - np.array(c)) ** 2, axis=1)
        c.append(rng.choice(y, p=d2 / d2.sum()))
    c = np.sort(np.array(c))
    for _ in range(n_iter):
        a = np.argmin(np.abs(y[:, None] - c), axis=1)
        new = np.array([y[a == k].mean() if np.any(a == k) else c[k] for k in range(K)])
        if np.allclose(new, c):
            break
        c = new
    return np.sort(c)


def _em_from(y, mu, n_iter, tol):
    K = len(mu)
    a = np.argmin(np.abs(y[:, None] - mu), axis=1)
    var = np.array([y[a == k].var() if np.sum(a == k) > 1 else y.var() / K for k in range(K)])
    var = np.maximum(var, 1e-6 * y.var())
    w = np.bincount(a, minlength=K) / len(y) + 1e-6
    w /= w.sum()
    prev = -np.inf
    for it in range(n_iter):
        logp = gaussian_loglik(y, mu, var) + np.log(w)
        norm = _logsumexp(logp, axis=1, keepdims=True)
        ll = norm.sum()
        r = np.exp(logp - norm)
        nk = r.sum(0) + 1e-12
        w = nk / nk.sum()
        mu = (r * y[:, None]).sum(0) / nk
        var = (r * (y[:, None] - mu) ** 2).sum(0) / nk + 1e-6 * y.var()
        if abs(ll - prev) < tol * abs(ll):
            break
        prev = ll
    return mu, var, w, ll, it + 1


def fit_gmm_em(y: np.ndarray, K: int = 3, n_iter: int = 1000, tol: float = 1e-9,
               n_restarts: int = 5, seed: int = 0) -> dict:
    """Fit a 1D K-component Gaussian mixture by EM, keeping the best of several
    k-means++ initializations (EM is prone to poor local optima).

    Components are returned sorted by mean (for T1: CSF < GM < WM), which
    fixes the label order.
    """
    y = np.asarray(y, dtype=np.float64).ravel()
    best = None
    for r in range(n_restarts):
        mu0 = kmeans_1d(y, K, seed=seed + r)
        mu, var, w, ll, n = _em_from(y, mu0, n_iter, tol)
        if best is None or ll > best[3]:
            best = (mu, var, w, ll, n)
    mu, var, w, ll, n = best
    order = np.argsort(mu)
    return {"mu": mu[order], "var": var[order], "w": w[order],
            "loglik": ll, "n_iter": n}


def most_ambiguous_patch(loglik: np.ndarray, mask: np.ndarray, size: int = 3):
    """Top-left corner of the fully in-mask size x size patch with the highest
    total per-pixel entropy under the beta = 0 posterior."""
    p = softmax(loglik)
    ent = -np.sum(p * np.log(p + 1e-300), -1)
    H, W = mask.shape
    best, arg = -1.0, None
    for i in range(H - size + 1):
        for j in range(W - size + 1):
            if mask[i:i + size, j:j + size].all():
                e = ent[i:i + size, j:j + size].sum()
                if e > best:
                    best, arg = e, (i, j)
    return arg


# ----------------------------------------------------------------------------
# Lattice helpers
# ----------------------------------------------------------------------------
def neighbor_sum(P: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Sum of P over the 4-neighbors of each pixel, counting only in-mask neighbors.

    P has shape (H, W, K) (or (H, W)); pixels outside `mask` contribute zero.
    """
    Pm = P * (mask[..., None] if P.ndim == 3 else mask)
    S = np.zeros_like(Pm, dtype=np.float64)
    S[1:] += Pm[:-1]
    S[:-1] += Pm[1:]
    S[:, 1:] += Pm[:, :-1]
    S[:, :-1] += Pm[:, 1:]
    return S


def checkerboard(shape) -> tuple[np.ndarray, np.ndarray]:
    ii, jj = np.indices(shape)
    red = (ii + jj) % 2 == 0
    return red, ~red


def one_hot(z: np.ndarray, K: int = 3) -> np.ndarray:
    return (z[..., None] == np.arange(K)).astype(np.float64)


def log_joint(z: np.ndarray, loglik: np.ndarray, mask: np.ndarray, beta: float) -> float:
    """Unnormalized log posterior of a labeling z (in-mask pixels only)."""
    ll = np.take_along_axis(loglik, z[..., None].clip(0), axis=-1)[..., 0]
    data = ll[mask].sum()
    # count each agreeing in-mask edge once (right and down neighbors)
    agree = 0
    a = mask[:, :-1] & mask[:, 1:]
    agree += np.sum((z[:, :-1] == z[:, 1:]) & a)
    b = mask[:-1] & mask[1:]
    agree += np.sum((z[:-1] == z[1:]) & b)
    return float(data + beta * agree)


# ----------------------------------------------------------------------------
# Mean-field VI
# ----------------------------------------------------------------------------
def mean_field(loglik: np.ndarray, mask: np.ndarray, beta: float,
               n_iter: int = 500, tol: float = 1e-7, q0: np.ndarray | None = None):
    """Mean-field coordinate ascent with red-black block updates.

    Updating all red pixels, then all black pixels, is exact coordinate ascent
    (pixels of one color are not neighbors), so the ELBO never decreases.
    Returns q of shape (H, W, K) (zero outside mask) and the number of sweeps.
    """
    q = softmax(loglik) if q0 is None else q0.copy()
    q = q * mask[..., None]
    red, black = checkerboard(mask.shape)
    for it in range(n_iter):
        q_old = q.copy()
        for color in (red, black):
            sel = color & mask
            new = softmax(loglik + beta * neighbor_sum(q, mask))
            q[sel] = new[sel]
        if np.max(np.abs(q - q_old)) < tol:
            break
    return q, it + 1


def mf_area_moments(q: np.ndarray, mask: np.ndarray, a: float = 1.0, k: int = GM):
    """Mean and variance of a * (# pixels with label k) under factorized q."""
    p = q[..., k][mask]
    return a * p.sum(), a ** 2 * np.sum(p * (1 - p))


# ----------------------------------------------------------------------------
# Red-black Gibbs sampling
# ----------------------------------------------------------------------------
def _sample_categorical(logits: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    p = softmax(logits)
    c = np.cumsum(p, axis=-1)
    u = rng.random(p.shape[:-1])[..., None]
    return np.minimum((u > c).sum(-1), p.shape[-1] - 1)


def gibbs(loglik: np.ndarray, mask: np.ndarray, beta: float, n_sweeps: int = 2000,
          burn: int = 500, init: str | np.ndarray = "mle", seed: int = 0,
          thin: int = 1, K: int = 3):
    """Red-black checkerboard Gibbs sampler for the Gaussian-Potts posterior.

    init: "mle" (argmax likelihood), "random", an int class label (all pixels
    set to that class), or an explicit label array.
    Returns a dict with marginal frequencies (after burn-in), per-sweep traces
    of the class counts and log joint, and the final state.
    """
    rng = np.random.default_rng(seed)
    if isinstance(init, np.ndarray):
        z = init.copy()
    elif init == "mle":
        z = np.argmax(loglik, -1)
    elif init == "random":
        z = rng.integers(0, K, size=mask.shape)
    else:
        z = np.full(mask.shape, int(init))
    z = np.where(mask, z, -1)
    red, black = checkerboard(mask.shape)
    counts = np.zeros(mask.shape + (K,))
    n_kept = 0
    trace_counts = np.zeros((n_sweeps, K), dtype=np.int64)
    trace_logjoint = np.zeros(n_sweeps)
    for s in range(n_sweeps):
        for color in (red, black):
            sel = color & mask
            logits = loglik + beta * neighbor_sum(one_hot(z, K), mask)
            draw = _sample_categorical(logits, rng)
            z[sel] = draw[sel]
        zm = z[mask]
        trace_counts[s] = np.bincount(zm, minlength=K)
        trace_logjoint[s] = log_joint(z, loglik, mask, beta)
        if s >= burn and (s - burn) % thin == 0:
            counts += one_hot(z, K)
            n_kept += 1
    return {"marginals": counts / max(n_kept, 1), "trace_counts": trace_counts,
            "trace_logjoint": trace_logjoint, "z_final": z, "n_kept": n_kept,
            "burn": burn}


# ----------------------------------------------------------------------------
# Exact enumeration on tiny grids (validation)
# ----------------------------------------------------------------------------
def exact_posterior(loglik: np.ndarray, beta: float, K: int = 3):
    """Exact posterior on a fully in-mask tiny grid by enumerating K^N labelings.

    Returns per-pixel marginals (H, W, K) and the exact distribution of the
    number of pixels with each label (array of shape (K, N+1)).
    """
    H, W, _ = loglik.shape
    N = H * W
    if K ** N > 5e6:
        raise ValueError("grid too large to enumerate")
    Z = np.array(list(itertools.product(range(K), repeat=N)), dtype=np.int64)  # (M, N)
    ll = loglik.reshape(N, K)
    data = ll[np.arange(N), Z].sum(1)
    Zg = Z.reshape(-1, H, W)
    agree = (Zg[:, :, :-1] == Zg[:, :, 1:]).sum((1, 2)) + (Zg[:, :-1] == Zg[:, 1:]).sum((1, 2))
    logp = data + beta * agree
    p = np.exp(logp - _logsumexp(logp))
    marg = np.stack([(p[:, None] * (Z == k)).sum(0) for k in range(K)], -1).reshape(H, W, K)
    count_dist = np.zeros((K, N + 1))
    for k in range(K):
        np.add.at(count_dist[k], (Z == k).sum(1), p)
    return marg, count_dist


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
def tv_distance(p: np.ndarray, q: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Per-pixel total variation distance between two (H, W, K) marginal arrays."""
    d = 0.5 * np.abs(p - q).sum(-1)
    return d[mask] if mask is not None else d


def dice(seg: np.ndarray, truth: np.ndarray, k: int, mask: np.ndarray) -> float:
    a, b = (seg == k) & mask, (truth == k) & mask
    return 2 * np.sum(a & b) / max(np.sum(a) + np.sum(b), 1)


def split_rhat_ess(chains: np.ndarray):
    """Rank-normalized split-R-hat and bulk ESS via ArviZ if available.

    chains: array (n_chains, n_draws) of a scalar summary (e.g., GM count).
    """
    try:
        import arviz as az
    except ImportError:  # pragma: no cover
        raise ImportError("pip install arviz") from None
    return float(az.rhat(chains)), float(az.ess(chains, method="bulk"))


# ----------------------------------------------------------------------------
# File discovery and slice preparation (shared by the notebooks)
# ----------------------------------------------------------------------------
def find_brainweb_files(data_dir: str | Path) -> dict:
    """Locate BrainWeb files in a folder by name.

    Returns {"t1": {noise_pct: path}, "crisp": path, "fuzzy": {"CSF"|"GM"|"WM"|"glial": path}}.
    """
    import re
    files = sorted(p for p in Path(data_dir).iterdir() if p.is_file() and not p.name.startswith("."))

    def first(pattern):
        hits = [p for p in files if re.search(pattern, p.name, re.I)]
        return hits[0] if hits else None

    t1 = {}
    for p in files:
        m = re.search(r"pn(\d+)", p.name, re.I)
        if m and re.search(r"t1", p.name, re.I):
            t1[int(m.group(1))] = p
    return {"t1": dict(sorted(t1.items())),
            "crisp": first(r"cri?sp|discrete"),
            "fuzzy": {"CSF": first(r"_csf"), "GM": first(r"_gr[ae]?y|grey|gray"),
                      "WM": first(r"_wht|white"), "glial": first(r"_gli")}}


def prepare_slice(t1_vol: np.ndarray, labels: np.ndarray, z: int) -> dict:
    """Crop axial slice z to the brain's bounding box (1-pixel margin).

    Returns y (intensities), mask, truth (0=CSF, 1=GM, 2=WM, -1 outside), crop.
    """
    lab2d = labels[z]
    mask = brain_mask_from_labels(lab2d)
    rows, cols = np.where(mask)
    crop = (slice(max(rows.min() - 1, 0), rows.max() + 2),
            slice(max(cols.min() - 1, 0), cols.max() + 2))
    return {"y": t1_vol[z][crop].astype(np.float64), "mask": mask[crop],
            "truth": labels_to_3class(lab2d[crop]), "crop": crop}


# ----------------------------------------------------------------------------
# Multi-chain red-black Gibbs (all chains advanced together; faster)
# ----------------------------------------------------------------------------
def gibbs_chains(loglik: np.ndarray, mask: np.ndarray, beta: float,
                 inits=("mle", "random", CSF, WM), n_sweeps: int = 3000,
                 burn: int = 500, seed: int = 0, track_logjoint: bool = True):
    """Run several red-black Gibbs chains in parallel (vectorized over chains).

    Only in-mask pixels are updated; neighbors outside the mask are ignored.
    inits: one entry per chain: "mle", "random", an int class, or a label array.

    Returns a dict with
      marginals     (H, W, K)  pooled post-burn-in label frequencies
      counts        (H, W, K)  pooled post-burn-in label counts
      n_kept        int        number of pooled post-burn-in samples
      trace_counts  (C, n_sweeps, K) pixels per class, every sweep
      trace_logjoint (C, n_sweeps)   unnormalized log posterior (if tracked)
    """
    rng = np.random.default_rng(seed)
    H, W, K = loglik.shape
    C = len(inits)
    Wp = W + 2
    # padded label image, flattened; -1 = outside mask / padding
    zp = np.full((C, (H + 2) * Wp), -1, dtype=np.int64)
    rr, cc = np.nonzero(mask)
    f_all = (rr + 1) * Wp + (cc + 1)
    ll_all = loglik[rr, cc]                       # (P, K)
    mle = np.argmax(ll_all, -1)
    for c, init in enumerate(inits):
        if isinstance(init, np.ndarray):
            zp[c, f_all] = init[rr, cc]
        elif isinstance(init, str) and init == "mle":
            zp[c, f_all] = mle
        elif isinstance(init, str) and init == "random":
            zp[c, f_all] = rng.integers(0, K, size=len(f_all))
        else:
            zp[c, f_all] = int(init)
    red = (rr + cc) % 2 == 0
    groups = []
    for sel in (red, ~red):
        f = f_all[sel]
        nb = np.stack([f - 1, f + 1, f - Wp, f + Wp], axis=1)   # (P_c, 4)
        groups.append((f, nb, ll_all[sel]))
    # edges counted once (right and down) for the log joint
    right = f_all + 1
    down = f_all + Wp
    ar = np.arange(K)
    counts = np.zeros((C, len(f_all), K), dtype=np.int64)
    trace_counts = np.zeros((C, n_sweeps, K), dtype=np.int64)
    trace_lj = np.zeros((C, n_sweeps)) if track_logjoint else None
    for s in range(n_sweeps):
        for f, nb, ll in groups:
            g = zp[:, nb]                                      # (C, P_c, 4)
            ncount = (g[..., None] == ar).sum(2)               # (C, P_c, K)
            logits = ll[None] + beta * ncount
            gumbel = -np.log(-np.log(rng.random(logits.shape)))
            zp[:, f] = np.argmax(logits + gumbel, -1)
        zm = zp[:, f_all]                                      # (C, P)
        oh = zm[..., None] == ar
        trace_counts[:, s] = oh.sum(1)
        if track_logjoint:
            data = np.take_along_axis(np.broadcast_to(ll_all, (C,) + ll_all.shape),
                                      zm[..., None], -1)[..., 0].sum(1)
            agree = (zp[:, right] == zm).sum(1) + (zp[:, down] == zm).sum(1)
            trace_lj[:, s] = data + beta * agree
        if s >= burn:
            counts += oh
    n_kept = C * max(n_sweeps - burn, 0)
    pooled = np.zeros((H, W, K))
    pooled[rr, cc] = counts.sum(0)
    return {"marginals": pooled / max(n_kept, 1), "counts": pooled, "n_kept": n_kept,
            "trace_counts": trace_counts, "trace_logjoint": trace_lj, "burn": burn}


# ----------------------------------------------------------------------------
# Calibration metrics against crisp labels
# ----------------------------------------------------------------------------
def smooth_marginals(counts: np.ndarray, n: int, alpha: float = 0.5) -> np.ndarray:
    """Add-alpha smoothing of sampled label frequencies, so a label never seen
    in the samples does not get probability exactly 0 (needed for log scores)."""
    K = counts.shape[-1]
    return (counts + alpha) / (n + K * alpha)


def log_score(P: np.ndarray, truth: np.ndarray, mask: np.ndarray, eps: float = 1e-12) -> float:
    """Mean negative log probability of the true label over in-mask pixels
    (a proper scoring rule; lower is better)."""
    t = truth[mask]
    p = P[mask][np.arange(len(t)), t]
    return float(-np.mean(np.log(np.clip(p, eps, 1.0))))


def expected_calibration_error(P: np.ndarray, truth: np.ndarray, mask: np.ndarray,
                               n_bins: int = 15) -> float:
    """ECE of the top-label confidence over in-mask pixels."""
    p = P[mask]
    conf = p.max(-1)
    correct = p.argmax(-1) == truth[mask]
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        sel = bins == b
        if sel.any():
            ece += sel.mean() * abs(correct[sel].mean() - conf[sel].mean())
    return float(ece)


# ----------------------------------------------------------------------------
# Linear-response correction of mean-field variance
# ----------------------------------------------------------------------------
def linear_response_var(loglik: np.ndarray, mask: np.ndarray, beta: float, k: int = GM,
                        h: float = 1e-3, a: float = 1.0, tol: float = 1e-11,
                        n_iter: int = 20000, q0: np.ndarray | None = None) -> dict:
    """Linear-response (LR) estimate of Var(V), V = a * #{pixels with label k}.

    Under the exact posterior, adding a field h to every in-mask pixel's
    log-likelihood for class k tilts p(z) by exp(h * #k), and
    d E_h[#k] / dh at h = 0 equals Var(#k). LR applies the same derivative to
    the mean-field fixed point (central finite difference, warm-started from
    the unperturbed solution), which reintroduces the correlations that the
    factorized q drops.

    Returns dict with lr_var, mf_var (plain mean-field), q (unperturbed), and
    asym: relative mismatch between the forward and backward differences
    (large values suggest the perturbation moved q to another fixed point).
    """
    if q0 is None:
        q0, _ = mean_field(loglik, mask, beta, n_iter=n_iter, tol=tol)
    base = q0[..., k][mask].sum()
    sums = []
    for s in (+h, -h):
        ll = loglik.copy()
        ll[..., k] += s * mask
        q, _ = mean_field(ll, mask, beta, n_iter=n_iter, tol=tol, q0=q0)
        sums.append(q[..., k][mask].sum())
    fwd, bwd = (sums[0] - base) / h, (base - sums[1]) / h
    lr = 0.5 * (fwd + bwd)
    _, mf_var = mf_area_moments(q0, mask, a=1.0, k=k)
    return {"lr_var": a ** 2 * lr, "mf_var": a ** 2 * mf_var, "q": q0,
            "asym": abs(fwd - bwd) / max(abs(lr), 1e-12)}


# ----------------------------------------------------------------------------
# Pseudo-likelihood estimate of the Potts coupling from a label image
# ----------------------------------------------------------------------------
def neighbor_label_counts(z: np.ndarray, mask: np.ndarray, K: int = 3) -> np.ndarray:
    """n[i, k] = number of in-mask 4-neighbors of pixel i with label k (in-mask pixels only)."""
    oh = one_hot(np.where(mask, z, -1), K)
    return neighbor_sum(oh, mask)[mask]


def potts_log_pseudolikelihood(beta: float, z: np.ndarray, mask: np.ndarray, K: int = 3) -> float:
    """log PL(beta) = sum_i [beta * n_i(z_i) - log sum_k exp(beta * n_i(k))] for the Potts prior."""
    n = neighbor_label_counts(z, mask, K)
    zi = z[mask]
    own = n[np.arange(len(zi)), zi]
    return float(np.sum(beta * own - _logsumexp(beta * n, axis=1)))


def estimate_beta_pl(z: np.ndarray, mask: np.ndarray, K: int = 3, lo: float = 0.0,
                     hi: float = 5.0, tol: float = 1e-6) -> float:
    """Maximum pseudo-likelihood estimate of the Potts coupling (golden-section search;
    the log pseudo-likelihood is concave in beta)."""
    g = (np.sqrt(5) - 1) / 2
    a_, b_ = lo, hi
    c, d = b_ - g * (b_ - a_), a_ + g * (b_ - a_)
    fc, fd = potts_log_pseudolikelihood(c, z, mask, K), potts_log_pseudolikelihood(d, z, mask, K)
    while b_ - a_ > tol:
        if fc > fd:
            b_, d, fd = d, c, fc
            c = b_ - g * (b_ - a_); fc = potts_log_pseudolikelihood(c, z, mask, K)
        else:
            a_, c, fc = c, d, fd
            d = a_ + g * (b_ - a_); fd = potts_log_pseudolikelihood(d, z, mask, K)
    return 0.5 * (a_ + b_)


# ----------------------------------------------------------------------------
# Synthetic noise realizations (for replicate experiments)
# ----------------------------------------------------------------------------
def add_rician_noise(clean: np.ndarray, pct: float, ref_intensity: float,
                     rng: np.random.Generator) -> np.ndarray:
    """Add MRI-style noise to a noise-free magnitude image.

    Gaussian noise with standard deviation sigma = pct/100 * ref_intensity is
    added independently to the real and imaginary channels, and the magnitude
    is taken (Rician statistics in tissue, Rayleigh in background). For
    BrainWeb T1, the reference intensity is the white-matter signal.
    """
    sigma = pct / 100.0 * ref_intensity
    re = clean + rng.normal(0.0, sigma, clean.shape)
    im = rng.normal(0.0, sigma, clean.shape)
    return np.sqrt(re ** 2 + im ** 2)
