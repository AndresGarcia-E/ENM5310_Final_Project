import gzip
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import bayes_seg as bs  # noqa: E402


def _tiny_problem(seed=1, H=3, W=3):
    rng = np.random.default_rng(seed)
    mu, var = np.array([0.0, 1.0, 2.0]), np.array([0.5, 0.5, 0.5])
    y = rng.normal(1.0, 0.8, size=(H, W))
    return bs.gaussian_loglik(y, mu, var), np.ones((H, W), bool)


def test_loader_byte_and_short(tmp_path):
    shape = (3, 4, 5)
    vb = np.arange(60, dtype=np.uint8).reshape(shape)
    vs = (np.arange(60) * 50).astype(">u2").reshape(shape)
    with gzip.open(tmp_path / "b.rawb.gz", "wb") as f:
        f.write(vb.tobytes())
    (tmp_path / "s.raws").write_bytes(vs.tobytes())
    assert np.array_equal(bs.load_brainweb(tmp_path / "b.rawb.gz", shape), vb)
    assert np.array_equal(bs.load_brainweb(tmp_path / "s.raws", shape), vs.astype(float))
    vl = (np.arange(60) * 50).astype("<u2").reshape(shape)  # little-endian copy
    (tmp_path / "l.raws").write_bytes(vl.tobytes())
    assert np.array_equal(bs.load_brainweb(tmp_path / "l.raws", shape), vl.astype(float))


def test_gmm_em_recovers_sorted_components():
    rng = np.random.default_rng(0)
    y = np.concatenate([rng.normal(m, s, n) for m, s, n in
                        [(300, 40, 3000), (900, 50, 5000), (100, 30, 2000)]])
    fit = bs.fit_gmm_em(y)
    assert np.all(np.diff(fit["mu"]) > 0)
    assert np.allclose(fit["mu"], [100, 300, 900], atol=10)
    assert np.allclose(np.sqrt(fit["var"]), [30, 40, 50], atol=5)


def test_beta_zero_matches_independent_posterior():
    loglik, mask = _tiny_problem(H=6, W=6)
    exact = bs.softmax(loglik)
    q, _ = bs.mean_field(loglik, mask, beta=0.0)
    assert np.allclose(q, exact, atol=1e-10)
    g = bs.gibbs(loglik, mask, beta=0.0, n_sweeps=6000, burn=100, seed=0)
    assert np.max(np.abs(g["marginals"] - exact)) < 0.03


def test_gibbs_matches_exact_enumeration():
    loglik, mask = _tiny_problem()
    for beta in (0.5, 1.5):
        exact, _ = bs.exact_posterior(loglik, beta)
        g = bs.gibbs(loglik, mask, beta, n_sweeps=40000, burn=1000, seed=3)
        assert bs.tv_distance(g["marginals"], exact).max() < 0.02, beta


def test_log_joint_matches_enumeration_ordering():
    loglik, mask = _tiny_problem()
    z1 = np.zeros((3, 3), int)
    z2 = z1.copy(); z2[1, 1] = 2
    beta = 1.0
    # z1 has all 12 edges agreeing; z2 loses 4
    d = bs.log_joint(z1, loglik, mask, beta) - bs.log_joint(z2, loglik, mask, beta)
    expected = loglik[1, 1, 0] - loglik[1, 1, 2] + 4 * beta
    assert np.isclose(d, expected)


def test_mean_field_underestimates_count_variance_on_tiny_grid():
    loglik, mask = _tiny_problem()
    beta = 1.5
    _, cdist = bs.exact_posterior(loglik, beta)
    n = np.arange(cdist.shape[1])
    exact_var = np.sum(cdist[bs.GM] * n ** 2) - np.sum(cdist[bs.GM] * n) ** 2
    q, _ = bs.mean_field(loglik, mask, beta)
    _, mf_var = bs.mf_area_moments(q, mask)
    assert mf_var < exact_var


def test_neighbor_sum_respects_mask():
    mask = np.array([[1, 1, 0], [1, 1, 1], [0, 1, 1]], bool)
    P = np.ones((3, 3))
    S = bs.neighbor_sum(P, mask)
    # every out-of-mask pixel is a corner neighbor; hand-counted in-mask neighbors:
    expected = np.array([[2, 2, 2], [2, 4, 2], [2, 2, 2]])
    assert np.array_equal(S, expected)


def test_gibbs_chains_matches_exact_enumeration():
    loglik, mask = _tiny_problem()
    for beta in (0.0, 1.0, 1.5):
        exact, _ = bs.exact_posterior(loglik, beta)
        g = bs.gibbs_chains(loglik, mask, beta, n_sweeps=12000, burn=500, seed=4)
        assert bs.tv_distance(g["marginals"], exact).max() < 0.02, beta


def test_gibbs_chains_respects_mask_and_logjoint():
    rng = np.random.default_rng(2)
    mu, var = np.array([0.0, 1.0, 2.0]), np.full(3, 0.5)
    loglik = bs.gaussian_loglik(rng.normal(1, 1, (8, 9)), mu, var)
    mask = np.ones((8, 9), bool); mask[:2, :3] = False; mask[5, 4] = False
    g = bs.gibbs_chains(loglik, mask, 0.8, n_sweeps=50, burn=10, seed=0)
    assert np.all(g["marginals"][~mask] == 0)
    assert np.allclose(g["marginals"][mask].sum(-1), 1)
    assert np.all(g["trace_counts"].sum(-1) == mask.sum())


def test_calibration_metrics():
    truth = np.array([[0, 1], [2, 1]]); mask = np.ones((2, 2), bool)
    P = bs.one_hot(truth).astype(float)
    assert bs.log_score(P, truth, mask) < 1e-9
    assert bs.expected_calibration_error(P, truth, mask) < 1e-12
    U = np.full((2, 2, 3), 1 / 3)
    assert np.isclose(bs.log_score(U, truth, mask), np.log(3))


def test_linear_response_exact_at_beta_zero_and_better_than_mf():
    loglik, mask = _tiny_problem(seed=2)
    n = np.arange(10)
    for beta in (0.0, 0.5, 1.0):
        _, cd = bs.exact_posterior(loglik, beta)
        exact = (cd[bs.GM] * n ** 2).sum() - ((cd[bs.GM] * n).sum()) ** 2
        r = bs.linear_response_var(loglik, mask, beta)
        if beta == 0.0:
            assert np.isclose(r["lr_var"], exact, rtol=1e-4)
            assert np.isclose(r["mf_var"], exact, rtol=1e-6)
        else:
            assert abs(r["lr_var"] - exact) < abs(r["mf_var"] - exact), beta


def test_pseudolikelihood_recovers_potts_coupling():
    H = W = 64
    mask = np.ones((H, W), bool)
    zero = np.zeros((H, W, 3))
    for beta in (0.4, 0.8):
        g = bs.gibbs_chains(zero, mask, beta, inits=("random",), n_sweeps=400, burn=399,
                            seed=7, track_logjoint=False)
        z = g["marginals"].argmax(-1)          # the single retained sample
        assert abs(bs.estimate_beta_pl(z, mask) - beta) < 0.1, beta


def test_add_rician_noise_scale():
    rng = np.random.default_rng(0)
    clean = np.full((200, 200), 1000.0)
    noisy = bs.add_rician_noise(clean, 5, 1000.0, rng)
    # at high SNR the Rician noise is close to Gaussian with sd sigma = 50
    assert abs(noisy.std() - 50) < 2 and abs(noisy.mean() - 1000) < 5
    assert np.array_equal(bs.add_rician_noise(clean, 0, 1000.0, rng), clean)
