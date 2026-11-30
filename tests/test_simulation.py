import numpy as np
import pandas as pd
import pytest
from scipy import stats

from market_risk_engine.garch import standardized_es, standardized_quantile
from market_risk_engine.risk import normal_var_es
from market_risk_engine.simulation import (
    cholesky_factor,
    fit_t_dof,
    monte_carlo_var_es,
    simulate_asset_returns,
)

MU = np.array([0.0004, 0.0002, 0.0003])
COV = np.array(
    [
        [0.00010, 0.00004, 0.00002],
        [0.00004, 0.00008, 0.00001],
        [0.00002, 0.00001, 0.00006],
    ]
)
W = np.array([0.5, 0.3, 0.2])


def test_cholesky_reconstructs_covariance():
    chol = cholesky_factor(COV)
    assert np.allclose(chol @ chol.T, COV)
    assert np.allclose(chol, np.tril(chol))


def test_cholesky_rejects_bad_matrices():
    with pytest.raises(ValueError, match="positive definite"):
        cholesky_factor(np.array([[1.0, 2.0], [2.0, 1.0]]))
    with pytest.raises(ValueError, match="symmetric"):
        cholesky_factor(np.array([[1.0, 0.1], [0.2, 1.0]]))
    with pytest.raises(ValueError, match="square"):
        cholesky_factor(np.ones((2, 3)))
    with pytest.raises(ValueError, match="NaN"):
        cholesky_factor(np.array([[1.0, np.nan], [np.nan, 1.0]]))


@pytest.mark.parametrize("dist,nu", [("normal", None), ("t", 8.0)])
def test_simulated_moments_match_inputs(dist, nu):
    sims = simulate_asset_returns(MU, COV, 400_000, np.random.default_rng(1), dist=dist, nu=nu)
    assert sims.shape == (400_000, 3)
    assert np.allclose(sims.mean(axis=0), MU, atol=5e-5)
    assert np.allclose(np.cov(sims.T), COV, rtol=0.05)


def test_t_simulation_has_fatter_tails_than_normal():
    rng_n, rng_t = np.random.default_rng(2), np.random.default_rng(2)
    normal = simulate_asset_returns(MU, COV, 400_000, rng_n)[:, 0]
    fat = simulate_asset_returns(MU, COV, 400_000, rng_t, dist="t", nu=5.0)[:, 0]
    assert stats.kurtosis(normal) < 0.2
    assert stats.kurtosis(fat) > 1.0


def test_same_seed_reproduces_and_different_seed_differs():
    df = pd.DataFrame(np.random.default_rng(0).multivariate_normal(MU, COV, 1000), columns=list("abc"))
    w = dict(zip("abc", W, strict=True))
    a = monte_carlo_var_es(df, w, 0.99, n_sims=20_000, seed=7)
    b = monte_carlo_var_es(df, w, 0.99, n_sims=20_000, seed=7)
    c = monte_carlo_var_es(df, w, 0.99, n_sims=20_000, seed=8)
    assert a == b
    assert a != c


def test_monte_carlo_normal_matches_closed_form():
    # Population parameters are known, so the portfolio is exactly normal with these moments.
    df = pd.DataFrame(np.random.default_rng(3).multivariate_normal(MU, COV, 200_000), columns=list("abc"))
    w = dict(zip("abc", W, strict=True))
    mu_p = float(df.mean().to_numpy() @ W)
    sigma_p = float(np.sqrt(W @ df.cov().to_numpy() @ W))
    for conf in (0.95, 0.99):
        exp_var, exp_es = normal_var_es(mu_p, sigma_p, conf)
        var, es = monte_carlo_var_es(df, w, conf, n_sims=1_000_000, seed=11)
        assert var == pytest.approx(exp_var, rel=0.02)
        assert es == pytest.approx(exp_es, rel=0.02)


def test_monte_carlo_t_matches_analytic_t_and_exceeds_normal_es():
    nu = 6.0
    df = pd.DataFrame(np.random.default_rng(4).multivariate_normal(MU, COV, 200_000), columns=list("abc"))
    w = dict(zip("abc", W, strict=True))
    mu_p = float(df.mean().to_numpy() @ W)
    sigma_p = float(np.sqrt(W @ df.cov().to_numpy() @ W))
    var, es = monte_carlo_var_es(df, w, 0.99, n_sims=1_000_000, seed=12, dist="t", nu=nu)
    exp_var = -(mu_p + sigma_p * standardized_quantile(0.01, "t", nu))
    exp_es = -mu_p + sigma_p * standardized_es(0.01, "t", nu)
    assert var == pytest.approx(exp_var, rel=0.03)
    assert es == pytest.approx(exp_es, rel=0.03)
    assert es > normal_var_es(mu_p, sigma_p, 0.99)[1]


def test_input_validation():
    rng = np.random.default_rng(0)
    for bad_nu in (None, 2.0, 1.5, float("inf")):
        with pytest.raises(ValueError, match="nu"):
            simulate_asset_returns(MU, COV, 10, rng, dist="t", nu=bad_nu)
    with pytest.raises(ValueError, match="dist"):
        simulate_asset_returns(MU, COV, 10, rng, dist="laplace")
    with pytest.raises(ValueError, match="mu"):
        simulate_asset_returns(MU[:2], COV, 10, rng)
    with pytest.raises(ValueError, match="n_sims"):
        simulate_asset_returns(MU, COV, 0, rng)
    df = pd.DataFrame(np.zeros((5, 2)), columns=["a", "b"])
    with pytest.raises(ValueError, match="differ"):
        monte_carlo_var_es(df, {"a": 0.5, "c": 0.5})


def test_fit_t_dof_recovers_known_value_and_is_large_for_normal_data():
    rng = np.random.default_rng(5)
    t_sample = stats.t.rvs(5, size=20_000, random_state=rng) * 0.01
    assert 4.0 < fit_t_dof(t_sample) < 6.5
    assert fit_t_dof(rng.normal(0, 0.01, 20_000)) > 20
    with pytest.raises(ValueError):
        fit_t_dof(np.zeros(10))
