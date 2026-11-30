"""Monte Carlo VaR/ES by simulating correlated asset returns.

Method: estimate the mean vector and covariance matrix of asset simple returns, factor the covariance as
``cov = L @ L.T`` (Cholesky), and turn independent standard normals ``z`` into correlated returns ``mu + L @ z``.
The Student-t variant divides by a shared chi-square mixing variable, which fattens the tails of every asset and of
the portfolio (a linear combination of a multivariate t has a t marginal with the same degrees of freedom), while
keeping the covariance equal to the estimated one. Sign convention: VaR/ES are positive losses (fractions of value).
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
from scipy import stats

from market_risk_engine.risk import historical_es, historical_var


def cholesky_factor(cov) -> np.ndarray:
    """Lower-triangular L with L @ L.T == cov; raises ValueError if cov is not a valid covariance matrix."""
    c = np.asarray(cov, dtype=float)
    if c.ndim != 2 or c.shape[0] != c.shape[1]:
        raise ValueError("covariance must be a square matrix")
    if not np.isfinite(c).all():
        raise ValueError("covariance contains NaN or infinite values")
    if not np.allclose(c, c.T, atol=1e-12):
        raise ValueError("covariance must be symmetric")
    try:
        return np.linalg.cholesky(c)
    except np.linalg.LinAlgError as exc:
        raise ValueError("covariance is not positive definite") from exc


def simulate_asset_returns(
    mu, cov, n_sims: int, rng: np.random.Generator, dist: str = "normal", nu: float | None = None
) -> np.ndarray:
    """Draw ``n_sims`` joint return vectors; result shape (n_sims, n_assets). Covariance equals ``cov`` for both dists."""
    mu = np.asarray(mu, dtype=float)
    chol = cholesky_factor(cov)
    if mu.shape != (chol.shape[0],):
        raise ValueError("mu must be a vector with one entry per asset")
    if n_sims < 1:
        raise ValueError("n_sims must be positive")
    z = rng.standard_normal((n_sims, chol.shape[0])) @ chol.T
    if dist == "normal":
        return mu + z
    if dist == "t":
        if nu is None or not np.isfinite(nu) or nu <= 2:
            raise ValueError("Student-t simulation needs finite nu > 2 (the variance must exist)")
        w = rng.chisquare(nu, size=(n_sims, 1))
        return mu + z * np.sqrt((nu - 2.0) / w)
    raise ValueError("dist must be 'normal' or 't'")


def fit_t_dof(returns) -> float:
    """Maximum-likelihood degrees of freedom of a Student-t fitted to a 1-D return sample (location and scale free)."""
    r = np.asarray(returns, dtype=float)
    if r.ndim != 1 or r.size < 50 or not np.isfinite(r).all():
        raise ValueError("need a finite 1-D sample with at least 50 observations")
    df, _, _ = stats.t.fit(r)
    return float(df)


def monte_carlo_var_es(
    asset_returns: pd.DataFrame,
    weights: Mapping[str, float],
    confidence: float = 0.99,
    n_sims: int = 200_000,
    seed: int = 42,
    dist: str = "normal",
    nu: float | None = None,
) -> tuple[float, float]:
    """One-day portfolio VaR and ES from simulated asset returns (mean/covariance estimated from ``asset_returns``)."""
    if set(weights) != set(asset_returns.columns):
        raise ValueError("weights and return columns differ")
    cols = list(asset_returns.columns)
    w = np.array([weights[c] for c in cols], dtype=float)
    mu = asset_returns.mean().to_numpy()
    cov = asset_returns.cov().to_numpy()
    rng = np.random.default_rng(seed)
    sims = simulate_asset_returns(mu, cov, n_sims, rng, dist=dist, nu=nu)
    port = sims @ w
    return historical_var(port, confidence), historical_es(port, confidence)
