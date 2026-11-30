"""GARCH(1,1) conditional volatility and next-day VaR/ES.

Model (returns r_t in percent inside the optimiser, converted back to fractions for the outputs):
    r_t = mu + e_t,  e_t = sigma_t * z_t,  sigma_t^2 = omega + alpha * e_{t-1}^2 + beta * sigma_{t-1}^2
with z_t standardised (mean 0, variance 1) normal or Student-t. The VaR/ES are for the NEXT trading day, using the
one-step variance forecast, so they react to recent volatility, unlike the unconditional in-sample numbers.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from arch import arch_model
from scipy import stats

_SCALE = 100.0  # arch works best with returns in percent


@dataclass(frozen=True)
class GarchFit:
    dist: str
    mu: float  # daily mean, fraction
    omega: float  # percent^2 units (as estimated)
    alpha: float
    beta: float
    nu: float | None  # Student-t degrees of freedom, None for normal
    sigma_next: float  # one-step-ahead conditional std dev, fraction
    cond_vol: pd.Series  # in-sample conditional std dev, fraction

    @property
    def persistence(self) -> float:
        return self.alpha + self.beta

    def update(self, r_new: float) -> GarchFit:
        """Advance the variance recursion one day with fixed parameters (no refit).

        ``sigma_next`` must currently be the forecast for the day whose return is ``r_new``; the result holds the
        forecast for the following day. ``cond_vol`` is left unchanged (it only describes the fitted window).
        """
        e = (float(r_new) - self.mu) * _SCALE
        var_today = (self.sigma_next * _SCALE) ** 2
        var_next = self.omega + self.alpha * e**2 + self.beta * var_today
        return replace(self, sigma_next=float(np.sqrt(var_next)) / _SCALE)


def fit_garch(returns: pd.Series, dist: str = "t") -> GarchFit:
    """Fit a constant-mean GARCH(1,1); raises RuntimeError if the optimiser did not converge."""
    if dist not in ("normal", "t"):
        raise ValueError("dist must be 'normal' or 't'")
    r = pd.Series(returns, dtype=float)
    if len(r) < 500 or not np.isfinite(r.to_numpy()).all():
        raise ValueError("need at least 500 finite returns to fit a GARCH model")
    model = arch_model(r * _SCALE, mean="Constant", vol="GARCH", p=1, q=1, dist=dist, rescale=False)
    res = model.fit(disp="off")
    if res.convergence_flag != 0:
        raise RuntimeError(f"GARCH fit did not converge (flag {res.convergence_flag})")
    p = res.params
    var_next = float(res.forecast(horizon=1, reindex=False).variance.iloc[-1, 0])
    return GarchFit(
        dist=dist,
        mu=float(p["mu"]) / _SCALE,
        omega=float(p["omega"]),
        alpha=float(p["alpha[1]"]),
        beta=float(p["beta[1]"]),
        nu=float(p["nu"]) if dist == "t" else None,
        sigma_next=float(np.sqrt(var_next)) / _SCALE,
        cond_vol=res.conditional_volatility / _SCALE,
    )


def standardized_quantile(alpha: float, dist: str, nu: float | None = None) -> float:
    """alpha-quantile of a mean-0, variance-1 normal or Student-t."""
    if dist == "normal":
        return float(stats.norm.ppf(alpha))
    if nu is None or nu <= 2:
        raise ValueError("Student-t needs nu > 2")
    return float(stats.t.ppf(alpha, nu) * np.sqrt((nu - 2.0) / nu))


def standardized_es(alpha: float, dist: str, nu: float | None = None) -> float:
    """Expected loss beyond the alpha-quantile for a mean-0, variance-1 distribution (positive number)."""
    if dist == "normal":
        z = stats.norm.ppf(alpha)
        return float(stats.norm.pdf(z) / alpha)
    if nu is None or nu <= 2:
        raise ValueError("Student-t needs nu > 2")
    ta = stats.t.ppf(alpha, nu)
    return float(stats.t.pdf(ta, nu) / alpha * (nu + ta**2) / (nu - 1.0) * np.sqrt((nu - 2.0) / nu))


def garch_var_es(fit: GarchFit, confidence: float = 0.99) -> tuple[float, float]:
    """Next-day VaR and ES (positive losses, fractions of value) from a fitted GARCH model."""
    if not 0.5 < confidence < 1.0:
        raise ValueError("confidence must be between 0.5 and 1")
    alpha = 1.0 - confidence
    q = standardized_quantile(alpha, fit.dist, fit.nu)
    var = -(fit.mu + fit.sigma_next * q)
    es = -fit.mu + fit.sigma_next * standardized_es(alpha, fit.dist, fit.nu)
    return float(var), float(es)
