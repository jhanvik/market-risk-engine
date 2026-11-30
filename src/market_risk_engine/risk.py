"""One-day Value at Risk (VaR) and Expected Shortfall (ES).

Sign convention: VaR and ES are POSITIVE numbers meaning a loss, as a fraction of portfolio value.
``confidence`` is e.g. 0.99; alpha = 1 - confidence is the tail probability.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm


def _clean(returns, confidence: float) -> np.ndarray:
    r = np.asarray(returns, dtype=float)
    if r.ndim != 1 or r.size < 2:
        raise ValueError("returns must be a 1-D array with at least two observations")
    if not np.isfinite(r).all():
        raise ValueError("returns contain NaN or infinite values")
    if not 0.5 < confidence < 1.0:
        raise ValueError("confidence must be between 0.5 and 1 (for example 0.99)")
    return r


def historical_var(returns, confidence: float = 0.99) -> float:
    """Empirical quantile of the return distribution (numpy 'linear' interpolation), sign-flipped."""
    r = _clean(returns, confidence)
    return float(-np.quantile(r, 1.0 - confidence))


def historical_es(returns, confidence: float = 0.99) -> float:
    """Average loss on the days at or beyond the VaR quantile."""
    r = _clean(returns, confidence)
    threshold = np.quantile(r, 1.0 - confidence)
    return float(-r[r <= threshold].mean())


def normal_var_es(mu: float, sigma: float, confidence: float) -> tuple[float, float]:
    """Closed-form VaR and ES of a normal return distribution with mean mu and standard deviation sigma."""
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    if not 0.5 < confidence < 1.0:
        raise ValueError("confidence must be between 0.5 and 1")
    alpha = 1.0 - confidence
    z = norm.ppf(alpha)
    var = -(mu + sigma * z)
    es = -mu + sigma * norm.pdf(z) / alpha
    return float(var), float(es)


def parametric_var_es(returns, confidence: float = 0.99) -> tuple[float, float]:
    """Variance-covariance style VaR/ES: normal distribution with the sample mean and standard deviation."""
    r = _clean(returns, confidence)
    return normal_var_es(float(r.mean()), float(r.std(ddof=1)), confidence)


def var_es_table(returns, confidences: tuple[float, ...] = (0.95, 0.99)) -> pd.DataFrame:
    """Historical vs normal VaR/ES side by side, one row per method and confidence level."""
    rows = []
    for c in confidences:
        h_var, h_es = historical_var(returns, c), historical_es(returns, c)
        n_var, n_es = parametric_var_es(returns, c)
        rows.append({"method": "historical", "confidence": c, "var": h_var, "es": h_es})
        rows.append({"method": "normal", "confidence": c, "var": n_var, "es": n_es})
    return pd.DataFrame(rows)
