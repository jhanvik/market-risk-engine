import numpy as np
import pandas as pd
import pytest
from scipy import integrate, stats

from market_risk_engine.garch import fit_garch, garch_var_es, standardized_es, standardized_quantile


def simulate_garch(n: int, omega=0.05, alpha=0.10, beta=0.85, seed=0) -> pd.Series:
    """GARCH(1,1) with normal innovations; omega is in percent^2, output is in fractions."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n)
    var = omega / (1 - alpha - beta)
    out = np.empty(n)
    for i in range(n):
        out[i] = np.sqrt(var) * z[i]
        var = omega + alpha * out[i] ** 2 + beta * var
    idx = pd.bdate_range("2000-01-03", periods=n)
    return pd.Series(out / 100.0, index=idx)


@pytest.fixture(scope="module")
def sample() -> pd.Series:
    return simulate_garch(4000)


@pytest.mark.parametrize("nu", [4.0, 8.0, 30.0])
@pytest.mark.parametrize("alpha", [0.05, 0.01])
def test_standardized_t_es_matches_numerical_integration(nu, alpha):
    s = np.sqrt((nu - 2) / nu)
    q = standardized_quantile(alpha, "t", nu)
    integral, _ = integrate.quad(lambda x: x * stats.t.pdf(x / s, nu) / s, -np.inf, q)
    assert standardized_es(alpha, "t", nu) == pytest.approx(-integral / alpha, rel=1e-6)


def test_standardized_t_has_unit_variance_and_normal_limit():
    nu = 7.0
    s = np.sqrt((nu - 2) / nu)
    var, _ = integrate.quad(lambda x: x**2 * stats.t.pdf(x / s, nu) / s, -np.inf, np.inf)
    assert var == pytest.approx(1.0, rel=1e-6)
    assert standardized_quantile(0.01, "t", 1e6) == pytest.approx(stats.norm.ppf(0.01), rel=1e-4)
    assert standardized_es(0.01, "t", 1e6) == pytest.approx(standardized_es(0.01, "normal"), rel=1e-4)
    with pytest.raises(ValueError):
        standardized_es(0.01, "t", 2.0)


def test_fit_recovers_persistence_and_forecasts(sample):
    fit = fit_garch(sample, dist="normal")
    assert fit.nu is None
    assert fit.persistence == pytest.approx(0.95, abs=0.05)
    assert 0 < fit.alpha < 0.3 and 0 < fit.beta < 1
    assert len(fit.cond_vol) == len(sample)
    assert (fit.cond_vol > 0).all()
    var99, es99 = garch_var_es(fit, 0.99)
    var95, es95 = garch_var_es(fit, 0.95)
    assert 0 < var95 < var99 < es99
    assert var95 < es95 < es99


def test_student_t_fit_reports_dof(sample):
    fit = fit_garch(sample, dist="t")
    assert fit.nu is not None and fit.nu > 2
    var99, es99 = garch_var_es(fit, 0.99)
    assert 0 < var99 < es99


def test_big_loss_raises_next_day_var(sample):
    base = garch_var_es(fit_garch(sample, dist="normal"), 0.99)[0]
    shocked = pd.concat([sample, pd.Series([-0.08], index=[sample.index[-1] + pd.offsets.BDay(1)])])
    assert garch_var_es(fit_garch(shocked, dist="normal"), 0.99)[0] > base


def test_input_validation(sample):
    with pytest.raises(ValueError, match="dist"):
        fit_garch(sample, dist="laplace")
    with pytest.raises(ValueError, match="500"):
        fit_garch(sample.iloc[:100])
    bad = sample.copy()
    bad.iloc[10] = np.nan
    with pytest.raises(ValueError, match="finite"):
        fit_garch(bad)
    with pytest.raises(ValueError, match="confidence"):
        garch_var_es(fit_garch(sample, dist="normal"), 1.2)


def test_var_es_formula_with_hand_computed_values():
    from market_risk_engine.garch import GarchFit

    fit = GarchFit("normal", 0.001, 0.05, 0.1, 0.85, None, 0.01, pd.Series([0.01]))
    var, es = garch_var_es(fit, 0.99)
    assert var == pytest.approx(0.022263, abs=2e-6)  # -(0.001 + 0.01 * -2.32635)
    assert es == pytest.approx(0.025652, abs=2e-6)  # -0.001 + 0.01 * 2.66521


def test_next_day_sigma_follows_the_garch_recursion(sample):
    fit = fit_garch(sample, dist="normal")
    e_last = (sample.iloc[-1] - fit.mu) * 100.0
    s_last = fit.cond_vol.iloc[-1] * 100.0
    expected = np.sqrt(fit.omega + fit.alpha * e_last**2 + fit.beta * s_last**2) / 100.0
    assert fit.sigma_next == pytest.approx(expected, rel=1e-4)
