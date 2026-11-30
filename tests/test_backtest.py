import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from market_risk_engine.backtest import (
    christoffersen_independence,
    conditional_coverage,
    evaluate_backtest,
    exceptions_by_year,
    kupiec_pof,
    rolling_var_forecasts,
)
from market_risk_engine.garch import fit_garch
from market_risk_engine.risk import historical_var


def make_series(n=900, seed=0) -> pd.Series:
    rng = np.random.default_rng(seed)
    return pd.Series(rng.standard_t(6, n) * 0.01, index=pd.bdate_range("2012-01-02", periods=n))


def make_garch_series(n=800, omega=0.05, alpha=0.10, beta=0.85, seed=0) -> pd.Series:
    """GARCH(1,1) with strong volatility clustering (iid data would give alpha near 0 and hide shock effects)."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n)
    var = omega / (1 - alpha - beta)
    out = np.empty(n)
    for i in range(n):
        out[i] = np.sqrt(var) * z[i]
        var = omega + alpha * out[i] ** 2 + beta * var
    return pd.Series(out / 100.0, index=pd.bdate_range("2012-01-02", periods=n))


# ---------- Kupiec ----------
@pytest.mark.parametrize("n,x,conf", [(250, 2, 0.99), (250, 8, 0.99), (1000, 62, 0.95), (500, 0, 0.99)])
def test_kupiec_matches_independent_binomial_formulation(n, x, conf):
    p0 = 1 - conf
    expected = -2 * (stats.binom.logpmf(x, n, p0) - stats.binom.logpmf(x, n, x / n))
    res = kupiec_pof(n, x, conf)
    assert res["lr"] == pytest.approx(expected, abs=1e-9)
    assert res["p_value"] == pytest.approx(stats.chi2.sf(expected, 1), abs=1e-12)


def test_kupiec_hand_value_zero_exceptions():
    # x = 0: LR = -2 * T * ln(1 - p0). With T=250, p0=0.01: 5.0252...
    assert kupiec_pof(250, 0, 0.99)["lr"] == pytest.approx(-2 * 250 * math.log(0.99), rel=1e-12)


def test_kupiec_exact_rate_gives_zero_and_validation():
    res = kupiec_pof(1000, 10, 0.99)
    assert res["lr"] == pytest.approx(0.0, abs=1e-9)
    assert res["p_value"] == pytest.approx(1.0)
    assert kupiec_pof(250, 250, 0.99)["p_value"] < 1e-6
    for args in ((0, 0, 0.99), (10, 11, 0.99), (10, -1, 0.99), (10, 1, 1.0)):
        with pytest.raises(ValueError):
            kupiec_pof(*args)


def test_kupiec_rejects_too_many_and_accepts_iid_exceptions():
    assert kupiec_pof(1000, 30, 0.99)["p_value"] < 0.001
    hits = np.random.default_rng(1).random(100_000) < 0.01
    assert kupiec_pof(len(hits), int(hits.sum()), 0.99)["p_value"] > 0.01


# ---------- Christoffersen ----------
def test_independence_zero_when_transition_rates_equal():
    hits = [0, 0, 1, 1, 0, 0, 0, 1, 0, 0]  # n00=4, n01=2, n10=2, n11=1 -> pi01 = pi11 = pi = 1/3
    res = christoffersen_independence(hits)
    assert (res["n00"], res["n01"], res["n10"], res["n11"]) == (4, 2, 2, 1)
    assert res["lr"] == pytest.approx(0.0, abs=1e-12)


def test_independence_hand_computed_clustered_sequence():
    hits = [0, 0, 0, 1, 1, 1, 0, 0, 0, 0]  # n00=5, n01=1, n10=1, n11=2
    pi, pi01, pi11 = 3 / 9, 1 / 6, 2 / 3
    ll0 = 6 * math.log(1 - pi) + 3 * math.log(pi)
    ll1 = 5 * math.log(1 - pi01) + 1 * math.log(pi01) + 1 * math.log(1 - pi11) + 2 * math.log(pi11)
    res = christoffersen_independence(hits)
    assert (res["n00"], res["n01"], res["n10"], res["n11"]) == (5, 1, 1, 2)
    assert res["lr"] == pytest.approx(-2 * (ll0 - ll1), rel=1e-12)
    assert res["lr"] > 0


def test_independence_power_and_size():
    rng = np.random.default_rng(2)
    iid = (rng.random(200_000) < 0.02).astype(int)
    assert christoffersen_independence(iid)["p_value"] > 0.01
    clustered = np.zeros(200_000, dtype=int)
    for t in range(1, len(clustered)):
        clustered[t] = rng.random() < (0.5 if clustered[t - 1] else 0.01)
    assert christoffersen_independence(clustered)["p_value"] < 1e-6


def test_independence_handles_no_exceptions_and_validation():
    res = christoffersen_independence(np.zeros(100, dtype=int))
    assert res["lr"] == pytest.approx(0.0)
    for bad in ([1], [0, 2, 1], [[0, 1], [1, 0]]):
        with pytest.raises(ValueError):
            christoffersen_independence(bad)


def test_conditional_coverage_is_sum_with_two_degrees_of_freedom():
    hits = np.zeros(300, dtype=int)
    hits[[10, 11, 12, 100, 200]] = 1
    pof = kupiec_pof(300, 5, 0.99)
    ind = christoffersen_independence(hits)
    cc = conditional_coverage(300, hits, 0.99)
    assert cc["lr"] == pytest.approx(pof["lr"] + ind["lr"])
    assert cc["p_value"] == pytest.approx(stats.chi2.sf(cc["lr"], 2))


# ---------- rolling forecasts ----------
def test_first_forecast_uses_exactly_the_first_window():
    r = make_series()
    f, _ = rolling_var_forecasts(r, window=250, methods=("historical", "normal"))
    assert f.index[0] == r.index[250]
    assert len(f) == len(r) - 250
    assert f[("historical", 0.99)].iloc[0] == pytest.approx(historical_var(r.iloc[:250], 0.99))
    mu, sd = r.iloc[:250].mean(), r.iloc[:250].std(ddof=1)
    assert f[("normal", 0.95)].iloc[0] == pytest.approx(-(mu + sd * stats.norm.ppf(0.05)))
    assert f[("historical", 0.99)].iloc[1] == pytest.approx(historical_var(r.iloc[1:251], 0.99))


def test_no_lookahead_changing_today_and_later_never_changes_forecasts_up_to_today():
    r = make_series(n=1100)
    f1, _ = rolling_var_forecasts(r, window=500, refit_every=40)
    cut = 800
    r2 = r.copy()
    r2.iloc[cut:] = np.random.default_rng(9).standard_t(3, len(r2) - cut) * 0.05
    f2, _ = rolling_var_forecasts(r2, window=500, refit_every=40)
    before = f1.index < r.index[cut + 1]  # forecast dated cut uses returns < cut only
    assert before.sum() > 100
    pd.testing.assert_frame_equal(f1[before], f2[before])
    assert not np.allclose(f1[~before].to_numpy(), f2[~before].to_numpy())


def test_garch_forecasts_positive_ordered_and_respond_to_shock():
    r = make_garch_series(n=800)
    f, info = rolling_var_forecasts(r, window=500, refit_every=25, methods=("garch_t",))
    assert info["garch_refit_failures"] == 0
    assert (f[("garch_t", 0.95)] > 0).all()
    assert (f[("garch_t", 0.99)] > f[("garch_t", 0.95)]).all()
    shocked = r.copy()
    shocked.iloc[600] = -0.15
    g, _ = rolling_var_forecasts(shocked, window=500, refit_every=25, methods=("garch_t",))
    assert g[("garch_t", 0.99)].iloc[601 - 500] > 1.5 * f[("garch_t", 0.99)].iloc[601 - 500]


def test_garch_update_follows_the_recursion_and_matches_daily_refit_params():
    r = make_series(n=700)
    fit = fit_garch(r.iloc[:500], "t")
    nxt = fit.update(r.iloc[500])
    e = (r.iloc[500] - fit.mu) * 100
    expected = math.sqrt(fit.omega + fit.alpha * e**2 + fit.beta * (fit.sigma_next * 100) ** 2) / 100
    assert nxt.sigma_next == pytest.approx(expected, rel=1e-12)
    assert nxt.omega == fit.omega and nxt.nu == fit.nu


def test_rolling_input_validation():
    r = make_series(n=300)
    with pytest.raises(ValueError, match="window"):
        rolling_var_forecasts(r, window=300)
    with pytest.raises(ValueError, match="methods"):
        rolling_var_forecasts(r, window=100, methods=("magic",))
    with pytest.raises(ValueError, match="refit"):
        rolling_var_forecasts(r, window=100, refit_every=0)
    bad = r.copy()
    bad.iloc[5] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        rolling_var_forecasts(bad, window=100)


# ---------- evaluation ----------
def test_evaluate_counts_exceptions_with_strict_inequality_and_year_table():
    idx = pd.bdate_range("2020-12-28", periods=8)
    realized = pd.Series([0.0, -0.05, 0.01, -0.02, -0.03, 0.0, -0.01, -0.04], index=idx)
    var = pd.DataFrame({("m", 0.99): [0.02, 0.02, 0.02, 0.02, 0.03, 0.02, 0.02, 0.02]}, index=idx)
    var.columns = pd.MultiIndex.from_tuples(var.columns, names=["method", "confidence"])
    res = evaluate_backtest(var, realized)
    # losses: 0, .05, -.01, .02, .03, 0, .01, .04 vs VaR -> exceptions on days 2 (.05>.02) and 8 (.04>.02); ties (.02, .03) are not
    assert res.loc[0, "exceptions"] == 2
    assert res.loc[0, "n_obs"] == 8
    assert res.loc[0, "expected"] == pytest.approx(0.08)
    yr = exceptions_by_year(var, realized, 0.99)
    assert yr.loc[2020, "m"] == 1 and yr.loc[2021, "m"] == 1
    assert yr["days"].sum() == 8


def test_evaluate_requires_aligned_returns():
    idx = pd.bdate_range("2020-01-01", periods=5)
    var = pd.DataFrame({("m", 0.95): np.full(5, 0.02)}, index=idx)
    var.columns = pd.MultiIndex.from_tuples(var.columns, names=["method", "confidence"])
    with pytest.raises(ValueError, match="missing"):
        evaluate_backtest(var, pd.Series([0.0, 0.0], index=idx[:2]))


def test_backtest_flags_a_bad_model_and_passes_a_good_one():
    r = make_series(n=3000, seed=4)
    f, _ = rolling_var_forecasts(r, window=500, methods=("historical",), confidences=(0.99,))
    good = evaluate_backtest(f, r).iloc[0]
    assert good["exceptions"] < 2.5 * good["expected"]
    too_small = f * 0.4
    bad = evaluate_backtest(too_small, r).iloc[0]
    assert bad["kupiec_p"] < 1e-6
    assert bad["exceptions"] > good["exceptions"]
