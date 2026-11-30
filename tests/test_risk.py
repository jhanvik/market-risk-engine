import numpy as np
import pytest

from market_risk_engine.risk import (
    historical_es,
    historical_var,
    normal_var_es,
    parametric_var_es,
    var_es_table,
)


@pytest.mark.parametrize(
    ("confidence", "var_z", "es_z"),
    [(0.95, 1.6449, 2.0627), (0.99, 2.3263, 2.6652)],
)
def test_normal_var_es_match_textbook_standard_normal_values(confidence, var_z, es_z):
    var, es = normal_var_es(0.0, 1.0, confidence)
    assert var == pytest.approx(var_z, abs=1e-4)
    assert es == pytest.approx(es_z, abs=1e-4)


def test_normal_var_es_scale_and_shift():
    var, es = normal_var_es(0.001, 0.01, 0.95)
    assert var == pytest.approx(0.01 * 1.6449 - 0.001, abs=1e-5)
    assert es == pytest.approx(0.01 * 2.0627 - 0.001, abs=1e-5)


def test_historical_var_and_es_on_evenly_spaced_returns():
    # 101 returns from -0.050 to +0.050 in steps of 0.001; the 5% quantile sits exactly on the 6th value (-0.045)
    r = np.linspace(-0.05, 0.05, 101)
    assert historical_var(r, 0.95) == pytest.approx(0.045)
    # tail = the six worst days -0.050 ... -0.045, mean -0.0475
    assert historical_es(r, 0.95) == pytest.approx(0.0475)


def test_es_is_at_least_var_and_var_rises_with_confidence():
    r = np.random.default_rng(1).standard_t(df=4, size=5000) * 0.01
    for c in (0.9, 0.95, 0.99):
        assert historical_es(r, c) >= historical_var(r, c)
        assert parametric_var_es(r, c)[1] >= parametric_var_es(r, c)[0]
    assert historical_var(r, 0.99) > historical_var(r, 0.95)


def test_historical_and_parametric_agree_on_a_large_normal_sample():
    r = np.random.default_rng(0).normal(0.0, 0.01, size=200_000)
    p_var, p_es = parametric_var_es(r, 0.95)
    assert historical_var(r, 0.95) == pytest.approx(p_var, abs=2e-4)
    assert historical_es(r, 0.95) == pytest.approx(p_es, abs=3e-4)


def test_normal_var_understates_tail_risk_for_fat_tailed_returns():
    # Student-t with 3 degrees of freedom, rescaled to unit variance: same variance as a normal, fatter tails
    t = np.random.default_rng(2).standard_t(df=3, size=400_000)
    r = t / np.sqrt(3.0) * 0.01
    assert historical_var(r, 0.999) > parametric_var_es(r, 0.999)[0]
    assert historical_es(r, 0.99) > parametric_var_es(r, 0.99)[1]


def test_inputs_are_validated():
    with pytest.raises(ValueError):
        historical_var([0.01], 0.99)
    with pytest.raises(ValueError):
        historical_var([0.01, np.nan, 0.02], 0.99)
    with pytest.raises(ValueError):
        historical_var([0.01, 0.02, 0.03], 1.5)
    with pytest.raises(ValueError):
        normal_var_es(0.0, 0.0, 0.99)


def test_table_has_both_methods_and_confidence_levels():
    r = np.random.default_rng(3).normal(0, 0.01, 1000)
    table = var_es_table(r)
    assert set(table["method"]) == {"historical", "normal"}
    assert sorted(set(table["confidence"])) == [0.95, 0.99]
    assert len(table) == 4


def test_historical_es_includes_days_exactly_at_the_var_quantile():
    # 2 days of -10%, 8 days of -5%, 90 flat days. The 5% quantile is exactly -5% (a tied value), so the tail
    # must include all ten losing days: mean = (2 * 0.10 + 8 * 0.05) / 10 = 0.06. Using '<' would give 0.10.
    r = np.r_[np.full(2, -0.10), np.full(8, -0.05), np.zeros(90)]
    assert historical_var(r, 0.95) == pytest.approx(0.05)
    assert historical_es(r, 0.95) == pytest.approx(0.06)
