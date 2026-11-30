import numpy as np
import pandas as pd
import pytest

from market_risk_engine.returns import common_sample, log_returns, portfolio_returns, simple_returns

IDX = pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07"])


def test_simple_and_log_returns_on_known_prices():
    prices = pd.DataFrame({"A": [100.0, 110.0, 121.0, 121.0]}, index=IDX)
    assert simple_returns(prices)["A"].tolist() == pytest.approx([0.10, 0.10, 0.0])
    assert log_returns(prices)["A"].tolist() == pytest.approx([np.log(1.1), np.log(1.1), 0.0])


def test_common_sample_drops_dates_where_any_asset_is_missing_and_never_fills():
    prices = pd.DataFrame({"A": [1.0, 2.0, 3.0, 4.0], "B": [np.nan, 5.0, 5.0, 10.0]}, index=IDX)
    assert list(common_sample(prices).index) == list(IDX[1:])
    # first usable return is 2020-01-06 (5 -> 5), not a return that spans the missing day
    assert simple_returns(prices).index[0] == IDX[2]


def test_non_positive_prices_are_rejected():
    with pytest.raises(ValueError, match="positive"):
        common_sample(pd.DataFrame({"A": [1.0, 0.0, 2.0, 3.0]}, index=IDX))


def test_portfolio_return_is_weighted_sum_of_simple_returns():
    r = pd.DataFrame({"A": [0.10, -0.02], "B": [0.00, 0.04]}, index=IDX[:2])
    p = portfolio_returns(r, {"A": 0.75, "B": 0.25})
    assert p.tolist() == pytest.approx([0.075, -0.005])


def test_portfolio_weights_must_match_columns():
    r = pd.DataFrame({"A": [0.1, 0.2], "B": [0.0, 0.0]}, index=IDX[:2])
    with pytest.raises(ValueError, match="differ"):
        portfolio_returns(r, {"A": 1.0})
