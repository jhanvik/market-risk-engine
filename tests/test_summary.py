import numpy as np
import pandas as pd

from market_risk_engine.summary import analyse, descriptive_stats, latest_price_file, plot_returns_histogram


def _prices(n: int = 600, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2015-01-01", periods=n)
    steps = rng.normal(0.0003, 0.01, size=(n, 2))
    prices = 100 * np.exp(np.cumsum(steps, axis=0))
    df = pd.DataFrame(prices, index=idx, columns=["A", "B"])
    df.loc[df.index[:50], "B"] = np.nan  # B starts later, like HYG in the real portfolio
    return df


def test_descriptive_stats_detect_fat_tails():
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(
        {"normal": rng.normal(0, 0.01, 5000), "fat": rng.standard_t(df=3, size=5000) * 0.01},
        index=pd.bdate_range("2010-01-01", periods=5000),
    )
    s = descriptive_stats(frame)
    assert s.loc["fat", "excess_kurtosis"] > s.loc["normal", "excess_kurtosis"] + 2
    assert s.loc["fat", "jarque_bera_p"] < 1e-6
    assert s.loc["normal", "jarque_bera_p"] > 0.001
    assert abs(s.loc["normal", "ann_vol"] - 0.01 * np.sqrt(252)) < 0.01


def test_analyse_uses_the_common_sample_and_returns_all_parts():
    prices = _prices()
    result = analyse(prices, {"A": 0.6, "B": 0.4})
    assert result["sample_start"] == prices.index[50].date()
    assert result["n_returns"] == 600 - 50 - 1
    assert set(result["stats"].index) == {"A", "B", "portfolio"}
    assert len(result["var_es"]) == 4
    assert result["portfolio_returns"].notna().all()


def test_histogram_is_written(tmp_path):
    returns = analyse(_prices(), {"A": 0.5, "B": 0.5})["portfolio_returns"]
    out = tmp_path / "hist.png"
    plot_returns_histogram(returns, out)
    assert out.stat().st_size > 1000


def test_latest_price_file_picks_the_newest_and_fails_when_empty(tmp_path):
    import pytest

    with pytest.raises(FileNotFoundError):
        latest_price_file(tmp_path)
    for name in ("prices_2026-01-02.csv", "prices_2026-11-25.csv", "prices_2025-12-31.csv"):
        (tmp_path / name).write_text("date\n")
    assert latest_price_file(tmp_path).name == "prices_2026-11-25.csv"
