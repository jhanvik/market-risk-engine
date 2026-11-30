"""Descriptive statistics and in-sample VaR/ES for the saved price file.

These numbers use the WHOLE sample, so they describe the data; they are not a backtest. The rolling,
out-of-sample test comes later.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import norm

from market_risk_engine.prices import load_portfolio, load_prices
from market_risk_engine.returns import common_sample, log_returns, portfolio_returns, simple_returns
from market_risk_engine.risk import var_es_table

TRADING_DAYS = 252


def descriptive_stats(returns: pd.DataFrame) -> pd.DataFrame:
    """Per column: annualised volatility, skewness, EXCESS kurtosis, extremes and a Jarque-Bera p-value."""
    rows = {}
    for col in returns.columns:
        x = returns[col].dropna()
        rows[col] = {
            "n": len(x),
            "ann_vol": x.std(ddof=1) * np.sqrt(TRADING_DAYS),
            "skew": x.skew(),
            "excess_kurtosis": x.kurt(),
            "min": x.min(),
            "max": x.max(),
            "jarque_bera_p": float(stats.jarque_bera(x).pvalue),
        }
    return pd.DataFrame(rows).T


def analyse(prices: pd.DataFrame, weights: dict[str, float], confidences: tuple[float, ...] = (0.95, 0.99)) -> dict:
    sample = common_sample(prices)
    asset_simple = simple_returns(prices)
    asset_log = log_returns(prices)
    port_simple = portfolio_returns(asset_simple, weights)
    port_log = np.log1p(port_simple).rename("portfolio")
    return {
        "sample_start": sample.index[0].date(),
        "sample_end": sample.index[-1].date(),
        "n_returns": len(asset_simple),
        "portfolio_returns": port_simple,
        "stats": descriptive_stats(pd.concat([asset_log, port_log], axis=1)),
        "var_es": var_es_table(port_simple, confidences),
    }


def plot_returns_histogram(returns: pd.Series, path: str | Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mu, sigma = returns.mean(), returns.std(ddof=1)
    x = np.linspace(returns.min(), returns.max(), 400)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(returns, bins=120, density=True, alpha=0.6, label="portfolio daily returns")
    ax.plot(x, norm.pdf(x, mu, sigma), label="normal with the same mean and std")
    ax.set_yscale("log")
    ax.set_ylim(bottom=1e-3)
    ax.set_xlabel("1-day portfolio return")
    ax.set_ylabel("density (log scale)")
    ax.set_title("Fat tails: realised returns vs a normal distribution")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def latest_price_file(directory: str | Path) -> Path:
    files = sorted(Path(directory).glob("prices_*.csv"))
    if not files:
        raise FileNotFoundError(f"no prices_*.csv in {directory}; run market_risk_engine.prices first")
    return files[-1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/portfolio.yaml")
    parser.add_argument("--data-dir", default="data/raw")
    parser.add_argument("--reports-dir", default="reports")
    args = parser.parse_args()

    weights = load_portfolio(args.config)["weights"]
    path = latest_price_file(args.data_dir)
    result = analyse(load_prices(path), weights)

    out = Path(args.reports_dir)
    out.mkdir(parents=True, exist_ok=True)
    result["stats"].to_csv(out / "descriptive_stats.csv")
    result["var_es"].to_csv(out / "var_es_in_sample.csv", index=False)
    plot_returns_histogram(result["portfolio_returns"], out / "returns_histogram.png")

    print(f"file: {path}")
    print(f"common sample: {result['sample_start']} to {result['sample_end']}, {result['n_returns']} daily returns")
    print("\nDescriptive statistics (log returns; kurtosis is excess, 0 for a normal):")
    print(result["stats"].to_string(float_format=lambda v: f"{v:.4f}"))
    print("\nIn-sample 1-day VaR/ES as a fraction of portfolio value (positive = loss):")
    print(result["var_es"].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nwrote {out}/descriptive_stats.csv, var_es_in_sample.csv, returns_histogram.png")


if __name__ == "__main__":
    main()
