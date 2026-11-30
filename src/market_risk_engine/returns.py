"""Return calculations. Conventions (also stated in the README):

* Asset returns are daily simple returns for P&L aggregation; log returns are used for statistics only.
* The portfolio uses fixed weights applied every day (daily rebalancing), so the portfolio simple return
  is the weighted sum of the asset simple returns.
* Only dates on which every asset has a price are used (no forward-filling, no imputation).
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd


def common_sample(prices: pd.DataFrame) -> pd.DataFrame:
    """Keep only dates where every column has a price."""
    clean = prices.dropna(how="any").sort_index()
    if len(clean) < 2:
        raise ValueError("need at least two dates with prices for every asset")
    if (clean <= 0).any().any():
        raise ValueError("prices must be positive")
    return clean


def simple_returns(prices: pd.DataFrame) -> pd.DataFrame:
    clean = common_sample(prices)
    return (clean / clean.shift(1) - 1.0).dropna()


def log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    clean = common_sample(prices)
    return np.log(clean / clean.shift(1)).dropna()


def portfolio_returns(asset_simple_returns: pd.DataFrame, weights: Mapping[str, float]) -> pd.Series:
    """Daily simple return of a fixed-weight (daily rebalanced) portfolio."""
    if set(weights) != set(asset_simple_returns.columns):
        raise ValueError(
            f"weights and return columns differ: {sorted(set(weights) ^ set(asset_simple_returns.columns))}"
        )
    w = pd.Series(weights, dtype=float).reindex(asset_simple_returns.columns)
    values = asset_simple_returns.to_numpy() @ w.to_numpy()
    return pd.Series(values, index=asset_simple_returns.index, name="portfolio")
