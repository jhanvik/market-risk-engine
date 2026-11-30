"""Download, store and validate daily adjusted prices for the portfolio in configs/portfolio.yaml.

Raw downloads are saved to disk with a metadata file; later steps read the saved file, never the network.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import pandas as pd
import yaml

WEIGHT_SUM_TOLERANCE = 1e-6


def load_portfolio(path: str | Path) -> dict:
    """Load a long-only portfolio config. Weights must be positive and sum to 1."""
    cfg = yaml.safe_load(Path(path).read_text())
    weights = cfg.get("weights") if isinstance(cfg, dict) else None
    if weights is None:
        raise ValueError("config must contain a 'weights' mapping")
    if not isinstance(weights, dict):
        raise TypeError("'weights' must be a mapping of ticker to weight")
    if not weights:
        raise ValueError("'weights' must not be empty")
    for ticker, weight in weights.items():
        if isinstance(weight, bool) or not isinstance(weight, (int, float)):
            raise TypeError(f"weight for {ticker} must be a number, got {weight!r}")
        if weight <= 0:
            raise ValueError(f"weight for {ticker} must be positive, got {weight!r}")
    total = sum(weights.values())
    if abs(total - 1.0) > WEIGHT_SUM_TOLERANCE:
        raise ValueError(f"weights must sum to 1, got {total:.6f}")
    return cfg


def extract_prices(raw: pd.DataFrame) -> pd.DataFrame:
    """Pick the adjusted price field from a yfinance multi-ticker frame (columns: field, ticker)."""
    if raw is None or raw.empty:
        raise ValueError("download returned no data")
    if not isinstance(raw.columns, pd.MultiIndex):
        raise ValueError("expected multi-ticker columns (field, ticker); got a flat frame")
    fields = raw.columns.get_level_values(0)
    field = "Adj Close" if "Adj Close" in fields else "Close"
    if field not in fields:
        raise ValueError("no 'Adj Close' or 'Close' field in download")
    prices = raw[field].copy()
    prices.index = pd.to_datetime(prices.index)
    if prices.index.tz is not None:
        prices.index = prices.index.tz_localize(None)
    return prices.sort_index()


def validate_prices(prices: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    """Fail loudly on missing tickers, empty or non-positive series; return a per-ticker coverage report."""
    if prices.index.has_duplicates:
        raise ValueError("duplicate dates in price index")
    missing = [t for t in tickers if t not in prices.columns]
    if missing:
        raise ValueError(f"tickers missing from download: {missing}")
    rows = []
    for ticker in tickers:
        series = prices[ticker]
        valid = series.dropna()
        if valid.empty:
            raise ValueError(f"{ticker}: no valid prices")
        if (valid <= 0).any():
            raise ValueError(f"{ticker}: non-positive prices")
        rows.append(
            {
                "ticker": ticker,
                "first_valid": valid.index[0].date(),
                "last_valid": valid.index[-1].date(),
                "n_valid": len(valid),
                "nan_after_first": int(series.loc[valid.index[0] :].isna().sum()),
            }
        )
    return pd.DataFrame(rows).set_index("ticker")


def download_prices(tickers: list[str], start: str, end: str | None = None) -> pd.DataFrame:
    """Download adjusted daily prices. Sequential on purpose: parallel threads contend for yfinance's SQLite cache."""
    import yfinance as yf

    raw = yf.download(
        list(tickers),
        start=start,
        end=end,
        auto_adjust=True,
        group_by="column",
        progress=False,
        threads=False,
    )
    return extract_prices(raw)


def save_raw(prices: pd.DataFrame, tickers: list[str], start: str, out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    last = prices.dropna(how="all").index[-1].date().isoformat()
    csv_path = out / f"prices_{last}.csv"
    prices.to_csv(csv_path)
    meta = {
        "source": "Yahoo Finance via yfinance (unofficial)",
        "yfinance_version": version("yfinance"),
        "downloaded_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "tickers": list(tickers),
        "requested_start": start,
        "last_date_in_file": last,
        "price_field": "adjusted close (auto_adjust=True)",
        "rows": len(prices),
    }
    (out / f"prices_{last}.meta.json").write_text(json.dumps(meta, indent=2))
    return csv_path


def load_prices(csv_path: str | Path) -> pd.DataFrame:
    return pd.read_csv(csv_path, index_col=0, parse_dates=True).sort_index()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/portfolio.yaml")
    parser.add_argument("--start", default="2005-01-01")
    parser.add_argument("--out", default="data/raw")
    args = parser.parse_args()

    tickers = list(load_portfolio(args.config)["weights"])
    prices = download_prices(tickers, args.start)
    report = validate_prices(prices, tickers)
    path = save_raw(prices, tickers, args.start, args.out)
    print(report.to_string())
    print(f"\nsaved {len(prices)} rows to {path}")


if __name__ == "__main__":
    main()
