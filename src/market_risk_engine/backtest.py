"""Rolling out-of-sample VaR backtest with Kupiec and Christoffersen tests.

For every test day t the model sees ONLY returns strictly before t (a trailing window), produces a 1-day VaR, and that
VaR is compared with the loss actually realised on day t. An "exception" is a day on which loss > VaR.

* Kupiec proportion-of-failures (POF): is the exception rate equal to 1 - confidence? (chi-square, 1 df)
* Christoffersen independence: do exceptions cluster (an exception today makes one tomorrow more likely)? (1 df)
* Conditional coverage = POF + independence (2 df).
GARCH parameters are re-estimated every ``refit_every`` days; in between, the variance recursion is advanced one day at a
time with the parameters held fixed. Run: ``uv run python -m market_risk_engine.backtest``
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import xlogy

from market_risk_engine.garch import GarchFit, fit_garch, garch_var_es
from market_risk_engine.prices import load_portfolio, load_prices
from market_risk_engine.returns import portfolio_returns, simple_returns
from market_risk_engine.summary import latest_price_file

METHODS = ("historical", "normal", "garch_t")


def kupiec_pof(n_obs: int, n_exceptions: int, confidence: float) -> dict:
    """Kupiec (1995) proportion-of-failures likelihood-ratio test."""
    if n_obs < 1 or not 0 <= n_exceptions <= n_obs:
        raise ValueError("need 0 <= n_exceptions <= n_obs and n_obs >= 1")
    if not 0.5 < confidence < 1.0:
        raise ValueError("confidence must be between 0.5 and 1")
    p0 = 1.0 - confidence
    phat = n_exceptions / n_obs
    ll_null = xlogy(n_obs - n_exceptions, 1.0 - p0) + xlogy(n_exceptions, p0)
    ll_alt = xlogy(n_obs - n_exceptions, 1.0 - phat) + xlogy(n_exceptions, phat)
    lr = max(0.0, float(-2.0 * (ll_null - ll_alt)))
    return {"lr": lr, "p_value": float(stats.chi2.sf(lr, 1))}


def christoffersen_independence(hits) -> dict:
    """Christoffersen (1998) independence test on a 0/1 exception sequence (first-order Markov alternative)."""
    h = np.asarray(hits, dtype=int)
    if h.ndim != 1 or h.size < 2 or not np.isin(h, (0, 1)).all():
        raise ValueError("hits must be a 1-D 0/1 sequence with at least two entries")
    a, b = h[:-1], h[1:]
    n00 = int(np.sum((a == 0) & (b == 0)))
    n01 = int(np.sum((a == 0) & (b == 1)))
    n10 = int(np.sum((a == 1) & (b == 0)))
    n11 = int(np.sum((a == 1) & (b == 1)))
    total = n00 + n01 + n10 + n11
    pi = (n01 + n11) / total
    pi01 = n01 / (n00 + n01) if (n00 + n01) else 0.0
    pi11 = n11 / (n10 + n11) if (n10 + n11) else 0.0
    ll_null = xlogy(n00 + n10, 1.0 - pi) + xlogy(n01 + n11, pi)
    ll_alt = xlogy(n00, 1.0 - pi01) + xlogy(n01, pi01) + xlogy(n10, 1.0 - pi11) + xlogy(n11, pi11)
    lr = max(0.0, float(-2.0 * (ll_null - ll_alt)))
    return {"lr": lr, "p_value": float(stats.chi2.sf(lr, 1)), "n00": n00, "n01": n01, "n10": n10, "n11": n11}


def conditional_coverage(n_obs: int, hits, confidence: float) -> dict:
    h = np.asarray(hits, dtype=int)
    pof = kupiec_pof(n_obs, int(h.sum()), confidence)
    ind = christoffersen_independence(h)
    lr = pof["lr"] + ind["lr"]
    return {"lr": lr, "p_value": float(stats.chi2.sf(lr, 2))}


def rolling_var_forecasts(
    returns: pd.Series,
    window: int = 500,
    confidences: tuple[float, ...] = (0.95, 0.99),
    refit_every: int = 5,
    methods: tuple[str, ...] = METHODS,
) -> tuple[pd.DataFrame, dict]:
    """One-day-ahead VaR forecasts for every day after the first ``window`` days.

    Returns (forecasts, info). ``forecasts`` has MultiIndex columns (method, confidence) and the test dates as index;
    the forecast on date t uses only returns before t.
    """
    unknown = set(methods) - set(METHODS)
    if unknown:
        raise ValueError(f"unknown methods: {sorted(unknown)}")
    if refit_every < 1:
        raise ValueError("refit_every must be at least 1")
    r = pd.Series(returns, dtype=float)
    if not np.isfinite(r.to_numpy()).all():
        raise ValueError("returns contain NaN or infinite values")
    if len(r) <= window or window < 50:
        raise ValueError("need window >= 50 and more returns than the window")
    vals = r.to_numpy()
    n = len(vals)
    out = {(m, c): np.empty(n - window) for m in methods for c in confidences}
    fit: GarchFit | None = None
    failures = 0
    for i in range(window, n):
        k = i - window
        past = vals[i - window : i]
        if "historical" in methods:
            for c in confidences:
                out[("historical", c)][k] = -np.quantile(past, 1.0 - c)
        if "normal" in methods:
            mu, sd = past.mean(), past.std(ddof=1)
            for c in confidences:
                out[("normal", c)][k] = -(mu + sd * stats.norm.ppf(1.0 - c))
        if "garch_t" in methods:
            if k % refit_every == 0:
                try:
                    fit = fit_garch(r.iloc[i - window : i], "t")
                except RuntimeError:
                    if fit is None:
                        raise
                    failures += 1
                    fit = fit.update(vals[i - 1])
            else:
                fit = fit.update(vals[i - 1])
            for c in confidences:
                out[("garch_t", c)][k] = garch_var_es(fit, c)[0]
    cols = pd.MultiIndex.from_tuples(list(out), names=["method", "confidence"])
    frame = pd.DataFrame(np.column_stack(list(out.values())), index=r.index[window:], columns=cols)
    return frame, {"garch_refit_failures": failures, "window": window, "refit_every": refit_every}


def evaluate_backtest(forecasts: pd.DataFrame, realized_returns: pd.Series) -> pd.DataFrame:
    """Exception counts and Kupiec / Christoffersen results for every (method, confidence) column."""
    loss = -realized_returns.reindex(forecasts.index)
    if loss.isna().any():
        raise ValueError("realized returns missing for some forecast dates")
    rows = []
    for (method, conf), var in forecasts.items():
        hits = (loss.to_numpy() > var.to_numpy()).astype(int)
        n, x = len(hits), int(hits.sum())
        pof = kupiec_pof(n, x, conf)
        ind = christoffersen_independence(hits)
        cc = conditional_coverage(n, hits, conf)
        rows.append(
            {
                "method": method,
                "confidence": conf,
                "n_obs": n,
                "exceptions": x,
                "expected": n * (1.0 - conf),
                "rate": x / n,
                "kupiec_lr": pof["lr"],
                "kupiec_p": pof["p_value"],
                "indep_lr": ind["lr"],
                "indep_p": ind["p_value"],
                "cc_lr": cc["lr"],
                "cc_p": cc["p_value"],
            }
        )
    return pd.DataFrame(rows)


def exceptions_by_year(forecasts: pd.DataFrame, realized_returns: pd.Series, confidence: float = 0.99) -> pd.DataFrame:
    loss = -realized_returns.reindex(forecasts.index)
    cols = {m: (loss > forecasts[(m, confidence)]).astype(int) for m in forecasts.columns.get_level_values(0).unique()}
    table = pd.DataFrame(cols).groupby(forecasts.index.year).sum()
    table.insert(0, "days", pd.Series(1, index=forecasts.index).groupby(forecasts.index.year).sum())
    table.index.name = "year"
    return table


def plot_exceptions(forecasts: pd.DataFrame, realized_returns: pd.Series, path: str | Path, confidence: float = 0.99):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    methods = list(forecasts.columns.get_level_values(0).unique())
    ret = realized_returns.reindex(forecasts.index)
    fig, axes = plt.subplots(len(methods), 1, figsize=(11, 3.2 * len(methods)), sharex=True, sharey=True)
    for ax, m in zip(np.atleast_1d(axes), methods, strict=True):
        var = forecasts[(m, confidence)]
        hit = -ret > var
        ax.plot(ret.index, ret, color="lightgrey", lw=0.6, label="daily return")
        ax.plot(var.index, -var, lw=1, label=f"-VaR {confidence:.0%}")
        ax.scatter(ret.index[hit], ret[hit], s=14, color="crimson", zorder=3, label=f"exceptions ({int(hit.sum())})")
        ax.set_title(m)
        ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/portfolio.yaml")
    parser.add_argument("--data-dir", default="data/raw")
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--window", type=int, default=500)
    parser.add_argument("--refit-every", type=int, default=5)
    args = parser.parse_args()

    weights = load_portfolio(args.config)["weights"]
    path = latest_price_file(args.data_dir)
    returns = simple_returns(load_prices(path)[list(weights)])
    port = portfolio_returns(returns, weights)
    forecasts, info = rolling_var_forecasts(port, window=args.window, refit_every=args.refit_every)
    summary = evaluate_backtest(forecasts, port)
    by_year = exceptions_by_year(forecasts, port)

    reports = Path(args.reports_dir)
    reports.mkdir(parents=True, exist_ok=True)
    tag = f"w{args.window}"
    flat = forecasts.copy()
    flat.columns = [f"{m}_{c}" for m, c in flat.columns]
    flat.insert(0, "realized_loss", -port.reindex(flat.index))
    flat.to_csv(reports / f"backtest_forecasts_{tag}.csv")
    summary.to_csv(reports / f"backtest_summary_{tag}.csv", index=False)
    by_year.to_csv(reports / f"backtest_exceptions_by_year_{tag}.csv")
    plot_exceptions(forecasts, port, reports / f"backtest_exceptions_99_{tag}.png")

    pd.options.display.float_format = "{:.4f}".format
    print(f"file: {path}")
    print(f"portfolio returns {port.index[0].date()} to {port.index[-1].date()} ({len(port)} days)")
    print(f"test period {forecasts.index[0].date()} to {forecasts.index[-1].date()} ({len(forecasts)} days)")
    print(
        f"window={info['window']} refit_every={info['refit_every']} garch_refit_failures={info['garch_refit_failures']}"
    )
    print("\nBacktest (exception = loss > VaR; p-values small means the test rejects at conventional levels):")
    print(summary.to_string(index=False))
    print("\nExceptions per calendar year at 99%:")
    print(by_year.to_string())
    print(f"\nwrote backtest_*_{tag}.csv/png to {reports}")


if __name__ == "__main__":
    main()
