"""Compare VaR/ES methods on the saved price file: historical, normal, Monte Carlo (normal and t) and GARCH.

The first four rows describe the whole sample (unconditional, in-sample). The GARCH rows are a one-day-ahead
FORECAST made from the last observation, so they depend on recent volatility and are not directly comparable to the
in-sample rows. Neither is a backtest; the rolling backtest is a separate step.
Run: ``uv run python -m market_risk_engine.compare``
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from market_risk_engine.garch import GarchFit, fit_garch, garch_var_es
from market_risk_engine.prices import load_portfolio, load_prices
from market_risk_engine.returns import portfolio_returns, simple_returns
from market_risk_engine.risk import var_es_table
from market_risk_engine.simulation import fit_t_dof, monte_carlo_var_es
from market_risk_engine.summary import TRADING_DAYS, latest_price_file

IN_SAMPLE = "in-sample, unconditional"
NEXT_DAY = "next-day forecast, conditional"


def build_comparison(
    asset_returns: pd.DataFrame,
    weights: dict[str, float],
    confidences: tuple[float, ...] = (0.95, 0.99),
    n_sims: int = 500_000,
    seed: int = 42,
) -> dict:
    """Return the comparison table plus the fitted t degrees of freedom and GARCH fits."""
    port = portfolio_returns(asset_returns, weights)
    nu = fit_t_dof(port)
    fits = {"garch_normal": fit_garch(port, "normal"), "garch_t": fit_garch(port, "t")}

    base = var_es_table(port, confidences).assign(scope=IN_SAMPLE)
    rows = []
    for c in confidences:
        for label, dist in (("monte_carlo_normal", "normal"), ("monte_carlo_t", "t")):
            var, es = monte_carlo_var_es(
                asset_returns, weights, c, n_sims=n_sims, seed=seed, dist=dist, nu=nu if dist == "t" else None
            )
            rows.append({"method": label, "confidence": c, "var": var, "es": es, "scope": IN_SAMPLE})
        for label, fit in fits.items():
            var, es = garch_var_es(fit, c)
            rows.append({"method": label, "confidence": c, "var": var, "es": es, "scope": NEXT_DAY})
    table = pd.concat([base, pd.DataFrame(rows)], ignore_index=True)
    table = table.sort_values(["confidence", "scope", "method"], kind="stable").reset_index(drop=True)
    return {"table": table, "portfolio": port, "t_dof": nu, "fits": fits}


def garch_params_table(fits: dict[str, GarchFit], last_date: pd.Timestamp) -> pd.DataFrame:
    rows = []
    for name, f in fits.items():
        rows.append(
            {
                "model": name,
                "mu_daily": f.mu,
                "omega_pct2": f.omega,
                "alpha": f.alpha,
                "beta": f.beta,
                "persistence": f.persistence,
                "nu": f.nu,
                "sigma_next_daily": f.sigma_next,
                "sigma_next_annualised": f.sigma_next * np.sqrt(TRADING_DAYS),
                "last_observation": last_date.date().isoformat(),
            }
        )
    return pd.DataFrame(rows)


def plot_conditional_vol(fit: GarchFit, portfolio: pd.Series, path: str | Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(fit.cond_vol.index, fit.cond_vol * np.sqrt(TRADING_DAYS), lw=1, label="GARCH(1,1)-t conditional volatility")
    ax.axhline(
        portfolio.std(ddof=1) * np.sqrt(TRADING_DAYS), color="grey", ls="--", lw=1, label="full-sample volatility"
    )
    ax.set_ylabel("annualised volatility")
    ax.set_title("Volatility clusters: conditional vs constant volatility")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/portfolio.yaml")
    parser.add_argument("--data-dir", default="data/raw")
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--n-sims", type=int, default=500_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    weights = load_portfolio(args.config)["weights"]
    path = latest_price_file(args.data_dir)
    returns = simple_returns(load_prices(path)[list(weights)])
    out = build_comparison(returns, weights, n_sims=args.n_sims, seed=args.seed)
    reports = Path(args.reports_dir)
    reports.mkdir(parents=True, exist_ok=True)

    last_date = returns.index[-1]
    params = garch_params_table(out["fits"], last_date)
    out["table"].to_csv(reports / "var_es_models.csv", index=False)
    params.to_csv(reports / "garch_params.csv", index=False)
    plot_conditional_vol(out["fits"]["garch_t"], out["portfolio"], reports / "garch_conditional_vol.png")

    pd.options.display.float_format = "{:.4f}".format
    print(f"file: {path}")
    print(f"sample: {returns.index[0].date()} to {last_date.date()}, {len(returns)} daily returns")
    print(f"portfolio Student-t MLE degrees of freedom: {out['t_dof']:.2f}")
    print("\nGARCH(1,1) parameters (omega in percent^2; sigma_next is for the day after the last observation):")
    print(params.to_string(index=False))
    print("\n1-day VaR/ES as a fraction of portfolio value (positive = loss):")
    print(out["table"].to_string(index=False))
    print(f"\nwrote {reports}/var_es_models.csv, garch_params.csv, garch_conditional_vol.png")


if __name__ == "__main__":
    main()
