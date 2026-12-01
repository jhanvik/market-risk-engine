# Market Risk Engine

![ci](https://github.com/jhanvik/market-risk-engine/actions/workflows/ci.yml/badge.svg)

One-day Value at Risk (VaR) and Expected Shortfall (ES) for a multi-asset ETF portfolio using historical, normal,
Monte Carlo (normal and Student-t) and GARCH(1,1) methods, with an out-of-sample rolling backtest and the Kupiec and
Christoffersen coverage tests.

This is an educational portfolio project on an **illustrative** portfolio, not investment advice and not a validated
production risk system.

## Main findings

All numbers below are produced by the code in this repo from Yahoo Finance prices downloaded on 2026-11-25.

1. **Returns are strongly fat-tailed.** The portfolio's daily excess kurtosis is about 12.7 (0 for a normal) and
   Jarque-Bera rejects normality. Every individual ETF rejects it too.
2. **A normal model understates tail risk.** In-sample at 99%, normal ES is 1.93% against 3.01% for historical ES.
3. **Out-of-sample, the models fail in different ways** (rolling 500-day window, 4,439 test days from 2009-04-06 to
   2026-11-25; an exception is a day with loss > VaR):

| Method | Confidence | Exceptions (expected) | Kupiec p | Independence p |
|---|---|---|---|---|
| Historical | 95% | 206 (222.0) | 0.27 | < 0.001 |
| Historical | 99% | 47 (44.4) | 0.70 | 0.0001 |
| Normal | 95% | 196 (222.0) | 0.07 | < 0.001 |
| Normal | 99% | 83 (44.4) | < 0.001 | < 0.001 |
| GARCH(1,1)-t | 95% | 276 (222.0) | 0.0003 | 0.15 |
| GARCH(1,1)-t | 99% | 70 (44.4) | 0.0004 | 0.029 |

   * **Normal VaR** has about twice the expected exceptions at 99% and clearly fails Kupiec.
   * **Historical VaR** gets the exception count right but the exceptions cluster (independence test rejects), e.g.
     10 exceptions in 2020. A trailing window is slow to react when volatility jumps.
   * **GARCH-t** reacts to volatility but **produces too many exceptions** at both levels (6.2% at 95%, 1.6% at 99%).
     I have not established why; see Limitations.

![Exceptions at 99%](reports/backtest_exceptions_99_w500.png)

### In-sample comparison (whole sample, 1-day, fraction of portfolio value)

The first four rows describe the whole 2007-2026 sample. The GARCH rows are a **forecast for the day after the last
observation** (2026-11-26), so they reflect current volatility and are not comparable to the in-sample rows.

| Method | VaR 95% | ES 95% | VaR 99% | ES 99% |
|---|---|---|---|---|
| Historical | 1.09% | 1.74% | 2.02% | 3.01% |
| Normal (variance-covariance) | 1.18% | 1.49% | 1.68% | 1.93% |
| Monte Carlo, normal | 1.18% | 1.49% | 1.68% | 1.93% |
| Monte Carlo, Student-t (nu = 2.96) | 0.96% | 1.62% | 1.90% | 3.00% |
| GARCH-normal, next day | 2.04% | 2.57% | 2.91% | 3.34% |
| GARCH-t, next day | 1.98% | 2.74% | 3.18% | 4.02% |

![Returns vs normal](reports/returns_histogram.png)
![GARCH conditional volatility](reports/garch_conditional_vol.png)

## Data

* Ten liquid ETFs (SPY, QQQ, IWM, EFA, EEM, TLT, IEF, LQD, HYG, GLD) with fixed weights in `configs/portfolio.yaml`.
  The portfolio is illustrative.
* Daily adjusted closes from Yahoo Finance through the unofficial `yfinance` package. Check Yahoo's terms before any
  use beyond personal research or education. Prices are **not** stored in this repository; `data/` is git-ignored.
  Adjusted prices can be revised, so re-downloading later may change results slightly.
* HYG starts on 2007-04-11, which sets the common sample start. Returns run from 2007-04-12 to 2026-11-25
  (4,939 daily returns).
* Each download is saved with a metadata file (source, library version, download time, tickers).

## Conventions

* VaR and ES are **positive numbers meaning a loss**, as a fraction of portfolio value, 1-day horizon.
* Portfolio return = weighted sum of asset simple returns with fixed weights (daily rebalancing, no transaction costs).
  Log returns are used for descriptive statistics only.
* Only dates on which every asset has a price are used (no forward-filling).
* Historical VaR is the empirical quantile (linear interpolation); ES is the average loss on days at or beyond it.

## Methods

* **Historical, normal:** empirical quantile; closed form with sample mean and standard deviation.
* **Monte Carlo:** Cholesky factor of the sample covariance turns independent normals into correlated asset returns.
  The Student-t variant divides by a shared chi-square draw (covariance matched), with degrees of freedom fitted to
  the portfolio by maximum likelihood.
* **GARCH(1,1):** constant mean, normal or Student-t errors, estimated with the `arch` package. Next-day VaR/ES use
  the one-step variance forecast and closed-form quantile and ES for the standardised distribution.
* **Backtest:** for each test day the model uses only the previous 500 returns. GARCH parameters are re-estimated every
  5 days; in between, the variance recursion is advanced daily with fixed parameters. Kupiec tests the exception rate;
  Christoffersen tests independence; conditional coverage is their sum.

## Run it

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12.

```bash
uv sync
uv run python -m market_risk_engine.prices     # download and save prices (needs internet)
uv run python -m market_risk_engine.summary    # descriptive statistics, in-sample VaR/ES, histogram
uv run python -m market_risk_engine.compare    # all methods, GARCH parameters and volatility plot
uv run python -m market_risk_engine.backtest   # rolling backtest, tests, exceptions chart
uv run pytest -q                               # 84 tests, no network needed
```

### Dashboard

A Streamlit viewer for the saved reports (methods comparison, backtest results, return statistics,
limitations). It only reads files in `reports/` and never downloads prices.

![Backtest tab: historical VaR at 99%, 47 exceptions vs 44.4 expected](docs/dashboard.png)

```bash
uv run streamlit run app/dashboard.py

# or with Docker
docker build -t market-risk-engine .
docker run --rm -p 127.0.0.1:8501:8501 market-risk-engine
```

Then open http://localhost:8501.

Outputs are written to `reports/`. The day-by-day forecast file is git-ignored.

## Tests

`pytest` covers input validation, textbook normal VaR/ES values, hand-computed historical cases, Monte Carlo against
closed-form results, the t-distribution ES formula against numerical integration, Kupiec against an independent
binomial formulation, Christoffersen against hand-computed transition counts, and a no-look-ahead test (changing
today's and later returns never changes earlier forecasts). The dashboard is tested headlessly with Streamlit's
`AppTest`. Tests that need Yahoo are mocked. CI runs lint, format
check and tests on every push.

## Limitations

* **Illustrative portfolio and data.** Ten ETFs, fixed weights, daily rebalancing, no costs, unofficial data source.
* **The backtest starts in April 2009** because the first 500 days are the estimation window. The 2008 crisis is not in
  the test period, and during 2009-2010 the window still contains it, which makes historical and normal VaR
  conservative early on. March 2020 is in the test period.
* **One window length (500 days) is reported.** Results may differ for other windows.
* **GARCH-t under-forecasts and the cause is not established.** Untested possibilities include a poor fit of the t
  shape to standardised residuals and asymmetry (a symmetric GARCH cannot capture leverage effects).
* **The Student-t degrees of freedom (2.96) are near the lower bound.** A single unconditional fit absorbs volatility
  clustering, so the Monte Carlo t result should not be read as a validated tail model.
* **Monte Carlo and the in-sample table use the full sample** to estimate parameters, so they are descriptive, not
  forecasts. Only the rolling backtest is out-of-sample.
* **Multiple tests, no adjustment.** Six method-confidence pairs and three tests each; a p-value of 0.029 is weak
  evidence. The independence test has low power with few exceptions and only checks first-order dependence.
* **ES is not backtested.** Only VaR exceptions are tested.
* **1-day horizon only.** No multi-day scaling, no liquidity or model-risk adjustments.

## Roadmap

Filtered historical simulation (GARCH volatility with an empirical residual quantile) to address the GARCH
under-forecasting, an ES backtest, and window-length sensitivity.

## Project structure

```
configs/portfolio.yaml        portfolio definition
src/market_risk_engine/
  prices.py                   download, validate and save prices
  returns.py                  returns and portfolio construction
  risk.py                     historical and normal VaR/ES
  simulation.py               Monte Carlo (normal, Student-t)
  garch.py                    GARCH(1,1) fit, next-day VaR/ES
  summary.py, compare.py      descriptive statistics and method comparison
  backtest.py                 rolling backtest, Kupiec, Christoffersen
  report_data.py              loads saved reports for the dashboard
app/dashboard.py              Streamlit viewer
Dockerfile                    container for the dashboard
tests/                        pytest suite
reports/                      generated tables and figures
```

## License

MIT (see `LICENSE`).
