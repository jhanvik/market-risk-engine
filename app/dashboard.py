"""Streamlit viewer for the saved market-risk reports. It reads only files in reports/ and never downloads data.

Run: uv run streamlit run app/dashboard.py
"""

from __future__ import annotations

import os
from pathlib import Path

import streamlit as st

from market_risk_engine.report_data import (
    METHOD_LABELS,
    backtest_row,
    describe_test_result,
    load_reports,
    methods_for_confidence,
)

ROOT = Path(__file__).resolve().parents[1]
REPORTS = Path(os.environ.get("MRE_REPORTS_DIR", ROOT / "reports"))

st.set_page_config(page_title="Market Risk Engine", layout="wide")
st.title("Market Risk Engine: VaR / ES methods and backtest")
st.caption(
    "Illustrative 10-ETF portfolio, 1-day horizon, prices from Yahoo Finance (unofficial) downloaded 2026-11-25. "
    "Educational project, not investment advice."
)

try:
    data = load_reports(REPORTS)
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

confidence = st.sidebar.selectbox("Confidence level", [0.99, 0.95], format_func=lambda c: f"{c:.0%}")
backtest_methods = ["historical", "normal", "garch_t"]
method = st.sidebar.selectbox("Backtest method", backtest_methods, format_func=lambda m: METHOD_LABELS[m])

tab_methods, tab_backtest, tab_data, tab_limits = st.tabs(["Methods", "Backtest", "Return statistics", "Limitations"])

with tab_methods:
    st.subheader(f"1-day VaR and ES at {confidence:.0%} (percent of portfolio value)")
    table = methods_for_confidence(data["var_es_models"], confidence).rename(
        columns={"var_pct": "VaR %", "es_pct": "ES %"}
    )
    st.dataframe(
        table,
        hide_index=True,
        column_config={
            "VaR %": st.column_config.NumberColumn(format="%.2f"),
            "ES %": st.column_config.NumberColumn(format="%.2f"),
        },
    )
    # Grouped (not stacked) bars: stacking would add VaR and ES together, which has no meaning.
    short = {
        METHOD_LABELS["historical"]: "Historical",
        METHOD_LABELS["normal"]: "Normal",
        METHOD_LABELS["monte_carlo_normal"]: "MC normal",
        METHOD_LABELS["monte_carlo_t"]: "MC Student-t",
        METHOD_LABELS["garch_normal"]: "GARCH-normal*",
        METHOD_LABELS["garch_t"]: "GARCH-t*",
    }
    chart = table.set_index("method")[["VaR %", "ES %"]]
    chart.index = [short.get(m, m) for m in chart.index]
    st.bar_chart(chart, stack=False, horizontal=True)
    st.caption("* next-day forecast; the other methods describe the whole sample.")
    st.info(
        "In-sample rows describe the whole 2007-2026 sample. GARCH rows are a forecast for the day after the last "
        "observation and reflect current volatility, so they are not comparable to the in-sample rows."
    )

with tab_backtest:
    row = backtest_row(data["backtest_summary"], method, confidence)
    st.subheader(f"{METHOD_LABELS[method]}: rolling 500-day backtest at {confidence:.0%}")
    c1, c2, c3 = st.columns(3)
    c1.metric(
        "Exceptions",
        int(row["exceptions"]),
        delta=f"{row['exceptions'] - row['expected']:+.1f} vs expected",
        delta_color="off",
    )
    c2.metric("Expected", f"{row['expected']:.1f}")
    c3.metric("Exception rate", f"{row['rate']:.2%}")
    st.write(
        f"Over {int(row['n_obs'])} test days, the Kupiec test {describe_test_result(row['kupiec_p'])} the correct exception "
        f"rate (p = {row['kupiec_p']:.4f}), and the Christoffersen independence test "
        f"{describe_test_result(row['indep_p'])} independence (p = {row['indep_p']:.4f}) at the 5% level."
    )
    st.caption("p-values are not adjusted for the several methods and tests shown; treat borderline values with care.")
    if confidence == 0.99:
        years = data["exceptions_by_year"]
        st.markdown("**Exceptions per calendar year at 99%**")
        st.bar_chart(years[[method]])
        chart = REPORTS / "backtest_exceptions_99_w500.png"
        if chart.is_file():
            st.image(str(chart), caption="Exceptions at 99%: historical, normal, GARCH-t")
    else:
        st.caption("The per-year table and chart are produced for the 99% level only.")

with tab_data:
    st.subheader("Descriptive statistics (daily log returns)")
    st.dataframe(
        data["descriptive_stats"],
        hide_index=True,
        column_config={"jarque_bera_p": st.column_config.NumberColumn("jarque_bera_p", format="%.1e")},
    )
    hist = REPORTS / "returns_histogram.png"
    if hist.is_file():
        st.image(str(hist))
    st.subheader("GARCH(1,1) parameters")
    st.dataframe(data["garch_params"], hide_index=True)
    vol = REPORTS / "garch_conditional_vol.png"
    if vol.is_file():
        st.image(str(vol))

with tab_limits:
    st.markdown(
        "* Illustrative portfolio, fixed weights with daily rebalancing, no costs, unofficial data source.\n"
        "* The backtest starts in April 2009 (first 500 days are the estimation window); the 2008 crisis is not in the "
        "test period.\n"
        "* One window length (500 days) is reported.\n"
        "* GARCH-t under-forecasts and the cause is not established.\n"
        "* Monte Carlo and the in-sample table use the full sample, so they are descriptive, not forecasts.\n"
        "* ES is not backtested; the tests cover VaR exceptions only."
    )
