"""Load and summarise the saved report files for the dashboard (no network, no price data needed)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

REPORT_FILES = {
    "descriptive_stats": "descriptive_stats.csv",
    "var_es_models": "var_es_models.csv",
    "garch_params": "garch_params.csv",
    "backtest_summary": "backtest_summary_w500.csv",
    "exceptions_by_year": "backtest_exceptions_by_year_w500.csv",
}

METHOD_LABELS = {
    "historical": "Historical",
    "normal": "Normal (variance-covariance)",
    "monte_carlo_normal": "Monte Carlo, normal",
    "monte_carlo_t": "Monte Carlo, Student-t",
    "garch_normal": "GARCH-normal (next day)",
    "garch_t": "GARCH-t (next day)",
}


def load_reports(directory: str | Path) -> dict[str, pd.DataFrame]:
    """Read every report table; raise FileNotFoundError naming the missing files and the commands that create them."""
    d = Path(directory)
    missing = [name for name in REPORT_FILES.values() if not (d / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"missing report files in {d}: {', '.join(missing)}. Create them with "
            "`uv run python -m market_risk_engine.summary`, `uv run python -m market_risk_engine.compare` and "
            "`uv run python -m market_risk_engine.backtest`."
        )
    out = {}
    for key, name in REPORT_FILES.items():
        frame = pd.read_csv(d / name, index_col=0 if key == "exceptions_by_year" else None)
        if key == "descriptive_stats":
            frame = (
                frame.rename(columns={frame.columns[0]: "asset"}) if frame.columns[0].startswith("Unnamed") else frame
            )
        out[key] = frame
    return out


def methods_for_confidence(models: pd.DataFrame, confidence: float) -> pd.DataFrame:
    """VaR/ES per method at one confidence level, with readable labels, in percent."""
    sub = models[models["confidence"].round(6) == round(confidence, 6)].copy()
    if sub.empty:
        raise ValueError(f"no rows for confidence {confidence}")
    sub["method"] = sub["method"].map(lambda m: METHOD_LABELS.get(m, m))
    sub["var_pct"] = sub["var"] * 100
    sub["es_pct"] = sub["es"] * 100
    return sub[["method", "scope", "var_pct", "es_pct"]].reset_index(drop=True)


def backtest_row(summary: pd.DataFrame, method: str, confidence: float) -> pd.Series:
    sub = summary[(summary["method"] == method) & (summary["confidence"].round(6) == round(confidence, 6))]
    if len(sub) != 1:
        raise ValueError(f"expected exactly one backtest row for {method} at {confidence}, found {len(sub)}")
    return sub.iloc[0]


def describe_test_result(p_value: float, level: float = 0.05) -> str:
    """Plain-language outcome of a hypothesis test at the given level (p-values are NOT adjusted for multiple tests)."""
    if not 0.0 <= p_value <= 1.0:
        raise ValueError("p_value must be between 0 and 1")
    return "rejects" if p_value < level else "does not reject"
