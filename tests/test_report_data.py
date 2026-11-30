from pathlib import Path

import pandas as pd
import pytest

from market_risk_engine.report_data import (
    REPORT_FILES,
    backtest_row,
    describe_test_result,
    load_reports,
    methods_for_confidence,
)

REPORTS = Path(__file__).resolve().parents[1] / "reports"


def test_load_committed_reports_has_all_tables():
    data = load_reports(REPORTS)
    assert set(data) == set(REPORT_FILES)
    assert {"method", "confidence", "var", "es", "scope"} <= set(data["var_es_models"].columns)
    assert len(data["backtest_summary"]) == 6
    assert "garch_t" in data["exceptions_by_year"].columns


def test_missing_files_are_named_with_a_hint(tmp_path):
    (tmp_path / "var_es_models.csv").write_text("method,confidence,var,es,scope\n")
    with pytest.raises(FileNotFoundError) as err:
        load_reports(tmp_path)
    assert "backtest_summary_w500.csv" in str(err.value)
    assert "market_risk_engine.backtest" in str(err.value)
    assert "var_es_models.csv" not in str(err.value)


def test_methods_for_confidence_converts_to_percent_and_labels():
    models = pd.DataFrame(
        {
            "method": ["historical", "normal", "historical"],
            "confidence": [0.99, 0.99, 0.95],
            "var": [0.02, 0.017, 0.011],
            "es": [0.03, 0.019, 0.017],
            "scope": ["s", "s", "s"],
        }
    )
    out = methods_for_confidence(models, 0.99)
    assert list(out["method"]) == ["Historical", "Normal (variance-covariance)"]
    assert out["var_pct"].tolist() == pytest.approx([2.0, 1.7])
    with pytest.raises(ValueError, match="confidence"):
        methods_for_confidence(models, 0.9)


def test_backtest_row_selects_exactly_one_row_and_matches_known_value():
    summary = load_reports(REPORTS)["backtest_summary"]
    row = backtest_row(summary, "historical", 0.99)
    assert int(row["exceptions"]) == 47 and int(row["n_obs"]) == 4439
    with pytest.raises(ValueError, match="exactly one"):
        backtest_row(summary, "nope", 0.99)


def describe_test_result_wording_and_validation():
    assert describe_test_result(0.049) == "rejects"
    assert describe_test_result(0.05) == "does not reject"
    assert describe_test_result(0.6) == "does not reject"
    assert describe_test_result(0.2, level=0.25) == "rejects"
    with pytest.raises(ValueError):
        describe_test_result(1.2)
