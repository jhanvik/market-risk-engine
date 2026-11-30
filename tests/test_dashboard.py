from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app" / "dashboard.py")


def run_app() -> AppTest:
    return AppTest.from_file(APP, default_timeout=60).run()


def test_dashboard_renders_with_default_selection():
    at = run_app()
    assert not at.exception
    assert at.title[0].value.startswith("Market Risk Engine")
    # default: 99% and historical -> 47 exceptions, 44.4 expected
    assert at.metric[0].value == "47"
    assert at.metric[1].value == "44.4"


def test_dashboard_switches_method_and_confidence():
    at = run_app()
    at.sidebar.selectbox[1].set_value("normal").run()
    assert not at.exception
    assert at.metric[0].value == "83"
    at.sidebar.selectbox[0].set_value(0.95).run()
    assert not at.exception
    assert at.metric[0].value == "196"


def test_dashboard_shows_error_when_reports_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("MRE_REPORTS_DIR", str(tmp_path))
    at = run_app()
    assert not at.exception
    assert len(at.error) == 1
    assert "missing report files" in at.error[0].value


@pytest.mark.parametrize("confidence", [0.95, 0.99])
def test_every_backtest_method_renders(confidence):
    at = run_app()
    at.sidebar.selectbox[0].set_value(confidence).run()
    for m in ("historical", "normal", "garch_t"):
        at.sidebar.selectbox[1].set_value(m).run()
        assert not at.exception, (m, confidence)
