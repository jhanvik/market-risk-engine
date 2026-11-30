import pandas as pd
import pytest

from market_risk_engine.prices import (
    download_prices,
    extract_prices,
    load_portfolio,
    load_prices,
    save_raw,
    validate_prices,
)

IDX = pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06"])


def _raw(adj: bool = False) -> pd.DataFrame:
    data = {("Close", "A"): [10.0, 11.0, 12.0], ("Close", "B"): [20.0, 21.0, 22.0]}
    if adj:
        data[("Adj Close", "A")] = [1.0, 2.0, 3.0]
        data[("Adj Close", "B")] = [4.0, 5.0, 6.0]
    return pd.DataFrame(data, index=IDX)


def test_extract_prefers_adj_close_when_present():
    assert extract_prices(_raw(adj=True))["A"].tolist() == [1.0, 2.0, 3.0]


def test_extract_uses_close_otherwise():
    assert extract_prices(_raw())["A"].tolist() == [10.0, 11.0, 12.0]


def test_extract_rejects_flat_or_empty_frames():
    with pytest.raises(ValueError):
        extract_prices(pd.DataFrame({"Close": [1.0]}, index=IDX[:1]))
    with pytest.raises(ValueError):
        extract_prices(pd.DataFrame())


def test_validate_reports_first_valid_date_and_gaps():
    prices = pd.DataFrame({"A": [None, 5.0, None], "B": [1.0, 2.0, 3.0]}, index=IDX)
    report = validate_prices(prices, ["A", "B"])
    assert report.loc["A", "first_valid"] == IDX[1].date()
    assert report.loc["A", "nan_after_first"] == 1
    assert report.loc["B", "n_valid"] == 3


def test_validate_rejects_missing_ticker():
    with pytest.raises(ValueError, match="missing"):
        validate_prices(pd.DataFrame({"A": [1.0, 2.0, 3.0]}, index=IDX), ["A", "B"])


def test_validate_rejects_non_positive_and_empty_series():
    with pytest.raises(ValueError, match="non-positive"):
        validate_prices(pd.DataFrame({"A": [1.0, 0.0, 3.0]}, index=IDX), ["A"])
    with pytest.raises(ValueError, match="no valid"):
        validate_prices(pd.DataFrame({"A": [None, None, None]}, index=IDX), ["A"])


def test_validate_rejects_duplicate_dates():
    dup = pd.DataFrame({"A": [1.0, 2.0]}, index=pd.to_datetime(["2020-01-02", "2020-01-02"]))
    with pytest.raises(ValueError, match="duplicate"):
        validate_prices(dup, ["A"])


def test_load_portfolio_accepts_valid_and_rejects_bad_weights(tmp_path):
    good = tmp_path / "good.yaml"
    good.write_text("weights:\n  A: 0.6\n  B: 0.4\n")
    assert load_portfolio(good)["weights"] == {"A": 0.6, "B": 0.4}
    for text in ("weights:\n  A: 0.6\n  B: 0.3\n", "weights:\n  A: 1.5\n  B: -0.5\n", "name: x\n"):
        bad = tmp_path / "bad.yaml"
        bad.write_text(text)
        with pytest.raises(ValueError):
            load_portfolio(bad)
    bad.write_text("weights:\n  A: high\n  B: 0.4\n")
    with pytest.raises(TypeError):
        load_portfolio(bad)


def test_saved_prices_round_trip(tmp_path):
    prices = extract_prices(_raw())
    path = save_raw(prices, ["A", "B"], "2020-01-01", tmp_path)
    assert path.name == "prices_2020-01-06.csv"
    assert (tmp_path / "prices_2020-01-06.meta.json").exists()
    loaded = load_prices(path)
    pd.testing.assert_frame_equal(loaded, prices, check_freq=False, check_names=False)


def test_download_is_sequential_and_adjusted(monkeypatch):
    import yfinance

    calls = {}

    def fake_download(tickers, **kwargs):
        calls.update(kwargs)
        calls["tickers"] = tickers
        return _raw()

    monkeypatch.setattr(yfinance, "download", fake_download)
    prices = download_prices(["A", "B"], "2020-01-01")
    assert calls["threads"] is False
    assert calls["auto_adjust"] is True
    assert calls["tickers"] == ["A", "B"]
    assert list(prices.columns) == ["A", "B"]
