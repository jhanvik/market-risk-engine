import numpy as np
import pandas as pd

from market_risk_engine.compare import IN_SAMPLE, NEXT_DAY, build_comparison, garch_params_table


def make_returns(n=1500, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cov = np.array([[1.0, 0.5, 0.2], [0.5, 1.2, 0.1], [0.2, 0.1, 0.8]]) * 1e-4
    data = rng.multivariate_normal([3e-4, 2e-4, 1e-4], cov, n)
    return pd.DataFrame(data, columns=list("abc"), index=pd.bdate_range("2010-01-04", periods=n))


def test_comparison_table_shape_and_ordering():
    w = {"a": 0.5, "b": 0.3, "c": 0.2}
    out = build_comparison(make_returns(), w, n_sims=50_000)
    t = out["table"]
    assert set(t["method"]) == {
        "historical",
        "normal",
        "monte_carlo_normal",
        "monte_carlo_t",
        "garch_normal",
        "garch_t",
    }
    assert len(t) == 12
    assert set(t.loc[t["method"].str.startswith("garch"), "scope"]) == {NEXT_DAY}
    assert set(t.loc[~t["method"].str.startswith("garch"), "scope"]) == {IN_SAMPLE}
    assert (t["es"] >= t["var"]).all()
    for method, grp in t.groupby("method"):
        v = grp.sort_values("confidence")["var"].to_numpy()
        assert v[0] < v[1], method
    assert out["t_dof"] > 2


def test_monte_carlo_normal_close_to_parametric_normal_on_normal_data():
    w = {"a": 0.5, "b": 0.3, "c": 0.2}
    t = build_comparison(make_returns(), w, n_sims=400_000)["table"]
    row = lambda m: t[(t["method"] == m) & (t["confidence"] == 0.99)].iloc[0]  # noqa: E731
    assert abs(row("monte_carlo_normal")["var"] - row("normal")["var"]) / row("normal")["var"] < 0.03
    assert abs(row("monte_carlo_normal")["es"] - row("normal")["es"]) / row("normal")["es"] < 0.03


def test_garch_params_table_columns():
    w = {"a": 0.5, "b": 0.3, "c": 0.2}
    r = make_returns()
    out = build_comparison(r, w, n_sims=10_000)
    p = garch_params_table(out["fits"], r.index[-1])
    assert list(p["model"]) == ["garch_normal", "garch_t"]
    assert (p["persistence"] < 1.0).all()
    assert p["last_observation"].iloc[0] == r.index[-1].date().isoformat()
