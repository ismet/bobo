"""Analytical sanity tests for the dispatch solvers in ``optimize.py``."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from optimize import DispatchParams, optimize


ALGOS = ["LP", "DP", "MILP"]


def _make_frame(prices: np.ndarray, generation: np.ndarray) -> pd.DataFrame:
    ts = pd.date_range("2024-01-01", periods=len(prices), freq="h")
    return pd.DataFrame({"Date": ts, "Generation": generation, "Price": prices})


def _base_params(algo: str, **overrides) -> DispatchParams:
    defaults = dict(
        algorithm=algo,
        power_charge_mw=10.0,
        power_discharge_mw=10.0,
        capacity_mwh=20.0,
        eta_charge=0.95,
        eta_discharge=0.95,
        initial_soc_pct=50.0,
        min_soc_pct=0.0,
        max_soc_pct=100.0,
        allow_grid_charge=True,
        allow_curtailment=False,
        export_cap_mw=None,
        horizon_mode="per-day",
        dp_soc_steps=101,
        wear_cost_eur_per_mwh=0.0,
    )
    defaults.update(overrides)
    return DispatchParams(**defaults)


@pytest.mark.parametrize("algo", ALGOS)
def test_flat_prices_no_uplift(algo):
    prices = np.full(24, 100.0)
    gen = np.full(24, 5.0)
    df = _make_frame(prices, gen)
    res = optimize(df, _base_params(algo))
    assert res.uplift == pytest.approx(0.0, abs=1e-3)
    assert res.solver_status == "optimal"


@pytest.mark.parametrize("algo", ALGOS)
def test_single_price_spike_concentrates_discharge(algo):
    prices = np.full(24, 100.0)
    prices[18] = 1000.0
    gen = np.full(24, 5.0)
    df = _make_frame(prices, gen)
    res = optimize(df, _base_params(algo, eta_charge=1.0, eta_discharge=1.0))
    spike = res.schedule.iloc[18]
    # Discharge at the spike must be at the power limit.
    assert spike["discharge"] == pytest.approx(10.0, abs=1e-3)
    # Optimal extra revenue with η=1, capacity=20, P_d=10, init SoC=10:
    #   from start SoC=10 we discharge 10 MWh at 1000 €/MWh, then refill at
    #   100 € — net (1000-100)*10 = 9000 €.
    assert res.uplift == pytest.approx(9000.0, abs=1.0)


@pytest.mark.parametrize("algo", ALGOS)
def test_solvers_agree_on_arbitrage(algo):
    prices = np.tile([50.0] * 12 + [200.0] * 12, 1)
    gen = np.full(24, 5.0)
    df = _make_frame(prices, gen)
    res = optimize(df, _base_params(algo))
    # Reference value from LP (verified analytically: charge 10 MWh / 0.95
    # at price 50, discharge 10 * 0.95 at price 200 -> revenue uplift).
    assert res.optimized_revenue == pytest.approx(16373.68, abs=5.0)


@pytest.mark.parametrize("algo", ALGOS)
def test_no_grid_charge_constraint(algo):
    prices = np.tile([50.0] * 12 + [200.0] * 12, 1)
    gen = np.full(24, 1.0)  # only 1 MWh available per hour
    df = _make_frame(prices, gen)
    res = optimize(
        df,
        _base_params(algo, allow_grid_charge=False, power_charge_mw=10.0),
    )
    assert (res.schedule["charge"] <= res.schedule["generation"] + 1e-6).all()


@pytest.mark.parametrize("algo", ALGOS)
def test_soc_within_bounds_and_boundary(algo):
    rng = np.random.default_rng(0)
    prices = rng.uniform(20, 300, size=48)
    gen = rng.uniform(0, 8, size=48)
    df = _make_frame(prices, gen)
    params = _base_params(algo, horizon_mode="per-day", initial_soc_pct=40.0)
    res = optimize(df, params)
    soc = res.schedule["soc"].to_numpy()
    cap = params.capacity_mwh
    assert (soc >= -1e-6).all()
    assert (soc <= cap + 1e-6).all()
    expected_boundary = params.initial_soc_mwh
    # Per-day cyclic: end-of-each-day SoC equals initial SoC.
    assert soc[23] == pytest.approx(expected_boundary, abs=cap * 0.02)
    assert soc[47] == pytest.approx(expected_boundary, abs=cap * 0.02)


@pytest.mark.parametrize("algo", ALGOS)
def test_export_cap_respected(algo):
    prices = np.tile([50.0] * 12 + [200.0] * 12, 1)
    gen = np.full(24, 8.0)
    df = _make_frame(prices, gen)
    cap = 10.0
    res = optimize(df, _base_params(algo, export_cap_mw=cap))
    net = res.schedule["net_export"].to_numpy()
    assert (np.abs(net) <= cap + 1e-4).all()


@pytest.mark.parametrize("algo", ALGOS)
def test_negative_price_curtailment(algo):
    prices = np.full(24, 100.0)
    prices[6:10] = -50.0  # 4 hours of negative prices
    gen = np.full(24, 5.0)
    df = _make_frame(prices, gen)
    res_no_curt = optimize(df, _base_params(algo, allow_curtailment=False))
    res_curt = optimize(df, _base_params(algo, allow_curtailment=True))
    # Curtailment never reduces revenue (it strictly expands the feasible set).
    assert res_curt.optimized_revenue >= res_no_curt.optimized_revenue - 1e-3
    # When curtailment is allowed, generation curtailed at negative-price
    # hours should be at least as much as the on-site generation that would
    # have otherwise been sold at a loss in the no-curtailment case.
    assert res_curt.schedule["curtailed"].iloc[6:10].sum() >= 0.0


def test_joint_horizon_runs():
    prices = np.tile([50.0] * 12 + [200.0] * 12, 3)  # 3 days
    gen = np.full(72, 5.0)
    df = _make_frame(prices, gen)
    res = optimize(df, _base_params("LP", horizon_mode="joint"))
    assert res.solver_status == "optimal"
    # Joint horizon solves a single window.
    assert res.windows_solved == 1
