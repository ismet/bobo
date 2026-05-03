"""Battery dispatch optimization for a co-located battery + power plant.

Given hourly day-ahead market clearing prices and hourly plant generation,
schedule battery charge/discharge to maximise day-ahead revenue, subject to
battery sizing, efficiency, SoC bounds, optional grid-export caps and an
optional ban on grid-import (charge-from-grid) and/or generation curtailment.

Three solvers are exposed via :func:`optimize`:

* ``"LP"``    — :func:`scipy.optimize.linprog` continuous LP.
* ``"DP"``    — pure NumPy backward dynamic programming on a discretised SoC.
* ``"MILP"``  — :mod:`pulp` mixed-integer LP enforcing no-simultaneous
  charge/discharge plus optional cycle and degradation costs.

All three accept the same :class:`DispatchParams` and return the same
:class:`DispatchResult`, so the UI can swap solvers transparently.

Sign convention. Per hour ``t``:

    net_export[t] = g[t] - curt[t] - c[t] + d[t]
    revenue[t]    = price[t] * net_export[t]

i.e. a positive ``c[t]`` (charge) reduces net export regardless of source.
The grid-charging toggle only changes the constraint
``c[t] <= g[t] - curt[t]`` when grid charging is disabled.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Iterable, Literal

import numpy as np
import pandas as pd

Algorithm = Literal["LP", "DP", "MILP"]
HorizonMode = Literal["per-day", "joint"]


@dataclass(frozen=True)
class DispatchParams:
    """User-facing battery + horizon parameters."""

    algorithm: Algorithm = "LP"
    # Battery sizing
    power_charge_mw: float = 10.0
    power_discharge_mw: float = 10.0
    capacity_mwh: float = 40.0
    eta_charge: float = 0.95
    eta_discharge: float = 0.95
    # Boundary SoC (% of capacity) — used for both initial and end-of-window.
    initial_soc_pct: float = 50.0
    # Operating SoC bounds (% of capacity).
    min_soc_pct: float = 0.0
    max_soc_pct: float = 100.0
    # Operating switches
    allow_grid_charge: bool = False
    allow_curtailment: bool = True
    # Optional grid-connection cap, applied symmetrically to net flow (MW).
    export_cap_mw: float | None = None
    # Horizon
    horizon_mode: HorizonMode = "per-day"
    # DP-only: state-grid resolution.
    dp_soc_steps: int = 101
    # MILP-only: optional cycle limit (full cycles per window).
    milp_max_cycles: float | None = None
    # Degradation (wear + calendar fade)
    wear_cost_eur_per_mwh: float = 10.0
    year1_fade_pct: float = 2.5
    long_term_fade_pct_per_yr: float = 1.5
    eol_retention_pct: float = 80.0
    # Cost & financing (UI-only)
    unit_capex_eur_per_kwh: float = 180.0
    fixed_opex_eur_per_mw_yr: float = 12000.0
    interest_rate_pct: float = 16.0
    project_lifetime_years: int = 20

    @property
    def degradation_cost_per_mwh(self) -> float:
        """Blended degradation penalty per MWh discharged (wear + amortized calendar)."""
        wear = self.wear_cost_eur_per_mwh
        total_fade_pct = min(
            self.year1_fade_pct
            + self.long_term_fade_pct_per_yr * (self.project_lifetime_years - 1),
            100.0 - self.eol_retention_pct,
        )
        lost_capacity_mwh = self.capacity_mwh * (total_fade_pct / 100.0)
        value_lost = lost_capacity_mwh * 1000.0 * self.unit_capex_eur_per_kwh
        expected_throughput = self.capacity_mwh * 365.0 * self.project_lifetime_years
        if expected_throughput <= 0:
            return wear
        calendar_cost = value_lost / expected_throughput
        return wear + calendar_cost

    @property
    def initial_soc_mwh(self) -> float:
        return self.capacity_mwh * (self.initial_soc_pct / 100.0)

    @property
    def min_soc_mwh(self) -> float:
        return self.capacity_mwh * (self.min_soc_pct / 100.0)

    @property
    def max_soc_mwh(self) -> float:
        return self.capacity_mwh * (self.max_soc_pct / 100.0)


@dataclass
class DispatchResult:
    """Aggregated solver output ready for the UI."""

    schedule: pd.DataFrame  # columns: timestamp, price, generation, charge,
    #                                  discharge, soc, net_export, revenue
    baseline_revenue: float
    optimized_revenue: float
    solve_seconds: float
    solver_status: str
    windows_solved: int = 0
    windows_failed: int = 0
    notes: list[str] = field(default_factory=list)

    @property
    def uplift(self) -> float:
        return self.optimized_revenue - self.baseline_revenue

    @property
    def uplift_pct(self) -> float:
        if self.baseline_revenue == 0:
            return float("nan")
        return 100.0 * self.uplift / self.baseline_revenue


# ---------------------------------------------------------------------------
# Window splitting
# ---------------------------------------------------------------------------
def _iter_windows(
    df: pd.DataFrame, mode: HorizonMode
) -> Iterable[tuple[pd.Timestamp | None, pd.DataFrame]]:
    """Yield ``(label, sub_df)`` pairs for each optimisation window.

    ``label`` is ``None`` for the joint horizon, or the calendar date for
    per-day mode. Frames are returned in chronological order.
    """
    if mode == "joint":
        yield None, df
        return
    # per-day: group by calendar date of the timestamp column.
    days = df["timestamp"].dt.normalize()
    for day, idx in df.groupby(days, sort=True).groups.items():
        yield day, df.loc[idx].sort_values("timestamp").reset_index(drop=True)


def _prepare_input(df_merged: pd.DataFrame) -> pd.DataFrame:
    """Drop hours with missing price or generation; return a clean frame.

    Expects columns ``Date / Generation / Price`` as produced in ``app.py``.
    """
    df = df_merged.rename(
        columns={"Date": "timestamp", "Generation": "generation", "Price": "price"}
    )[["timestamp", "generation", "price"]].copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["generation"] = pd.to_numeric(df["generation"], errors="coerce")
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    before = len(df)
    df = df.dropna(subset=["price", "generation"]).reset_index(drop=True)
    df.attrs["dropped_rows"] = before - len(df)
    df.attrs["total_rows"] = before
    return df


def _baseline_revenue(df: pd.DataFrame) -> float:
    """Revenue with no battery and no curtailment: sum(price * generation)."""
    return float((df["price"] * df["generation"]).sum())



# ---------------------------------------------------------------------------
# LP solver — scipy.optimize.linprog
# ---------------------------------------------------------------------------
def _solve_window_lp(
    prices: np.ndarray, generation: np.ndarray, params: DispatchParams
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
    """Continuous LP for a single window. Returns (c, d, curt, soc, status)."""
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix, lil_matrix

    n = len(prices)
    if n == 0:
        empty = np.zeros(0)
        return empty, empty, empty, empty, "empty"

    soc_init = params.initial_soc_mwh
    min_soc = params.min_soc_mwh
    max_soc = params.max_soc_mwh
    if not (min_soc - 1e-9 <= soc_init <= max_soc + 1e-9):
        nan = np.full(n, np.nan)
        return nan, nan, nan, nan, "infeasible: initial SoC outside min/max bounds"

    # Variable layout: x = [c (n), d (n), curt (n), soc (n)]
    nv = 4 * n
    c_idx = slice(0, n)
    d_idx = slice(n, 2 * n)
    k_idx = slice(2 * n, 3 * n)  # curtailment
    s_idx = slice(3 * n, 4 * n)

    # Objective: minimise -revenue + degradation. Constants drop, so coefficients are:
    #   c: +price,  d: -price + deg,  curt: +price,  soc: 0
    deg = params.degradation_cost_per_mwh
    obj = np.zeros(nv)
    obj[c_idx] = prices
    obj[d_idx] = -prices + deg
    obj[k_idx] = prices

    # Bounds.
    bounds: list[tuple[float, float]] = [(0.0, 0.0)] * nv
    for t in range(n):
        bounds[t] = (0.0, params.power_charge_mw)
        bounds[n + t] = (0.0, params.power_discharge_mw)
        if params.allow_curtailment:
            bounds[2 * n + t] = (0.0, max(0.0, float(generation[t])))
        else:
            bounds[2 * n + t] = (0.0, 0.0)
        bounds[3 * n + t] = (min_soc, max_soc)

    # Equality constraints: energy balance + end-of-window SoC.
    eq_rows = lil_matrix((n + 1, nv))
    eq_rhs = np.zeros(n + 1)
    inv_eta_d = 1.0 / params.eta_discharge
    for t in range(n):
        # soc[t] - eta_c * c[t] + d[t]/eta_d - soc[t-1] = 0   (soc[-1] = init)
        eq_rows[t, 3 * n + t] = 1.0
        eq_rows[t, t] = -params.eta_charge
        eq_rows[t, n + t] = inv_eta_d
        if t == 0:
            eq_rhs[t] = soc_init
        else:
            eq_rows[t, 3 * n + t - 1] = -1.0
    # End-of-window SoC = initial SoC.
    eq_rows[n, 3 * n + (n - 1)] = 1.0
    eq_rhs[n] = soc_init

    # Inequality constraints.
    ineq_rows: list[np.ndarray] = []
    ineq_rhs: list[float] = []

    # Grid-charge ban: c[t] + curt[t] <= g[t]
    if not params.allow_grid_charge:
        for t in range(n):
            row = np.zeros(nv)
            row[t] = 1.0
            row[2 * n + t] = 1.0
            ineq_rows.append(row)
            ineq_rhs.append(float(generation[t]))

    # Export cap (symmetric on net = g - curt - c + d).
    cap = params.export_cap_mw
    if cap is not None:
        for t in range(n):
            # net <= cap  ->  -curt - c + d <= cap - g
            row_pos = np.zeros(nv)
            row_pos[t] = -1.0
            row_pos[n + t] = 1.0
            row_pos[2 * n + t] = -1.0
            ineq_rows.append(row_pos)
            ineq_rhs.append(cap - float(generation[t]))
            # net >= -cap  ->  curt + c - d <= cap + g
            row_neg = np.zeros(nv)
            row_neg[t] = 1.0
            row_neg[n + t] = -1.0
            row_neg[2 * n + t] = 1.0
            ineq_rows.append(row_neg)
            ineq_rhs.append(cap + float(generation[t]))

    A_ub = np.array(ineq_rows) if ineq_rows else None
    b_ub = np.array(ineq_rhs) if ineq_rhs else None
    A_eq = csr_matrix(eq_rows)

    res = linprog(
        obj,
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=A_eq,
        b_eq=eq_rhs,
        bounds=bounds,
        method="highs",
    )
    if not res.success:
        nan = np.full(n, np.nan)
        return nan, nan, nan, nan, f"infeasible: {res.message}"
    x = res.x
    return x[c_idx], x[d_idx], x[k_idx], x[s_idx], "optimal"



# ---------------------------------------------------------------------------
# MILP solver — PuLP + CBC
# ---------------------------------------------------------------------------
def _solve_window_milp(
    prices: np.ndarray, generation: np.ndarray, params: DispatchParams
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
    """MILP with a binary per hour banning simultaneous charge/discharge."""
    import pulp

    n = len(prices)
    if n == 0:
        empty = np.zeros(0)
        return empty, empty, empty, empty, "empty"

    soc_init = params.initial_soc_mwh
    min_soc = params.min_soc_mwh
    max_soc = params.max_soc_mwh
    if not (min_soc - 1e-9 <= soc_init <= max_soc + 1e-9):
        nan = np.full(n, np.nan)
        return nan, nan, nan, nan, "infeasible: initial SoC outside min/max bounds"

    prob = pulp.LpProblem("battery_dispatch", pulp.LpMaximize)
    P_c = params.power_charge_mw
    P_d = params.power_discharge_mw

    c = [pulp.LpVariable(f"c_{t}", lowBound=0, upBound=P_c) for t in range(n)]
    d = [pulp.LpVariable(f"d_{t}", lowBound=0, upBound=P_d) for t in range(n)]
    curt_ub = [
        max(0.0, float(generation[t])) if params.allow_curtailment else 0.0
        for t in range(n)
    ]
    k = [pulp.LpVariable(f"k_{t}", lowBound=0, upBound=curt_ub[t]) for t in range(n)]
    s = [pulp.LpVariable(f"s_{t}", lowBound=min_soc, upBound=max_soc) for t in range(n)]
    b = [pulp.LpVariable(f"b_{t}", cat=pulp.LpBinary) for t in range(n)]

    # Objective: revenue - degradation; constants (sum p*g) included for
    # readability of the reported objective value.
    deg = params.degradation_cost_per_mwh
    prob += pulp.lpSum(
        prices[t] * (generation[t] - k[t] - c[t] + d[t]) - deg * d[t]
        for t in range(n)
    )

    # Energy balance.
    for t in range(n):
        prev = soc_init if t == 0 else s[t - 1]
        prob += s[t] == prev + params.eta_charge * c[t] - d[t] / params.eta_discharge
    # End-of-window SoC.
    prob += s[n - 1] == soc_init
    # No simultaneous charge/discharge.
    for t in range(n):
        prob += c[t] <= P_c * b[t]
        prob += d[t] <= P_d * (1 - b[t])
    # Grid-charge ban.
    if not params.allow_grid_charge:
        for t in range(n):
            prob += c[t] + k[t] <= float(generation[t])
    # Export cap (symmetric).
    if params.export_cap_mw is not None:
        cap = params.export_cap_mw
        for t in range(n):
            prob += generation[t] - k[t] - c[t] + d[t] <= cap
            prob += generation[t] - k[t] - c[t] + d[t] >= -cap
    # Cycle limit (throughput in MWh out of the battery).
    if params.milp_max_cycles is not None:
        prob += pulp.lpSum(d[t] for t in range(n)) <= params.milp_max_cycles * params.capacity_mwh

    solver = pulp.PULP_CBC_CMD(msg=False)
    status = prob.solve(solver)
    status_name = pulp.LpStatus[status]
    if status_name != "Optimal":
        nan = np.full(n, np.nan)
        return nan, nan, nan, nan, f"milp: {status_name}"
    return (
        np.array([c[t].value() or 0.0 for t in range(n)]),
        np.array([d[t].value() or 0.0 for t in range(n)]),
        np.array([k[t].value() or 0.0 for t in range(n)]),
        np.array([s[t].value() or 0.0 for t in range(n)]),
        "optimal",
    )



# ---------------------------------------------------------------------------
# DP solver — backward induction on a discretised SoC grid
# ---------------------------------------------------------------------------
def _solve_window_dp(
    prices: np.ndarray, generation: np.ndarray, params: DispatchParams
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
    """Discretise SoC into ``params.dp_soc_steps`` levels and solve via DP.

    For each hour ``t`` and every pair (start SoC level ``i``, end SoC level
    ``j``) the implied charge/discharge is computed analytically; curtailment
    is chosen to maximise hourly revenue given the resulting net export.
    """
    n = len(prices)
    if n == 0:
        empty = np.zeros(0)
        return empty, empty, empty, empty, "empty"

    soc_init = params.initial_soc_mwh
    min_soc = params.min_soc_mwh
    max_soc = params.max_soc_mwh
    if not (min_soc - 1e-9 <= soc_init <= max_soc + 1e-9):
        nan = np.full(n, np.nan)
        return nan, nan, nan, nan, "dp: infeasible: initial SoC outside min/max bounds"

    K = max(2, int(params.dp_soc_steps))
    if max_soc > min_soc:
        soc_levels = np.linspace(min_soc, max_soc, K)
        init_idx = int(round((soc_init - min_soc) / (max_soc - min_soc) * (K - 1)))
    else:
        soc_levels = np.full(K, min_soc)
        init_idx = 0
    init_idx = min(max(init_idx, 0), K - 1)

    # Precompute per-transition charge/discharge (independent of t).
    delta = soc_levels[None, :] - soc_levels[:, None]  # delta[i, j]
    c_mat = np.where(delta > 0, delta / params.eta_charge, 0.0)
    d_mat = np.where(delta < 0, -delta * params.eta_discharge, 0.0)
    feas_power = (c_mat <= params.power_charge_mw + 1e-9) & (
        d_mat <= params.power_discharge_mw + 1e-9
    )

    NEG_INF = -1e18
    V_next = np.full(K, NEG_INF)
    V_next[init_idx] = 0.0
    policy = np.full((n, K), -1, dtype=np.int32)

    for t in range(n - 1, -1, -1):
        g_t = float(generation[t])
        p_t = float(prices[t])

        # Curtailment is chosen per (i, j). With curt allowed and price >= 0
        # the optimum is curt = 0; with price < 0 push curt to its upper bound.
        if params.allow_curtailment:
            if p_t >= 0:
                curt = np.zeros_like(c_mat)
            else:
                if params.allow_grid_charge:
                    curt = np.full_like(c_mat, max(0.0, g_t))
                else:
                    curt = np.clip(g_t - c_mat, 0.0, max(0.0, g_t))
        else:
            curt = np.zeros_like(c_mat)

        net = g_t - curt - c_mat + d_mat

        feasible = feas_power.copy()
        if not params.allow_grid_charge:
            feasible &= (c_mat + curt) <= g_t + 1e-9
        if params.export_cap_mw is not None:
            feasible &= np.abs(net) <= params.export_cap_mw + 1e-9

        reward = np.where(feasible, p_t * net - params.degradation_cost_per_mwh * d_mat, NEG_INF)
        # candidate[i, j] = reward[i, j] + V_next[j]
        candidate = reward + V_next[None, :]
        best_j = np.argmax(candidate, axis=1)
        V_curr = candidate[np.arange(K), best_j]
        # Mark unreachable rows (no feasible j) explicitly.
        V_curr = np.where(np.isfinite(V_curr) & (V_curr > NEG_INF / 2), V_curr, NEG_INF)
        policy[t] = best_j
        V_next = V_curr

    if V_next[init_idx] <= NEG_INF / 2:
        nan = np.full(n, np.nan)
        return nan, nan, nan, nan, "dp: infeasible"

    # Forward reconstruction.
    c_out = np.zeros(n)
    d_out = np.zeros(n)
    k_out = np.zeros(n)
    s_out = np.zeros(n)
    i = init_idx
    for t in range(n):
        j = int(policy[t, i])
        c_out[t] = c_mat[i, j]
        d_out[t] = d_mat[i, j]
        g_t = float(generation[t])
        p_t = float(prices[t])
        if params.allow_curtailment and p_t < 0:
            if params.allow_grid_charge:
                k_out[t] = max(0.0, g_t)
            else:
                k_out[t] = float(np.clip(g_t - c_out[t], 0.0, max(0.0, g_t)))
        else:
            k_out[t] = 0.0
        s_out[t] = soc_levels[j]
        i = j
    return c_out, d_out, k_out, s_out, "optimal"



# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
_SOLVERS = {
    "LP": _solve_window_lp,
    "DP": _solve_window_dp,
    "MILP": _solve_window_milp,
}


def optimize(df_merged: pd.DataFrame, params: DispatchParams) -> DispatchResult:
    """Solve dispatch over the merged price/generation frame.

    ``df_merged`` is the same shape produced in ``app.py``: columns
    ``Date / Generation / Price``. Returns a :class:`DispatchResult` whose
    ``schedule`` aligns one row per input hour (after dropping rows with
    missing price or generation).
    """
    if params.algorithm not in _SOLVERS:
        raise ValueError(f"Unknown algorithm: {params.algorithm}")
    solver = _SOLVERS[params.algorithm]

    df = _prepare_input(df_merged)
    notes: list[str] = []
    dropped = int(df.attrs.get("dropped_rows", 0))
    if dropped:
        notes.append(
            f"Dropped {dropped} hour(s) with missing price or generation."
        )
    if df.empty:
        return DispatchResult(
            schedule=pd.DataFrame(
                columns=[
                    "timestamp", "price", "generation", "charge",
                    "discharge", "soc", "net_export", "revenue",
                ]
            ),
            baseline_revenue=0.0,
            optimized_revenue=0.0,
            solve_seconds=0.0,
            solver_status="empty",
            notes=notes,
        )

    pieces: list[pd.DataFrame] = []
    statuses: list[str] = []
    failed = 0
    succeeded = 0
    t_start = time.perf_counter()
    for _label, sub in _iter_windows(df, params.horizon_mode):
        prices = sub["price"].to_numpy(dtype=float)
        gen = sub["generation"].to_numpy(dtype=float)
        c, d, k, s, status = solver(prices, gen, params)
        statuses.append(status)
        if status != "optimal":
            failed += 1
            # Fallback: zero-dispatch for this window so downstream maths work.
            c = np.zeros_like(prices)
            d = np.zeros_like(prices)
            k = np.zeros_like(prices)
            s = np.full_like(prices, params.initial_soc_mwh)
        else:
            succeeded += 1
        net_export = gen - k - c + d
        revenue = prices * net_export
        pieces.append(
            pd.DataFrame(
                {
                    "timestamp": sub["timestamp"].to_numpy(),
                    "price": prices,
                    "generation": gen,
                    "charge": c,
                    "discharge": d,
                    "curtailed": k,
                    "soc": s,
                    "net_export": net_export,
                    "revenue": revenue,
                }
            )
        )
    solve_seconds = time.perf_counter() - t_start
    schedule = (
        pd.concat(pieces, ignore_index=True)
        if pieces
        else pd.DataFrame()
    )

    if failed:
        notes.append(f"{failed} window(s) failed to solve; filled with zero dispatch.")

    overall_status = (
        "optimal" if failed == 0 else f"partial ({succeeded} ok / {failed} failed)"
    )
    return DispatchResult(
        schedule=schedule,
        baseline_revenue=_baseline_revenue(df),
        optimized_revenue=float(schedule["revenue"].sum()) if not schedule.empty else 0.0,
        solve_seconds=solve_seconds,
        solver_status=overall_status,
        windows_solved=succeeded,
        windows_failed=failed,
        notes=notes,
    )
