"""Single-class overbooking model (constant and scenario-based show-up rates).

Decision variable ``x`` = number of extra tickets sold beyond capacity ``C``.
Expected profit::

    Z(x) = p (C + x) - kappa * sum_s p_s * max(0, r_s (C + x) - C)

linearised with auxiliary variables ``b_s >= r_s (C + x) - C, b_s >= 0`` and
solved as an integer program with PuLP/CBC.
"""
from __future__ import annotations

from typing import Sequence

import pandas as pd
import pulp

from src import config

Scenario = tuple[float, float]  # (probability, show-up rate)


def solve_overbooking_lp(capacity: int, price: float, penalty: float,
                         scenarios: Sequence[Scenario],
                         max_extra: int | None = None) -> dict:
    """Solve the single-class ILP for one flight.

    Parameters
    ----------
    capacity : seats on the aircraft
    price : ticket price p
    penalty : expected IDB cost per bumped passenger (kappa)
    scenarios : list of ``(probability, show_up_rate)``; a constant show-up rate
        is the special case ``[(1.0, r)]``
    max_extra : optional upper bound on x

    Returns
    -------
    dict with ``x`` (optimal extra tickets), ``profit`` (expected profit incl. base revenue)
    and ``net_gain`` (profit minus the no-overbooking revenue ``p * C``).
    """
    prob = pulp.LpProblem("Overbooking", pulp.LpMaximize)
    x = pulp.LpVariable("x", lowBound=0, upBound=max_extra, cat="Integer")
    b = pulp.LpVariable.dicts("bumped", range(len(scenarios)), lowBound=0, cat="Continuous")

    prob += price * (capacity + x) - pulp.lpSum(
        scenarios[i][0] * b[i] * penalty for i in range(len(scenarios)))
    for i, (_, rate) in enumerate(scenarios):
        prob += b[i] >= (capacity + x) * rate - capacity

    prob.solve(pulp.PULP_CBC_CMD(msg=False))
    best_x = int(round(x.varValue or 0))
    profit = float(pulp.value(prob.objective) or 0.0)
    return {"x": best_x, "profit": profit, "net_gain": profit - price * capacity,
            "status": pulp.LpStatus[prob.status]}


def expected_profit(capacity: int, price: float, penalty: float,
                    scenarios: Sequence[Scenario], x: int) -> float:
    """Closed-form expected profit Z(x), including base revenue."""
    bumped = sum(p * max(0.0, r * (capacity + x) - capacity) for p, r in scenarios)
    return price * (capacity + x) - penalty * bumped


def brute_force_optimum(capacity: int, price: float, penalty: float,
                        scenarios: Sequence[Scenario],
                        max_extra: int = config.MAX_EXTRA_SINGLE) -> tuple[int, float]:
    """Enumerate x = 0..max_extra; used to cross-check the ILP. Returns (x*, profit*)."""
    best_x, best = 0, expected_profit(capacity, price, penalty, scenarios, 0)
    for x in range(1, max_extra + 1):
        z = expected_profit(capacity, price, penalty, scenarios, x)
        if z > best + 1e-9:
            best_x, best = x, z
    return best_x, best


def run_constant_rate_analysis(routes: pd.DataFrame, price: float = config.BASE_FARE,
                               rates: Sequence[float] = config.SHOW_UP_RATES) -> pd.DataFrame:
    """Optimal overbooking for each route and each constant show-up rate.

    ``routes`` has columns ``Route`` and ``Capacity``.
    """
    penalty = config.expected_idb_penalty(price)
    rows = []
    for rate in rates:
        for _, r in routes.iterrows():
            cap = int(r["Capacity"])
            sol = solve_overbooking_lp(cap, price, penalty, [(1.0, rate)], config.MAX_EXTRA_SINGLE)
            rows.append({
                "Show_Up_Rate": rate, "Route": r["Route"], "Capacity": cap, "Ticket_Price": price,
                "Optimal_Extra": sol["x"], "Profit_With_OB": round(sol["profit"], 2),
                "Profit_No_OB": round(price * cap, 2), "Net_Gain": round(sol["net_gain"], 2),
            })
    return pd.DataFrame(rows)


def run_scenario_analysis(routes: pd.DataFrame, price: float = config.BASE_FARE,
                          scenarios: Sequence[Scenario] = config.SCENARIOS_SINGLE) -> pd.DataFrame:
    """Optimal overbooking for each route under the scenario-based show-up distribution."""
    penalty = config.expected_idb_penalty(price)
    rows = []
    for _, r in routes.iterrows():
        cap = int(r["Capacity"])
        sol = solve_overbooking_lp(cap, price, penalty, scenarios)
        bf_x, _ = brute_force_optimum(cap, price, penalty, scenarios)
        rows.append({
            "Route": r["Route"], "Capacity": cap, "Ticket_Price": price,
            "Avg_Penalty": round(penalty, 2), "Optimal_Extra": sol["x"],
            "Profit_With_OB": round(sol["profit"], 2), "Profit_No_OB": round(price * cap, 2),
            "Net_Gain": round(sol["net_gain"], 2), "Matches_Enumeration": sol["x"] == bf_x,
        })
    return pd.DataFrame(rows)


def profit_curves(capacity: int, price: float, penalty: float,
                  scenarios: Sequence[Scenario], max_x: int = 20) -> pd.DataFrame:
    """Additional revenue, expected bumping cost and net additional profit for x = 0..max_x."""
    rows = []
    for x in range(max_x + 1):
        cost = penalty * sum(p * max(0.0, r * (capacity + x) - capacity) for p, r in scenarios)
        rows.append({"x": x, "Additional_Revenue": price * x,
                     "Expected_Bumping_Cost": cost, "Net_Additional_Profit": price * x - cost})
    return pd.DataFrame(rows)


def run_plane_case_studies(planes: Sequence[tuple[str, int]] = config.CASE_STUDY_PLANES,
                           price: float = config.BASE_FARE,
                           scenarios: Sequence[Scenario] = config.SCENARIOS_SINGLE,
                           max_x: int = 20) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Solve and tabulate the profit curves for a handful of representative aircraft."""
    penalty = config.expected_idb_penalty(price)
    summary, curves = [], {}
    for name, cap in planes:
        sol = solve_overbooking_lp(cap, price, penalty, scenarios)
        summary.append({"Plane": name, "Capacity": cap, "Optimal_Extra": sol["x"],
                        "Max_Additional_Profit": round(sol["net_gain"], 2)})
        curves[name] = profit_curves(cap, price, penalty, scenarios, max_x)
    return pd.DataFrame(summary), curves
