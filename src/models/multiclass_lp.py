"""Three-class ILP (First / Comfort+ / Main) with cabin substitution.

Decision variables ``x_f, x_c, x_m`` are the extra tickets sold per cabin.
Features:

* class-specific show-up scenarios and IDB penalties (penalty scales with fare);
* upgrade substitution: free First seats absorb bumped Comfort+ passengers and
  free Comfort+ seats absorb bumped Main passengers;
* a *global* upgrade pool (sum over scenarios <= expected free seats), so one
  empty seat cannot be re-used in every scenario;
* priority bumping ``b_f[s] <= alpha * (b_c[s] + b_m[s])`` (First is bumped last);
* upgrade opportunity cost ``gamma * (fare difference)`` in the objective.
"""
from __future__ import annotations

from typing import Sequence

import pandas as pd
import pulp

from src import config
from src.models.single_class_lp import solve_overbooking_lp

Scenario = tuple[float, float]


def multiclass_overbooking_lp(
    cap_first: int, cap_comfort: int, cap_main: int,
    price_first: float, price_comfort: float, price_main: float,
    pen_first: float, pen_comfort: float, pen_main: float,
    scenarios_first: Sequence[Scenario], scenarios_comfort: Sequence[Scenario],
    scenarios_main: Sequence[Scenario],
    max_extra: int = config.MAX_EXTRA_MULTI,
    allow_substitution: bool = True,
    priority_alpha: float = config.PRIORITY_ALPHA,
    upgrade_gamma: float = config.UPGRADE_GAMMA,
) -> dict:
    """Solve the multi-class overbooking ILP for one aircraft.

    Returns a dict with optimal extras per class, expected profit, net gain over
    the no-overbooking revenue, expected upgrades and bumped passengers, the
    denied-boarding rate and the solver status.
    """
    prob = pulp.LpProblem("Multiclass_Overbooking", pulp.LpMaximize)

    x_f = pulp.LpVariable("x_first", 0, max_extra, cat="Integer")
    x_c = pulp.LpVariable("x_comfort", 0, max_extra, cat="Integer")
    x_m = pulp.LpVariable("x_main", 0, max_extra, cat="Integer")

    n_f, n_c, n_m = len(scenarios_first), len(scenarios_comfort), len(scenarios_main)
    b_f = pulp.LpVariable.dicts("bump_first", range(n_f), lowBound=0)
    b_c = pulp.LpVariable.dicts("bump_comfort", range(n_c), lowBound=0)
    b_m = pulp.LpVariable.dicts("bump_main", range(n_m), lowBound=0)

    base_rev = price_first * cap_first + price_comfort * cap_comfort + price_main * cap_main
    extra_rev = price_first * x_f + price_comfort * x_c + price_main * x_m

    # Linearisation of max(0, show-ups - capacity)
    for s, (_, rs) in enumerate(scenarios_first):
        prob += b_f[s] >= (cap_first + x_f) * rs - cap_first, f"bump_F_{s}"
    for s, (_, rs) in enumerate(scenarios_comfort):
        prob += b_c[s] >= (cap_comfort + x_c) * rs - cap_comfort, f"bump_C_{s}"
    for s, (_, rs) in enumerate(scenarios_main):
        prob += b_m[s] >= (cap_main + x_m) * rs - cap_main, f"bump_M_{s}"

    # Priority bumping rule: First overflow <= alpha * lower-cabin overflow
    for s in range(min(n_f, n_c, n_m)):
        prob += b_f[s] <= priority_alpha * (b_c[s] + b_m[s]), f"priority_F_{s}"

    u_cf = u_mc = None
    if allow_substitution:
        u_cf = pulp.LpVariable.dicts("upg_comfort_to_first", range(n_c), lowBound=0)
        u_mc = pulp.LpVariable.dicts("upg_main_to_comfort", range(n_m), lowBound=0)

        # Expected free seats = global upgrade pool
        free_first = max(cap_first - sum(p * r for p, r in scenarios_first) * cap_first, 0)
        free_comfort = max(cap_comfort - sum(p * r for p, r in scenarios_comfort) * cap_comfort, 0)

        for s in range(n_c):
            prob += u_cf[s] <= b_c[s], f"upg_cf_le_bump_{s}"
        for s in range(n_m):
            prob += u_mc[s] <= b_m[s], f"upg_mc_le_bump_{s}"
        prob += pulp.lpSum(u_cf[s] for s in range(n_c)) <= free_first, "global_pool_CF"
        prob += pulp.lpSum(u_mc[s] for s in range(n_m)) <= free_comfort, "global_pool_MC"

        cost_cf = upgrade_gamma * (price_first - price_comfort)
        cost_mc = upgrade_gamma * (price_comfort - price_main)
        upgrade_cost = (
            pulp.lpSum(scenarios_comfort[s][0] * u_cf[s] * cost_cf for s in range(n_c))
            + pulp.lpSum(scenarios_main[s][0] * u_mc[s] * cost_mc for s in range(n_m)))
        pen = (pulp.lpSum(scenarios_first[s][0] * b_f[s] * pen_first for s in range(n_f))
               + pulp.lpSum(scenarios_comfort[s][0] * (b_c[s] - u_cf[s]) * pen_comfort for s in range(n_c))
               + pulp.lpSum(scenarios_main[s][0] * (b_m[s] - u_mc[s]) * pen_main for s in range(n_m)))
        prob += base_rev + extra_rev - pen - upgrade_cost
    else:
        pen = (pulp.lpSum(scenarios_first[s][0] * b_f[s] * pen_first for s in range(n_f))
               + pulp.lpSum(scenarios_comfort[s][0] * b_c[s] * pen_comfort for s in range(n_c))
               + pulp.lpSum(scenarios_main[s][0] * b_m[s] * pen_main for s in range(n_m)))
        prob += base_rev + extra_rev - pen

    prob.solve(pulp.PULP_CBC_CMD(msg=False))

    def val(v) -> float:
        return v.varValue or 0.0

    opt_xf, opt_xc, opt_xm = (int(round(val(v))) for v in (x_f, x_c, x_m))
    if allow_substitution:
        exp_upg_cf = sum(scenarios_comfort[s][0] * val(u_cf[s]) for s in range(n_c))
        exp_upg_mc = sum(scenarios_main[s][0] * val(u_mc[s]) for s in range(n_m))
    else:
        exp_upg_cf = exp_upg_mc = 0.0

    exp_bumped_f = sum(scenarios_first[s][0] * max(val(b_f[s]), 0) for s in range(n_f))
    exp_bumped_c = sum(scenarios_comfort[s][0] * max(val(b_c[s]) - (val(u_cf[s]) if u_cf else 0), 0)
                       for s in range(n_c))
    exp_bumped_m = sum(scenarios_main[s][0] * max(val(b_m[s]) - (val(u_mc[s]) if u_mc else 0), 0)
                       for s in range(n_m))

    total_sold = cap_first + opt_xf + cap_comfort + opt_xc + cap_main + opt_xm
    total_bumped = exp_bumped_f + exp_bumped_c + exp_bumped_m
    total_profit = float(pulp.value(prob.objective) or 0.0)

    return {
        "x_first": opt_xf, "x_comfort": opt_xc, "x_main": opt_xm,
        "total_profit": round(total_profit, 2), "base_profit": round(base_rev, 2),
        "net_gain": round(total_profit - base_rev, 2),
        "exp_upg_cf": round(exp_upg_cf, 3), "exp_upg_mc": round(exp_upg_mc, 3),
        "exp_bumped_f": round(exp_bumped_f, 3), "exp_bumped_c": round(exp_bumped_c, 3),
        "exp_bumped_m": round(exp_bumped_m, 3),
        "db_rate": round(total_bumped / total_sold if total_sold else 0.0, 5),
        "status": pulp.LpStatus[prob.status],
    }


def solve_fleet(df_planes: pd.DataFrame, base_fare: float = config.BASE_FARE,
                allow_substitution: bool = True) -> pd.DataFrame:
    """Run the multi-class ILP for every row of the fleet table."""
    fares = config.class_fares(base_fare)
    pens = config.class_penalties(base_fare)
    rows = []
    for _, row in df_planes.iterrows():
        cap_f, cap_c, cap_m = (int(row["Delta First"]), int(row["Delta Comfort"]), int(row["Delta Main"]))
        res = multiclass_overbooking_lp(
            cap_f, cap_c, cap_m,
            fares["First"], fares["Comfort"], fares["Main"],
            pens["First"], pens["Comfort"], pens["Main"],
            config.SCENARIOS_FIRST, config.SCENARIOS_COMFORT, config.SCENARIOS_MAIN,
            allow_substitution=allow_substitution)
        rows.append({
            "Airport": row["airport"], "Plane": row["plane model"],
            "Total_Seats": int(row["no of seats"]),
            "Cap_First": cap_f, "Cap_Comfort": cap_c, "Cap_Main": cap_m,
            "Extra_First": res["x_first"], "Extra_Comfort": res["x_comfort"], "Extra_Main": res["x_main"],
            "Base_Profit": res["base_profit"], "Total_Profit": res["total_profit"],
            "Net_Gain": res["net_gain"],
            "Exp_Upg_CF": res["exp_upg_cf"], "Exp_Upg_MC": res["exp_upg_mc"],
            "Exp_Bumped_F": res["exp_bumped_f"], "Exp_Bumped_C": res["exp_bumped_c"],
            "Exp_Bumped_M": res["exp_bumped_m"], "DB_Rate": res["db_rate"], "Status": res["status"],
        })
    return pd.DataFrame(rows)


def compare_models(df_planes: pd.DataFrame, base_fare: float = config.BASE_FARE) -> pd.DataFrame:
    """Full multi-class results plus single-class baseline and no-substitution comparison.

    Adds columns ``Net_Gain_Single``, ``MultiClass_Uplift``, ``Net_Gain_NoSub`` and
    ``Substitution_Benefit``.
    """
    df = solve_fleet(df_planes, base_fare, allow_substitution=True)
    nosub = solve_fleet(df_planes, base_fare, allow_substitution=False)

    penalty_main = config.expected_idb_penalty(base_fare)
    single = [solve_overbooking_lp(int(t), base_fare, penalty_main, config.SCENARIOS_SINGLE,
                                   config.MAX_EXTRA_MULTI)["net_gain"]
              for t in df["Total_Seats"]]
    df["Net_Gain_Single"] = [round(v, 2) for v in single]
    df["MultiClass_Uplift"] = df["Net_Gain"] - df["Net_Gain_Single"]
    df["Net_Gain_NoSub"] = nosub["Net_Gain"].values
    df["Substitution_Benefit"] = df["Net_Gain"] - df["Net_Gain_NoSub"]
    return df


def summarize_by_aircraft(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate multi-class results by aircraft model."""
    return (df.groupby("Plane").agg(
        Routes=("Airport", "count"),
        Avg_Extra_First=("Extra_First", "mean"),
        Avg_Extra_Comfort=("Extra_Comfort", "mean"),
        Avg_Extra_Main=("Extra_Main", "mean"),
        Avg_Net_Gain=("Net_Gain", "mean"),
        Total_Net_Gain=("Net_Gain", "sum"),
    ).round(1).reset_index())
