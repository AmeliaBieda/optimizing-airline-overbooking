"""Monte Carlo simulation of the operational voluntary-bumping (VDB) layer.

The strategic ILP fixes how many extra tickets to sell. Here we simulate the
day of departure for that fixed decision:

1. draw a show-up rate per class from its scenario distribution, then actual
   show-ups ~ Binomial(tickets sold, rate);
2. ``K = max(0, total show-ups - total capacity)`` passengers must leave;
3. each passenger volunteers with probability ``p_vol`` and picks a voucher tier
   from {250, 350, 450, 550}; the cheapest offers are accepted first and, if
   needed, the airline climbs the voucher ladder (Main -> Comfort+ -> First);
4. any remaining excess becomes involuntary denied boarding (IDB) and is
   charged the expected IDB penalty of the passenger's class.

Two simulators live here: the *base layer* (flat 1% volunteer rate, form +
ladder) and the *profile simulator* used for the class-specific sensitivity
analysis. Both are benchmarked against an IDB-only policy.
"""
from __future__ import annotations

from itertools import product
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from src import config

CLASSES = config.CLASS_ORDER  # ["Main", "Comfort", "First"]
TIERS = np.array(config.VOUCHER_TIERS, dtype=float)


def _normalised(p: Sequence[float]) -> np.ndarray:
    arr = np.asarray(p, dtype=float)
    return arr / arr.sum()


def _route_records(df_routes: pd.DataFrame) -> list[dict]:
    return df_routes.reset_index(drop=True).to_dict("records")


def _route_arrays(route: Mapping) -> tuple[dict, dict]:
    caps = {"First": int(route["Cap_First"]), "Comfort": int(route["Cap_Comfort"]),
            "Main": int(route["Cap_Main"])}
    extras = {"First": int(route["Extra_First"]), "Comfort": int(route["Extra_Comfort"]),
              "Main": int(route["Extra_Main"])}
    return caps, extras


# --------------------------------------------------------------------------- #
# Show-ups and IDB
# --------------------------------------------------------------------------- #
def draw_show_ups(n_sold: int, scenarios: Sequence[tuple[float, float]],
                  rng: np.random.Generator) -> tuple[int, float]:
    """Draw a scenario show-up rate, then Binomial(n_sold, rate) arrivals."""
    probs = _normalised([p for p, _ in scenarios])
    rates = np.array([r for _, r in scenarios], dtype=float)
    rate = float(rng.choice(rates, p=probs))
    return int(rng.binomial(int(n_sold), rate)), rate


def idb_cost(remaining: int, showups: Mapping[str, int], accepted: Mapping[str, int],
             penalties: Mapping[str, float]) -> tuple[float, dict, int]:
    """IDB cost for the passengers left after VDB; Main is bumped first, First last."""
    remaining = int(remaining)
    counts = {c: 0 for c in CLASSES}
    cost = 0.0
    for c in CLASSES:
        if remaining <= 0:
            break
        available = max(int(showups.get(c, 0)) - int(accepted.get(c, 0)), 0)
        bumped = min(remaining, available)
        counts[c] += bumped
        cost += bumped * penalties[c]
        remaining -= bumped
    return cost, counts, remaining


# --------------------------------------------------------------------------- #
# Base layer: voluntary form + voucher ladder
# --------------------------------------------------------------------------- #
def initial_bid_pool(showups: Mapping[str, int], rng: np.random.Generator,
                     form_probs: Mapping[str, Sequence[float]],
                     p_vol: float) -> list[dict]:
    """Passengers who submit the voluntary form, with their chosen voucher tier."""
    pool = []
    for c, n_show in showups.items():
        n_show = int(n_show)
        if n_show <= 0:
            continue
        n_sub = int((rng.random(n_show) < p_vol).sum())
        if n_sub == 0:
            continue
        for amount in rng.choice(TIERS, size=n_sub, p=_normalised(form_probs[c])):
            pool.append({"class": c, "bid": float(amount)})
    return pool


def accept_cheapest_bids(pool: list[dict], needed: int) -> tuple[list[dict], int]:
    """Accept the cheapest bids first. Returns (accepted, still_needed)."""
    if needed <= 0 or not pool:
        return [], max(int(needed), 0)
    accepted = sorted(pool, key=lambda b: b["bid"])[:int(needed)]
    return accepted, max(int(needed) - len(accepted), 0)


def dynamic_voucher_rounds(showups: Mapping[str, int], accepted_counts: Mapping[str, int],
                           needed: int, rng: np.random.Generator,
                           form_probs: Mapping[str, Sequence[float]],
                           p_vol: float) -> tuple[list[dict], int]:
    """Climb the voucher ladder 250 -> 550 (Main, then Comfort+, then First).

    A not-yet-accepted passenger who is willing to volunteer accepts a voucher
    that is at least the amount he/she would have chosen on the form.
    """
    accepted: list[dict] = []
    remaining = int(needed)
    for c in CLASSES:
        if remaining <= 0:
            break
        n_avail = max(int(showups.get(c, 0)) - int(accepted_counts.get(c, 0)), 0)
        if n_avail == 0:
            continue
        n_willing = int((rng.random(n_avail) < p_vol).sum())
        if n_willing == 0:
            continue
        latent = list(rng.choice(TIERS, size=n_willing, p=_normalised(form_probs[c])))
        for voucher in config.VOUCHER_TIERS:
            if remaining <= 0:
                break
            idx = [i for i, a in enumerate(latent) if a <= voucher]
            take = min(remaining, len(idx))
            if take == 0:
                continue
            accepted.extend({"class": c, "bid": float(voucher)} for _ in range(take))
            chosen = set(idx[:take])
            latent = [a for i, a in enumerate(latent) if i not in chosen]
            remaining -= take
    return accepted, remaining


def simulate_one_flight(route: Mapping, rng: np.random.Generator,
                        penalties: Mapping[str, float] | None = None,
                        form_probs: Mapping[str, Sequence[float]] | None = None,
                        p_vol: float = config.VOLUNTEER_PROBABILITY) -> dict:
    """Simulate one departure of one route using the ILP's extra-ticket decision."""
    penalties = penalties or config.class_penalties()
    form_probs = form_probs or config.VDB_FORM_PROBS_BASE
    caps, extras = _route_arrays(route)
    sold = {c: caps[c] + extras[c] for c in caps}

    showups, rates = {}, {}
    for c in ("First", "Comfort", "Main"):
        showups[c], rates[c] = draw_show_ups(sold[c], config.CLASS_SCENARIOS[c], rng)

    needed = max(sum(showups.values()) - sum(caps.values()), 0)
    out = {"needed": needed, "vdb": 0, "idb": 0, "vdb_cost": 0.0, "idb_cost": 0.0,
           "total_disruption_cost": 0.0,
           "showups_first": showups["First"], "showups_comfort": showups["Comfort"],
           "showups_main": showups["Main"],
           "vdb_main": 0, "vdb_comfort": 0, "vdb_first": 0,
           "idb_main": 0, "idb_comfort": 0, "idb_first": 0}
    if needed == 0:
        return out

    pool = initial_bid_pool(showups, rng, form_probs, p_vol)
    accepted_initial, remaining = accept_cheapest_bids(pool, needed)
    counts = {c: 0 for c in CLASSES}
    for a in accepted_initial:
        counts[a["class"]] += 1

    accepted_ladder, remaining = dynamic_voucher_rounds(showups, counts, remaining, rng,
                                                        form_probs, p_vol)
    for a in accepted_ladder:
        counts[a["class"]] += 1

    idb_c, idb_counts, _ = idb_cost(remaining, showups, counts, penalties)
    vdb_all = accepted_initial + accepted_ladder
    vdb_c = float(sum(a["bid"] for a in vdb_all))
    out.update({
        "vdb": len(vdb_all), "idb": sum(idb_counts.values()),
        "vdb_cost": vdb_c, "idb_cost": idb_c, "total_disruption_cost": vdb_c + idb_c,
        "vdb_main": counts["Main"], "vdb_comfort": counts["Comfort"], "vdb_first": counts["First"],
        "idb_main": idb_counts["Main"], "idb_comfort": idb_counts["Comfort"],
        "idb_first": idb_counts["First"],
    })
    return out


def run_voluntary_monte_carlo(df_routes: pd.DataFrame, n_simulations: int = 3000,
                              seed: int = config.SEED_BASE_MC) -> pd.DataFrame:
    """Run the base VDB Monte Carlo for every route; one output row per simulated flight."""
    rng = np.random.default_rng(seed)
    penalties = config.class_penalties()
    rows = []
    for route_id, route in enumerate(_route_records(df_routes)):
        for sim in range(n_simulations):
            out = simulate_one_flight(route, rng, penalties)
            out.update({"route_id": route_id, "Airport": route["Airport"],
                        "Plane": route["Plane"], "Total_Seats": route["Total_Seats"],
                        "simulation": sim})
            rows.append(out)
    return pd.DataFrame(rows)


def add_idb_only_benchmark(mc: pd.DataFrame,
                           penalties: Mapping[str, float] | None = None) -> pd.DataFrame:
    """Add the cost of an IDB-only policy (every required removal is involuntary).

    Vectorised: Main is bumped first, then Comfort+, then First.
    """
    penalties = penalties or config.class_penalties()
    mc = mc.copy()
    remaining = mc["needed"].to_numpy(dtype=int)
    cost = np.zeros(len(mc))
    for c in CLASSES:
        avail = mc[f"showups_{c.lower()}"].to_numpy(dtype=int)
        bumped = np.minimum(remaining, avail)
        cost += bumped * penalties[c]
        remaining = remaining - bumped
    mc["idb_only_cost"] = cost
    mc["cost_saving_vs_idb_only"] = mc["idb_only_cost"] - mc["total_disruption_cost"]
    return mc


def summarize_monte_carlo(mc: pd.DataFrame) -> pd.DataFrame:
    """Per-aircraft summary: probabilities, expected VDB/IDB per class and per 100 flights."""
    g = mc.groupby(["Plane", "Total_Seats"])
    s = g.agg(
        Simulations=("simulation", "count"),
        Prob_Operational_Overbooked=("needed", lambda x: np.mean(x > 0)),
        Prob_IDB=("idb", lambda x: np.mean(x > 0)),
        Avg_Needed_Removals=("needed", "mean"),
        Avg_VDB=("vdb", "mean"), Avg_IDB=("idb", "mean"),
        Avg_VDB_Main=("vdb_main", "mean"), Avg_VDB_Comfort=("vdb_comfort", "mean"),
        Avg_VDB_First=("vdb_first", "mean"),
        Avg_IDB_Main=("idb_main", "mean"), Avg_IDB_Comfort=("idb_comfort", "mean"),
        Avg_IDB_First=("idb_first", "mean"),
        Avg_VDB_Cost=("vdb_cost", "mean"), Avg_IDB_Cost=("idb_cost", "mean"),
        Avg_Total_Disruption_Cost=("total_disruption_cost", "mean"),
    ).reset_index()
    s["Prob_Operational_Overbooked_%"] = 100 * s["Prob_Operational_Overbooked"]
    s["Prob_IDB_%"] = 100 * s["Prob_IDB"]
    for col in ["VDB", "IDB", "Needed_Removals", "VDB_Main", "VDB_Comfort", "VDB_First",
                "IDB_Main", "IDB_Comfort", "IDB_First"]:
        src = "Avg_Needed_Removals" if col == "Needed_Removals" else f"Avg_{col}"
        s[f"{col}_per_100_flights"] = 100 * s[src]
    return s


def compare_with_idb_only(mc: pd.DataFrame) -> pd.DataFrame:
    """Expected disruption cost: IDB-only benchmark vs. voluntary bumping (needs benchmark columns)."""
    comp = mc.groupby(["Plane", "Total_Seats"]).agg(
        Avg_IDB_Only_Cost=("idb_only_cost", "mean"),
        Avg_With_Voluntary_Cost=("total_disruption_cost", "mean"),
        Avg_Saving=("cost_saving_vs_idb_only", "mean"),
        IDB_Only_Prob_Cost_Positive=("idb_only_cost", lambda x: np.mean(x > 0)),
        With_Voluntary_Prob_IDB=("idb", lambda x: np.mean(x > 0)),
    ).reset_index()
    comp["Avg_Saving_%"] = np.where(comp["Avg_IDB_Only_Cost"] > 0,
                                    100 * comp["Avg_Saving"] / comp["Avg_IDB_Only_Cost"], 0.0)
    return comp


# --------------------------------------------------------------------------- #
# Class-specific sensitivity analysis (profile simulator)
# --------------------------------------------------------------------------- #
_SENS_PROBS = {c: _normalised(p) for c, p in config.VDB_FORM_PROBS_SENSITIVITY.items()}

PROFILE_COLUMNS = ["needed", "vdb", "idb", "vdb_cost", "idb_cost", "total_cost",
                   "vdb_main", "vdb_comfort", "vdb_first", "idb_main", "idb_comfort", "idb_first"]


def simulate_flight_profile(route: Mapping, p_vol: Mapping[str, float],
                            rng: np.random.Generator,
                            penalties: Mapping[str, float]) -> tuple:
    """Simulate one departure given class-specific volunteer probabilities.

    Volunteers across all classes are pooled and the cheapest vouchers are
    accepted first; the rest is IDB (Main -> Comfort+ -> First).
    Returns a tuple ordered as :data:`PROFILE_COLUMNS`.
    """
    caps, extras = _route_arrays(route)
    showups = {}
    for c in caps:
        n = caps[c] + extras[c]
        probs = _normalised([p for p, _ in config.CLASS_SCENARIOS[c]])
        rates = np.array([r for _, r in config.CLASS_SCENARIOS[c]])
        showups[c] = int(rng.binomial(n, float(rng.choice(rates, p=probs))))

    k = max(sum(showups.values()) - sum(caps.values()), 0)
    if k == 0:
        return (0, 0, 0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 0)

    offers: list[tuple[float, str]] = []
    for c in CLASSES:
        pv = p_vol.get(c, 0.0)
        if showups[c] == 0 or pv <= 0:
            continue
        n_vol = int(rng.binomial(showups[c], pv))
        if n_vol:
            offers.extend((float(t), c) for t in rng.choice(TIERS, size=n_vol, p=_SENS_PROBS[c]))
    offers.sort(key=lambda o: o[0])

    remaining = k
    vdb_counts = {c: 0 for c in CLASSES}
    vdb_cost = 0.0
    for voucher, c in offers:
        if remaining <= 0:
            break
        vdb_cost += voucher
        vdb_counts[c] += 1
        remaining -= 1

    idb_c, idb_counts, _ = idb_cost(remaining, showups, vdb_counts, penalties)
    return (k, sum(vdb_counts.values()), sum(idb_counts.values()), vdb_cost, idb_c,
            vdb_cost + idb_c,
            vdb_counts["Main"], vdb_counts["Comfort"], vdb_counts["First"],
            idb_counts["Main"], idb_counts["Comfort"], idb_counts["First"])


def run_profile_sweep(df_routes: pd.DataFrame, n_sim: int,
                      profiles: Mapping[str, Mapping[str, float]] = config.VDB_PROFILES,
                      seed: int = config.SEED_PROFILE) -> pd.DataFrame:
    """Simulate every named behavioural profile on every route; one row per flight."""
    rng = np.random.default_rng(seed)
    pens = config.class_penalties()
    routes = _route_records(df_routes)
    rows, names = [], []
    for name, pv in profiles.items():
        for route in routes:
            for _ in range(n_sim):
                rows.append(simulate_flight_profile(route, pv, rng, pens))
                names.append(name)
    df = pd.DataFrame(rows, columns=PROFILE_COLUMNS)
    df.insert(0, "profile", names)
    return df


def summarize_profiles(sweep: pd.DataFrame,
                       profiles: Mapping[str, Mapping[str, float]] = config.VDB_PROFILES) -> pd.DataFrame:
    """Aggregate the profile sweep across routes, with cost/IDB reduction vs the IDB-only baseline."""
    names = list(profiles)
    agg = sweep.groupby("profile").agg(
        P_overbooked=("needed", lambda x: np.mean(x > 0)),
        P_IDB=("idb", lambda x: np.mean(x > 0)),
        E_VDB=("vdb", "mean"), E_IDB=("idb", "mean"),
        E_vdb_main=("vdb_main", "mean"), E_vdb_comfort=("vdb_comfort", "mean"),
        E_vdb_first=("vdb_first", "mean"),
        E_idb_main=("idb_main", "mean"), E_idb_comfort=("idb_comfort", "mean"),
        E_idb_first=("idb_first", "mean"),
        E_vdb_cost=("vdb_cost", "mean"), E_idb_cost=("idb_cost", "mean"),
        E_total_cost=("total_cost", "mean"),
        P95_total_cost=("total_cost", lambda x: np.percentile(x, 95)),
        P99_total_cost=("total_cost", lambda x: np.percentile(x, 99)),
    ).reindex(names).reset_index()
    agg.insert(1, "p_main", [profiles[n]["Main"] for n in names])
    agg.insert(2, "p_comfort", [profiles[n]["Comfort"] for n in names])
    agg.insert(3, "p_first", [profiles[n]["First"] for n in names])
    base_cost = max(float(agg.loc[agg["profile"] == names[0], "E_total_cost"].iloc[0]), 1e-9)
    base_idb = max(float(agg.loc[agg["profile"] == names[0], "E_IDB"].iloc[0]), 1e-9)
    agg["cost_reduction_pct"] = 100 * (base_cost - agg["E_total_cost"]) / base_cost
    agg["idb_reduction_pct"] = 100 * (base_idb - agg["E_IDB"]) / base_idb
    agg["vdb_share_pct"] = np.where(agg["E_total_cost"] > 0,
                                    100 * agg["E_vdb_cost"] / agg["E_total_cost"], 0.0)
    agg["saving_vs_idb_only"] = base_cost - agg["E_total_cost"]
    return agg


def run_single_class_sweep(df_routes: pd.DataFrame, n_sim: int,
                           values: Sequence[float] = config.SWEEP_1D_VALUES,
                           base_profile: str = "Realistic",
                           seed: int = config.SEED_SWEEP_1D) -> pd.DataFrame:
    """Vary one class's p_vol at a time, holding the others at ``base_profile``."""
    rng = np.random.default_rng(seed)
    pens = config.class_penalties()
    routes = _route_records(df_routes)
    base = config.VDB_PROFILES[base_profile]
    out = []
    for vary in CLASSES:
        for pv in values:
            p = dict(base)
            p[vary] = pv
            costs, idbs = [], []
            for route in routes:
                for _ in range(n_sim):
                    r = simulate_flight_profile(route, p, rng, pens)
                    idbs.append(r[2])
                    costs.append(r[5])
            out.append({"vary_class": vary, "p_swept": pv,
                        "E_total_cost": float(np.mean(costs)), "E_idb": float(np.mean(idbs)),
                        "P_IDB": float(np.mean(np.array(idbs) > 0))})
    return pd.DataFrame(out)


def run_2d_grid(df_routes: pd.DataFrame, n_sim: int,
                p_main_grid: Sequence[float] = config.GRID_P_MAIN,
                p_first_grid: Sequence[float] = config.GRID_P_FIRST,
                base_profile: str = "Realistic",
                seed: int = config.SEED_GRID_2D) -> pd.DataFrame:
    """Joint Main x First acceptance grid (Comfort+ fixed): mean and P95 disruption cost."""
    rng = np.random.default_rng(seed)
    pens = config.class_penalties()
    routes = _route_records(df_routes)
    p_comfort = config.VDB_PROFILES[base_profile]["Comfort"]
    rows = []
    for pm, pf in product(p_main_grid, p_first_grid):
        p = {"Main": pm, "Comfort": p_comfort, "First": pf}
        means, p95s = [], []
        for route in routes:
            costs = [simulate_flight_profile(route, p, rng, pens)[5] for _ in range(n_sim)]
            means.append(np.mean(costs))
            p95s.append(np.percentile(costs, 95))
        rows.append({"p_main": pm, "p_first": pf,
                     "E_cost": float(np.mean(means)), "P95_cost": float(np.mean(p95s))})
    return pd.DataFrame(rows)
