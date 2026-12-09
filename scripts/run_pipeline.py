#!/usr/bin/env python
"""End-to-end pipeline: estimation -> single-class LP -> multi-class ILP -> Monte Carlo VDB.

Usage (from the repository root)::

    python scripts/run_pipeline.py              # default simulation sizes (~minutes)
    python scripts/run_pipeline.py --mode quick # smoke test (~seconds)
    python scripts/run_pipeline.py --mode full  # notebook-sized simulations (slow)

Tables are written to ``reports/tables/`` and figures to ``reports/figures/``.
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from src import config, data_estimation, visualization as viz  # noqa: E402
from src.models import multiclass_lp, single_class_lp  # noqa: E402
from src.simulation import voluntary_bumping as vb  # noqa: E402

log = logging.getLogger("pipeline")


def save_table(df: pd.DataFrame, name: str) -> None:
    """Write a DataFrame to reports/tables/<name>.csv."""
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    path = config.TABLES_DIR / f"{name}.csv"
    df.to_csv(path, index=False)
    log.info("  table  -> %s (%d rows)", path.name, len(df))


def stage(title: str) -> float:
    log.info("=" * 70)
    log.info(title)
    log.info("=" * 70)
    return time.time()


def main(mode: str = "default") -> None:
    sizes = config.SIM_SIZES[mode]
    log.info("Simulation mode '%s': %s", mode, sizes)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ 1
    t = stage("1/5  Parameter estimation")
    est = data_estimation.estimate_all_parameters(save=True)
    df_planes = data_estimation.load_fleet()
    routes = data_estimation.route_capacity_table(df_planes)
    save_table(est.fleet_summary, "fleet_summary")
    save_table(routes, "route_capacities")
    p = est.parameters
    log.info("  avg seats/route=%.0f | base fare cfg=$%.2f est=%s | hotel est=%s taxi est=%s",
             p["avg_seats_per_route"], config.BASE_FARE, p["base_fare_estimated_mean"],
             p["hotel_cost_estimated"], p["taxi_cost_estimated"])
    log.info("  delay probabilities (est): %s", p["delay_probabilities_estimated"])
    viz.plot_fleet_capacity(est.fleet_summary)
    if est.fares is not None:
        viz.plot_fare_distribution(est.fares)
    else:
        log.warning("  fare plot skipped (raw fare file missing)")
    if est.hotels is not None:
        viz.plot_hotel_taxi_costs(est.hotels)
    else:
        log.warning("  hotel/taxi plot skipped (raw hotel file missing)")
    log.info("  done in %.1fs", time.time() - t)

    # ------------------------------------------------------------------ 2
    t = stage("2/5  Single-class LP (constant & scenario-based show-up rates)")
    const = single_class_lp.run_constant_rate_analysis(routes)
    scen = single_class_lp.run_scenario_analysis(routes)
    cases, curves = single_class_lp.run_plane_case_studies()
    save_table(const, "single_class_constant_rates")
    save_table(scen, "single_class_scenarios")
    save_table(cases, "single_class_plane_case_studies")
    viz.plot_constant_rate_extra_vs_capacity(const)
    viz.plot_scenario_extra_vs_capacity(scen)
    viz.plot_plane_profit_curves(cases, curves)
    log.info("  total additional profit (scenario model): $%.2f | ILP == enumeration on all routes: %s",
             scen["Net_Gain"].sum(), bool(scen["Matches_Enumeration"].all()))
    log.info("  done in %.1fs", time.time() - t)

    # ------------------------------------------------------------------ 3
    t = stage("3/5  Multi-class ILP (with / without cabin substitution)")
    df_multi = multiclass_lp.compare_models(df_planes)
    save_table(df_multi, "multiclass_results")
    save_table(multiclass_lp.summarize_by_aircraft(df_multi), "multiclass_summary_by_aircraft")
    viz.plot_penalty_breakdown()
    viz.plot_single_vs_multiclass(df_multi)
    viz.plot_extra_by_class(df_multi)
    viz.plot_substitution_gain(df_multi)
    log.info("  total net gain (multi-class)   : $%.2f", df_multi["Net_Gain"].sum())
    log.info("  total uplift vs single-class   : $%.2f", df_multi["MultiClass_Uplift"].sum())
    log.info("  total substitution benefit     : $%.2f", df_multi["Substitution_Benefit"].sum())
    log.info("  average denied-boarding rate   : %.4f%%", 100 * df_multi["DB_Rate"].mean())
    log.info("  done in %.1fs", time.time() - t)

    # ------------------------------------------------------------------ 4
    t = stage("4/5  Monte Carlo: voluntary bumping layer vs IDB-only")
    mc = vb.run_voluntary_monte_carlo(df_multi, n_simulations=sizes["base"], seed=config.SEED_BASE_MC)
    mc = vb.add_idb_only_benchmark(mc)
    mc_summary = vb.summarize_monte_carlo(mc)
    comparison = vb.compare_with_idb_only(mc)
    strategic = df_multi[["Plane", "Total_Seats", "Extra_First", "Extra_Comfort", "Extra_Main",
                          "Net_Gain", "DB_Rate"]].sort_values("Total_Seats")
    save_table(strategic, "vdb_strategic_decision")
    save_table(mc_summary, "vdb_monte_carlo_summary")
    save_table(comparison, "vdb_vs_idb_only_cost")
    viz.plot_strategic_decision(df_multi)
    viz.plot_vdb_cost_comparison(comparison)
    viz.plot_bumped_by_class(mc_summary)
    viz.plot_idb_probability(mc_summary)
    viz.plot_cost_distribution(mc)
    log.info("  %d simulated flights | mean IDB-only cost $%.2f -> with VDB $%.2f (saving %.1f%%)",
             len(mc), mc["idb_only_cost"].mean(), mc["total_disruption_cost"].mean(),
             100 * mc["cost_saving_vs_idb_only"].mean() / max(mc["idb_only_cost"].mean(), 1e-9))
    log.info("  done in %.1fs", time.time() - t)

    # ------------------------------------------------------------------ 5
    t = stage("5/5  Sensitivity: class-specific volunteer acceptance profiles")
    sweep = vb.run_profile_sweep(df_multi, n_sim=sizes["profile"], seed=config.SEED_PROFILE)
    agg = vb.summarize_profiles(sweep)
    save_table(agg, "vdb_profile_summary")
    viz.plot_profile_cost_composition(agg)
    viz.plot_profile_class_breakdown(agg)
    viz.plot_tail_risk(agg)
    viz.plot_cost_saving_frontier(agg)
    log.info("\n%s", agg[["profile", "P_IDB", "E_VDB", "E_IDB", "E_total_cost", "P95_total_cost",
                          "cost_reduction_pct"]].round(3).to_string(index=False))

    sweep_1d = vb.run_single_class_sweep(df_multi, n_sim=sizes["sweep_1d"])
    save_table(sweep_1d, "vdb_single_class_sweep")
    viz.plot_single_class_sensitivity(sweep_1d)

    grid = vb.run_2d_grid(df_multi, n_sim=sizes["grid_2d"])
    save_table(grid, "vdb_main_first_grid")
    viz.plot_sensitivity_heatmap(grid)
    log.info("  done in %.1fs", time.time() - t)

    n_tables = len(list(config.TABLES_DIR.glob("*.csv")))
    n_figs = len(list(config.FIGURES_DIR.glob("*.png")))
    log.info("Pipeline finished: %d tables in %s, %d figures in %s",
             n_tables, config.TABLES_DIR, n_figs, config.FIGURES_DIR)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=list(config.SIM_SIZES), default="default",
                        help="Monte Carlo size: quick (smoke test), default, or full (notebook sizes).")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")
    t0 = time.time()
    main(args.mode)
    log.info("Total runtime: %.1fs", time.time() - t0)
