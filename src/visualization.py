"""All plotting functions. Charts are rendered headlessly and saved to ``reports/figures/``.

Every function takes already-computed DataFrames (no optimisation or simulation
happens here), writes ``<name>.png`` at 300 DPI and returns the file path.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # headless backend: never call plt.show()

from pathlib import Path  # noqa: E402
from typing import Mapping, Sequence  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import config  # noqa: E402

BG = "#F7F9FC"
CLASS_COLORS = {"Main": "#2ca02c", "Comfort": "#1f77b4", "First": "#d62728"}
RATE_COLORS = {0.95: "#1f77b4", 0.90: "#ff7f0e", 0.85: "#2ca02c"}


def save_figure(fig: plt.Figure, name: str, out_dir: Path | None = None) -> Path:
    """Save ``fig`` as ``<out_dir>/<name>.png`` (300 DPI, tight bbox) and close it."""
    out_dir = Path(out_dir) if out_dir else config.FIGURES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.png"
    fig.savefig(path, dpi=config.FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def _style(ax: plt.Axes, grid_axis: str = "both") -> None:
    ax.grid(True, axis=grid_axis, linestyle="--", alpha=0.5)
    for sp in ax.spines.values():
        sp.set_edgecolor("gray")


def _plane_labels(df: pd.DataFrame) -> list[str]:
    return (df["Plane"] + "\n" + df["Total_Seats"].astype(int).astype(str) + " seats").tolist()


# --------------------------------------------------------------------------- #
# Phase 1: data estimation
# --------------------------------------------------------------------------- #
def plot_fare_distribution(fares: pd.Series, out_dir: Path | None = None) -> Path:
    """Sorted Delta market fares with the mean fare line."""
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.scatter(fares.index, fares, color="lightblue", s=10, label="Fares")
    ax.axhline(fares.mean(), color="orange", linestyle="--", linewidth=2,
               label=f"Mean fare: ${fares.mean():.2f}")
    ax.set_title("Delta Flight Market Fares (NYC Origin, <= 3 Hours)", fontsize=14)
    ax.set_xlabel("Index of tickets (sorted by price)")
    ax.set_ylabel("Fare ($)")
    ax.legend(loc="upper left")
    _style(ax)
    return save_figure(fig, "01_fare_distribution", out_dir)


def plot_fleet_capacity(fleet_summary: pd.DataFrame, out_dir: Path | None = None) -> Path:
    """Routes assigned and seats per aircraft model."""
    fig, axes = plt.subplots(2, 1, figsize=(8, 8))
    by_routes = fleet_summary.sort_values("Route_Count", ascending=False)
    by_seats = fleet_summary.sort_values("Seats", ascending=False)
    axes[0].bar(by_routes["plane model"], by_routes["Route_Count"], color="#2ca02c")
    axes[0].set_title("Number of Routes Assigned by Airplane Model")
    axes[0].set_ylabel("Number of routes")
    axes[1].bar(by_seats["plane model"], by_seats["Seats"], color="#ff7f0e")
    axes[1].set_title("Number of Seats per Airplane Model")
    axes[1].set_ylabel("Number of seats")
    for ax in axes:
        ax.tick_params(axis="x", rotation=45)
        for lbl in ax.get_xticklabels():
            lbl.set_ha("right")
        _style(ax, "y")
    fig.tight_layout(pad=2.0)
    return save_figure(fig, "02_fleet_capacity", out_dir)


def plot_hotel_taxi_costs(hotels: pd.DataFrame, out_dir: Path | None = None) -> Path:
    """Hotel rates and estimated taxi costs for hotels within 5 km of JFK."""
    hotel = hotels["avg_price"].dropna().reset_index(drop=True)
    taxi = hotels["taxi_cost"].dropna().reset_index(drop=True)
    fig, axes = plt.subplots(2, 1, figsize=(8, 8))
    axes[0].plot(hotel.index, hotel, marker="s", color="#2ca02c", label="Hotel rate")
    axes[0].axhline(hotel.mean(), color="black", linestyle="--", label=f"Avg hotel: ${hotel.mean():.2f}")
    axes[0].set_title("Hotel Average Rates (within 5 km of JFK)")
    axes[0].set_ylabel("Rate ($)")
    axes[1].plot(taxi.index, taxi, marker="o", color="#1f77b4", label="Taxi cost")
    axes[1].axhline(taxi.mean(), color="black", linestyle="--", label=f"Avg taxi: ${taxi.mean():.2f}")
    axes[1].set_title("Estimated Taxi Costs to Hotels (within 5 km of JFK)")
    axes[1].set_ylabel("Cost ($)")
    for ax in axes:
        ax.legend()
        _style(ax)
    fig.tight_layout(pad=2.0)
    return save_figure(fig, "03_hotel_taxi_costs", out_dir)


# --------------------------------------------------------------------------- #
# Phase 2: single-class model
# --------------------------------------------------------------------------- #
def plot_constant_rate_extra_vs_capacity(df: pd.DataFrame, out_dir: Path | None = None) -> Path:
    """Optimal extra tickets vs capacity for each constant show-up rate."""
    fig, ax = plt.subplots(figsize=(8, 5))
    offsets = {0.95: 10, 0.90: -15, 0.85: 12}
    for rate in sorted(df["Show_Up_Rate"].unique(), reverse=True):
        d = (df[df["Show_Up_Rate"] == rate].groupby("Capacity")["Optimal_Extra"].max()
             .reset_index().sort_values("Capacity"))
        color = RATE_COLORS.get(rate, None)
        ax.plot(d["Capacity"], d["Optimal_Extra"], marker="o", color=color, linewidth=2.5,
                label=f"{int(round(rate * 100))}% show-up rate")
        for cap, val in zip(d["Capacity"], d["Optimal_Extra"]):
            ax.annotate(int(val), (cap, val), textcoords="offset points",
                        xytext=(0, offsets.get(rate, 10)), ha="center", fontsize=9,
                        fontweight="bold", color=color)
    ax.set_title("Optimal extra tickets sold vs. plane capacity (constant show-up rate)")
    ax.set_xlabel("Plane capacity (seats)")
    ax.set_ylabel("Optimal extra tickets sold")
    ax.legend(title="Show-up rate", loc="upper left")
    _style(ax)
    return save_figure(fig, "04_constant_rate_extra_vs_capacity", out_dir)


def plot_scenario_extra_vs_capacity(df: pd.DataFrame, out_dir: Path | None = None) -> Path:
    """Optimal extra tickets vs capacity under scenario-based show-up rates."""
    d = df.groupby("Capacity")["Optimal_Extra"].max().reset_index().sort_values("Capacity")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(d["Capacity"], d["Optimal_Extra"], marker="s", color="red", linewidth=2.5)
    for cap, val in zip(d["Capacity"], d["Optimal_Extra"]):
        ax.annotate(int(val), (cap, val), textcoords="offset points", xytext=(0, 10),
                    ha="center", fontsize=10, fontweight="bold", color="red")
    ax.set_xlim(d["Capacity"].min() - 10, d["Capacity"].max() + 10)
    ax.set_ylim(-0.5, d["Optimal_Extra"].max() + 1)
    ax.set_title("Optimal Extra Tickets Sold vs. Plane Capacity\n(Scenario-Based Show-Up Rates)")
    ax.set_xlabel("Plane capacity (seats)")
    ax.set_ylabel("Optimal extra tickets sold")
    _style(ax)
    return save_figure(fig, "05_scenario_extra_vs_capacity", out_dir)


def plot_plane_profit_curves(summary: pd.DataFrame, curves: Mapping[str, pd.DataFrame],
                             out_dir: Path | None = None) -> Path:
    """2x2 revenue / expected bumping cost / net profit curves for four aircraft."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for ax, (_, row) in zip(axes.flatten(), summary.iterrows()):
        c = curves[row["Plane"]]
        ax.plot(c["x"], c["Additional_Revenue"], marker="o", markersize=4, color="#1f77b4",
                label="Additional revenue")
        ax.plot(c["x"], c["Expected_Bumping_Cost"], marker="^", markersize=4, color="#d62728",
                label="Expected bumping cost")
        ax.plot(c["x"], c["Net_Additional_Profit"], marker="s", markersize=4, color="#2ca02c",
                label="Net additional profit")
        ax.axvline(row["Optimal_Extra"], color="black", linestyle="--",
                   label=f"Optimal: {int(row['Optimal_Extra'])} tickets")
        ax.set_title(f"{row['Plane']} | Capacity: {int(row['Capacity'])}\n"
                     f"Max additional profit: ${row['Max_Additional_Profit']:.0f}")
        ax.set_xlabel("Additional tickets sold")
        ax.set_ylabel("USD")
        ax.legend(fontsize=8, loc="upper left")
        _style(ax)
    fig.suptitle("How Optimal Overbooking Changes with Plane Size (Scenario-Based LP)", fontsize=15)
    fig.tight_layout()
    return save_figure(fig, "06_plane_profit_curves", out_dir)


# --------------------------------------------------------------------------- #
# Phase 3: multi-class model
# --------------------------------------------------------------------------- #
def plot_penalty_breakdown(base_fare: float = config.BASE_FARE, out_dir: Path | None = None) -> Path:
    """Stacked expected IDB penalty per bumped passenger, by cabin class."""
    classes = ["Main", "Comfort", "First"]
    fares = [config.class_fares(base_fare)[c] for c in classes]
    c200 = [config.P_DELAY_1_2H * 2 * f for f in fares]
    c400 = [config.P_DELAY_2H_PLUS * 4 * f for f in fares]
    cext = [config.P_DELAY_2H_PLUS * config.EXTRA_STAY for _ in fares]
    x = np.arange(len(classes))
    fig, ax = plt.subplots(figsize=(8, 5), facecolor=BG)
    ax.set_facecolor(BG)
    ax.bar(x, c200, 0.45, color="#5B8DD9", label="200% fare (delay 1-2 h)")
    ax.bar(x, c400, 0.45, bottom=c200, color="#E05C5C", label="400% fare (delay > 2 h)")
    ax.bar(x, cext, 0.45, bottom=[a + b for a, b in zip(c200, c400)], color="#F5A623",
           label=f"Hotel + taxi + meal (${config.EXTRA_STAY:.2f})")
    for xi, tot in zip(x, [a + b + c for a, b, c in zip(c200, c400, cext)]):
        ax.text(xi, tot + 15, f"${tot:.2f}", ha="center", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(["Main Cabin", "Comfort+", "First"])
    ax.set_ylabel("Expected IDB penalty per bumped passenger ($)")
    ax.set_title("Expected Denied-Boarding Penalty Breakdown by Class")
    ax.legend(loc="upper left")
    _style(ax, "y")
    return save_figure(fig, "07_penalty_breakdown", out_dir)


def plot_single_vs_multiclass(df: pd.DataFrame, out_dir: Path | None = None) -> Path:
    """Average net gain per aircraft size: single-class baseline vs multi-class model."""
    d = df.groupby("Total_Seats")[["Net_Gain_Single", "Net_Gain"]].mean().reset_index()
    x, w = np.arange(len(d)), 0.35
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(x - w / 2, d["Net_Gain_Single"], w, label="Single-class baseline", color="#ff7f0e", alpha=0.85)
    ax.bar(x + w / 2, d["Net_Gain"], w, label="Multi-class + substitution", color="#1f77b4", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(c)} seats" for c in d["Total_Seats"]], rotation=30, ha="right")
    ax.set_ylabel("Average net additional profit ($)")
    ax.set_title("Single-Class vs. Multi-Class with Substitution\nNet Additional Profit by Aircraft Size")
    ax.legend()
    _style(ax, "y")
    return save_figure(fig, "08_single_vs_multiclass", out_dir)


def plot_extra_by_class(df: pd.DataFrame, out_dir: Path | None = None) -> Path:
    """Optimal extra tickets per cabin class, averaged by aircraft size."""
    d = df.groupby("Total_Seats")[["Extra_First", "Extra_Comfort", "Extra_Main"]].mean().reset_index()
    x, w = np.arange(len(d)), 0.25
    fig, ax = plt.subplots(figsize=(11, 5))
    for off, col, lab, color in [(-w, "Extra_First", "First", CLASS_COLORS["First"]),
                                 (0, "Extra_Comfort", "Comfort+", CLASS_COLORS["Comfort"]),
                                 (w, "Extra_Main", "Main", CLASS_COLORS["Main"])]:
        bars = ax.bar(x + off, d[col], w, label=lab, color=color, alpha=0.85)
        for b in bars:
            if b.get_height() > 0:
                ax.annotate(f"{b.get_height():.1f}", (b.get_x() + b.get_width() / 2, b.get_height()),
                            xytext=(0, 4), textcoords="offset points", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(c)} seats" for c in d["Total_Seats"]], rotation=30, ha="right")
    ax.set_ylabel("Optimal extra tickets (avg per capacity group)")
    ax.set_title("Multi-Class Overbooking: Optimal Extra Tickets by Cabin Class\n"
                 "(Scenario-Based Show-Up, With Substitution)")
    ax.legend()
    _style(ax, "y")
    return save_figure(fig, "09_extra_tickets_by_class", out_dir)


def plot_substitution_gain(df: pd.DataFrame, out_dir: Path | None = None) -> Path:
    """Net gain with vs. without cabin substitution."""
    d = df.groupby("Total_Seats")[["Net_Gain_NoSub", "Net_Gain"]].mean().reset_index()
    x, w = np.arange(len(d)), 0.35
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(x - w / 2, d["Net_Gain_NoSub"], w, label="Without substitution", color="#ff7f0e", alpha=0.85)
    ax.bar(x + w / 2, d["Net_Gain"], w, label="With substitution", color="#1f77b4", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(c)} seats" for c in d["Total_Seats"]], rotation=30, ha="right")
    ax.set_ylabel("Average net additional profit ($)")
    ax.set_title("Impact of Multi-Class Substitution on Net Overbooking Profit")
    ax.legend()
    _style(ax, "y")
    return save_figure(fig, "10_substitution_gain", out_dir)


# --------------------------------------------------------------------------- #
# Phase 6: Monte Carlo VDB
# --------------------------------------------------------------------------- #
def plot_strategic_decision(df: pd.DataFrame, out_dir: Path | None = None) -> Path:
    """Total extra tickets chosen by the ILP (fixed input of the Monte Carlo layer)."""
    d = df.sort_values("Total_Seats").drop_duplicates(["Plane", "Total_Seats"]).copy()
    d["Total_Extra"] = d["Extra_First"] + d["Extra_Comfort"] + d["Extra_Main"]
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(_plane_labels(d), d["Total_Extra"], color="#1f77b4")
    ax.tick_params(axis="x", rotation=30)
    for lbl in ax.get_xticklabels():
        lbl.set_ha("right")
    ax.set_ylabel("Total optimal extra tickets sold")
    ax.set_title("Strategic ILP Overbooking Decision Used Before Voluntary Bumping")
    _style(ax, "y")
    return save_figure(fig, "11_strategic_decision", out_dir)


def plot_vdb_cost_comparison(comp: pd.DataFrame, out_dir: Path | None = None) -> Path:
    """Average disruption cost per flight: IDB-only vs voluntary bumping."""
    d = comp.sort_values("Total_Seats")
    x, w = np.arange(len(d)), 0.35
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(x - w / 2, d["Avg_IDB_Only_Cost"], w, label="IDB-only benchmark", color="#E05C5C")
    ax.bar(x + w / 2, d["Avg_With_Voluntary_Cost"], w, label="With voluntary bumping", color="#5B8DD9")
    ax.set_xticks(x)
    ax.set_xticklabels(_plane_labels(d), rotation=30, ha="right")
    ax.set_ylabel("Average disruption cost per flight ($)")
    ax.set_title("Monte Carlo: Expected Disruption Cost With and Without Voluntary Bumping")
    ax.legend()
    _style(ax, "y")
    return save_figure(fig, "12_vdb_cost_comparison", out_dir)


def plot_bumped_by_class(summary: pd.DataFrame, out_dir: Path | None = None) -> Path:
    """Expected VDB and IDB passengers by class per 100 flights (stacked)."""
    d = summary.sort_values("Total_Seats").reset_index(drop=True)
    x, w = np.arange(len(d)), 0.36
    fig, ax = plt.subplots(figsize=(13, 5.5))
    bottom_v = np.zeros(len(d))
    bottom_i = np.zeros(len(d))
    for c in config.CLASS_ORDER:
        v = d[f"VDB_{c}_per_100_flights"].to_numpy()
        i = d[f"IDB_{c}_per_100_flights"].to_numpy()
        ax.bar(x - w / 2, v, w, bottom=bottom_v, color=CLASS_COLORS[c], alpha=0.85, label=f"VDB {c}")
        ax.bar(x + w / 2, i, w, bottom=bottom_i, color=CLASS_COLORS[c], alpha=0.55,
               hatch="//", label=f"IDB {c}")
        bottom_v += v
        bottom_i += i
    for xi, v, i in zip(x, bottom_v, bottom_i):
        ax.text(xi - w / 2, v, f"{v:.0f}", ha="center", va="bottom", fontsize=8)
        ax.text(xi + w / 2, i, f"{i:.0f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(_plane_labels(d), rotation=30, ha="right")
    ax.set_ylabel("Expected bumped passengers per 100 flights")
    ax.set_title("Monte Carlo: VDB and IDB Passengers by Cabin Class per 100 Flights")
    ax.legend(ncol=3, fontsize=9)
    _style(ax, "y")
    return save_figure(fig, "13_bumped_by_class_per_100_flights", out_dir)


def plot_idb_probability(summary: pd.DataFrame, out_dir: Path | None = None) -> Path:
    """Probability of at least one involuntary denied boarding per flight."""
    d = summary.sort_values("Total_Seats").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(12, 5))
    bars = ax.bar(np.arange(len(d)), d["Prob_IDB_%"], color="#E05C5C")
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{b.get_height():.1f}%",
                ha="center", va="bottom", fontsize=8)
    ax.set_xticks(np.arange(len(d)))
    ax.set_xticklabels(_plane_labels(d), rotation=30, ha="right")
    ax.set_ylabel("Probability of at least one IDB (%)")
    ax.set_title("Monte Carlo: Probability of Involuntary Denied Boarding")
    _style(ax, "y")
    return save_figure(fig, "14_idb_probability", out_dir)


def plot_cost_distribution(mc: pd.DataFrame, out_dir: Path | None = None) -> Path:
    """Histogram of the total disruption cost per simulated flight."""
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(mc["total_disruption_cost"], bins=40, color="#5B8DD9", alpha=0.85)
    ax.set_xlabel("Total disruption cost per simulated flight ($)")
    ax.set_ylabel("Frequency")
    ax.set_title("Monte Carlo Distribution of Disruption Cost After Voluntary Bumping")
    _style(ax, "y")
    return save_figure(fig, "15_disruption_cost_distribution", out_dir)


# --------------------------------------------------------------------------- #
# Phase 6 extension: sensitivity analysis
# --------------------------------------------------------------------------- #
def plot_profile_cost_composition(agg: pd.DataFrame, out_dir: Path | None = None) -> Path:
    """VDB voucher vs IDB penalty cost per flight, by behavioural profile."""
    xi = np.arange(len(agg))
    fig, ax = plt.subplots(figsize=(13, 5), facecolor=BG)
    ax.set_facecolor(BG)
    ax.bar(xi, agg["E_vdb_cost"], 0.55, color="#5B8DD9", alpha=0.88, label="VDB voucher cost")
    ax.bar(xi, agg["E_idb_cost"], 0.55, bottom=agg["E_vdb_cost"], color="#E05C5C", alpha=0.88,
           label="IDB penalty cost")
    labels = []
    for i, r in agg.iterrows():
        total = r["E_vdb_cost"] + r["E_idb_cost"]
        txt = f"${total:.0f}" if i == 0 else f"${total:.0f}\n-{r['cost_reduction_pct']:.0f}%"
        ax.text(xi[i], total, txt, ha="center", va="bottom", fontsize=9)
        labels.append("IDB-only baseline" if r["profile"] == "IDB-only" else
                      f"{r['profile']}\nM:{r['p_main']:.2f} / C:{r['p_comfort']:.2f} / F:{r['p_first']:.2f}")
    ax.set_xticks(xi)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Expected disruption cost per flight ($)")
    ax.set_title("Disruption Cost Composition by Volunteer Acceptance Profile\n"
                 "(M = Main, C = Comfort+, F = First)")
    ax.legend(loc="upper right")
    _style(ax, "y")
    return save_figure(fig, "16_profile_cost_composition", out_dir)


def plot_profile_class_breakdown(agg: pd.DataFrame, out_dir: Path | None = None) -> Path:
    """IDB and VDB passengers per 100 flights by class, across profiles."""
    xi = np.arange(len(agg))
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), facecolor=BG)
    for ax, (title, prefix) in zip(axes, [("IDB passengers per 100 flights", "idb"),
                                          ("VDB passengers per 100 flights", "vdb")]):
        ax.set_facecolor(BG)
        bottom = np.zeros(len(agg))
        for c in config.CLASS_ORDER:
            vals = 100 * agg[f"E_{prefix}_{c.lower()}"].to_numpy()
            ax.bar(xi, vals, 0.55, bottom=bottom, label=c, color=CLASS_COLORS[c], alpha=0.85)
            bottom += vals
        ax.set_xticks(xi)
        ax.set_xticklabels([p.replace(" ", "\n") for p in agg["profile"]], fontsize=9)
        ax.set_ylabel("Expected count per 100 flights")
        ax.set_title(title)
        ax.legend(title="Cabin class")
        _style(ax, "y")
    fig.suptitle("IDB and VDB Breakdown by Cabin Class Across Profiles", fontsize=13)
    fig.tight_layout()
    return save_figure(fig, "17_profile_class_breakdown", out_dir)


def plot_single_class_sensitivity(sweep: pd.DataFrame, out_dir: Path | None = None) -> Path:
    """Disruption cost and IDB probability as one class's p_vol varies."""
    styles = {"Main": "o-", "Comfort": "s--", "First": "^:"}
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor=BG)
    for ax, (metric, ylabel, title) in zip(axes, [
            ("E_total_cost", "E[disruption cost per flight] ($)", "Total Disruption Cost vs. p_vol"),
            ("P_IDB", "P(at least one IDB per flight)", "IDB Probability vs. p_vol")]):
        ax.set_facecolor(BG)
        for c in config.CLASS_ORDER:
            sub = sweep[sweep["vary_class"] == c].sort_values("p_swept")
            ax.plot(sub["p_swept"], sub[metric], styles[c], color=CLASS_COLORS[c], linewidth=2.2,
                    markersize=7, label=f"{c} varied (others at Realistic)")
        ax.set_xlabel("p_vol of the varied class")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=9)
        _style(ax)
    fig.suptitle("Single-Class Sensitivity: Effect of Increasing One Class's Acceptance Rate", fontsize=12)
    fig.tight_layout()
    return save_figure(fig, "18_single_class_sensitivity", out_dir)


def plot_sensitivity_heatmap(grid: pd.DataFrame, out_dir: Path | None = None) -> Path:
    """Mean and P95 disruption cost over the Main x First acceptance grid."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), facecolor=BG)
    for ax, (col, title) in zip(axes, [("E_cost", "Mean disruption cost ($)"),
                                       ("P95_cost", "95th-percentile disruption cost ($)")]):
        piv = grid.pivot(index="p_first", columns="p_main", values=col)
        im = ax.imshow(piv.values, aspect="auto", cmap="RdYlGn_r", origin="lower")
        fig.colorbar(im, ax=ax, label="Disruption cost ($)")
        ax.set_xticks(range(len(piv.columns)))
        ax.set_xticklabels([f"{v:.2f}" for v in piv.columns], rotation=45, ha="right")
        ax.set_yticks(range(len(piv.index)))
        ax.set_yticklabels([f"{v:.2f}" for v in piv.index])
        ax.set_xlabel("p_vol Main Cabin")
        ax.set_ylabel("p_vol First Class")
        ax.set_title(title)
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                ax.text(j, i, f"${piv.values[i, j]:.0f}", ha="center", va="center", fontsize=7.5)
    fig.suptitle("Joint Sensitivity to Main and First Class Acceptance Rates "
                 "(Comfort+ fixed at Realistic)", fontsize=12)
    fig.tight_layout()
    return save_figure(fig, "19_sensitivity_heatmap", out_dir)


def plot_tail_risk(agg: pd.DataFrame, out_dir: Path | None = None) -> Path:
    """Mean, P95 and P99 disruption cost by profile."""
    xi, w = np.arange(len(agg)), 0.25
    fig, ax = plt.subplots(figsize=(13, 5), facecolor=BG)
    ax.set_facecolor(BG)
    ax.bar(xi - w, agg["E_total_cost"], w, label="Mean cost", color="#5B8DD9", alpha=0.88)
    ax.bar(xi, agg["P95_total_cost"], w, label="P95 cost", color="#F5A623", alpha=0.88)
    ax.bar(xi + w, agg["P99_total_cost"], w, label="P99 cost", color="#E05C5C", alpha=0.88)
    ax.set_xticks(xi)
    ax.set_xticklabels([p.replace(" ", "\n") for p in agg["profile"]], fontsize=9)
    ax.set_ylabel("Disruption cost per flight ($)")
    ax.set_title("Mean, P95 and P99 Disruption Cost Across Profiles")
    ax.legend()
    _style(ax, "y")
    return save_figure(fig, "20_tail_risk", out_dir)


def plot_cost_saving_frontier(agg: pd.DataFrame, out_dir: Path | None = None) -> Path:
    """Voucher spend vs total saving relative to the IDB-only baseline."""
    fig, ax = plt.subplots(figsize=(9, 6), facecolor=BG)
    ax.set_facecolor(BG)
    ax.scatter(agg["E_vdb_cost"], agg["saving_vs_idb_only"], s=120, c=range(len(agg)),
               cmap="Blues", zorder=5, edgecolors="gray")
    for _, r in agg.iterrows():
        ax.annotate(r["profile"], (r["E_vdb_cost"], r["saving_vs_idb_only"]),
                    textcoords="offset points", xytext=(8, 4), fontsize=9)
    x_max = max(agg["E_vdb_cost"].max(), 1) * 1.3
    ax.plot([0, x_max], [0, x_max], "k--", alpha=0.5, label="Break-even (saving = voucher spend)")
    ax.fill_between([0, x_max], [0, x_max], [0, x_max * 3], alpha=0.07, color="green",
                    label="Net positive region")
    ax.set_xlabel("Expected VDB voucher spend per flight ($)")
    ax.set_ylabel("Expected total saving vs. IDB-only ($)")
    ax.set_title("VDB Cost-Saving Trade-off Frontier\nPoints above the dashed line = net cost reduction")
    ax.legend(fontsize=9)
    _style(ax)
    return save_figure(fig, "21_cost_saving_frontier", out_dir)
