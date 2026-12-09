"""Parameter estimation from the raw CSV datasets.

Each estimator reads one dataset and returns the estimated value(s) together
with the series needed for plotting. :func:`estimate_all_parameters` runs them
all, falls back to the constants in :mod:`src.config` when a raw file is
missing, and writes ``data/processed/parameters.json``.
"""
from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src import config

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Fleet
# --------------------------------------------------------------------------- #
def load_fleet(path: Path = config.PLANES_CSV) -> pd.DataFrame:
    """Load the fleet table (one row per airport / aircraft model pair)."""
    if not path.exists():
        raise FileNotFoundError(f"Fleet file not found: {path}")
    df = pd.read_csv(path)
    df.columns = (df.columns.str.replace('"', "", regex=False)
                  .str.replace("﻿", "", regex=False).str.strip())
    return df


def estimate_fleet_capacity(df_planes: pd.DataFrame) -> tuple[float, pd.DataFrame]:
    """Route-weighted average seats per route and a per-model summary.

    Returns
    -------
    avg_seats_per_route : float
    summary : DataFrame with Route_Count, Seats, Total_Capacity per aircraft model
    """
    summary = (df_planes.groupby("plane model")
               .agg(Route_Count=("plane model", "count"), Seats=("no of seats", "first"))
               .reset_index())
    summary["Total_Capacity"] = summary["Route_Count"] * summary["Seats"]
    avg = summary["Total_Capacity"].sum() / summary["Route_Count"].sum()
    return float(avg), summary


def route_capacity_table(df_planes: pd.DataFrame) -> pd.DataFrame:
    """Average capacity (int) per destination airport, used by the single-class LP."""
    out = df_planes.groupby("airport")["no of seats"].mean().astype(int).reset_index()
    out.columns = ["Route", "Capacity"]
    return out


# --------------------------------------------------------------------------- #
# Fares
# --------------------------------------------------------------------------- #
def estimate_base_fare(fares_csv: Path, destinations: list[str],
                       chunksize: int = 1_000_000) -> tuple[float, pd.Series]:
    """Mean Delta fare out of JFK/LGA/EWR to the fleet's destinations.

    The raw DB1B file is ~260 MB, so it is streamed in chunks and only the
    required columns are loaded.

    Returns
    -------
    mean_fare : float
    fares : sorted Series of individual market fares (for plotting)
    """
    cols = ["ORIGIN", "DEST", "OP_CARRIER_GROUP", "MARKET_FARE"]
    parts = []
    for chunk in pd.read_csv(fares_csv, usecols=cols, chunksize=chunksize):
        mask = (chunk["ORIGIN"].isin(config.FARE_ORIGINS)
                & chunk["DEST"].isin(destinations)
                & chunk["OP_CARRIER_GROUP"].isin(config.DELTA_CARRIER_GROUPS))
        parts.append(chunk.loc[mask, "MARKET_FARE"])
    fares = pd.concat(parts).dropna().sort_values().reset_index(drop=True)
    return float(fares.mean()), fares


# --------------------------------------------------------------------------- #
# Delays between consecutive flights
# --------------------------------------------------------------------------- #
def estimate_delay_probabilities(flights_csv: Path, destinations: list[str]) -> dict[str, float]:
    """Probability of waiting <=1h, 1-2h, >2h for the next flight to the same destination."""
    df = pd.read_csv(flights_csv)
    df = df[df["DEST"].isin(destinations)].copy()
    # Data covers Nov, Dec (2019) and Jan (2020)
    df["Year"] = np.where(df["MONTH"] >= 11, 2019, 2020)
    date = pd.to_datetime({"year": df["Year"], "month": df["MONTH"], "day": df["DAY_OF_MONTH"]})
    df["Datetime"] = date + pd.to_timedelta(df["CRS_DEP_M"], unit="m")
    df = df.sort_values(["DEST", "Datetime"])
    nxt = df.groupby("DEST")["Datetime"].shift(-1)
    gaps = ((nxt - df["Datetime"]).dt.total_seconds() / 3600).dropna()
    n = len(gaps)
    return {
        "n_gaps": int(n),
        "p_0_1h": float((gaps <= 1).sum() / n),
        "p_1_2h": float(((gaps > 1) & (gaps <= 2)).sum() / n),
        "p_2h_plus": float((gaps > 2).sum() / n),
    }


# --------------------------------------------------------------------------- #
# Hotel & taxi costs
# --------------------------------------------------------------------------- #
def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two points on Earth, in km."""
    r = 6371.0
    lat1, lon1, lat2, lon2 = map(math.radians, (lat1, lon1, lat2, lon2))
    a = (math.sin((lat2 - lat1) / 2) ** 2
         + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2)
    return r * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def estimate_hotel_taxi_costs(hotels_csv: Path) -> tuple[float, float, pd.DataFrame]:
    """Average hotel rate and taxi cost for hotels within 5 km of JFK.

    Returns
    -------
    avg_hotel, avg_taxi, df_jfk (hotels with ``avg_price`` and ``taxi_cost`` columns)
    """
    df = pd.read_csv(hotels_csv, encoding="latin1")
    df["distance_km"] = [haversine_km(config.JFK_LAT, config.JFK_LON, la, lo)
                         for la, lo in zip(df["latitude"], df["longitude"])]
    near = df[df["distance_km"] <= config.HOTEL_RADIUS_KM].copy()
    near["avg_price"] = (near["low_rate"] + near["high_rate"]) / 2
    near["taxi_cost"] = ((config.TAXI_BASE + config.TAXI_PER_KM * near["distance_km"]
                          + config.TAXI_SURCHARGE) * (1 + config.TAXI_TIP))
    return float(near["avg_price"].dropna().mean()), float(near["taxi_cost"].dropna().mean()), near


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
@dataclass
class EstimationResult:
    """Container for estimated parameters and the series used for plotting."""
    parameters: dict[str, Any] = field(default_factory=dict)
    fares: pd.Series | None = None
    fleet_summary: pd.DataFrame | None = None
    hotels: pd.DataFrame | None = None
    notes: list[str] = field(default_factory=list)


def _fallback(res: EstimationResult, name: str, path: Path) -> None:
    msg = f"Raw file missing: {path.name} -> falling back to config constants for {name}."
    log.warning(msg)
    res.notes.append(msg)


def estimate_all_parameters(save: bool = True) -> EstimationResult:
    """Estimate every parameter from raw data, falling back to config values.

    The *estimated* values are recorded next to the *config* values used by the
    models; any discrepancy is logged. The models themselves always read
    :mod:`src.config`, which keeps the whole project on one consistent set.
    """
    res = EstimationResult()
    df_planes = load_fleet()
    destinations = df_planes["airport"].dropna().unique().tolist()
    avg_seats, res.fleet_summary = estimate_fleet_capacity(df_planes)
    p: dict[str, Any] = {"avg_seats_per_route": round(avg_seats, 2),
                         "n_fleet_rows": int(len(df_planes))}

    # --- fares ---
    p["base_fare_config"] = config.BASE_FARE
    if config.FARES_CSV.exists():
        log.info("Estimating base fare from %s (streaming ~260 MB)...", config.FARES_CSV.name)
        mean_fare, res.fares = estimate_base_fare(config.FARES_CSV, destinations)
        p["base_fare_estimated_mean"] = round(mean_fare, 2)
        p["base_fare_estimated_median"] = round(float(res.fares.median()), 2)
        p["n_fare_observations"] = int(len(res.fares))
        if abs(mean_fare - config.BASE_FARE) > 0.5:
            note = (f"Estimated mean fare ${mean_fare:.2f} differs from config BASE_FARE "
                    f"${config.BASE_FARE:.2f}; models use the config value.")
            log.warning(note)
            res.notes.append(note)
    else:
        _fallback(res, "base fare", config.FARES_CSV)
        p["base_fare_estimated_mean"] = None

    # --- delay probabilities ---
    p["delay_probabilities_config"] = [config.P_DELAY_0_1H, config.P_DELAY_1_2H, config.P_DELAY_2H_PLUS]
    if config.FLIGHTS_CSV.exists():
        d = estimate_delay_probabilities(config.FLIGHTS_CSV, destinations)
        p["delay_probabilities_estimated"] = {k: round(v, 4) if isinstance(v, float) else v
                                              for k, v in d.items()}
    else:
        _fallback(res, "delay probabilities", config.FLIGHTS_CSV)
        p["delay_probabilities_estimated"] = None

    # --- hotel / taxi ---
    p["hotel_cost_config"] = config.HOTEL_COST
    p["taxi_cost_config"] = config.TAXI_COST
    p["meal_cost_config"] = config.MEAL_COST
    if config.HOTELS_CSV.exists():
        hotel, taxi, res.hotels = estimate_hotel_taxi_costs(config.HOTELS_CSV)
        p["hotel_cost_estimated"] = round(hotel, 2)
        p["taxi_cost_estimated"] = round(taxi, 2)
        p["n_hotels_within_5km"] = int(len(res.hotels))
    else:
        _fallback(res, "hotel/taxi costs", config.HOTELS_CSV)
        p["hotel_cost_estimated"] = p["taxi_cost_estimated"] = None

    # --- derived constants used by the models ---
    p["class_multipliers"] = config.CLASS_MULTIPLIERS
    p["class_fares"] = {k: round(v, 2) for k, v in config.class_fares().items()}
    p["class_expected_idb_penalty"] = {k: round(v, 2) for k, v in config.class_penalties().items()}
    p["extra_stay_cost"] = round(config.EXTRA_STAY, 2)
    p["random_seed"] = config.RANDOM_SEED

    res.parameters = p
    if save:
        config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        with open(config.PARAMETERS_JSON, "w", encoding="utf-8") as fh:
            json.dump(p, fh, indent=2)
        log.info("Parameters written to %s", config.PARAMETERS_JSON)
    return res
