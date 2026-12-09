"""Single source of truth for paths, constants, scenarios and RNG seeds.

Every other module imports its parameters from here so that the whole project
uses one consistent set of numbers.
"""
from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths (all anchored to the repository root)
# --------------------------------------------------------------------------- #
ROOT_DIR: Path = Path(__file__).resolve().parents[1]
DATA_DIR: Path = ROOT_DIR / "data"
PROCESSED_DIR: Path = DATA_DIR / "processed"
REPORTS_DIR: Path = ROOT_DIR / "reports"
TABLES_DIR: Path = REPORTS_DIR / "tables"
FIGURES_DIR: Path = REPORTS_DIR / "figures"
PRESENTATION_DIR: Path = REPORTS_DIR / "presentation"

FARES_CSV: Path = DATA_DIR / "T_DB1B_MARKET.csv"      # BTS DB1B market fares (~260 MB)
FLIGHTS_CSV: Path = DATA_DIR / "jfk_flight_data.csv"  # JFK take-off data (Kaggle)
HOTELS_CSV: Path = DATA_DIR / "new_york_hotels.csv"   # NY hotels (Kaggle)
PLANES_CSV: Path = DATA_DIR / "plane_infoo.csv"       # fleet / cabin layout (team-collected)
PARAMETERS_JSON: Path = PROCESSED_DIR / "parameters.json"

# --------------------------------------------------------------------------- #
# Randomness
# --------------------------------------------------------------------------- #
RANDOM_SEED: int = 42

# --------------------------------------------------------------------------- #
# Fares
# --------------------------------------------------------------------------- #
# The original notebooks disagreed: Phase 1 of the single-class notebook gives
# $248.78 (all Delta NYC <=3h fares), overbooking-4 gave $249.43 (a pre-filtered
# data.csv restricted to MARKET_FARE > 0 and 7 carrier-group codes). We use
# $248.78 everywhere (it is the figure in the formulation tables and Phase 6).
BASE_FARE: float = 248.78
MULTIPLIER_COMFORT: float = 1.42
MULTIPLIER_FIRST: float = 2.97
CLASS_MULTIPLIERS = {"Main": 1.0, "Comfort": MULTIPLIER_COMFORT, "First": MULTIPLIER_FIRST}

FARE_ORIGINS = ["JFK", "LGA", "EWR"]
DELTA_CARRIER_GROUPS = ["--:DL", "DL", "DL:DL", "DL:DL:DL", "DL:--", "DL:DL:--",
                        "DL:--:DL", "DL:DL:--:DL:DL"]

# --------------------------------------------------------------------------- #
# Denied-boarding (IDB) cost parameters
# --------------------------------------------------------------------------- #
HOTEL_COST: float = 169.21
TAXI_COST: float = 15.70
MEAL_COST: float = 30.00
EXTRA_STAY: float = HOTEL_COST + TAXI_COST + MEAL_COST

# Probability that a bumped passenger is delayed <=1h / 1-2h / >2h
P_DELAY_0_1H: float = 0.26
P_DELAY_1_2H: float = 0.25
P_DELAY_2H_PLUS: float = 0.49

# Haversine / taxi model used for hotel & taxi estimation
JFK_LAT: float = 40.6399
JFK_LON: float = -73.7787
HOTEL_RADIUS_KM: float = 5.0
TAXI_BASE: float = 3.00
TAXI_PER_KM: float = 2.19
TAXI_SURCHARGE: float = 3.00
TAXI_TIP: float = 0.20


def expected_idb_penalty(fare: float, extra_stay: float = EXTRA_STAY) -> float:
    """Expected IDB compensation per bumped passenger paying ``fare``.

    kappa = pi1*0 + pi2*2*fare + pi3*(4*fare + hotel + taxi + meal)
    """
    return (P_DELAY_0_1H * 0.0
            + P_DELAY_1_2H * 2.0 * fare
            + P_DELAY_2H_PLUS * (4.0 * fare + extra_stay))


def class_fares(base_fare: float = BASE_FARE) -> dict[str, float]:
    """Fare per cabin class (Main, Comfort, First)."""
    return {k: base_fare * m for k, m in CLASS_MULTIPLIERS.items()}


def class_penalties(base_fare: float = BASE_FARE) -> dict[str, float]:
    """Expected IDB penalty per bumped passenger for each cabin class."""
    return {k: expected_idb_penalty(f) for k, f in class_fares(base_fare).items()}


# --------------------------------------------------------------------------- #
# Show-up scenarios: list of (probability, show-up rate)
# --------------------------------------------------------------------------- #
SHOW_UP_RATES = [0.95, 0.90, 0.85]            # constant-rate analysis
SCENARIOS_MAIN = [(0.10, 0.85), (0.25, 0.90), (0.60, 0.95), (0.05, 1.00)]
SCENARIOS_COMFORT = [(0.05, 0.88), (0.20, 0.92), (0.65, 0.96), (0.10, 1.00)]
SCENARIOS_FIRST = [(0.05, 0.92), (0.15, 0.95), (0.65, 0.98), (0.15, 1.00)]
SCENARIOS_SINGLE = SCENARIOS_MAIN
CLASS_SCENARIOS = {"Main": SCENARIOS_MAIN, "Comfort": SCENARIOS_COMFORT, "First": SCENARIOS_FIRST}

# Case-study aircraft used for the revenue/cost/profit curves (name, seats)
CASE_STUDY_PLANES = [("Embraer 170", 70), ("Canadair RJ 900", 86),
                     ("Airbus A220-300", 130), ("Airbus A321", 194)]

# --------------------------------------------------------------------------- #
# Optimisation settings
# --------------------------------------------------------------------------- #
MAX_EXTRA_SINGLE: int = 100      # enumeration bound, single-class
MAX_EXTRA_MULTI: int = 50        # x_k upper bound, multi-class ILP
PRIORITY_ALPHA: float = 0.10     # b_first <= alpha * (b_comfort + b_main)
UPGRADE_GAMMA: float = 0.10      # upgrade opportunity cost fraction

# --------------------------------------------------------------------------- #
# Voluntary denied boarding (VDB) / Monte Carlo
# --------------------------------------------------------------------------- #
CLASS_ORDER = ["Main", "Comfort", "First"]     # operational bumping priority
VOUCHER_TIERS = [250.0, 350.0, 450.0, 550.0]
VOLUNTEER_PROBABILITY: float = 0.01            # base layer: 1% submit the form

# P(tier | passenger volunteers) in the base Monte Carlo layer
VDB_FORM_PROBS_BASE = {
    "Main": [0.05, 0.15, 0.35, 0.45],
    "Comfort": [0.03, 0.12, 0.35, 0.50],
    "First": [0.02, 0.08, 0.30, 0.60],
}
# Class-specific tier distributions used in the sensitivity analysis
VDB_FORM_PROBS_SENSITIVITY = {
    "Main": [0.05, 0.20, 0.40, 0.35],
    "Comfort": [0.03, 0.12, 0.35, 0.50],
    "First": [0.01, 0.04, 0.25, 0.70],
}
# Named behavioural profiles: class -> volunteer acceptance probability
VDB_PROFILES = {
    "IDB-only": {"Main": 0.00, "Comfort": 0.00, "First": 0.00},
    "Low uptake": {"Main": 0.05, "Comfort": 0.02, "First": 0.01},
    "Realistic": {"Main": 0.15, "Comfort": 0.06, "First": 0.02},
    "Good uptake": {"Main": 0.30, "Comfort": 0.12, "First": 0.04},
    "High uptake": {"Main": 0.50, "Comfort": 0.20, "First": 0.06},
    "Ideal uptake": {"Main": 0.70, "Comfort": 0.30, "First": 0.08},
}
SWEEP_1D_VALUES = [0.00, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]
GRID_P_MAIN = [0.00, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70]
GRID_P_FIRST = [0.00, 0.02, 0.04, 0.06, 0.08, 0.10, 0.15, 0.20]

# Simulation sizes (flights per route). "full" reproduces the notebooks;
# "default" is faster and gives very similar averages; "quick" is a smoke test.
SIM_SIZES = {
    "full": {"base": 3000, "profile": 5000, "sweep_1d": 3000, "grid_2d": 2000},
    "default": {"base": 3000, "profile": 1000, "sweep_1d": 300, "grid_2d": 200},
    "quick": {"base": 300, "profile": 100, "sweep_1d": 30, "grid_2d": 20},
}
# Seeds of the individual Monte Carlo stages (as in the notebooks)
SEED_BASE_MC: int = 123
SEED_PROFILE: int = 7
SEED_SWEEP_1D: int = 99
SEED_GRID_2D: int = 77

# --------------------------------------------------------------------------- #
# Plot settings
# --------------------------------------------------------------------------- #
FIG_DPI: int = 300
