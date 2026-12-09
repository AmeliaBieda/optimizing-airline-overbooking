# Optimizing Airline Overbooking Strategies – Delta Air Lines NYC Operations

An Operations Research project that decides **how many extra tickets** Delta should sell on short-haul
flights out of JFK / LGA / EWR (≤ 3 h), and how the resulting **denied boardings** should be handled.
It combines parameter estimation from public data, single- and multi-class integer linear programs
(PuLP/CBC) and a Monte Carlo simulation of a voluntary-bumping (VDB) operational layer.

## 1. Problem Statement

An empty seat is a perishable resource, but a passenger who shows up and cannot board is expensive.
Airlines therefore sell `x` tickets beyond capacity `C` and trade the marginal revenue of one extra
ticket against the expected denied-boarding (IDB) cost. The project answers:

1. How many extra tickets maximise expected profit for each aircraft/route, given uncertain show-up?
2. How does the answer change with several cabins (First, Comfort+, Main) that have different fares,
   penalties and the possibility to upgrade bumped passengers into free seats of a higher cabin?
3. Given the optimal plan, how much does a voluntary-bumping programme (vouchers of $250–$550) reduce
   the realised disruption cost and tail risk compared with involuntary bumping only?

## 2. Data Sources

| File (in `data/`) | Source | Used for |
|---|---|---|
| `T_DB1B_MARKET.csv` | [BTS DB1B Market](https://www.transtats.bts.gov/tables.asp?QO_VQ=EFI&QO_anzr=Nv4yv0r) | Mean Delta fare NYC → fleet destinations |
| `jfk_flight_data.csv` | [Kaggle – JFK take-off data](https://www.kaggle.com/datasets/deepankurk/flight-take-off-data-jfk-airport) | Gap to the next flight → delay probabilities 0.26 / 0.25 / 0.49 |
| `new_york_hotels.csv` | [Kaggle – New York hotels](https://www.kaggle.com/datasets/gdberrio/new-york-hotels) | Hotel (\$169.21) and taxi (\$15.70) cost within 5 km of JFK |
| `plane_infoo.csv` | Collected by the project team | Aircraft, seats and First / Comfort+ / Main layout per route |

`T_DB1B_MARKET.csv` (~260 MB) is git-ignored; download it from BTS to re-estimate fares. If a raw file
is missing, the pipeline logs a warning and falls back to the constants in `src/config.py`
(`plane_infoo.csv` is required).

## 3. Mathematical Formulation

### 3.1 Single-class LP

Let $x \in \mathbb{Z}_{\ge 0}$ be the number of extra tickets sold, $C$ the aircraft capacity, $p = \$248.78$ the average fare, and $(p_s, r_s)$ the show-up rate scenarios.

Expected IDB penalty per bumped passenger:

$$
\kappa = \pi_1 \cdot 0 + \pi_2 \cdot 2p + \pi_3 \cdot (4p + K_{\text{hotel}} + K_{\text{taxi}} + K_{\text{meal}}), \quad \pi = (0.26,\ 0.25,\ 0.49)
$$

$$
\begin{aligned}
\max_{x} \quad & p(C + x) - \kappa \sum_{s} p_s b_s \\
\text{s.t.} \quad & b_s \ge r_s(C + x) - C, \quad b_s \ge 0, \quad x \in \mathbb{Z}_{\ge 0}
\end{aligned}
$$

The constant-rate model is the special case of a single scenario $(1, r)$ with $r \in \{0.95,\ 0.90,\ 0.85\}$. Overbooking is profitable while $p > r \cdot \kappa$. The scenario set is $\{(0.10, 0.85),\ (0.25, 0.90),\ (0.60, 0.95),\ (0.05, 1.00)\}$.

### 3.2 Multi-class ILP with cabin substitution

Variables $x_f, x_c, x_m ∈ [0, 50]$ (integer), bump variables $b_k^s$, upgrade variables $u_cf^s$, $u_mc^s$.
Fares $p, 1.42p, 2.97p$; penalties $κ_k = κ(p_k)$; class-specific show-up scenarios.


$$
\begin{aligned}
\max_{x_f, x_c, x_m} \quad & \sum_{k} p_k (C_k + x_k) \\
& - \sum_{k} \bar{\kappa}_k \sum_{s} p_s^{(k)} (b_k^s - u_k^s) && \text{(IDB penalties net of upgrades)} \\
& - \sum_{s} p_s^{(c)} u_{cf}^s \delta_{cf} - \sum_{s} p_s^{(m)} u_{mc}^s \delta_{mc} && \text{(upgrade opportunity cost)} \\[6pt]
\text{s.t.} \quad & b_k^s \ge r_s^{(k)} (C_k + x_k) - C_k, \quad b_k^s \ge 0 && \forall k, s \\
& b_f^s \le \alpha (b_c^s + b_m^s) && \text{(priority bumping, } \alpha = 0.10\text{)} \\
& u_{cf}^s \le b_c^s, \quad u_{mc}^s \le b_m^s && \forall s \\
& \sum_{s} u_{cf}^s \le C_f (1 - \bar{r}_f), \quad \sum_{s} u_{mc}^s \le C_c (1 - \bar{r}_c) && \text{(global upgrade pool)} \\
& \delta_{cf} = \gamma (p_f - p_c), \quad \delta_{mc} = \gamma (p_c - p_m), \quad \gamma = 0.10
\end{aligned}
$$

The *global* pool stops one empty seat from being re-used in every scenario. Cabin partitions are fixed
and show-ups are independent across classes in the ILP.

### 3.3 Monte Carlo voluntary-bumping layer

The ILP decision $(x_F*, x_C*, x_M*)$ is held fixed. For each simulated departure:

1. Draw $R_j$ from class scenarios, then $S_j \sim\text{Binomial}(C_j + x_j, R_j)$.
2. $K = \max(0, \sum S_j − \sum C_j)$ passengers must be removed.
3. Each passenger submits the voluntary form with probability $p_vol$ (1 % in the base layer) and picks a
   voucher $q ∈ {250, 350, 450, 550}$ (class-specific tier probabilities). The cheapest bids are accepted
   first; if more are needed the voucher ladder 250 → 550 is climbed (Main → Comfort+ → First).
4. The remaining excess becomes IDB, charged $κ_j$ (Main bumped first, First last).

Disruption cost $= \sum\text{ voucher } + \sum κ_j\cdot\text{IDB}_j$, compared with an **IDB-only benchmark** in which all $K$
removals are involuntary. A sensitivity analysis sweeps six behavioural profiles
(IDB-only … Ideal uptake), one-class-at-a-time $p_vol$ curves and a Main × First heat map (mean and P95 cost).

## 4. Repository Structure

```
optimizing-airline-overbooking/
├── README.md  requirements.txt  .gitignore
├── data/                         raw CSVs (+ processed/parameters.json, generated)
├── src/
│   ├── config.py                 paths, constants, multipliers, scenarios, seeds
│   ├── data_estimation.py        fares, delays, hotel/taxi, fleet capacity
│   ├── models/single_class_lp.py constant & scenario-based PuLP model
│   ├── models/multiclass_lp.py   3-class ILP, substitution, upgrade pool, priority bumping
│   ├── simulation/voluntary_bumping.py  Monte Carlo VDB, IDB-only benchmark, sensitivity
│   └── visualization.py          all plots (headless, 300 DPI)
├── scripts/run_pipeline.py       end-to-end CLI
├── notebooks/sensitivity_dashboard.ipynb  interactive ipywidgets dashboard
└── reports/
    ├── presentation/Overbooking.pdf
    ├── tables/                   13 CSV outputs
    └── figures/                  21 PNG charts
```

No `passenger_protection.py` was created: the source notebooks contain no separate passenger-protection
analysis (priority bumping is part of the ILP, and the protection logic of the simulation lives in `voluntary_bumping.py`).

## 5. How to Run

```bash
pip install -r requirements.txt
python scripts/run_pipeline.py              # default Monte Carlo sizes (~3 min)
python scripts/run_pipeline.py --mode quick # smoke test (~1 min)
python scripts/run_pipeline.py --mode full  # notebook-sized simulations (slow)
jupyter notebook notebooks/sensitivity_dashboard.ipynb
```

All runs use `RANDOM_SEED = 42` for reproducibility. PuLP must be < 4 (the 4.x API is not compatible).

## 6. Key Results Summary

Estimated parameters reproduce the constants in `config.py`: mean fare \$248.78 (median \$210.50, 22,337
fares), hotel \$169.21, taxi \$15.70, delay split 25.95 / 25.17 / 48.88 %.
Results below come from the default pipeline run (17 destinations, 39 route/aircraft rows).

| Result | Value |
|---|---|
| Single-class, constant rate: total extra profit at 95 % / 90 % / 85 % show-up | \$25.8k / \$55.0k / \$88.3k |
| Single-class, scenario model: extra tickets per route / total gain | 4–10 / \$22,287 |
| Multi-class ILP total net gain (39 rows) | \$58,565 |
| Uplift of multi-class over single-class baseline | +\$7,922 |
| Value of cabin substitution | +\$17,926 |
| Average expected denied-boarding rate | 0.31 % |
| Typical multi-class plan (avg extra tickets per flight) | First 0.0, Comfort+ 1.6, Main 5.2 |
| Monte Carlo (117,000 flights): mean cost, IDB-only → with VDB | \$881 → \$690 (−21.7 %) |
| Share of flights needing removals / with ≥ 1 IDB (base 1 % volunteers) | ≈ 43 % / ≈ 20 % |
| Profile analysis, mean cost reduction (Low → Ideal uptake) | 35 % → 60 % |

Takeaways: high-fare cabins should be overbooked less (First: zero extra tickets); upgrades into
free seats add large value only because the pool is bounded globally; and voluntary bumping compresses the
right tail of disruption cost more than its mean. Main-cabin acceptance is the dominant lever
(see `reports/figures/18_*` and `19_*`).

## 7. Notes on Data Discrepancies

* **Base fare** – the original notebooks used both \$248.78 (all Delta NYC ≤ 3 h fares) and \$249.43
  (pre-filtered `data.csv`, fares > 0). The repository uses **\$248.78** everywhere (`config.BASE_FARE`), which
  the raw-data estimation reproduces exactly.
* **Fleet file** – the single-class notebook read the older `plane_info.csv`; the repository uses the updated
  `plane_infoo.csv`, so a few route capacities differ (e.g. BNA 94 vs 97 seats).
* Presentation: `reports/presentation/Overbooking.pdf`.
