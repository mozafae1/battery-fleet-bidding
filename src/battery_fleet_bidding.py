
###########################################################
        # Title: Battery Fleet Bidding
        # Author: Emadaldin Mozafari Majd
        # Due Date: 03.11.2025
###########################################################

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Tuple, List, Callable, Dict
from scipy.optimize import linprog
from matplotlib.ticker import FuncFormatter, AutoMinorLocator

# -------------------------------
# mask generator and mapper of indices
# -------------------------------

def generate_masks(directions: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return a up_mask and down_mask given the directions.
    """
    up_mask = (np.asarray(directions) == "up").astype(int)   # shape (M,)
    down_mask = 1 - up_mask
    return up_mask, down_mask

def map_index(T: int, M: int, N: int):
    """
    Return a function that maps (t, m, i) -> flat index in a T × M × N array.
    """
    def idx(t, m, i):
        return i + N * (m + M * t)
    return idx

# --------------------------------
# optimization object
# -------------------------------


# ---------- objective function ----------

def form_objective(market_prices: pd.DataFrame, spot_price: pd.Series, up_mask: np.ndarray, dt_hours: float) -> np.ndarray:
    """
    linprog minimizes c @ x; we want to maximize profit:
      profit = Σ_{t,m,i} (market_price[t,m] - energy_value[t,m]) * p[t,m,i]
    The function return is  c= - (market - energy_value) broadcasted to all assets i.
    """
    T, M = market_prices.shape
    energy_sign = np.where(up_mask == 1, +1.0, -1.0)  # shape (M,)
    spot = spot_price.to_numpy(float)
    energy_value = spot[:, None] * energy_sign[None, :] * float(dt_hours)  # (T,M)
    base = (market_prices.to_numpy(float) + energy_value)  # (T,M)
    return -base

# ---------- prequalified bounds ----------

def form_prequalified_bounds(T: int, M: int, N: int, prequalified_powers: pd.DataFrame) -> List[Tuple[float, float]]:
    """
    Variable bounds: 0 <= p[t,m,i] <= prequalified_powers[i,m]
    Returns a list of (lb, ub) of length T * M * N.
    """
    pq = prequalified_powers.to_numpy(dtype=float)  
    bounds: List[Tuple[float, float]] = []
    for t in range(T):
        for m in range(M):
            for i in range(N):
                bounds.append((0.0, float(pq[i, m])))
    return bounds

# ---------- constraints auxiliary function: to create a dense row of zeros ----------

def zero_row(size: int) -> np.ndarray:
    r = np.zeros(size, dtype=float)
    return r

# ---------- constraints: discharge capacity ----------

def discharge_cap_constraints(T: int, M: int, N: int, up_mask: np.ndarray, P: np.ndarray, idx: Callable[[int,int,int], int]) -> Tuple[List[np.ndarray], List[float]]:
    """
    Σ_{m in up} p[t,m,i] <= P[i]   for all (t,i)
    """
    S = T * M * N
    N_rows: List[np.ndarray] = []
    b_vals: List[float] = []

    up_idx = np.nonzero(up_mask == 1)[0]
    for t in range(T):
        for i in range(N):
            row = zero_row(S)
            for m in up_idx:
                row[idx(t, m, i)] = 1.0
            N_rows.append(row)
            b_vals.append(float(P[i]))
    return N_rows, b_vals

# ---------- constraints: charge capacity ----------

def charge_cap_constraints(T: int, M: int, N: int, down_mask: np.ndarray, P: np.ndarray,
    idx: Callable[[int,int,int], int]) -> Tuple[List[np.ndarray], List[float]]:
    """
    Σ_{m in down} p[t,m,i] <= P[i]   for all (t,i)
    """
    S = T * M * N
    N_rows: List[np.ndarray] = []
    b_vals: List[float] = []

    down_idx = np.nonzero(down_mask == 1)[0]
    for t in range(T):
        for i in range(N):
            row = zero_row(S)
            for m in down_idx:
                row[idx(t, m, i)] = 1.0
            N_rows.append(row)
            b_vals.append(float(P[i]))
    return N_rows, b_vals

# ---------- constraints: SoC upper bound ----------

def soc_upper_constraints(T: int, M: int, N: int, up_mask: np.ndarray, down_mask: np.ndarray, E: np.ndarray, e0: np.ndarray, 
    dt_hours: float, idx: Callable[[int,int,int], int]) -> Tuple[List[np.ndarray], List[float]]:
    """
    e_t = e0 + Σ_{τ < t} (Σ_down p[τ] - Σ_up p[τ]) * dt  <= E
    create for t=1, ..., T (i.e., after the first step has elapsed).
    """
    S = T * M * N
    N_rows: List[np.ndarray] = []
    b_vals: List[float] = []

    up_idx = np.nonzero(up_mask == 1)[0]
    down_idx = np.nonzero(down_mask == 1)[0]
    dt = float(dt_hours)

    for t in range(1, T + 1):
        for i in range(N):
            row = zero_row(S)
            for tau in range(t): 
                for m in down_idx:
                    row[idx(tau, m, i)] += dt
                for m in up_idx:
                    row[idx(tau, m, i)] -= dt
            N_rows.append(row)
            b_vals.append(float(E[i] - e0[i]))
    return N_rows, b_vals

# ---------- constraints: SoC lower bound (>= 0) ----------

def soc_lower_constraints(T: int, M: int, N: int, up_mask: np.ndarray, down_mask: np.ndarray,
    e0: np.ndarray, dt_hours: float, idx: Callable[[int,int,int], int]) -> Tuple[List[np.ndarray], List[float]]:
    """
    e_t >= 0  ⇔  Σ_up p - Σ_down p  <= e0   (after accumulating to time t)
    Build for t = 1, ..., T.
    """
    S = T * M * N
    N_rows: List[np.ndarray] = []
    b_vals: List[float] = []

    up_idx = np.nonzero(up_mask == 1)[0]
    down_idx = np.nonzero(down_mask == 1)[0]
    dt = float(dt_hours)

    for t in range(1, T + 1):
        for i in range(N):
            row = zero_row(S)
            for tau in range(t): 
                for m in up_idx:
                    row[idx(tau, m, i)] += dt
                for m in down_idx:
                    row[idx(tau, m, i)] -= dt
            N_rows.append(row)
            b_vals.append(float(e0[i]))
    return N_rows, b_vals

# ---------- form the LP ----------

def form_lp(asset_power_capacity: list, asset_energy_capacity: list, directions: np.ndarray,
    prequalified_powers: pd.DataFrame, market_prices: pd.DataFrame, spot_price: pd.Series,
    e0: np.ndarray, dt_hours: float = 1.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Tuple[float,float]], np.ndarray, Tuple[int,int,int]]:
    """
    Build (c, N_ub, b_ub, bounds, up_mask, (T,M,N)) for scipy.optimize.linprog.
    Variables are p[t,m,i] (MW), flattened with map_index(T,M,N).
    """
    # Shapes and basic arrays
    T, M = market_prices.shape
    N = int(len(asset_power_capacity))
    P = np.asarray(asset_power_capacity, dtype=float)       
    E = np.asarray(asset_energy_capacity, dtype=float)       
    e0 = np.asarray(e0, dtype=float)                         
    up_mask, down_mask = generate_masks(np.asarray(directions))
    idx = map_index(T, M, N)
    S = T * M * N
    base_c = form_objective(market_prices, spot_price, up_mask, dt_hours)  
    c = -np.tile(-base_c.reshape(T, M, 1), (1, 1, N)).reshape(S) 

    # Bounds and Constraints
    bounds = form_prequalified_bounds(T, M, N, prequalified_powers)
    N_rows: List[np.ndarray] = []
    b_vals: List[float] = []

    for builder in (
        lambda: discharge_cap_constraints(T, M, N, up_mask, P, idx),
        lambda: charge_cap_constraints(T, M, N, down_mask, P, idx),
        lambda: soc_upper_constraints(T, M, N, up_mask, down_mask, E, e0, dt_hours, idx),
        lambda: soc_lower_constraints(T, M, N, up_mask, down_mask, e0, dt_hours, idx),
    ):
        N_part, b_part = builder()
        N_rows.extend(N_part)
        b_vals.extend(b_part)

    N_ub = np.asarray(N_rows, dtype=float)
    b_ub = np.asarray(b_vals, dtype=float)

    return c, N_ub, b_ub, bounds, up_mask, (T, M, N)

def solve_lp(c, N_ub, b_ub, bounds):
    """
    Solve the linear program concerning the bidding for the fleet of batteries
    """
    res = linprog(c, A_ub=N_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(f"LP solver failed to solve the optimization problem: {res.message}")
    return res

def unpack_solution(res, shape_TMN, directions):
    """
    Unpacks the solution of LP and returns the flattened version
    """

    T, M, N = shape_TMN
    up_mask, down_mask = generate_masks(directions)
    idx = map_index(T, M, N)
    x = res.x
    p = np.zeros((T, M, N))
    for t in range(T):
        for m in range(M):
            for i in range(N):
                p[t, m, i] = x[idx(t, m, i)]
    return p, up_mask

def soc_evolution(p, up_mask, e0, dt_hours=1):
    """
    Calculates the state-of-charge (SoC) evolution of each asset over time
    """
    T, M, N = p.shape
    e = np.zeros((T + 1, N))
    e[0, :] = e0
    for t in range(T):
        discharge = (p[t, :, :] * up_mask[:, None]).sum(axis=0)           
        charge    = (p[t, :, :] * (1 - up_mask)[:, None]).sum(axis=0)     
        e[t + 1, :] = e[t, :] + dt_hours * (charge - discharge)
    return e

def profit_breakdown(p, market_prices: pd.DataFrame, spot_price: pd.Series, up_mask, dt_hours=1.0) -> Dict[str, float]:
    """
    Returns a dictionary consists of market revenue, energy value and total_profit
    """
    T = market_prices.shape[0]
    market_rev = (market_prices.values[:, :, None] * p).sum()
    energy_value = 0.0
    for t in range(T):
        discharge = (p[t, :, :] * up_mask[:, None]).sum()
        charge    = (p[t, :, :] * (1 - up_mask)[:, None]).sum()
        energy_value += float(spot_price.iat[t]) * (discharge - charge) * dt_hours
    total_profit = market_rev - energy_value
    return {"market_rev": market_rev, "energy_value": energy_value, "total_profit": total_profit}


# --------------------------------
# Visualization 
# -------------------------------

# ---------- styling functions ----------

def use_pro_style():
    """
    Apply a clean and professional Matplotlib style.
    """
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#222222",
        "axes.linewidth": 1.0,
        "axes.titlesize": 14,
        "axes.titleweight": 600,
        "axes.labelsize": 12,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.frameon": False,
        "legend.fontsize": 11,
        "font.size": 11,
        "savefig.dpi": 160,
        "lines.linewidth": 2.0,
        "lines.markersize": 4.0,
        "figure.autolayout": False,  
    })

def legend_outside_right(ax, ncol=1):
    """
    Place legend outside the plotting area on the right.
    """
    ax.figure.subplots_adjust(right=0.80)
    ax.legend(
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        borderaxespad=0.0,
        frameon=True,
        framealpha=0.9,
        edgecolor="#dddddd",
        ncol=ncol,
    )

def legend_above(ax, ncol=3):
    """
    Place legend above the axes, centered.
    """
    ax.figure.subplots_adjust(top=0.80)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.18),
        borderaxespad=0.0,
        frameon=True,
        framealpha=0.9,
        edgecolor="#dddddd",
        ncol=ncol,
    )

def pad_ylim(ax, y, pad_frac=0.08):
    """
    Add symmetric padding to current y-limits based on data.
    """
    y = np.asarray(y, float)
    y = y[np.isfinite(y)]
    if y.size == 0:
        return
    ymin, ymax = float(y.min()), float(y.max())
    if np.isclose(ymin, ymax):
        delta = 1.0 if ymax == 0 else abs(ymax) * pad_frac
        ax.set_ylim(ymin - delta, ymax + delta)
    else:
        span = ymax - ymin
        pad = span * pad_frac
        ax.set_ylim(ymin - pad, ymax + pad)

# ---------- plots ----------

def plot_soc_asset_level(e: np.ndarray, timesteps: pd.Index, asset_labels: list[str] | None = None,
    title: str = "State of Charge per Asset (MWh)", figsize=(12, 5)) -> None:
    """
    e: (T+1, N) SoC per asset, including initial state e[0].
    timesteps: length T index for trading period.
    """
    use_pro_style()
    e = np.asarray(e, float)
    T1, N = e.shape
    assert len(timesteps) + 1 == T1, "e must have one more row than timesteps (initial state)."

    soc_time = [timesteps[0]] + list(timesteps)
    if asset_labels is None:
        asset_labels = [f"battery {i}" for i in range(N)]

    fig, ax = plt.subplots(figsize=figsize, constrained_layout=False)
    for a_idx in range(N):
        ax.plot(soc_time, e[:, a_idx], label=asset_labels[a_idx])

    ax.set_title(title)
    ax.set_xlabel("Time")
    ax.set_ylabel("MWh")
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.grid(True, which="major")
    ax.grid(True, which="minor", alpha=0.15)
    pad_ylim(ax, e)
    ncol = 1 if N <= 12 else 2 if N <= 24 else 3
    legend_outside_right(ax, ncol=ncol)

    plt.show()


def plot_power_allocations_market_level(p: np.ndarray, timesteps: pd.Index, markets: list[str],
    title_prefix: str = "Power Allocation in ", figsize=(11, 4)) -> None:
    """
    p: (T, M, N) power per (time, market, asset).
    Makes one figure per market (single line each → no legend needed).
    """
    use_pro_style()
    p = np.asarray(p, float)
    T, M, _N = p.shape
    assert len(timesteps) == T
    assert len(markets) == M

    fleet_p_by_market = p.sum(axis=2)  # (T, M)

    for m_idx, m_name in enumerate(markets):
        fig, ax = plt.subplots(figsize=figsize, constrained_layout=False)
        y = fleet_p_by_market[:, m_idx]
        ax.plot(timesteps, y)
        ax.set_title(f"{title_prefix}{m_name} (MW)")
        ax.set_xlabel("Time")
        ax.set_ylabel("MW")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.yaxis.set_minor_locator(AutoMinorLocator())
        ax.grid(True, which="major")
        ax.grid(True, which="minor", alpha=0.15)
        pad_ylim(ax, y)
        plt.tight_layout()
        plt.show()


def plot_profit_breakdown(
    p: np.ndarray,
    market_prices: pd.DataFrame,
    spot_price: pd.Series,
    up_mask: np.ndarray,
    timesteps: pd.Index,
    title: str = "Hourly Revenue Breakdown",
    figsize=(11, 4.8),
):
    """
    Returns dict of underlying series.
    """
    use_pro_style()
    p = np.asarray(p, float)
    up_mask = np.asarray(up_mask, float)

    T, M, _N = p.shape
    assert market_prices.shape == (T, M)
    assert len(spot_price) == T
    assert len(timesteps) == T
    assert up_mask.shape == (M,)

    lamb = market_prices.to_numpy(dtype=float)[:, :, None]
    market_rev_hourly = (lamb * p).sum(axis=(1, 2))

    p_sum = p.sum(axis=2)
    energy_transfer = (p_sum * up_mask[None, :]).sum(axis=1) \
                      - (p_sum * (1.0 - up_mask)[None, :]).sum(axis=1)
    energy_val_hourly = spot_price.to_numpy(dtype=float) * energy_transfer
    profit_hourly = market_rev_hourly + energy_val_hourly

    fig, ax = plt.subplots(figsize=figsize, constrained_layout=False)
    ax.plot(timesteps, market_rev_hourly, label="Market revenue (€/h)")
    ax.plot(timesteps, -energy_val_hourly, label="Energy cost (€/h)")
    ax.plot(timesteps, profit_hourly, label="Profit (€/h)")

    ax.set_title(title)
    ax.set_xlabel("Time")
    ax.set_ylabel("€ per hour")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"€{v:,.0f}"))
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.grid(True, which="major")
    ax.grid(True, which="minor", alpha=0.15)
    pad_ylim(ax, np.vstack([market_rev_hourly, -energy_val_hourly, profit_hourly]))
    legend_above(ax, ncol=3)

    plt.show()

    return {"market_rev_hourly": market_rev_hourly,"energy_val_hourly": energy_val_hourly,"profit_hourly": profit_hourly,}

# ---------- summary ----------

def build_summary_dataframe(revenues: Dict[str, float]) -> pd.DataFrame:
    """
    revenues: dict with keys 'market_rev', 'energy_value', 'total_profit'
    """
    df = pd.DataFrame({
        "Total market revenue (€)": [round(float(revenues["market_rev"]), 2)],
        "Total energy value (€)":   [round(float(revenues["energy_value"]), 2)],
        "Total profit (€)":         [round(float(revenues["total_profit"]), 2)],
    })
    return df


def report_revenue_breakdown(revenues: Dict[str, float]) -> None:
    df = build_summary_dataframe(revenues)
    print("\n=========== Revenue Summary ===========")
    print(df.to_string(index=False))



# ======================================================================
# Main
# ======================================================================
if __name__ == "__main__":

    np.random.seed(0)

    # Example fleet (lists)
    asset_power_capacity  = [20.0, 5.0, 5.0, 5.0, 5.0]  # <-- lists
    asset_energy_capacity = [20.0, 5.0, 5.0, 5.0, 5.0]  # <-- lists

    n_assets    = len(asset_power_capacity)
    n_markets   = 4
    n_timesteps = 24

    # Assets and markets
    directions = np.random.choice(["up", "down"], size = n_markets)
    assets     = [f"a{i}" for i in range(1, n_assets + 1)]
    markets    = [f"m{i + 1}_{direction}" for i, direction in enumerate(directions)]
    timesteps  = pd.date_range(start="2025-01-01 00:00+01:00", periods=n_timesteps, freq="1h")

    # Prequalified powers (randomized example)
    prequalified_powers = np.tile(
        np.array(asset_power_capacity).reshape(-1, 1),
        (1, len(markets))
    ) * np.random.randint(0, 6, size = (len(assets), len(markets))) / 5

    prequalified_powers = pd.DataFrame( 
        columns = markets,
        index   = assets,
        data    = prequalified_powers
    )
    prequalified_powers.index.name = "asset_id" 
    prequalified_powers.columns.name = "market"

    # Spot price (synthetic daily curve; replace with the real DA vector)
    rng = np.random.default_rng(42)
    base_spot = 40 + 20 * np.sin(np.linspace(0, 2*np.pi, n_timesteps))
    noise = rng.normal(0, 3, size=n_timesteps)
    spot_price = pd.Series((base_spot + noise).clip(10, 200), index=timesteps, name="spot")

    # Unit in EUR/MW
    market_prices = np.random.rand(len(timesteps), len(markets)).round(4) * 100
    market_prices = pd.DataFrame(
        columns = markets,
        index   = timesteps,
        data    = market_prices
    )
    market_prices.index.name   = "datetime"
    market_prices.columns.name = "market"

    # Initial SoC (Assume 50% of energy capacity)
    e0 = 0.5 * np.asarray(asset_energy_capacity, float)

    # Form & solve LP
    c, N_ub, b_ub, bounds, up_mask, shape_lp = form_lp(
        asset_power_capacity=asset_power_capacity, asset_energy_capacity=asset_energy_capacity,
        directions=directions,prequalified_powers=prequalified_powers,market_prices=market_prices,
        spot_price=spot_price,e0=e0,dt_hours=1.0)
    res = solve_lp(c, N_ub, b_ub, bounds)
    p, up_mask = unpack_solution(res, shape_lp, directions)
    e = soc_evolution(p, up_mask, e0, dt_hours=1.0)
    rev = profit_breakdown(p, market_prices, spot_price, up_mask, dt_hours=1.0)

    # Plotting
    plot_power_allocations_market_level(p, timesteps=spot_price.index, markets=markets)
    plot_soc_asset_level(e, timesteps=spot_price.index, asset_labels=assets)
    rev_series = plot_profit_breakdown(p, market_prices, spot_price, up_mask, timesteps=spot_price.index)

    # Summary table
    rev_totals = {"market_rev": rev["market_rev"], "energy_value": rev["energy_value"], "total_profit": rev["total_profit"]}
    report_revenue_breakdown(rev_totals)
