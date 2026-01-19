# Battery Fleet Bidding (Linear Programming)

This repository implements a linear programming (LP) formulation for co-optimizing the market bids of a fleet of battery energy storage systems across multiple markets and hourly timesteps.

## Problem overview
We maximize total fleet profit by allocating per-asset power (MW) to multiple markets at each timestep, while respecting:
- Asset power limits (charge/discharge capacity)
- Market-specific prequalification limits
- State-of-charge (SoC) dynamics
- SoC bounds (0 to energy capacity)

The model is expressed as a linear program and solved with `scipy.optimize.linprog` (HiGHS).

## Repository contents
- `src/battery_fleet_bidding.py`: LP construction, solver call, and visualization utilities
- `report/`: Problem statement and mathematical formulation (PDF)
- `data/`: Placeholder for input datasets (optional)
- `figures/`: Placeholder for saved plots (optional)

## Quick start

### 1) Create environment and install dependencies
```bash
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows (PowerShell):
# .\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
