"""Synthetic demonstration data (NOT real factory data)."""
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).parent
PRODUCTS = {"Gear": 40, "Bearing": 25, "Shaft": 55, "Valve": 70}   # base minutes
MACHINES = {"CNC": 10, "Lathe": 30, "Milling": 45, "Press": 0}     # extra minutes

def production_data(n=800, seed=42):
    r = np.random.default_rng(seed)
    df = pd.DataFrame({"Product Type": r.choice(list(PRODUCTS), n),
                       "Machine Type": r.choice(list(MACHINES), n),
                       "Workload": r.integers(10, 101, n),
                       "Production Quantity": r.integers(10, 501, n)})
    df["Production Time"] = (df["Product Type"].map(PRODUCTS) + df["Machine Type"].map(MACHINES)
        + 0.6 * df["Workload"] + 0.8 * df["Production Quantity"] + r.normal(0, 15, n)).round(1)
    return df

def quality_data(n=1200, seed=7):
    r = np.random.default_rng(seed)
    t = r.normal(200, 17, n).clip(140, 260).round(1)
    p = r.normal(60, 10, n).clip(25, 95).round(1)
    m = r.uniform(40, 600, n).round(1)
    bad = (t < 180) | (t > 222) | (p < 47) | (p > 74) | (m > 480)
    bad ^= r.random(n) < 0.04                                      # label noise
    return pd.DataFrame({"Temperature": t, "Pressure": p, "Production Time": m,
                         "Quality": np.where(bad, "FAIL", "PASS")})

def load(name):
    path = ROOT / "dataset" / f"{name}_data.csv"
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        (production_data if name == "production" else quality_data)().to_csv(path, index=False)
    return pd.read_csv(path)
