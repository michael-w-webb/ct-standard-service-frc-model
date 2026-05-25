from pathlib import Path
import pandas as pd

import sys
from pathlib import Path


# ============================================================
# ADD PROJECT ROOT TO PYTHON PATH
# ============================================================

PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parent
    .parent
)

sys.path.append(
    str(PROJECT_ROOT)
)

from config import DATA_DIR


# ============================================================
# CONFIG
# ============================================================

DATA_DIR = Path(DATA_DIR)

HOURLY_LMP_FILE = (
    DATA_DIR
    / "ct_hourly_loads_consolidated.parquet"
)

HENRY_HUB_FILE = (
    DATA_DIR
    / "henry_hub_daily.parquet"
)

MONTHLY_GAS_FILE = (
    DATA_DIR
    / "monthly_gas_prices.csv"
)

OUTPUT_DIR = (
    DATA_DIR
    / "market_features"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

OUTPUT_FILE = (
    OUTPUT_DIR
    / "iso_ne_hourly_market_features.parquet"
)


# ============================================================
# LOAD HOURLY ISO-NE DATA
# ============================================================

print("Loading hourly ISO-NE dataset...")

df = pd.read_parquet(
    HOURLY_LMP_FILE
)

df.columns = [
    str(c).strip().lower()
    for c in df.columns
]

df["date"] = pd.to_datetime(
    df["date"],
    errors="coerce",
)

df = df.dropna(
    subset=["date"]
).copy()

df["year_month"] = (
    df["date"]
    .dt.to_period("M")
    .astype(str)
)

df["date_only"] = (
    df["date"]
    .dt.normalize()
)

required_hourly_cols = [
    "realtime_lmp",
]

missing_hourly = [
    c
    for c in required_hourly_cols
    if c not in df.columns
]

if missing_hourly:

    raise ValueError(
        (
            "Missing required hourly columns: "
            f"{missing_hourly}"
        )
    )

for col in required_hourly_cols:

    df[col] = pd.to_numeric(
        df[col],
        errors="coerce",
    )


# ============================================================
# LOAD HENRY HUB / FORWARD CURVE DATA
# ============================================================

print("Loading Henry Hub dataset...")

hh_df = pd.read_parquet(
    HENRY_HUB_FILE
)

hh_df.index = pd.to_datetime(
    hh_df.index
)

hh_df = hh_df.sort_index()

required_hh_cols = [
    "hh_spot",
    "hh_fut_1",
    "hh_fut_2",
    "hh_fut_3",
    "hh_fut_4",
    "front_spread",
    "slope_1_4",
    "curve_instability",
]

missing_hh = [
    c
    for c in required_hh_cols
    if c not in hh_df.columns
]

if missing_hh:

    raise ValueError(
        (
            "Missing Henry Hub columns: "
            f"{missing_hh}"
        )
    )

hh_df = hh_df[
    required_hh_cols
].copy()

hh_df = hh_df.dropna(
    subset=["hh_spot"]
)

# Normalize index to daily
hh_df.index = (
    pd.to_datetime(hh_df.index)
    .normalize()
)

# Expand to continuous daily index
full_idx = pd.date_range(
    start=hh_df.index.min(),
    end=hh_df.index.max(),
    freq="D",
)

hh_df = hh_df.reindex(full_idx)

# Forward fill missing days
hh_df = hh_df.ffill()

# Remove accidental date column
hh_df = hh_df.drop(
    columns=["date"],
    errors="ignore",
)


# ============================================================
# MERGE HENRY HUB INTO HOURLY DATA
# ============================================================

print("Merging Henry Hub features...")

df = df.join(
    hh_df,
    on="date_only",
)

fut_cols = [
    "hh_fut_1",
    "hh_fut_2",
    "hh_fut_3",
    "hh_fut_4",
]

df["curve_shift_abs"] = (
    df[fut_cols]
    .diff()
    .abs()
    .mean(axis=1)
)


# ============================================================
# LOAD MONTHLY GAS PRICES
# ============================================================

print("Loading monthly gas prices...")

gas = pd.read_csv(
    MONTHLY_GAS_FILE
)

gas.columns = [
    str(c).strip()
    for c in gas.columns
]

date_col = [
    c
    for c in gas.columns
    if c.lower() == "date"
][0]

gas_price_col = [
    c
    for c in gas.columns
    if c != date_col
][0]

gas["month_date"] = pd.to_datetime(
    gas[date_col],
    format="%b-%Y",
    errors="coerce",
)

if gas["month_date"].isna().all():

    gas["month_date"] = pd.to_datetime(
        gas[date_col],
        errors="coerce",
    )

gas["year_month"] = (
    gas["month_date"]
    .dt.to_period("M")
    .astype(str)
)

gas["gas_price"] = pd.to_numeric(
    gas[gas_price_col],
    errors="coerce",
)

df = df.merge(
    gas[
        [
            "year_month",
            "gas_price",
        ]
    ],
    on="year_month",
    how="left",
)


# ============================================================
# FINAL FEATURE SELECTION
# ============================================================

print("Selecting final feature columns...")

final_columns = [
    "date",
    "realtime_lmp",
    "gas_price",
    "hh_spot",
    "front_spread",
    "slope_1_4",
    "curve_shift_abs",
    "curve_instability",
]

missing_final = [
    c
    for c in final_columns
    if c not in df.columns
]

if missing_final:

    raise ValueError(
        (
            "Missing final feature columns: "
            f"{missing_final}"
        )
    )

feature_df = df[
    final_columns
].copy()

feature_df = feature_df.sort_values(
    "date"
)

feature_df = feature_df.dropna(
    subset=[
        "date",
        "realtime_lmp",
    ]
)

print("\nFinal dataset summary")
print(feature_df.info())

print("\nDate range:")
print(
    feature_df["date"].min(),
    "to",
    feature_df["date"].max(),
)

print("\nSample:")
print(feature_df.head())


# ============================================================
# SAVE OUTPUT
# ============================================================

feature_df.to_parquet(
    OUTPUT_FILE,
    index=False,
)

print("\nDone.")
print(f"Saved market feature dataset to:")
print(OUTPUT_FILE)