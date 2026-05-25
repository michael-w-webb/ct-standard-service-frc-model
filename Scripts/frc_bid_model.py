# ============================================================
# MODELING NOTES
# ============================================================
#
# This script estimates Connecticut Standard Service Full
# Requirements Contract (FRC) bid prices using observable
# market conditions available prior to auction dates.
#
# ------------------------------------------------------------
# MODEL OBJECTIVE
# ------------------------------------------------------------
#
# The objective of the model is not to forecast wholesale
# electricity prices directly, but rather to estimate the
# relationship between:
#
#   • historical FRC bid prices
#   • recent ISO-NE market conditions
#   • natural gas market conditions
#   • forward-curve structure indicators
#
# using only information that would have been observable
# to market participants at the time bids were submitted.
#
# The model is therefore intentionally structured as an
# ex ante procurement-pricing model rather than an ex post
# realized-cost model.
#
#
# ------------------------------------------------------------
# MODEL SELECTION
# ------------------------------------------------------------
#
# Ridge regression was selected because:
#
#   1. The sample size is relatively small
#      (~300 procurement observations).
#
#   2. Many explanatory variables are moderately correlated,
#      particularly:
#
#         • gas prices
#         • Henry Hub spot prices
#         • forward-curve structure variables
#         • recent LMP conditions
#
#   3. The objective is interpretability and stability rather
#      than maximizing predictive complexity.
#
# Ridge regression provides coefficient shrinkage that helps:
#
#   • reduce coefficient instability
#   • mitigate multicollinearity
#   • improve out-of-sample robustness
#   • avoid overfitting during stress periods
#
# while preserving an interpretable linear structure.
#
#
# ------------------------------------------------------------
# FEATURE SELECTION
# ------------------------------------------------------------
#
# Predictors were intentionally limited to variables plausibly
# observable to suppliers before bid submission, including:
#
#   • recent 30-day ISO-NE real-time LMP averages
#   • monthly gas prices
#   • Henry Hub spot prices
#   • forward-curve spreads
#   • forward-curve slope measures
#   • forward-curve instability indicators
#   • seasonal auction timing variables
#
# The model intentionally excludes:
#
#   • realized delivery-period prices
#   • ex post load outcomes
#   • realized volatility after auction dates
#   • manually constructed stress labels
#
# in order to avoid look-ahead bias.
#
#
# ------------------------------------------------------------
# PREPROCESSING
# ------------------------------------------------------------
#
# Numeric variables:
#
#   • median imputation for missing values
#   • standard scaling prior to regression
#
# Categorical variables:
#
#   • most-frequent imputation
#   • one-hot encoding with first-category drop
#
# Standardization is required because Ridge regularization
# penalizes coefficients based on scale magnitude.
#
#
# ------------------------------------------------------------
# HYPERPARAMETER SELECTION
# ------------------------------------------------------------
#
# The Ridge penalty parameter alpha is selected using
# RidgeCV across a logarithmically spaced grid:
#
#     np.logspace(-3, 4, 50)
#
# spanning weak to strong regularization regimes.
#
# This wide range was chosen because:
#
#   • the true degree of multicollinearity is uncertain
#   • stress-period observations are unusually influential
#   • procurement pricing relationships may shift over time
#
#
# ------------------------------------------------------------
# VALIDATION APPROACH
# ------------------------------------------------------------
#
# Leave-One-Out Cross Validation (LOOCV) is used because:
#
#   • the procurement dataset is relatively small
#   • preserving training observations is important
#   • the goal is approximate out-of-sample diagnostics
#
# LOOCV generates one prediction per observation using a
# model trained without that observation.
#
# Reported diagnostics therefore reflect approximate
# out-of-sample performance rather than in-sample fit.
#
#
# ------------------------------------------------------------
# INTERPRETATION
# ------------------------------------------------------------
#
# This model should be interpreted as an exploratory
# statistical procurement model intended to:
#
#   • evaluate relationships between procurement outcomes
#     and observable market conditions
#
#   • examine periods where procurement pricing diverged
#     materially from historical relationships
#
#   • support discussion of procurement structure and
#     market behavior
#
# The model is not intended to represent:
#
#   • a definitive estimate of supplier costs
#   • a production forecasting system
#   • a market-clearing simulation
#   • a causal estimate of procurement inefficiency
#
# Market structure, supplier risk preferences, liquidity
# conditions, and regulatory uncertainty may all influence
# procurement outcomes beyond the variables included here.
#
#
# I primarily use the model to identify periods where
# observable market conditions become unusually poor predictors
# of procurement outcomes.
#
# Large or persistent prediction errors may indicate periods
# where:
#
#   • supplier risk tolerance changed materially
#   • market liquidity deteriorated
#   • procurement uncertainty increased
#   • forward market relationships became unstable
#   • historical pricing relationships broke down
#
# In this sense, the model may be more informative as a tool
# for identifying periods of procurement stress or structural
# instability than as a pure forecasting system.
#
# Periods where market variables consistently fail to explain
# procurement outcomes may warrant additional examination of:
#
#   • auction structure
#   • market concentration
#   • hedging constraints
#   • supplier participation
#   • broader market conditions
#
# ============================================================  

from pathlib import Path
import re

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import (
    LeaveOneOut,
    cross_val_predict,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
)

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

BID_FILE = (
    DATA_DIR
    / "eco_eversource_ss_bid_history.xlsx"
)

MARKET_FEATURES_FILE = (
    DATA_DIR
    / "market_features"
    / "iso_ne_hourly_market_features.parquet"
)

OUTPUT_DIR = (
    DATA_DIR
    / "frc_bid_price_model"
)

CHART_DIR = (
    OUTPUT_DIR
    / "charts"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

CHART_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

MODEL_INPUTS_OUT = (
    OUTPUT_DIR
    / "frc_bid_model_inputs.csv"
)

PREDICTIONS_OUT = (
    OUTPUT_DIR
    / "frc_bid_model_predictions.csv"
)

COEFFICIENTS_OUT = (
    OUTPUT_DIR
    / "frc_bid_model_coefficients.csv"
)

SUMMARY_OUT = (
    OUTPUT_DIR
    / "frc_bid_model_summary.csv"
)

MODEL_OUT = (
    OUTPUT_DIR
    / "frc_bid_price_model.joblib"
)

FEATURES_OUT = (
    OUTPUT_DIR
    / "frc_bid_model_features.joblib"
)


# ============================================================
# HELPERS
# ============================================================

def clean_col(c):

    return (
        str(c)
        .strip()
        .lower()
        .replace("\n", " ")
        .replace("\r", " ")
        .replace("/", "_")
        .replace("-", "_")
        .replace(".", "")
        .replace("%", "pct")
        .replace("#", "num")
        .replace("$", "dollar")
    )


def normalize_columns(df):

    df = df.copy()

    df.columns = [
        clean_col(c)
        for c in df.columns
    ]

    df.columns = [
        re.sub(r"\s+", "_", c).strip("_")
        for c in df.columns
    ]

    return df


def parse_half_coverage(
    half_value,
    year_value,
):

    if pd.isna(half_value) or pd.isna(year_value):
        return pd.NaT, pd.NaT

    try:
        year = int(float(year_value))

    except Exception:
        return pd.NaT, pd.NaT

    half = str(half_value).strip().lower()

    first_half_terms = [
        "h1",
        "1",
        "first",
        "first half",
        "jan",
        "jan-jun",
        "jan_jun",
        "january",
        "january-june",
        "january_june",
    ]

    second_half_terms = [
        "h2",
        "2",
        "second",
        "second half",
        "jul",
        "jul-dec",
        "jul_dec",
        "july",
        "july-december",
        "july_december",
    ]

    if any(term in half for term in first_half_terms):

        return (
            pd.Timestamp(year, 1, 1),
            pd.Timestamp(year, 6, 30),
        )

    if any(term in half for term in second_half_terms):

        return (
            pd.Timestamp(year, 7, 1),
            pd.Timestamp(year, 12, 31),
        )

    raise ValueError(
        f"Could not parse Half Covered value: {half_value}"
    )


def summarize_recent_market(
    hourly,
    bid_date,
    lookback_days=30,
):

    end = pd.Timestamp(bid_date)

    start = (
        end
        - pd.Timedelta(days=lookback_days)
    )

    tmp = hourly.loc[
        (hourly["date"] >= start)
        &
        (hourly["date"] < end)
    ].copy()

    prefix = f"recent_{lookback_days}d"

    empty_result = {
        f"{prefix}_lmp_mean": np.nan,
        f"{prefix}_gas_price_mean": np.nan,
        f"{prefix}_hh_spot_mean": np.nan,
        f"{prefix}_front_spread_mean": np.nan,
        f"{prefix}_slope_1_4_mean": np.nan,
        f"{prefix}_curve_shift_abs_mean": np.nan,
        f"{prefix}_curve_instability_mean": np.nan,
    }

    if tmp.empty:
        return pd.Series(empty_result)

    out = {
        f"{prefix}_lmp_mean":
            tmp["realtime_lmp"].mean(),

        f"{prefix}_gas_price_mean":
            tmp["gas_price"].mean(),

        f"{prefix}_hh_spot_mean":
            tmp["hh_spot"].mean(),

        f"{prefix}_front_spread_mean":
            tmp["front_spread"].mean(),

        f"{prefix}_slope_1_4_mean":
            tmp["slope_1_4"].mean(),

        f"{prefix}_curve_shift_abs_mean":
            tmp["curve_shift_abs"].mean(),

        f"{prefix}_curve_instability_mean":
            tmp["curve_instability"].mean(),
    }

    return pd.Series(out)


# ============================================================
# MAIN
# ============================================================

def main():

    # ========================================================
    # LOAD BID DATA
    # ========================================================

    print("Loading FRC bid history...")

    bid_raw = pd.read_excel(
        BID_FILE,
        sheet_name="Sheet1",
    )

    bid = normalize_columns(
        bid_raw
    )

    required_bid_cols = [
        "bid_rate",
        "bid_date",
        "half_covered",
        "year_covered",
    ]

    missing_bid = [
        c
        for c in required_bid_cols
        if c not in bid.columns
    ]

    if missing_bid:

        raise ValueError(
            (
                "Missing required bid columns: "
                f"{missing_bid}"
            )
        )

    # ========================================================
    # LOAD MARKET FEATURE DATASET
    # ========================================================

    print(
        "Loading consolidated "
        "market feature dataset..."
    )

    hourly = pd.read_parquet(
        MARKET_FEATURES_FILE
    )

    hourly = normalize_columns(
        hourly
    )

    hourly["date"] = pd.to_datetime(
        hourly["date"],
        errors="coerce",
    )

    hourly = hourly.dropna(
        subset=["date"]
    ).copy()

    required_market_cols = [
        "realtime_lmp",
        "gas_price",
        "hh_spot",
        "front_spread",
        "slope_1_4",
        "curve_shift_abs",
        "curve_instability",
    ]

    missing_market = [
        c
        for c in required_market_cols
        if c not in hourly.columns
    ]

    if missing_market:

        raise ValueError(
            (
                "Missing market columns: "
                f"{missing_market}"
            )
        )

    # ========================================================
    # CLEAN BID DATA
    # ========================================================

    frc = bid.copy()

    frc["bid_date"] = pd.to_datetime(
        frc["bid_date"],
        errors="coerce",
    )

    frc["bid_price_cents_kwh"] = pd.to_numeric(
        frc["bid_rate"],
        errors="coerce",
    )

    frc["bid_price_mwh"] = (
        frc["bid_price_cents_kwh"]
        * 10.0
    )

    coverage_dates = frc.apply(
        lambda r: parse_half_coverage(
            r["half_covered"],
            r["year_covered"],
        ),
        axis=1,
        result_type="expand",
    )

    coverage_dates.columns = [
        "coverage_start",
        "coverage_end",
    ]

    frc = pd.concat(
        [frc, coverage_dates],
        axis=1,
    )

    frc = frc.dropna(
        subset=[
            "bid_date",
            "coverage_start",
            "coverage_end",
            "bid_price_mwh",
        ]
    ).copy()

    frc["bid_month"] = (
        frc["bid_date"]
        .dt.month
    )

    frc["coverage_half"] = (
        frc["half_covered"]
        .astype(str)
        .str.strip()
    )

    print(f"Clean FRC rows: {len(frc):,}")

    # ========================================================
    # BUILD EX ANTE MARKET FEATURES
    # ========================================================

    print(
        "Building ex ante "
        "market summaries..."
    )

    recent_30 = frc.apply(
        lambda r: summarize_recent_market(
            hourly,
            r["bid_date"],
            lookback_days=30,
        ),
        axis=1,
    )

    frc = pd.concat(
        [
            frc.reset_index(drop=True),
            recent_30.reset_index(drop=True),
        ],
        axis=1,
    )

    frc.to_csv(
        MODEL_INPUTS_OUT,
        index=False,
    )

    print(
        f"Saved model inputs: "
        f"{MODEL_INPUTS_OUT}"
    )

    # ========================================================
    # MODEL
    # ========================================================

    target = "bid_price_mwh"

    numeric_features = [
        "bid_month",
        "recent_30d_lmp_mean",
        "recent_30d_gas_price_mean",
        "recent_30d_hh_spot_mean",
        "recent_30d_front_spread_mean",
        "recent_30d_slope_1_4_mean",
        "recent_30d_curve_shift_abs_mean",
        "recent_30d_curve_instability_mean",
    ]

    numeric_features = [
        c
        for c in numeric_features
        if c in frc.columns
    ]

    categorical_features = [
        "coverage_half",
    ]

    model_df = frc.dropna(
        subset=[target]
    ).copy()

    X = model_df[
        numeric_features
        + categorical_features
    ]

    y = model_df[target]

    numeric_pipe = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="median"
                ),
            ),
            (
                "scaler",
                StandardScaler(),
            ),
        ]
    )

    categorical_pipe = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent"
                ),
            ),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    drop="first",
                ),
            ),
        ]
    )

    preprocess = ColumnTransformer(
        transformers=[
            (
                "num",
                numeric_pipe,
                numeric_features,
            ),
            (
                "cat",
                categorical_pipe,
                categorical_features,
            ),
        ],
        remainder="drop",
    )

    alphas = np.logspace(
        -3,
        4,
        50,
    )

    model = Pipeline(
        steps=[
            (
                "preprocess",
                preprocess,
            ),
            (
                "ridge",
                RidgeCV(alphas=alphas),
            ),
        ]
    )

    print("Fitting Ridge model...")

    model.fit(X, y)

    joblib.dump(
        model,
        MODEL_OUT,
    )

    joblib.dump(
        {
            "numeric_features":
                numeric_features,

            "categorical_features":
                categorical_features,

            "target":
                target,
        },
        FEATURES_OUT,
    )

    loo = LeaveOneOut()

    cv_pred = cross_val_predict(
        model,
        X,
        y,
        cv=loo,
    )

    model_df[
        "predicted_bid_price_mwh_loo"
    ] = cv_pred

    model_df[
        "bid_price_error_mwh"
    ] = (
        model_df["bid_price_mwh"]
        - model_df[
            "predicted_bid_price_mwh_loo"
        ]
    )

    # ========================================================
    # METRICS
    # ========================================================

    metrics = {
        "n_bids":
            len(model_df),

        "ridge_alpha":
            model.named_steps["ridge"].alpha_,

        "mae":
            mean_absolute_error(y, cv_pred),

        "rmse":
            mean_squared_error(y, cv_pred),

        "r2_loo":
            r2_score(y, cv_pred),
    }

    summary = pd.DataFrame([metrics])

    summary.to_csv(
        SUMMARY_OUT,
        index=False,
    )

    model_df.to_csv(
        PREDICTIONS_OUT,
        index=False,
    )

    print(summary.T)

    # ========================================================
    # COEFFICIENTS
    # ========================================================

    preprocessor = (
        model.named_steps["preprocess"]
    )

    ridge = (
        model.named_steps["ridge"]
    )

    feature_names = []

    feature_names.extend(
        numeric_features
    )

    cat_encoder = (
        preprocessor
        .named_transformers_["cat"]
        .named_steps["onehot"]
    )

    cat_names = (
        cat_encoder
        .get_feature_names_out(
            categorical_features
        )
    )

    feature_names.extend(
        cat_names.tolist()
    )

    coef = pd.DataFrame({
        "feature":
            feature_names,

        "coefficient":
            ridge.coef_,
    })

    coef["abs_coefficient"] = (
        coef["coefficient"].abs()
    )

    coef = coef.sort_values(
        "abs_coefficient",
        ascending=False,
    )

    coef.to_csv(
        COEFFICIENTS_OUT,
        index=False,
    )

    print(coef.head(20))

    # ========================================================
    # CHART 1
    # PREDICTION ERROR OVER TIME
    # ========================================================

    plot_df = model_df.sort_values(
        "bid_date"
    ).copy()

    plt.figure(figsize=(12, 6))

    plt.scatter(
        plot_df["bid_date"],
        plot_df["bid_price_error_mwh"],
        alpha=0.7,
    )

    plt.axhline(
        0,
        linestyle="--",
    )

    plt.xlabel("Bid Date")

    plt.ylabel(
        "Prediction Error ($/MWh)"
    )

    plt.title(
        "FRC Bid Price Prediction Error Over Time"
    )

    plt.tight_layout()

    plt.savefig(
        CHART_DIR
        / "frc_prediction_error_over_time.png",
        dpi=150,
    )

    plt.close()

    # ========================================================
    # CHART 2
    # ACTUAL VS PREDICTED
    # ========================================================

    plot_df = model_df.sort_values(
        "bid_date"
    ).copy()

    auction_context = (
        plot_df.groupby(
            "bid_date",
            as_index=False,
        )
        .agg(
            recent_lmp=(
                "recent_30d_lmp_mean",
                "mean",
            ),

            actual_bid_avg=(
                "bid_price_mwh",
                "mean",
            ),

            predicted_bid_avg=(
                "predicted_bid_price_mwh_loo",
                "mean",
            ),
        )
        .sort_values("bid_date")
    )

    fig, ax1 = plt.subplots(
        figsize=(14, 7)
    )

    ax1.scatter(
        plot_df["bid_date"],
        plot_df["bid_price_mwh"],
        alpha=0.50,
        label="Actual FRC Bid Price",
    )

    ax1.scatter(
        plot_df["bid_date"],
        plot_df[
            "predicted_bid_price_mwh_loo"
        ],
        alpha=0.50,
        marker="x",
        label="Predicted FRC Bid Price",
    )

    ax1.plot(
        auction_context["bid_date"],
        auction_context["actual_bid_avg"],
        linewidth=1.8,
        label=(
            "Avg Actual Bid "
            "by Auction Date"
        ),
    )

    ax1.plot(
        auction_context["bid_date"],
        auction_context[
            "predicted_bid_avg"
        ],
        linewidth=1.8,
        linestyle="--",
        label=(
            "Avg Predicted Bid "
            "by Auction Date"
        ),
    )

    ax1.plot(
        auction_context["bid_date"],
        auction_context["recent_lmp"],
        linewidth=2.0,
        linestyle=":",
        label="Recent 30-Day Avg LMP",
    )

    ax1.set_xlabel(
        "Bid / Auction Date"
    )

    ax1.set_ylabel(
        "Price ($/MWh)"
    )

    ax1.legend(loc="best")

    plt.title(
        (
            "FRC Bid Prices vs "
            "Predicted Bid Prices Over Time"
        )
    )

    plt.tight_layout()

    plt.savefig(
        CHART_DIR
        / "actual_vs_predicted_frc_bid_prices.png",
        dpi=150,
    )

    plt.close()

    print("\nDone.")
    print(
        f"Outputs saved to: {OUTPUT_DIR}"
    )


if __name__ == "__main__":
    main()