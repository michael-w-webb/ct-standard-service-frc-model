# Connecticut Standard Service FRC Bid Model

Exploratory modeling of Connecticut standard service Full Requirements Contract (FRC) bid prices using historical procurement and wholesale market data.

---

# Repository Overview

This repository contains an open-source analytical workflow for examining historical Connecticut standard service procurement outcomes.

The project estimates historical FRC bid prices using:
- ISO-NE real-time electricity market conditions
- CT specific natural gas market conditions
- Henry Hub forward-curve structure
- historical procurement auction data

The model is intentionally structured as an exploratory ex ante procurement model using only information that would have been observable to market participants prior to auction dates.

The repository includes:
- market-feature dataset construction
- procurement bid preprocessing
- Ridge regression modeling
- leave-one-out cross validation
- coefficient diagnostics
- visualization outputs

---

# Repository Structure

```text
.
├── config.py
├── requirements.txt
├── frc_run_full_pipeline.py
│
├── Data/
│   ├── ct_hourly_loads_consolidated.parquet
│   ├── henry_hub_daily.parquet
│   ├── monthly_gas_prices.csv
│   ├── eco_eversource_ss_bid_history.xlsx
│   │
│   └── market_features/
│       └── iso_ne_hourly_market_features.parquet
│
├── Scripts/
│   ├── frc_data_set_creation_script.py
│   └── frc_bid_model.py
│
└── Output/
    ├── charts/
    ├── frc_bid_model_predictions.csv
    ├── frc_bid_model_coefficients.csv
    └── frc_bid_model_summary.csv
```

---

# Installation

## Clone Repository

```bash
git clone https://github.com/michael-w-webb/ct-standard-service-frc-model.git
cd ct-standard-service-frc-model
```

---

## Create Virtual Environment

Windows PowerShell:

```powershell
python -m venv .venv
```

Activate environment:

```powershell
.venv\Scripts\Activate.ps1
```

---

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

# Required Input Data

The repository expects the following input files inside the `Data/` directory:

| File | Description |
|---|---|
| `eco_eversource_ss_bid_history.xlsx` | Historical Connecticut standard service bid data |
| `ct_hourly_loads_consolidated.parquet` | Consolidated ISO-NE hourly market data |
| `henry_hub_daily.parquet` | Henry Hub spot and forward-curve data |
| `monthly_gas_prices.csv` | Monthly natural gas price series |

---

# Running the Pipeline

Run the full workflow:

```bash
python frc_run_full_pipeline.py
```

This will:

1. Build the consolidated market-feature dataset
2. Estimate the FRC bid model
3. Generate charts and outputs

---

# Primary Outputs

Outputs are written to:

```text
Output/
```

Including:
- model predictions
- coefficient tables
- summary diagnostics
- visualization charts

Key charts include:
- FRC prediction error over time
- actual vs predicted procurement bid prices

---

# Modeling Notes

The model uses:
- Ridge regression
- leave-one-out cross validation
- standardized explanatory variables
- ex ante market features only

The objective is not to produce a production forecasting system, but rather to:
- evaluate relationships between procurement outcomes and observable market conditions
- identify periods where historical pricing relationships weakened
- support discussion of procurement structure and market behavior

Large prediction errors may indicate periods where procurement outcomes diverged materially from historical market relationships.

---

# License

MIT License

---

# Disclaimer

This repository is intended for transparency, exploratory analysis, and public discussion purposes.

The model should not be interpreted as:
- a definitive estimate of supplier costs
- a production procurement forecasting system
- a causal estimate of procurement inefficiency

Market structure, liquidity conditions, supplier risk tolerance, and regulatory uncertainty may all influence procurement outcomes beyond the variables included here.