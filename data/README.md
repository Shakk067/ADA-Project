# Data

## Raw data (`raw/`)

| File | Content | Source |
|---|---|---|
| `crsp_us_monthly/crsp_monthly_clean.parquet` | Monthly panel of U.S. common stocks (NYSE, AMEX, Nasdaq), 1970–2024 | CRSP monthly stock file, through WRDS |
| `fama_french/F-F_Momentum_Factor.csv` | Momentum factor (UMD), monthly and annual, in percent | Kenneth R. French Data Library |
| `fama_french/ff_factors_benchmark.csv` | Fama-French factors, risk-free rate and momentum, monthly, in decimals | Kenneth R. French Data Library |



| Variable | Meaning |
|---|---|
| `PERMNO` | Stock identifier |
| `MONTH` | Month (YYYY-MM) |
| `RET` | Monthly return, adjusted for delisting |
| `PRC` | Price in USD, in absolute value |
| `ME` | Market capitalisation, in millions of USD |
| `IND12` | Fama-French 12-industry classification |
| `SHRCD` | Share code (10 or 11: common stocks) |

## Processed data (`processed/`)

Written by the notebooks; they allow each notebook to be run on its own.

| File | Written by | Content |
|---|---|---|
| `excess_returns.parquet` | 01 | Month × stock excess returns |
| `universe.parquet` | 01 | Month × stock flags: in the 500-stock universe at the end of the month |
| `factors.csv` | 01 | Momentum factor, risk-free rate and market excess return |
| `members.parquet` | 01 | Universe members by month, with size rank and industry |
| `replica_pcr.csv`, `replica_clusters.csv` | 03 | Out-of-sample replicas from PCR and from the clusters |
| `lasso_weights.parquet`, `enet_weights.parquet` | 04 | Stock weights of the Lasso and Elastic Net replicas, by window |
| `replicas.csv` | 04 | Out-of-sample returns of the replicas compared in notebook 04 |
