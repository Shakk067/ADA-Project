"""Functions shared by several notebooks; functions used by a single notebook
are defined in that notebook.

Conventions:

1. No look-ahead: the stocks available in month t + 1 are selected with data
   up to the end of month t, and models are evaluated on month t + 1.
2. Every estimator, including the standardisation, is fitted on the window
   only and applied unchanged to the following month. Hyperparameters are
   chosen inside the window by validation ordered in time: each fold is
   trained on earlier months and validated on the months that follow.
3. Design choices use the validation period (1980-1994); reported results
   use the test period (1995-2024).
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LassoCV, LinearRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# the notebooks run from the code/ folder
PROCESSED = Path("../data/processed")

WINDOW = 36                              # months per estimation window (chosen in 02_design)
VALIDATION = ("1980-01", "1994-12")      # predicted months used for design choices
TEST = ("1995-01", "2024-12")            # predicted months reported in the paper

# market stress periods, used to split the test months into stress and calm
CRISES = {
    "Dot-com bust": ("2000-03", "2002-10"),
    "Global financial crisis": ("2007-10", "2009-06"),
    "Momentum crash 2009": ("2009-03", "2009-09"),
    "COVID-19": ("2020-02", "2020-12"),
}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_data():
    """Read the tables written by 01_data_preparation.

    Returns
    -------
    excess : DataFrame, month x stock (PERMNO), monthly excess returns
    universe : DataFrame of bools, month x stock, True if the stock is among the
        500 largest at the end of that month
    factors : DataFrame, month x {MOM, RF, MKT_RF}, in decimals
    """
    excess = pd.read_parquet(PROCESSED / "excess_returns.parquet")
    universe = pd.read_parquet(PROCESSED / "universe.parquet")
    for table in (excess, universe):
        table.index = pd.PeriodIndex(table.index, freq="M")
        table.columns = table.columns.astype(int)
    factors = pd.read_csv(PROCESSED / "factors.csv", index_col="MONTH")
    factors.index = pd.PeriodIndex(factors.index, freq="M")
    return excess, universe, factors


def window_ends(first, last):
    """End months of the windows whose next month runs from `first` to `last`."""
    return pd.period_range(first, last, freq="M") - 1


def window_months(end, window=WINDOW):
    """The `window` months up to and including `end`."""
    return pd.period_range(end - window + 1, end, freq="M")


def candidates(excess, universe, end, window=WINDOW):
    """Stocks in the universe at the end of `end` that have a return in every
    month of the window. Both conditions use data up to `end` only."""
    members = universe.columns[universe.loc[end]]
    complete = excess.loc[window_months(end, window), members].notna().all()
    return list(complete.index[complete])


def window_data(excess, universe, target, end, window=WINDOW):
    """Training data of the window ending in `end`, and the month after it.

    A stock without a return in the next month (it left CRSP without a
    delisting return) gets 0: the position is closed at no gain or loss.

    Returns X (window x stocks), y (window), x_next (1 x stocks), y_next
    (a number) and the list of stocks.
    """
    stocks = candidates(excess, universe, end, window)
    months = window_months(end, window)
    X = excess.loc[months, stocks].to_numpy()
    y = target.loc[months].to_numpy()
    x_next = excess.loc[[end + 1], stocks].fillna(0.0).to_numpy()
    y_next = target.loc[end + 1]
    return X, y, x_next, y_next, stocks


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def lasso_model():
    """Lasso on standardised returns; the penalty is chosen inside the window
    by validation ordered in time (TimeSeriesSplit, 5 folds: each fold is
    trained on the first months and validated on the next ones)."""
    return make_pipeline(StandardScaler(),
                         LassoCV(cv=TimeSeriesSplit(n_splits=5), alphas=40, max_iter=5000, tol=1e-3))


def stock_weights(model, stocks):
    """Weights on the stocks' excess returns of a fitted linear pipeline
    (scaler first, linear model last): replica = X @ weights + intercept."""
    model = getattr(model, "best_estimator_", model)   # a GridSearchCV wraps the pipeline
    w = model[-1].coef_
    if "pca" in model.named_steps:                     # principal component regression
        w = model.named_steps["pca"].components_.T @ w
    w = np.where(np.abs(w) < 1e-12, 0.0, w)            # a rounding error (about 1e-17) is not a selected stock
    return pd.Series(w / model[0].scale_, index=stocks)


def rolling_replica(make_model, excess, universe, target, ends, window=WINDOW):
    """Fit a new model on each window and predict the month after it.

    Returns a DataFrame indexed by the predicted month (columns factor,
    replica, r2_in_sample, n_candidates, n_held) and a dict
    {window end: Series of stock weights}.
    """
    rows, weights = [], {}
    for end in ends:
        X, y, x_next, y_next, stocks = window_data(excess, universe, target, end, window)
        model = make_model().fit(X, y)
        w = stock_weights(model, stocks)
        weights[end] = w
        rows.append({
            "month": end + 1,
            "factor": y_next,
            "replica": model.predict(x_next)[0],
            "r2_in_sample": r_squared(y, model.predict(X)),
            "n_candidates": len(stocks),
            "n_held": int((w != 0).sum()),
        })
    return pd.DataFrame(rows).set_index("month"), weights


# ---------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------
def r_squared(y_true, y_pred):
    """Coefficient of determination, computed once over all the months
    (1 - SSE / total sum of squares around the mean of y_true)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return 1.0 - np.sum((y_true - y_pred) ** 2) / np.sum((y_true - y_true.mean()) ** 2)


def scores(factor, replica):
    """Correlation, annualised tracking error and out-of-sample R^2 of a replica."""
    factor = np.asarray(factor, dtype=float)
    replica = np.asarray(replica, dtype=float)
    return {
        "correlation": np.corrcoef(factor, replica)[0, 1],
        "tracking_error": np.std(factor - replica, ddof=1) * np.sqrt(12),
        "oos_r2": r_squared(factor, replica),
    }


def in_crisis(months):
    """True for the months that fall in one of the CRISES periods."""
    months = pd.PeriodIndex(months, freq="M")
    inside = np.zeros(len(months), dtype=bool)
    for start, end in CRISES.values():
        inside |= (months >= pd.Period(start, "M")) & (months <= pd.Period(end, "M"))
    return inside


# ---------------------------------------------------------------------------
# Stability of a selection
# ---------------------------------------------------------------------------
def jaccard(a, b):
    """Number of common elements of two sets divided by the size of their union."""
    if not a and not b:
        return np.nan          # undefined for two empty sets
    return len(a & b) / len(a | b)


def mean_overlap(selections, lags):
    """Mean Jaccard similarity between the selections of windows h months apart,
    for each h in `lags`; `selections` maps each window end to a set."""
    return {h: np.nanmean([jaccard(selections[t], selections[t + h]) for t in selections if t + h in selections])
            for h in lags}


def mean_retention(selections, lags):
    """Mean share of the elements selected at window end t that are still
    selected at t + h, for each h in `lags` (empty selections at t are skipped)."""
    return {h: np.mean([len(selections[t] & selections[t + h]) / len(selections[t])
                        for t in selections if t + h in selections and selections[t]])
            for h in lags}


# ---------------------------------------------------------------------------
# The momentum rule
# ---------------------------------------------------------------------------
def momentum_signal(returns):
    """Return from month t-11 to t-1, known at the end of month t.

    For a portfolio formed at the end of t and held in t+1, these are months
    -12 to -2 relative to the holding month, as in the momentum factor. The
    value is missing unless all 11 returns exist.
    """
    log_returns = np.log1p(returns.clip(lower=-0.9999))   # a -100% month would give log(0)
    return np.expm1(log_returns.rolling(11).sum().shift(1))


def momentum_rule(returns, universe, signal, k):
    """Equal-weighted return of the k past winners minus the k past losers.

    Formed at the end of month t among the stocks of the universe of t, held
    in t+1. A stock without a return in t+1 counts as 0, as in window_data.
    """
    rule = {}
    for t in returns.index[:-1]:
        s = signal.loc[t, universe.columns[universe.loc[t]]].dropna().sort_values()
        if len(s) < 2 * k:
            continue
        next_month = returns.loc[t + 1].fillna(0.0)
        rule[t + 1] = next_month[s.index[-k:]].mean() - next_month[s.index[:k]].mean()
    return pd.Series(rule, name=f"rule_{k}")


def rescaled(series, target, ends, window=WINDOW):
    """Replica a + b * series, with a and b fitted by OLS on each window and
    applied to the month after it."""
    replica = {}
    for end in ends:
        x = series.reindex(window_months(end, window)).dropna()   # the rule starts in 1971
        ols = LinearRegression().fit(x.to_frame(), target.loc[x.index])
        replica[end + 1] = ols.predict(series.loc[[end + 1]].to_frame())[0]
    return pd.Series(replica, name="replica")


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def shade_crises(ax):
    """Shade the CRISES periods on a time axis."""
    for start, end in CRISES.values():
        ax.axvspan(pd.Period(start, "M").to_timestamp(), pd.Period(end, "M").to_timestamp(how="end"),
                   color="grey", alpha=0.15, lw=0)
