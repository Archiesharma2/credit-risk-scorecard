"""Turn default probabilities into approval decisions using expected profit."""
import numpy as np
import pandas as pd

LGD = 0.60  # assumption: 60% of the loan is lost when a borrower defaults


def fill_rates(df, train):
    """Fill missing interest rates with the training median for that grade."""
    medians = train.groupby("loan_grade")["loan_int_rate"].median()
    rate = df["loan_int_rate"].fillna(df["loan_grade"].map(medians))
    return rate.fillna(train["loan_int_rate"].median()) / 100


def expected_profit(pd_hat, amount, rate, lgd=LGD):
    """(1 - PD) x interest earned - PD x LGD x EAD, with EAD = loan amount."""
    return (1 - pd_hat) * amount * rate - pd_hat * lgd * amount


def realised_profit(defaulted, amount, rate, lgd=LGD):
    """What each loan actually earned or lost, given the true outcome."""
    return np.where(defaulted == 1, -lgd * amount, amount * rate)


def profit_curve(pd_hat, loan_profit, cutoffs=None):
    """Total realised profit if we approve every loan with PD below a cutoff."""
    if cutoffs is None:
        cutoffs = np.round(np.arange(0.01, 1.00, 0.01), 2)
    pd_hat, loan_profit = np.asarray(pd_hat), np.asarray(loan_profit)
    return pd.DataFrame([{
        "cutoff": c,
        "approval_rate": float((pd_hat < c).mean()),
        "profit": float(loan_profit[pd_hat < c].sum()),
    } for c in cutoffs])


def best_cutoff(curve):
    return float(curve.loc[curve["profit"].idxmax(), "cutoff"])
