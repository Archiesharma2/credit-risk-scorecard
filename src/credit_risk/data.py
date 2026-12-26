"""Load, clean and split the loan data."""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = ROOT / "data" / "raw" / "credit_risk_dataset.csv"

TARGET = "loan_status"  # 1 = defaulted, 0 = repaid
NUMERIC = [
    "person_age", "person_income", "person_emp_length", "loan_amnt",
    "loan_int_rate", "loan_percent_income", "cb_person_cred_hist_length",
]
CATEGORICAL = [
    "person_home_ownership", "loan_intent", "loan_grade",
    "cb_person_default_on_file",
]
FEATURES = NUMERIC + CATEGORICAL


def load_raw(path=RAW_PATH):
    return pd.read_csv(path)


def clean(df):
    """Remove duplicates and impossible values. Missing values are kept."""
    df = df.drop_duplicates()
    df = df[df["person_age"] <= 100].copy()
    # Nobody can have worked for longer than (age - 14) years.
    impossible = df["person_emp_length"] > df["person_age"] - 14
    df.loc[impossible, "person_emp_length"] = float("nan")
    return df.reset_index(drop=True)


def split(df, seed=42):
    """60% train, 20% validation, 20% test, with equal default rates.

    train: fit the models. validation: choose the cutoff. test: final marks.
    """
    train, rest = train_test_split(
        df, test_size=0.4, stratify=df[TARGET], random_state=seed)
    valid, test = train_test_split(
        rest, test_size=0.5, stratify=rest[TARGET], random_state=seed)
    return train, valid, test
