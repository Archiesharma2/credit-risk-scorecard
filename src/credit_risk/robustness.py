"""Do the conclusions survive other data splits and loss assumptions?

Run: python -m credit_risk.robustness
"""
import numpy as np
import pandas as pd

from . import profit
from .data import ROOT, TARGET
from .pipeline import run


def cutoff_uplift(out, lgd):
    """Re-choose the cutoff on validation for this LGD, then judge on test."""
    earned = {}
    for name in ("valid", "test"):
        df = out[name]
        earned[name] = np.asarray(profit.realised_profit(
            df[TARGET], df["loan_amnt"],
            profit.fill_rates(df, out["train"]), lgd))
    cutoff = profit.best_cutoff(
        profit.profit_curve(out["pd_valid"], earned["valid"]))
    ours = earned["test"][out["pd_test"] < cutoff].sum()
    base = earned["test"][out["pd_test"] < 0.5].sum()
    return cutoff, ours / base - 1


def main(seeds=(1, 2, 3, 4, 5)):
    rows = []
    for seed in seeds:
        out = run(seed)
        res = out["results"]
        row = {"seed": seed, "scorecard_auc": res["scorecard_test"]["auc"],
               **{f"lgbm_{k}": v for k, v in res["lightgbm_test"].items()}}
        for lgd in (0.45, 0.60, 0.75):
            cutoff, uplift = cutoff_uplift(out, lgd)
            row[f"cutoff_lgd{lgd:.2f}"] = cutoff
            row[f"uplift_lgd{lgd:.2f}"] = uplift
        rows.append(row)
    table = pd.DataFrame(rows).set_index("seed")
    table.to_csv(ROOT / "reports" / "robustness.csv")
    print(table.T.round(4).to_string())


if __name__ == "__main__":
    main()
