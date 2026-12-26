"""Run the whole project: python -m credit_risk.pipeline"""
import json

import numpy as np

from . import profit
from .data import FEATURES, ROOT, TARGET, clean, load_raw, split
from .model import evaluate, fit_model, predict_pd
from .scorecard import Scorecard


def run(seed=42):
    train, valid, test = split(clean(load_raw()), seed)
    card = Scorecard().fit(train[FEATURES], train[TARGET])
    model = fit_model(train[FEATURES], train[TARGET], seed)

    pd_valid = predict_pd(model, valid[FEATURES])
    pd_test = predict_pd(model, test[FEATURES])
    rate_valid = profit.fill_rates(valid, train)
    rate_test = profit.fill_rates(test, train)

    # Choose the cutoff on validation, then judge it once on test.
    curve = profit.profit_curve(pd_valid, profit.realised_profit(
        valid[TARGET], valid["loan_amnt"], rate_valid))
    cutoff = profit.best_cutoff(curve)
    earned = np.asarray(profit.realised_profit(
        test[TARGET], test["loan_amnt"], rate_test))

    def policy(approve):
        approve = np.asarray(approve)
        return {"profit": float(earned[approve].sum()),
                "approval_rate": float(approve.mean())}

    policies = {
        "approve_all": policy(np.ones(len(test), bool)),
        "pd_below_0.50": policy(pd_test < 0.5),
        "profit_cutoff": policy(pd_test < cutoff),
        "loan_by_loan": policy(profit.expected_profit(
            pd_test, test["loan_amnt"], rate_test) > 0),
    }
    base = policies["pd_below_0.50"]["profit"]
    results = {
        "rows": {"train": len(train), "valid": len(valid), "test": len(test)},
        "scorecard_test": evaluate(
            test[TARGET], card.predict_pd(test[FEATURES])),
        "lightgbm_test": evaluate(test[TARGET], pd_test),
        "cutoff": cutoff,
        "policies_test": policies,
        "uplift_vs_0.50": policies["profit_cutoff"]["profit"] / base - 1,
        "loan_by_loan_uplift_vs_0.50":
            policies["loan_by_loan"]["profit"] / base - 1,
    }
    return {"results": results, "card": card, "model": model, "curve": curve,
            "train": train, "valid": valid, "test": test,
            "pd_valid": pd_valid, "pd_test": pd_test}


if __name__ == "__main__":
    results = run()["results"]
    path = ROOT / "reports" / "metrics.json"
    path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
