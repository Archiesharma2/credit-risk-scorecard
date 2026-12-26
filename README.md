# Credit Risk Scorecard and Profit-Based Approval

Predicts which loan applicants will default, then chooses the approval cutoff that earns the most money rather than the one that is most accurate.

## Results
Measured on 6,483 held-out test loans:

| Model | AUC | KS | Brier |
|---|---|---|---|
| WoE scorecard (logistic regression) | 0.888 | 0.640 | 0.093 |
| LightGBM + isotonic calibration | 0.948 | 0.752 | 0.053 |

Approving loans with PD below **0.20** earned **13.1% more** than the usual 0.50 cutoff. Over five other random splits, the uplift ranged from 10.7% to 13.6%.

![Profit by cutoff](reports/figures/profit_curve.png)
![ROC and calibration](reports/figures/roc_calibration.png)

## Method
1. **Clean:** remove duplicates and impossible ages, and blank out impossible employment lengths.
2. **Split:** 60% train, 20% validation, 20% test. The cutoff is chosen on validation; test is used only for final results.
3. **Scorecard:** Weight of Evidence binning, Information Value filter, logistic regression, then points (600 = 50:1 odds, 20 points double the odds).
4. **LightGBM:** isotonic calibration on out-of-fold predictions. No SMOTE, because resampling distorts the probabilities the profit rule needs.
5. **Cutoff:** maximise (1 - PD) x interest - PD x LGD x EAD.
6. **Reason codes:** SHAP values, grouped by original feature.

## Assumptions and limitations
- LGD is assumed to be 60%, EAD is the full loan amount, and interest is one year with no funding or operating costs.
- The uplift depends on LGD: about 3-6% at an LGD of 45%, and 22-27% at 75% (`reports/robustness.csv`).
- `loan_grade` and `loan_int_rate` are set by the lender, so the models partly reuse the lender's own judgement.
- The data only covers loans that were granted, so results may not hold for applicants who would have been rejected (reject inference).
- There are no dates, so performance over time could not be tested.
- Age is a model input. A real lender would need a legal and fairness review.

## Run it
```bash
python -m venv .venv
.venv\Scripts\activate          # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest
python -m credit_risk.pipeline    # writes reports/metrics.json
python -m credit_risk.robustness  # five splits, three LGD values
jupyter notebook notebooks/credit_risk_analysis.ipynb
```

## Data
Credit Risk Dataset, 32,581 loans, public domain (CC0): [OpenML 43454](https://www.openml.org/d/43454), also published on Kaggle.
