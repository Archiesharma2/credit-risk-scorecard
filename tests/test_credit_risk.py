import numpy as np
import pandas as pd
import pytest

from credit_risk import profit
from credit_risk.data import FEATURES, TARGET, clean, load_raw, split
from credit_risk.model import (
    encode, fit_model, ks_statistic, reason_codes, shap_values)
from credit_risk.scorecard import Scorecard


@pytest.fixture(scope="module")
def parts():
    return split(clean(load_raw()))


@pytest.fixture(scope="module")
def card(parts):
    return Scorecard().fit(parts[0][FEATURES], parts[0][TARGET])


def test_raw_data_is_the_expected_file():
    assert load_raw().shape == (32581, 12)


def test_clean_removes_impossible_values():
    df = clean(load_raw())
    assert df["person_age"].max() <= 100
    assert not (df["person_emp_length"] > df["person_age"] - 14).any()
    assert not df.duplicated().any()


def test_splits_do_not_overlap_and_keep_default_rate(parts):
    train, valid, test = parts
    assert not set(train.index) & set(valid.index)
    assert not set(train.index) & set(test.index)
    assert not set(valid.index) & set(test.index)
    rates = [p[TARGET].mean() for p in parts]
    assert max(rates) - min(rates) < 0.005


def test_woe_sign_and_iv(card):
    for table in card.binner_.tables_.values():
        average = np.average(table["default_rate"], weights=table["loans"])
        clear = table[(table["default_rate"] - average).abs() > 0.01]
        # Riskier than average must mean negative WoE.
        assert ((clear["default_rate"] > average) == (clear["woe"] < 0)).all()
    assert (card.binner_.information_value() >= 0).all()


def test_points_add_up_to_score(card, parts):
    X = parts[2][FEATURES].head(200)
    points = card.points_table()
    total = np.zeros(len(X))
    for col in card.features_:
        lookup = points[points["feature"] == col].set_index("bin")["points"]
        total += card.binner_._to_bins(X[col], col).map(lookup).to_numpy()
    np.testing.assert_allclose(total, card.score(X))


def test_twenty_points_doubles_the_odds(card, parts):
    X = parts[2][FEATURES].head(200)
    p = card.predict_pd(X)
    expected = 600 + 20 * np.log2(((1 - p) / p) / 50)
    np.testing.assert_allclose(card.score(X), expected)


def test_unseen_and_missing_values_do_not_crash(card, parts):
    X = parts[2][FEATURES].head(2).copy()
    X["person_home_ownership"] = "HOUSEBOAT"
    X["loan_int_rate"] = np.nan
    assert np.isfinite(card.score(X)).all()
    assert len(encode(X)) == 2


def test_profit_by_hand():
    # 10,000 loan at 10%, PD 20%, LGD 60%: 0.8*1000 - 0.2*6000 = -400
    assert profit.expected_profit(0.2, 10_000, 0.10) == pytest.approx(-400)
    earned = profit.realised_profit(np.array([0, 1]), 10_000, 0.10)
    np.testing.assert_allclose(earned, [1000, -6000])


def test_best_cutoff_by_hand():
    curve = profit.profit_curve(
        [0.1, 0.3, 0.8], [100, 50, -500], cutoffs=[0.2, 0.5, 0.9])
    assert list(curve["profit"]) == [100, 150, -350]
    assert profit.best_cutoff(curve) == 0.5


def test_ks_is_one_for_perfect_and_zero_for_useless():
    y = np.array([0, 0, 1, 1])
    assert ks_statistic(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1
    assert ks_statistic(y, np.full(4, 0.5)) == 0


def test_reason_codes_only_list_risk_increasing_features():
    row = pd.Series({"a": 0.5, "b": -2.0, "c": 1.0})
    assert reason_codes(row) == ["c", "a"]


def test_shap_uses_original_features_and_adds_up(parts):
    train = parts[0].head(2000)
    model = fit_model(train[FEATURES], train[TARGET])
    X = parts[2][FEATURES].head(50)
    table = shap_values(model, X)
    assert set(table.columns) == set(FEATURES)
    # Baseline + contributions must equal the model's raw prediction.
    booster = model.calibrated_classifiers_[0].estimator
    raw = booster.predict(encode(X), raw_score=True)
    baseline = raw - table.sum(axis=1).to_numpy()
    np.testing.assert_allclose(baseline, baseline[0], atol=1e-6)
