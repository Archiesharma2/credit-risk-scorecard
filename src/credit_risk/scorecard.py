"""WoE binning, Information Value and a points-based scorecard."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from .data import CATEGORICAL, NUMERIC


class WoEBinner:
    """Replace each value with the Weight of Evidence (WoE) of its bin.

    WoE = ln(share of all good loans in bin / share of all bad loans in bin)
    Positive WoE = safer than average. Negative WoE = riskier than average.
    """

    def __init__(self, max_bins=5, min_bin_share=0.05):
        self.max_bins = max_bins
        self.min_bin_share = min_bin_share

    def _find_edges(self, x, y):
        """A small decision tree picks the cut points that best separate risk."""
        known = x.notna()
        tree = DecisionTreeClassifier(
            max_leaf_nodes=self.max_bins,
            min_samples_leaf=self.min_bin_share, random_state=0)
        tree.fit(x[known].to_frame(), y[known])
        cuts = sorted(tree.tree_.threshold[tree.tree_.feature >= 0])
        return [-np.inf, *cuts, np.inf]

    def _to_bins(self, x, col):
        if col in self.edges_:
            bins = pd.cut(x, self.edges_[col]).astype(object)
        else:
            bins = x.astype(object)
        return bins.where(x.notna(), "Missing").astype(str)

    def fit(self, X, y):
        self.edges_ = {c: self._find_edges(X[c], y) for c in NUMERIC}
        self.tables_ = {}
        for col in NUMERIC + CATEGORICAL:
            grouped = y.groupby(self._to_bins(X[col], col))
            bad = grouped.sum()
            good = grouped.size() - bad
            # +0.5 avoids ln(0) if a bin has no good or no bad loans.
            good_share = (good + 0.5) / (good.sum() + 0.5)
            bad_share = (bad + 0.5) / (bad.sum() + 0.5)
            woe = np.log(good_share / bad_share)
            self.tables_[col] = pd.DataFrame({
                "loans": good + bad,
                "default_rate": bad / (good + bad),
                "woe": woe,
                "iv": (good_share - bad_share) * woe,
            })
        return self

    def transform(self, X):
        # Values never seen in training get 0, meaning "average risk".
        return pd.DataFrame({
            col: self._to_bins(X[col], col).map(table["woe"]).fillna(0.0)
            for col, table in self.tables_.items()
        })

    def information_value(self):
        iv = {col: table["iv"].sum() for col, table in self.tables_.items()}
        return pd.Series(iv, name="iv").sort_values(ascending=False)


class Scorecard:
    """Logistic regression on WoE values, rescaled into points.

    A score of 600 means 50:1 odds of repaying. Every extra 20 points
    doubles the odds.
    """

    def __init__(self, base_score=600, base_odds=50, pdo=20, min_iv=0.02):
        self.min_iv = min_iv
        self.factor = pdo / np.log(2)
        self.offset = base_score - self.factor * np.log(base_odds)

    def fit(self, X, y):
        self.binner_ = WoEBinner().fit(X, y)
        iv = self.binner_.information_value()
        self.features_ = list(iv[iv >= self.min_iv].index)
        woe = self.binner_.transform(X)[self.features_]
        self.model_ = LogisticRegression(max_iter=1000).fit(woe, y)
        return self

    def predict_pd(self, X):
        woe = self.binner_.transform(X)[self.features_]
        return self.model_.predict_proba(woe)[:, 1]

    def score(self, X):
        """Exact (unrounded) credit score. Higher is safer."""
        woe = self.binner_.transform(X)[self.features_]
        return self.offset - self.factor * self.model_.decision_function(woe)

    def points_table(self):
        """Points for every bin. A borrower's score is the sum of their rows."""
        n = len(self.features_)
        base = (self.offset - self.factor * self.model_.intercept_[0]) / n
        rows = []
        for col, coef in zip(self.features_, self.model_.coef_[0]):
            for bin_name, row in self.binner_.tables_[col].iterrows():
                rows.append({
                    "feature": col, "bin": bin_name,
                    "loans": int(row["loans"]),
                    "default_rate": row["default_rate"], "woe": row["woe"],
                    "points": base - self.factor * coef * row["woe"],
                })
        return pd.DataFrame(rows)
