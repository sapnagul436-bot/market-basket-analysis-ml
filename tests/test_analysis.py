
from pathlib import Path
import unittest

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR = BASE_DIR / "outputs"


class TestMarketBasketAnalysis(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.basket = pd.read_csv(
            DATA_DIR / "transaction_basket.csv",
            index_col=0
        )

        cls.apriori = pd.read_csv(
            OUTPUT_DIR / "apriori_itemsets.csv"
        )

        cls.fpgrowth = pd.read_csv(
            OUTPUT_DIR / "fpgrowth_itemsets.csv"
        )

        cls.rules = pd.read_csv(
            OUTPUT_DIR / "association_rules.csv"
        )

        cls.recommendations = pd.read_csv(
            OUTPUT_DIR / "bundle_recommendations.csv"
        )

    def test_transaction_data_not_empty(self):
        self.assertGreater(self.basket.shape[0], 0)
        self.assertGreater(self.basket.shape[1], 0)

    def test_basket_contains_binary_values(self):
        values = set(self.basket.to_numpy().flatten())
        self.assertTrue(values.issubset({0, 1}))

    def test_no_missing_values(self):
        self.assertFalse(self.basket.isnull().values.any())

    def test_apriori_and_fpgrowth_match(self):
        apriori = dict(zip(
            self.apriori["itemsets"],
            self.apriori["support"]
        ))

        fpgrowth = dict(zip(
            self.fpgrowth["itemsets"],
            self.fpgrowth["support"]
        ))

        self.assertEqual(set(apriori), set(fpgrowth))

        for itemset in apriori:
            self.assertAlmostEqual(
                apriori[itemset],
                fpgrowth[itemset],
                places=8
            )

    def test_rule_metrics_are_valid(self):
        self.assertTrue(self.rules["support"].between(0, 1).all())
        self.assertTrue(self.rules["confidence"].between(0, 1).all())
        self.assertTrue((self.rules["lift"] > 0).all())

    def test_recommendations_have_positive_lift(self):
        self.assertTrue(
            (self.recommendations["lift"] > 1).all()
        )

    def test_recommendations_are_from_association_rules(self):
        rule_pairs = set(zip(
            self.rules["antecedents"],
            self.rules["consequents"]
        ))

        recommendation_pairs = set(zip(
            self.recommendations["antecedents"],
            self.recommendations["consequents"]
        ))

        self.assertTrue(recommendation_pairs.issubset(rule_pairs))


if __name__ == "__main__":
    unittest.main()
