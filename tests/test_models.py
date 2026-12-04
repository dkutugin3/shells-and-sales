import unittest

import numpy as np
from sklearn.linear_model import LogisticRegression

from models import Boosting, CART, Forest, KNN, Linear, Logistic


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.x = np.arange(10, dtype=float).reshape(-1, 1)
        self.classes = (self.x[:, 0] >= 5).astype(int)
        self.values = 2 * self.x[:, 0] + 3

    def test_knn_zero_distance_and_tie(self):
        x = [[0], [1], [1], [2]]
        model = KNN("reg", k=4, weights="distance").fit(x, [100, 2, 4, 100])
        np.testing.assert_allclose(model.predict([[1]]), [3])
        model = KNN("clf", k=2).fit([[0], [2]], [1, 0])
        np.testing.assert_array_equal(model.predict([[1]]), [0])

    def test_linear_recovers_affine_function(self):
        np.testing.assert_allclose(Linear().fit(self.x, self.values).predict([[15]]), [33])

    def test_logistic_probabilities_match_reference(self):
        x = (self.x - self.x.mean()) / self.x.std()
        actual = Logistic(C=2).fit(x, self.classes).predict_proba(x)
        reference = LogisticRegression(C=2, tol=1e-10).fit(x, self.classes)
        np.testing.assert_allclose(actual, reference.predict_proba(x), atol=1e-6)

    def test_cart_splits_binary_and_uses_means(self):
        tree = CART("clf", max_depth=1).fit(self.x, self.classes)
        np.testing.assert_array_equal(tree.predict(self.x), self.classes)
        tree = CART("reg", max_depth=1).fit(self.x, self.values)
        np.testing.assert_allclose(tree.predict([[0], [9]]), [7, 17])

    def test_forest_bootstrap_and_determinism(self):
        x = np.column_stack([self.x, self.x ** 2])
        for task, y in (("clf", self.classes), ("reg", self.values)):
            first = Forest(task, n_estimators=20, max_features=1).fit(x, y)
            second = Forest(task, n_estimators=20, max_features=1).fit(x, y)
            self.assertEqual(len(first.trees_), 20)
            np.testing.assert_allclose(first.predict(x), second.predict(x))
            self.assertNotEqual(first.predict(x)[0], first.predict(x)[-1])

    def test_boosting_improves_on_constant(self):
        reg = Boosting("reg", n_estimators=30, max_depth=2).fit(self.x, self.values)
        self.assertLess(np.mean((reg.predict(self.x) - self.values) ** 2), 1.0)
        clf = Boosting("clf", n_estimators=25, max_depth=2).fit(self.x, self.classes)
        np.testing.assert_array_equal(clf.predict(self.x), self.classes)
        self.assertLess(clf.predict_proba([[0]])[0, 1], 0.1)


if __name__ == "__main__":
    unittest.main()
