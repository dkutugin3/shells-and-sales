"""Учебные модели для бинарной классификации и одномерной регрессии."""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit
from sklearn.base import BaseEstimator


def binary_probabilities(positive):
    return np.column_stack((1 - positive, positive))


class KNN(BaseEstimator):
    """Точный поиск соседей полным перебором."""

    def __init__(self, task, k=5, weights="uniform", p=2):
        self.task = task
        self.k = k
        self.weights = weights
        self.p = p

    def fit(self, X, y):
        self.X_ = np.asarray(X, dtype=float)
        self.y_ = np.asarray(y, dtype=float)
        if not 1 <= self.k <= len(self.y_):
            raise ValueError("k должно быть от 1 до размера train")
        return self

    def _mean(self, X):
        # При равенстве расстояний сохраняем порядок строк train.
        difference = np.abs(np.asarray(X)[:, None, :] - self.X_[None, :, :])
        distance = np.sum(difference ** self.p, axis=2) ** (1 / self.p)
        nearest = np.argsort(distance, axis=1, kind="stable")[:, :self.k]
        y = self.y_[nearest]
        if self.weights == "uniform":
            return y.mean(axis=1)
        distance = np.take_along_axis(distance, nearest, axis=1)
        zero = distance == 0
        weights = np.divide(1, distance, out=np.zeros_like(distance), where=~zero)
        weights = np.where(zero.any(axis=1, keepdims=True), zero, weights)
        return np.sum(weights * y, axis=1) / weights.sum(axis=1)

    def predict_proba(self, X):
        return binary_probabilities(self._mean(X))

    def predict(self, X):
        value = self._mean(X)
        return (value > 0.5).astype(int) if self.task == "clf" else value


class Linear(BaseEstimator):
    """МНК с интерсептом, решаемый устойчивым решателем lstsq."""

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        center = X.mean(axis=0)
        self.coef_ = np.linalg.lstsq(X - center, y - y.mean(), rcond=None)[0]
        self.intercept_ = y.mean() - center @ self.coef_
        return self

    def predict(self, X):
        return np.asarray(X) @ self.coef_ + self.intercept_


class Logistic(BaseEstimator):
    """Бинарная log-loss с L2, минимизируемая методом Ньютона."""

    def __init__(self, C=1.0, max_iter=100, tol=1e-8):
        self.C = C
        self.max_iter = max_iter
        self.tol = tol

    @staticmethod
    def _design(X):
        return np.column_stack([np.ones(len(X)), X])

    def fit(self, X, y):
        design, y = self._design(X), np.asarray(y, dtype=float)
        coefficients = np.zeros(design.shape[1])
        regularization = np.r_[0, np.full(design.shape[1] - 1, 1 / self.C)]

        def objective(coef):
            logits = design @ coef
            return np.logaddexp(0, (1 - 2 * y) * logits).sum() + (
                regularization @ coef ** 2
            ) / 2

        for iteration in range(1, self.max_iter + 1):
            probabilities = expit(design @ coefficients)
            gradient = design.T @ (probabilities - y) + regularization * coefficients
            if np.linalg.norm(gradient, ord=np.inf) <= self.tol:
                break
            variance = probabilities * (1 - probabilities)
            hessian = (design.T * variance) @ design + np.diag(regularization)
            direction = np.linalg.solve(hessian, gradient)
            scale, loss = 1.0, objective(coefficients)
            while scale > 1e-8 and objective(coefficients - scale * direction) > loss:
                scale *= 0.5
            coefficients -= scale * direction
        self.intercept_, self.coef_ = coefficients[0], coefficients[1:]
        self.n_iter_ = iteration
        return self

    def predict_proba(self, X):
        return binary_probabilities(expit(np.asarray(X) @ self.coef_ + self.intercept_))

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] > 0.5).astype(int)


@dataclass
class Node:
    value: float
    leaf: int = -1
    feature: int = -1
    threshold: float = 0.0
    left: "Node | None" = None
    right: "Node | None" = None


class CART(BaseEstimator):
    """Жадное бинарное дерево с точным поиском порога по отсортированным значениям."""

    def __init__(self, task, max_depth=None, min_samples_leaf=1,
                 max_features=None, seed=42):
        self.task = task
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.seed = seed

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        rng = np.random.default_rng(self.seed)
        n_features = X.shape[1]
        if self.max_features == "sqrt":
            feature_count = max(1, int(np.sqrt(n_features)))
        else:
            feature_count = self.max_features or n_features
        self.leaf_values_ = []

        def grow(x, values, depth):
            node = Node(float(values.mean()))
            centered = values - node.value
            stopped = (
                len(values) < 2 * self.min_samples_leaf
                or np.all(centered == 0)
                or (self.max_depth is not None and depth >= self.max_depth)
            )
            split = None
            if not stopped:
                # Только лес случайно выбирает признаки на каждом узле.
                features = (np.arange(n_features) if feature_count == n_features
                            else rng.choice(n_features, feature_count, replace=False))
                split = self._best_split(x, centered, features)
            if split is None:
                node.leaf = len(self.leaf_values_)
                self.leaf_values_.append(node.value)
                return node
            node.feature, node.threshold = split
            left = x[:, node.feature] <= node.threshold
            node.left = grow(x[left], values[left], depth + 1)
            node.right = grow(x[~left], values[~left], depth + 1)
            return node

        self.root_ = grow(X, y, 0)
        self.leaf_values_ = np.asarray(self.leaf_values_)
        return self

    def _best_split(self, X, centered, features):
        # Снижение SSE = s_l²/n_l + s_r²/n_r после центрирования y.
        # Для бинарных 0/1 взвешенный Gini пропорционален SSE.
        n = len(centered)
        left_size = np.arange(1, n)
        best_gain, split = 1e-12, None
        for feature in features:
            order = np.argsort(X[:, feature], kind="stable")
            ordered = X[order, feature]
            valid = ((ordered[:-1] < ordered[1:])
                     & (left_size >= self.min_samples_leaf)
                     & (n - left_size >= self.min_samples_leaf))
            if not valid.any():
                continue
            sums = np.cumsum(centered[order])[:-1]
            gains = sums ** 2 / left_size + (centered.sum() - sums) ** 2 / (n - left_size)
            gains[~valid] = -np.inf
            index = np.argmax(gains)
            if gains[index] > best_gain:
                best_gain = gains[index]
                low, high = ordered[index:index + 2]
                middle = low + (high - low) / 2
                split = int(feature), middle if middle < high else low
        return split

    def apply(self, X):
        leaves = np.empty(len(X), dtype=int)
        for index, row in enumerate(np.asarray(X)):
            node = self.root_
            while node.leaf == -1:
                node = node.left if row[node.feature] <= node.threshold else node.right
            leaves[index] = node.leaf
        return leaves

    def predict_value(self, X):
        return self.leaf_values_[self.apply(X)]

    def predict_proba(self, X):
        return binary_probabilities(self.predict_value(X))

    def predict(self, X):
        value = self.predict_value(X)
        return (value > 0.5).astype(int) if self.task == "clf" else value


class Forest(BaseEstimator):
    """Bootstrap для каждого дерева, подвыборка признаков в каждом узле."""

    def __init__(self, task, n_estimators=100, max_depth=None, min_samples_leaf=1,
                 max_features=None, seed=42):
        self.task = task
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.seed = seed

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y)
        rng = np.random.default_rng(self.seed)
        self.trees_ = []
        for _ in range(self.n_estimators):
            indices = rng.integers(len(y), size=len(y))
            tree = CART(self.task, self.max_depth, self.min_samples_leaf,
                        self.max_features, seed=int(rng.integers(2**32)))
            self.trees_.append(tree.fit(X[indices], y[indices]))
        return self

    def _mean(self, X):
        return np.mean([tree.predict_value(X) for tree in self.trees_], axis=0)

    def predict_proba(self, X):
        return binary_probabilities(self._mean(X))

    def predict(self, X):
        value = self._mean(X)
        return (value > 0.5).astype(int) if self.task == "clf" else value


class Boosting(BaseEstimator):
    """Аддитивная модель на CART для squared error и бинарной log-loss."""

    def __init__(self, task, n_estimators=100, learning_rate=0.1, max_depth=3,
                 min_samples_leaf=1):
        self.task = task
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        self.initial_ = y.mean()
        if self.task == "clf":
            prior = np.clip(self.initial_, 1e-12, 1 - 1e-12)
            self.initial_ = np.log(prior / (1 - prior))
        raw = np.full(len(y), self.initial_)
        self.trees_ = []
        for _ in range(self.n_estimators):
            prediction = expit(raw) if self.task == "clf" else raw
            residual = y - prediction
            tree = CART("reg", self.max_depth, self.min_samples_leaf).fit(X, residual)
            leaves = tree.apply(X)
            if self.task == "clf":
                # Ньютоновская поправка отдельно для каждого листа.
                numerator = np.bincount(leaves, weights=residual)
                denominator = np.bincount(leaves, weights=prediction * (1 - prediction))
                tree.leaf_values_ = np.divide(
                    numerator, denominator, out=np.zeros_like(numerator), where=denominator > 1e-12
                )
            raw += self.learning_rate * tree.leaf_values_[leaves]
            self.trees_.append(tree)
        return self

    def _raw(self, X):
        raw = np.full(len(X), self.initial_)
        for tree in self.trees_:
            raw += self.learning_rate * tree.predict_value(X)
        return raw

    def predict_proba(self, X):
        return binary_probabilities(expit(self._raw(X)))

    def predict(self, X):
        raw = self._raw(X)
        return (raw > 0).astype(int) if self.task == "clf" else raw
