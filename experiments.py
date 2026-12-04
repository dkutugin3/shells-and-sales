"""Данные, сетки гиперпараметров и единый протокол оценки."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingClassifier, GradientBoostingRegressor,
    RandomForestClassifier, RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, ParameterGrid, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from models import Boosting, CART, Forest, KNN, Linear, Logistic

ROOT = Path(__file__).resolve().parent
SEED = 42
TASKS = {"clf": "Классификация", "reg": "Регрессия"}
GROUPS = {
    "base": "По умолчанию",
    "features": "Только предобработка",
    "tune": "Только подбор параметров",
    "combined": "Предобработка и подбор параметров",
}
VARIANTS = {
    "sklearn_base": "sklearn · базовый",
    "sklearn_best": "sklearn · улучшенный",
    "numpy_base": "NumPy · базовый",
    "numpy_best": "NumPy · с улучшениями",
}


@dataclass
class Dataset:
    task: str
    x_train: pd.DataFrame
    x_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    folds: tuple
    summary: dict


def load_data(task):
    if task == "clf":
        df = pd.read_csv(ROOT / "data/crabs.csv")
        X = df[["FL", "RW", "CL", "CW", "BD"]]
        y = df["sp"].map({"B": 0, "O": 1})
        train, test = train_test_split(
            np.arange(len(y)), test_size=0.25, stratify=y, random_state=SEED
        )
        folds = StratifiedKFold(5, shuffle=True, random_state=SEED).split(
            X.iloc[train], y.iloc[train]
        )
        info = {"Blue (0)": int((y == 0).sum()), "Orange (1)": int((y == 1).sum())}
    else:
        df = pd.read_csv(ROOT / "data/saratoga_houses.csv")
        X = df[["lotSize", "age", "livingArea", "bedrooms", "fireplaces", "bathrooms", "rooms"]]
        y = df["price"] / 1000
        # Не допускаем совпадения полного профиля признаков между частями.
        groups = pd.factorize(pd.MultiIndex.from_frame(X))[0]
        train, test = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED)
                           .split(X, y, groups))
        folds = tuple(GroupKFold(5).split(X.iloc[train], y.iloc[train], groups[train]))
        assert not set(groups[train]).intersection(groups[test])
        for fit, valid in folds:
            assert not set(groups[train][fit]).intersection(groups[train][valid])
        info = {"Уникальные профили признаков": np.unique(groups).size,
                "Профилей в test": np.unique(groups[test]).size}
    assert not X.isna().any().any() and not y.isna().any()
    assert not set(train).intersection(test) and len(train) + len(test) == len(df)
    summary = {"Строк": len(df), "Признаков": X.shape[1], "Train": len(train),
               "Test": len(test), "Пропусков": 0, **info}
    return Dataset(task, X.iloc[train], X.iloc[test], y.iloc[train], y.iloc[test],
                   tuple(folds), summary)


def extra_features(X):
    """Фиксированные преобразования без статистик по выборке."""
    X = X.copy()
    if "CL" in X:
        X["RW_per_CL"] = X["RW"] / X["CL"]
        X["FL_per_CL"] = X["FL"] / X["CL"]
        X["BD_per_CW"] = X["BD"] / X["CW"]
    else:
        X["log_lot_size"] = np.log1p(X.pop("lotSize"))
        X["age_squared"] = X["age"] ** 2
        X["area_per_room"] = X["livingArea"] / X["rooms"]
    return X


def default_params(lab, task):
    if lab == "knn":
        return {"k": 5, "weights": "uniform", "p": 2}
    if lab == "linear":
        return {"C": 1.0} if task == "clf" else {}
    if lab == "tree":
        return {"max_depth": None, "min_samples_leaf": 1}
    if lab == "forest":
        return {"n_estimators": 100, "max_features": "sqrt" if task == "clf" else None,
                "max_depth": None, "min_samples_leaf": 1}
    if lab == "boost":
        return {"n_estimators": 100, "learning_rate": 0.1, "max_depth": 3,
                "min_samples_leaf": 1}
    raise ValueError(f"Неизвестный эксперимент: {lab}")


def search_grid(lab, task):
    if lab == "knn":
        return {"k": [3, 5, 9, 15, 25], "weights": ["uniform", "distance"], "p": [1, 2]}
    if lab == "linear":
        return {"C": [0.01, 0.1, 1.0, 10.0, 100.0]} if task == "clf" else {}
    if lab == "tree":
        return {"max_depth": [2, 4, 6, 10, None], "min_samples_leaf": [1, 4, 10]}
    if lab == "forest":
        return {"max_depth": [5, 10, None], "min_samples_leaf": [1, 4, 8],
                "max_features": ["sqrt", None]}
    if lab == "boost":
        return {"n_estimators": [60, 100, 160], "learning_rate": [0.03, 0.1],
                "max_depth": [1, 2, 3], "min_samples_leaf": [1, 5]}
    raise ValueError(lab)


def model(lab, task, params, own):
    clf = task == "clf"
    if lab == "knn":
        if own:
            return KNN(task, **params)
        cls = KNeighborsClassifier if clf else KNeighborsRegressor
        return cls(n_neighbors=params["k"], weights=params["weights"], p=params["p"])
    if lab == "linear":
        if clf:
            return Logistic(**params) if own else LogisticRegression(max_iter=2000, tol=1e-10, **params)
        return Linear() if own else LinearRegression()
    if lab == "tree":
        if own:
            return CART(task, seed=SEED, **params)
        cls = DecisionTreeClassifier if clf else DecisionTreeRegressor
    elif lab == "forest":
        if own:
            return Forest(task, seed=SEED, **params)
        cls = RandomForestClassifier if clf else RandomForestRegressor
        # В sklearn max_features=1.0 соответствует всем признакам.
        params = {**params, "max_features": params["max_features"] or 1.0}
    elif lab == "boost":
        if own:
            return Boosting(task, **params)
        cls = GradientBoostingClassifier if clf else GradientBoostingRegressor
    else:
        raise ValueError(lab)
    return cls(random_state=SEED, **params)


@dataclass
class Config:
    params: dict
    scale: bool = False
    extra: bool = False

    def describe(self):
        return f"масштабирование={self.scale}, признаки={self.extra}, {self.params}"


def estimator(lab, task, config, own=False):
    return Pipeline([
        ("features", FunctionTransformer(extra_features) if config.extra else "passthrough"),
        ("scale", StandardScaler() if config.scale else "passthrough"),
        ("model", model(lab, task, config.params, own)),
    ])


def baseline(lab, task):
    # Логистическая регрессия имеет общий масштаб под L2 уже в бейзлайне.
    return Config(default_params(lab, task), scale=(lab == "linear" and task == "clf"))


def settings(lab, task):
    base = baseline(lab, task)
    transformed = Config(base.params, scale=(base.scale or lab == "knn"), extra=True)
    yield "base", base
    if lab == "knn":
        yield "features", Config(base.params, scale=True)
    yield "features", transformed

    grid = search_grid(lab, task)
    if grid:
        for combination in ParameterGrid(grid):
            params = {**base.params, **combination}
            yield "tune", Config(params, scale=base.scale)
            if lab == "knn":
                yield "combined", Config(params, scale=True)
            yield "combined", Config(params, scale=transformed.scale, extra=True)


def primary(task, y, pred):
    return (f1_score(y, pred, average="macro") if task == "clf"
            else mean_absolute_error(y, pred))


def cv_scores(lab, data, config, own=False):
    scores = []
    for train, validation in data.folds:
        pipeline = estimator(lab, data.task, config, own)
        pipeline.fit(data.x_train.iloc[train], data.y_train.iloc[train])
        prediction = pipeline.predict(data.x_train.iloc[validation])
        scores.append(primary(data.task, data.y_train.iloc[validation], prediction))
    return np.array(scores)


def rank(task, scores):
    return float(scores.mean()) * (-1 if task == "clf" else 1)


def tune(lab, data):
    """Сравниваем гипотезы на train-CV, включая исходный бейзлайн."""
    grouped = {}
    for family, config in settings(lab, data.task):
        scores = cv_scores(lab, data, config)
        grouped.setdefault(family, []).append((config, scores))
    best = []
    for family, trials in grouped.items():
        config, scores = min(trials, key=lambda item: rank(data.task, item[1]))
        best.append((family, config, scores, len(trials)))
    selected = min(best, key=lambda item: rank(data.task, item[2]))
    table = pd.DataFrame([
        {"Гипотеза": GROUPS[family], "Число вариантов": count,
         "CV среднее": scores.mean(), "CV σ": scores.std(ddof=1),
         "Лучшая конфигурация": config.describe(), "Выбрано": family == selected[0]}
        for family, config, scores, count in best
    ])
    return selected[1], table


def test_metrics(task, y, pred):
    if task == "clf":
        return {"F1 macro": f1_score(y, pred, average="macro"),
                "Accuracy": accuracy_score(y, pred)}
    return {"MAE": mean_absolute_error(y, pred), "RMSE": root_mean_squared_error(y, pred),
            "R²": r2_score(y, pred)}


def evaluate(lab, data, improved):
    base = baseline(lab, data.task)
    rows, predictions = [], {}
    variants = [(base, False), (improved, False), (base, True), (improved, True)]
    for variant, (config, own) in zip(VARIANTS, variants, strict=True):
        cv = cv_scores(lab, data, config, own)
        pipeline = estimator(lab, data.task, config, own)
        pipeline.fit(data.x_train, data.y_train)
        pred = pipeline.predict(data.x_test)
        predictions[variant] = pred
        rows.append({"Алгоритм": lab, "Задача": data.task, "Версия": variant,
                     "N test": len(pred), "CV среднее": cv.mean(), "CV σ": cv.std(ddof=1),
                     **test_metrics(data.task, data.y_test, pred)})
    return pd.DataFrame(rows), predictions
