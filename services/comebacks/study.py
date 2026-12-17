"""One team per game, observed at 15:00. Positive differences favor that team."""

from numbers import Integral
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

DATA = Path(__file__).resolve().parents[2] / "data" / "comebacks_15m.csv"
TARGET = "comeback_win"
LABELS = {
    "side": "Map side",
    "gold_deficit_15": "Gold deficit",
    "gold_swing_10_15": "Gold swing",
    "xp_diff_15": "XP difference",
    "cs_diff_15": "CS difference",
    "kills_15": "Kills",
    "deaths_15": "Deaths",
}
FEATURES = list(LABELS)
NUMERIC = FEATURES[1:]
SIDES = ("Blue", "Red")
SEED = 42
CUTOFF = "2026-01-01"
BANDS = [0, 500, 1000, 2000, 3000, 5000, float("inf")]
BAND_NAMES = ["1-500", "501-1k", "1k-2k", "2k-3k", "3k-5k", ">5k"]


def load_games(path=DATA):
    games = pd.read_csv(path, dtype={"patch": "string"}, parse_dates=["date"])
    if games.empty or games.isna().any().any() or not games.game_id.is_unique:
        raise ValueError("Expected complete rows with unique game IDs.")
    if not games.date.dt.year.isin([2025, 2026]).all():
        raise ValueError("Expected only the two study seasons.")
    if not games[TARGET].isin([0, 1]).all() or not games.side.isin(SIDES).all():
        raise ValueError("Invalid outcome or map side.")
    if (games.gold_deficit_15 <= 0).any() or (games[['kills_15', 'deaths_15']] < 0).any().any():
        raise ValueError("Check the gold deficit and score counts.")
    return games


def split(games):
    earlier = games.date < CUTOFF
    return games.loc[earlier], games.loc[~earlier]


def bands(games):
    return pd.cut(games.gold_deficit_15, BANDS, labels=BAND_NAMES)


def band_stats(games):
    return games.groupby(bands(games), observed=True)[TARGET].agg(["size", "sum", "mean"])


def fit(train, weight="balanced"):
    # Keep the side flag first so each importance maps to one original field.
    prep = ColumnTransformer([
        ("side", OneHotEncoder(drop="if_binary", handle_unknown="ignore",
                               sparse_output=False), ["side"]),
        ("scores", "passthrough", NUMERIC),
    ])
    forest = RandomForestClassifier(
        n_estimators=160, min_samples_leaf=25, random_state=SEED,
        class_weight=weight, n_jobs=1,
    )
    model = Pipeline([("prepare", prep), ("forest", forest)])
    return model.fit(train[FEATURES], train[TARGET])


def importance(model):
    return pd.Series(model.named_steps["forest"].feature_importances_,
                     index=FEATURES).sort_values(ascending=False)


def evaluate(actual, predicted):
    if not len(actual) or not set(actual).union(predicted).issubset({0, 1}):
        raise ValueError("Expected nonempty binary labels.")
    tn, fp, fn, tp = map(int, confusion_matrix(actual, predicted, labels=[0, 1]).ravel())
    accuracy = (tn + tp) / (tn + fp + fn + tp)
    recall = tp / max(1, tp + fn)
    specificity = tn / max(1, tn + fp)
    return {
        "Accuracy": accuracy, "Error": 1 - accuracy, "Recall": recall,
        "Precision": tp / max(1, tp + fp), "Balanced accuracy": (recall + specificity) / 2,
        "Caught": tp, "Missed": fn, "False alarms": fp, "Correct losses": tn,
    }


def validation_scores(train):
    """Compare weighting and split strategies without using the final test season."""
    if (train.date >= CUTOFF).any():
        raise ValueError("Validation requires only the training season.")
    last_quarter = train.date.dt.quarter.eq(4)
    early, late = train.loc[~last_quarter], train.loc[last_quarter]
    # Keep the sample sizes equal while allowing different patches in each split.
    shuffled, holdout = train_test_split(
        train, test_size=len(late), random_state=SEED, stratify=train[TARGET]
    )
    rows = []
    for split_name, weighting, training, validation in [
        ("Oct-Dec", None, early, late),
        ("Oct-Dec", "balanced", early, late),
        ("Random", "balanced", shuffled, holdout),
    ]:
        model = fit(training, weighting)
        actual = validation[TARGET]
        scores = evaluate(actual, model.predict(validation[FEATURES]))
        rows.append({"Split": split_name, "Weights": weighting or "equal",
                     "Games": len(actual), "Wins": int(actual.sum()), **scores})
    return pd.DataFrame(rows)


def scenario(side, deficit, diff10, xp, cs, kills, deaths):
    values = (deficit, diff10, xp, cs, kills, deaths)
    if any(isinstance(v, bool) or not isinstance(v, Integral) for v in values):
        raise ValueError("Enter whole numbers for all six scores.")
    if side not in SIDES or deficit <= 0 or min(kills, deaths) < 0:
        raise ValueError("Choose a side, positive deficit and nonnegative counts.")
    # The reference team is fixed at minute 15, even if it led at minute 10.
    swing = -deficit - diff10
    return pd.DataFrame([[side, deficit, swing, xp, cs, kills, deaths]], columns=FEATURES)


def predict(model, row):
    inputs = row[FEATURES]
    return int(model.predict(inputs)[0]), float(model.predict_proba(inputs)[0, 1])
