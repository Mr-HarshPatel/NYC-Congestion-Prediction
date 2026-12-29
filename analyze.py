"""Reproduce the six classifiers and peak-window comparison from the NYC CRZ study."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "intervals.csv"
RESULTS = ROOT / "results"
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
KEYS = ["Toll Week", "Hour of Day", "Day of Week", "Minute of Hour"]
SEED = 42


def aggregate(path):
    """Sum zone entries across all crossings and vehicle classes for the study dates."""
    raw = pd.read_csv(path, usecols=KEYS + ["CRZ Entries", "Toll Date"], na_values="?")
    dates = pd.to_datetime(raw["Toll Date"], format="%m/%d/%Y")
    raw = raw.loc[dates.between("2025-01-05", "2025-03-08")].copy()
    if raw.empty or raw.isna().any().any():
        raise ValueError("Expected complete MTA data for January 5 through March 8, 2025.")
    raw["Toll Week"] = pd.to_datetime(raw["Toll Week"], format="%m/%d/%Y")
    print(f"Source rows: {len(raw):,}")
    return raw.groupby(KEYS, as_index=False, sort=True)["CRZ Entries"].sum()


def prepare(frame):
    # The original notebooks sorted the grouped dimensions in this order before splitting.
    df = frame.sort_values(KEYS).reset_index(drop=True)
    if len(df) != 9072 or df.duplicated(KEYS).any() or df.isna().any().any():
        raise ValueError("Expected one complete record for each of the 9,072 intervals.")
    df["Day of Week"] = df["Day of Week"].astype("category")
    # This sample-wide threshold defines the retrospective target in the original study.
    median = df["CRZ Entries"].median()
    high = (df["CRZ Entries"] >= median).astype(int)
    print(f"Intervals: {len(df):,} | Total entries: {df['CRZ Entries'].sum():,} | Median: {median:,.0f}")
    return df, high


def metrics(observed, predicted):
    tn, fp, fn, tp = confusion_matrix(observed, predicted, labels=[0, 1]).ravel()
    return dict(accuracy=(tp + tn) / len(observed), precision=tp / (tp + fp),
                recall=tp / (tp + fn), f1=2 * tp / (2 * tp + fp + fn),
                tn=tn, fp=fp, fn=fn, tp=tp, errors=fp + fn)


def benchmark(df, high):
    features = pd.get_dummies(df[["Hour of Day", "Day of Week", "Minute of Hour"]],
                              drop_first=True, dtype=float)
    train_x, test_x, train_y, test_y = train_test_split(
        features, high, test_size=0.2, random_state=SEED)
    models = {
        "CART": DecisionTreeClassifier(random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=SEED),
        "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "SVM": make_pipeline(StandardScaler(), SVC(kernel="rbf", random_state=SEED)),
        "Neural network": MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=300, random_state=SEED),
        "Gaussian Naive Bayes": GaussianNB(),
    }
    scores = {}
    for name, model in models.items():
        model.fit(train_x, train_y)
        scores[name] = metrics(test_y, model.predict(test_x))
    return pd.DataFrame.from_dict(scores, orient="index").rename_axis("model")


def schedules(df, high):
    day = df["Day of Week"]
    h = df["Hour of Day"]
    weekday = day.isin(DAYS[:5])
    baseline = (h >= np.where(weekday, 5, 9)) & (h < 21)
    proposal = (h >= np.where(weekday, 6, 10)) & (h < np.select(
        [weekday, day == "Saturday"], [20, 21], default=17))
    scores = {"MTA study schedule": metrics(high, baseline),
              "Proposed schedule": metrics(high, proposal)}
    return pd.DataFrame.from_dict(scores, orient="index").rename_axis("schedule")


def hourly_rates(df, high):
    return (df.assign(high=high).pivot_table(index="Day of Week", columns="Hour of Day",
            values="high", aggfunc="mean", observed=True).reindex(DAYS))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, help="Rebuild intervals.csv from the March 2025 MTA CSV")
    args = parser.parse_args()
    if args.raw:
        df, high = prepare(aggregate(args.raw))
        DATA.parent.mkdir(exist_ok=True)
        df.to_csv(DATA, index=False)
    else:
        df, high = prepare(pd.read_csv(DATA, parse_dates=["Toll Week"]))
    RESULTS.mkdir(exist_ok=True)
    for name, table in [("models", benchmark(df, high)), ("schedules", schedules(df, high))]:
        table.to_csv(RESULTS / f"{name}.csv", float_format="%.6f")
        print(table.round(4).to_string())
    rates = hourly_rates(df, high)
    rates.to_csv(RESULTS / "hourly_rates.csv", float_format="%.6f")
    from plot import heatmap
    heatmap(rates, RESULTS / "traffic.png")


if __name__ == "__main__":
    main()
