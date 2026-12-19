#!/usr/bin/env python3

import argparse
import numpy as np
import pandas as pd

from pathlib import Path
from typing import Tuple
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression

def suffix_num(col: str) -> int:
    try:
        return int(col.split("_")[-1])
    except Exception:
        # If suffix is missing/bad, sort this column to the end
        return 10**9
    
def creatinine_col(df: pd.DataFrame) -> Tuple[list, list]:
    """
    Return creatinine date/result columns sorted by numeric suffix.
    """
    date_columns = [c for c in df.columns if c.startswith("creatinine_date_")]
    result_columns = [c for c in df.columns if c.startswith("creatinine_result_")]
    date_columns =  sorted(date_columns, key=suffix_num)
    result_columns =  sorted(result_columns, key=suffix_num)
    return date_columns, result_columns

def create_feature_table(df: pd.DataFrame) -> pd.DataFrame:
    """
     Build a per-row feature table from age, sex and creatinine time-series measurement.
    """
    feature_table = pd.DataFrame(index=df.index)
    feature_table["age"] = pd.to_numeric(df.get("age"),errors="coerce")
    sex = df.get("sex")
    if sex is None:
        feature_table["male"] = np.nan
    else:
        s = sex.astype("string").str.strip().str.lower()
        feature_table["male"] = np.where(
            s.isna(), np.nan,
            np.where(
                s.str.startswith("m"), 1.0,
                np.where(s.str.startswith("f"), 0.0, np.nan)
            )
        )

    date_columns, result_columns = creatinine_col(df)
    if date_columns:
        clean_dates = df[date_columns].apply(pd.to_datetime, errors="coerce")
    else:
        clean_dates = None
    if result_columns:
        clean_results = df[result_columns].apply(pd.to_numeric, errors="coerce")
    else:
        clean_results = None

    n = len(df)
    features = {
        "creatinine_count": np.full(n, np.nan),
        "creatinine_first": np.full(n, np.nan),
        "creatinine_last": np.full(n, np.nan),
        "creatinine_min": np.full(n, np.nan),
        "creatinine_max": np.full(n, np.nan),
        "creatinine_mean": np.full(n, np.nan),
        "creatinine_std": np.full(n, np.nan),
        "creatinine_range": np.full(n, np.nan),
        "creatinine_first_last_difference": np.full(n, np.nan), 
        "creatinine_final_change": np.full(n, np.nan), 
        "creatinine_max_change": np.full(n, np.nan),
        "creatinine_span": np.full(n, np.nan),
        "creatinine_overall_change_rate": np.full(n, np.nan), 
        "creatinine_largest_jump": np.full(n, np.nan),          
    }

    if clean_dates is None or clean_results is None:
        for i, j in features.items():
            feature_table[i] = j
        return feature_table
    
    # For each patient keep only valid pairs and sort by time
    np_dates = clean_dates.to_numpy(dtype="datetime64[ns]")
    np_result = clean_results.to_numpy(dtype=float)

    for i in range(n):
        d = np_dates[i]
        r = np_result[i]
        filters = np.isfinite(r) & ~np.isnat(d)
        if not np.any(filters):
            continue
        d = d[filters]
        r = r[filters]
        order = np.argsort(d)
        d = d[order]
        r = r[order]

        features["creatinine_count"][i] = float(len(r))
        features["creatinine_first"][i] = float(r[0])
        features["creatinine_last"][i] = float(r[-1])
        features["creatinine_min"][i] = float(np.min(r))
        features["creatinine_max"][i] = float(np.max(r))
        features["creatinine_mean"][i] = float(np.mean(r))
        features["creatinine_range"][i] = float(np.max(r) - np.min(r))
        features["creatinine_first_last_difference"][i] = float(r[-1] - r[0])
        features["creatinine_span"][i] = float((d[-1] - d[0]) / np.timedelta64(1, "h"))
        if len(r) > 1:
            features["creatinine_std"][i] = float(np.std(r))
            dr = np.diff(r)
            dt = (np.diff(d) / np.timedelta64(1, "h")).astype(float)
            # Avoid division by zero when two measurements share the same timestamp
            dt = np.where(dt==0, np.nan, dt)
            gradient = dr/dt

            features["creatinine_final_change"][i] = float(dr[-1])
            features["creatinine_max_change"][i] = float(np.nanmax(np.abs(dr)))
            span = float((d[-1] - d[0]) / np.timedelta64(1, "h"))
            if span > 0:
                features["creatinine_overall_change_rate"][i] = float((r[-1] - r[0]) / span)
            features["creatinine_largest_jump"][i] = float(np.nanmax(np.abs(gradient)))
        else:
            features["creatinine_final_change"][i] = 0.0
            features["creatinine_std"][i] = 0.0
            features["creatinine_max_change"][i] = 0.0
            features["creatinine_overall_change_rate"][i] = 0.0
            features["creatinine_largest_jump"][i] = 0.0
    for i, j in features.items():
        feature_table[i] = j


    return feature_table

def fit_train(train_df: pd.DataFrame) -> Pipeline:
    target = train_df["aki"].astype(str).str.strip().str.lower().map({"y": 1, "n": 0})
    if target.isna().any():
        raise ValueError("Unexpected Label in Aki")
    f_table = create_feature_table(train_df)
    Logistic_Cla = LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        solver="lbfgs",
    )

    model = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", Logistic_Cla),
        ]
    )
    model.fit(f_table, target.to_numpy())
    return model

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="test.csv")
    parser.add_argument("--output", default="aki.csv")
    parser.add_argument("--train", default="/data/training.csv")
    flags = parser.parse_args()
    test_path = Path(flags.input)
    out_path = Path(flags.output)
    train_path = Path(flags.train)

    if not train_path.exists():
        print(f"Training file not found: {train_path}")
        return 1
    if not test_path.exists():
        print(f"Test file not found: {test_path}")
        return 1

    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    train.columns = train.columns.str.strip().str.lower()
    test.columns = test.columns.str.strip().str.lower()

    model = fit_train(train)
    test_table = create_feature_table(test)
    proba_y = model.predict_proba(test_table)[:, 1]
    predic = np.where(proba_y >= 0.5, "y", "n")
    pd.DataFrame({"aki": predic}).to_csv(out_path, index=False)


if __name__ == "__main__":
    main()