"""
Tests for model.py: End-to-end run and basic Cross validation.
"""
import os
import unittest
import tempfile
import subprocess
import numpy as np
import pandas as pd
import model
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score
from sklearn.metrics import fbeta_score
from pathlib import Path

def check_training_csv() -> Path:
    """
    Find training csv in common locations and return the path.
    """
    lists = [
        Path("/data/training.csv"),
        Path("training.csv"),
    ]

    for i in lists:
        if i.exists():
            return i
    raise FileNotFoundError("Can't find training.csv at /data/training.csv or /training.csv")

def check_test_csv() -> Path:
    """
    Find test csv in common locations and return the path.
    """
    lists = [
        Path("/data/test.csv"),
        Path("test.csv"),
    ]

    for i in lists:
        if i.exists():
            return i
    raise FileNotFoundError("Can't find test.csv at /data/test.csv or /test.csv")

class TestModel(unittest.TestCase):
    def test_feature_table_size(self):
        train_path = check_training_csv()
        df = pd.read_csv(train_path)
        table = model.create_feature_table(df)
        self.assertIsInstance(table, pd.DataFrame)
        self.assertEqual(len(table), len(df))

    def test_model_output(self):
        train_path = check_training_csv()
        test_path = check_test_csv()

        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td)/"aki.csv"
            cmd = [
                "python3", "model.py",
                f"--train={train_path}",
                f"--input={test_path}",
                f"--output={out_path}",
            ]

            if os.name == "nt":
                cmd[0] = "python"

            result = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(
                result.returncode, 0, msg = f"model train failed.\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
            )

            self.assertTrue(out_path.exists(), "aki not created")
            result = pd.read_csv(out_path)
            self.assertIn("aki", result.columns, "no coloum aki found")
            self.assertEqual(len(result), len(pd.read_csv(test_path)), "length not match")
            value_set = set(result["aki"].astype(str).str.strip().str.lower().unique())
            self.assertTrue(value_set.issubset({"y", "n"}), f"Predictions have unexpected label{value_set}")

    def test_model_CV(self):
        train_path = check_training_csv()
        df = pd.read_csv(train_path)

        CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        acc_scores = []
        f3_scores = []
        lables = df["aki"].astype(str).str.strip().str.lower().map({"y": 1, "n":0})
        for t, v in CV.split(df, lables):
            train = df.iloc[t].copy()
            validation = df.iloc[v].copy()
            m = model.fit_train(train)
            table = model.create_feature_table(validation)
            predic = m.predict_proba(table)[:, 1]
            result = (predic >= 0.5).astype(int)
            acc_score = accuracy_score(lables.iloc[v], result)
            f3_score = fbeta_score(lables.iloc[v], result, beta=3, zero_division=0)
            acc_scores.append(acc_score)
            f3_scores.append(f3_score)
        
        acc_scores = np.array(acc_scores, dtype=float)
        f3_scores = np.array(f3_scores, dtype=float)
        self.assertTrue(np.isfinite(acc_scores).all(), "Contain value that is not finite")

        print(f"\n\nAccuracy per fold = {acc_scores.round(4).tolist()} \nmean = {acc_scores.mean():.4f}")
        print(f"F3 per fold = {f3_scores.round(4).tolist()} \nmean = {f3_scores.mean():.4f}\n")


if __name__ == "__main__":
    unittest.main()