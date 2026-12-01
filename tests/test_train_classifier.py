"""Testes de train_classifier.py."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

import train_classifier as tc
from csv_classifier.description_normalizer import normalize_description

DATA = ROOT / "datasets" / "training" / "transactions_labeled.csv"


class SelectThresholdTests(unittest.TestCase):
    def test_select_threshold_picks_lowest_meeting_target(self):
        classes = np.array(["A", "B"])
        proba = np.array([
            [0.55, 0.00],  # errado (real B)
            [0.55, 0.00],  # errado (real B)
            [0.70, 0.10],
            [0.10, 0.80],
        ])
        # margem padrão (0.10) satisfeita em todas as linhas: top1 - top2 >= 0.10
        y = np.array(["B", "B", "A", "B"])
        t, table = tc.select_threshold(proba, y, classes)
        self.assertEqual(list(table.columns), ["threshold", "coverage", "precision"])
        self.assertAlmostEqual(table.loc[table.threshold.round(2) == 0.30, "precision"].iloc[0], 0.5)
        self.assertAlmostEqual(t, 0.60)
        self.assertAlmostEqual(table.loc[table.threshold.round(2) == 0.60, "precision"].iloc[0], 1.0)

    def test_select_threshold_respects_margin(self):
        classes = np.array(["A", "B"])
        proba = np.array([[0.55, 0.50]])
        y = np.array(["A"])
        _, table = tc.select_threshold(proba, y, classes)
        self.assertTrue((table["coverage"] == 0).all())


class GroupedCvTests(unittest.TestCase):
    def test_grouped_cv_no_overlap(self):
        df = pd.read_csv(DATA, sep=";", encoding="utf-8-sig")
        # >=5 linhas por classe: evita o aviso "least populated class" do sklearn
        df = df.groupby("categoria").head(25).reset_index(drop=True)
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
        for tr, te in tc.grouped_splits(df, df["estabelecimento"], splitter):
            self.assertFalse(set(df.iloc[tr]["estabelecimento"]) & set(df.iloc[te]["estabelecimento"]))


class ModelTests(unittest.TestCase):
    def test_vectorizers_keep_rare_terms(self):
        # min_df=1: comerciantes que aparecem uma vez ainda geram features
        features = tc.build_model().named_steps["features"]
        for name, vec in features.transformer_list:
            with self.subTest(vectorizer=name):
                self.assertEqual(vec.min_df, 1)

    def test_model_accepts_raw_and_normalized(self):
        df = pd.read_csv(DATA, sep=";", encoding="utf-8-sig").sample(300, random_state=1)
        model = tc.build_model()
        model.fit(df["descricao"], df["categoria"])
        raw = "Compra no débito - DROGARIA X"
        a = model.predict_proba([raw])
        b = model.predict_proba([normalize_description(raw)])
        np.testing.assert_allclose(a, b)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.joblib"
            joblib.dump(model, path)
            np.testing.assert_allclose(joblib.load(path).predict_proba([raw]), a)
            code = (
                "import sys, joblib\n"
                f"sys.path.insert(0, {str(ROOT / 'src')!r})\n"
                f"m = joblib.load({str(path)!r})\n"
                f"print(m.predict_proba([{raw!r}]).shape)\n"
            )
            r = subprocess.run([sys.executable, "-c", code], cwd=tmp,
                               capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)


if __name__ == "__main__":
    unittest.main()
