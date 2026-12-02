import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.hms_project_202212004 import TARGET_COLUMN, run_linear_regression


class RatingEvaluationTests(unittest.TestCase):
    def setUp(self):
        scores = np.linspace(2, 9, 21)
        self.movies = pd.DataFrame({
            "movie_id": range(21),
            "runtime_min": np.arange(21) + 90,
            "netizen_score": scores,
            TARGET_COLUMN: scores,
        })

    def test_holdout_ratings_do_not_change_predictions(self):
        original = run_linear_regression(self.movies)
        changed = self.movies.copy()
        changed.loc[original["test_indices"], TARGET_COLUMN] += 100
        again = run_linear_regression(changed)
        self.assertNotIn(TARGET_COLUMN, original["features"])
        self.assertEqual((original["train_count"], original["test_count"]), (16, 5))
        np.testing.assert_allclose(original["y_pred"], again["y_pred"])
        self.assertGreater(again["mse"], original["mse"])

    def test_missing_labels_and_duplicate_movies_do_not_count(self):
        movies = self.movies.copy()
        movies.loc[0, TARGET_COLUMN] = np.nan
        movies = pd.concat([movies, movies.iloc[[1]]], ignore_index=True)
        result = run_linear_regression(movies)
        self.assertEqual(result["train_count"] + result["test_count"], 20)
        self.assertNotIn(0, result["test_indices"])

    def test_constant_inputs_not_rescued_by_target(self):
        self.movies["runtime_min"] = 90
        self.movies["netizen_score"] = 0
        self.assertIsNotNone(run_linear_regression(self.movies)["skipped"])


if __name__ == "__main__":
    unittest.main()
