import unittest

import numpy as np
import pandas as pd

from ml.features import build_supervised_frame
from ml.split import chronological_split
from ml.tests.synthetic_fixtures import make_synthetic_daily_series
from ml.train import predict, train_xgboost_baseline


def _make_low_noise_seasonal_series(n_days=150, seed=7):
    """A near-deterministic synthetic signal (much less noise than the
    shared realistic fixture) — used only to prove the trainer CAN learn
    a learnable pattern, not to make claims about real climate data.
    """
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2020-01-01", periods=n_days, freq="D")
    seasonal = 10 + 5 * np.sin(2 * np.pi * idx.dayofyear / 365.25)
    noise = rng.normal(0, 0.05, n_days)
    return pd.Series(seasonal + noise, index=idx, name="TEST_FIXTURE_low_noise")


class TestTrain(unittest.TestCase):
    def setUp(self):
        series = make_synthetic_daily_series(n_days=150)
        frame, self.feature_columns = build_supervised_frame(series, n_lags=5)
        self.train_df, self.val_df, self.test_df = chronological_split(frame, 0.7, 0.15)

    def test_train_and_predict_returns_finite_values_of_right_shape(self):
        booster = train_xgboost_baseline(
            self.train_df[self.feature_columns], self.train_df["target"], self.feature_columns,
            self.val_df[self.feature_columns], self.val_df["target"],
            num_boost_round=30,
        )
        preds = predict(booster, self.test_df[self.feature_columns], self.feature_columns)
        self.assertEqual(len(preds), len(self.test_df))
        self.assertTrue(all(p == p for p in preds))  # no NaNs

    def test_train_without_validation_set_still_works(self):
        booster = train_xgboost_baseline(
            self.train_df[self.feature_columns], self.train_df["target"], self.feature_columns,
            num_boost_round=10,
        )
        preds = predict(booster, self.test_df[self.feature_columns], self.feature_columns)
        self.assertEqual(len(preds), len(self.test_df))

    def test_model_beats_a_constant_predictor_on_a_learnable_low_noise_signal(self):
        # Uses a near-deterministic signal (not the shared noisy fixture)
        # to prove the trainer can actually learn a learnable pattern.
        # On the shared realistic fixture, noise can dominate a short
        # window enough that a constant predictor is competitive — that
        # is an honest property of noisy data, not something to assert
        # against here.
        series = _make_low_noise_seasonal_series(n_days=150)
        frame, feature_columns = build_supervised_frame(series, n_lags=5)
        train_df, val_df, test_df = chronological_split(frame, 0.7, 0.15)

        booster = train_xgboost_baseline(
            train_df[feature_columns], train_df["target"], feature_columns,
            val_df[feature_columns], val_df["target"],
            num_boost_round=50,
        )
        preds = predict(booster, test_df[feature_columns], feature_columns)
        y_test = test_df["target"].to_numpy()
        model_mae = sum(abs(p - t) for p, t in zip(preds, y_test)) / len(y_test)
        mean_pred = train_df["target"].mean()
        constant_mae = sum(abs(mean_pred - t) for t in y_test) / len(y_test)
        self.assertLess(model_mae, constant_mae)


if __name__ == "__main__":
    unittest.main()
