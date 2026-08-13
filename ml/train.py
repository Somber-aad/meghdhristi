"""XGBoost baseline trainer.

Uses xgboost's native Booster API (`xgb.DMatrix` / `xgb.train`), not the
scikit-learn wrapper — scikit-learn is not an approved project
dependency (see docs/ARCHITECTURE.md's technology table, which lists
Pandas/NumPy/Xarray/XGBoost only) and the native API is sufficient for a
single regression target with early stopping.
"""
import xgboost as xgb

DEFAULT_PARAMS = {
    "max_depth": 4,
    "eta": 0.05,
    "objective": "reg:squarederror",
    "eval_metric": "rmse",
    "seed": 42,
}
DEFAULT_NUM_BOOST_ROUND = 200
DEFAULT_EARLY_STOPPING_ROUNDS = 20


def train_xgboost_baseline(
    X_train, y_train, feature_columns,
    X_val=None, y_val=None, params: dict = None,
    num_boost_round: int = DEFAULT_NUM_BOOST_ROUND,
    early_stopping_rounds: int = DEFAULT_EARLY_STOPPING_ROUNDS,
) -> xgb.Booster:
    p = dict(DEFAULT_PARAMS)
    if params:
        p.update(params)

    dtrain = xgb.DMatrix(X_train, label=y_train, feature_names=list(feature_columns))
    train_kwargs = {}
    evals = [(dtrain, "train")]

    if X_val is not None and y_val is not None and len(X_val) > 0:
        dval = xgb.DMatrix(X_val, label=y_val, feature_names=list(feature_columns))
        evals.append((dval, "val"))
        train_kwargs["early_stopping_rounds"] = early_stopping_rounds

    return xgb.train(
        p, dtrain, num_boost_round=num_boost_round,
        evals=evals, verbose_eval=False, **train_kwargs,
    )


def predict(booster: xgb.Booster, X, feature_columns) -> "np.ndarray":
    return booster.predict(xgb.DMatrix(X, feature_names=list(feature_columns)))
