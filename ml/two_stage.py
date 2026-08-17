"""Two-stage rainfall formulation (Experiment 3): occurrence, then amount.

WHY THIS, AND WHY ONLY THIS
---------------------------
Experiments 1 and 2 were both beaten by naive persistence on MAE. The
segmented diagnosis (`ml/evaluate.py`'s occurrence + segment metrics,
reproducible via `python -m ml.cli compare-experiments`) showed the
reason is not amount error but OCCURRENCE:

    Exp 1 test window: TP=33 FP=77 FN=0 TN=0  -> POD 1.000, FAR 0.700, CSI 0.300
    Exp 2 test window: TP=33 FP=77 FN=0 TN=0  -> POD 1.000, FAR 0.700, CSI 0.300
    persistence:       TP=28 FP= 6 FN=5 TN=71 -> POD 0.848, FAR 0.176, CSI 0.718

Both regressors predicted measurable rain on 110 of 110 test days, 77 of
which were dry — they never produced a single dry forecast (TN=0). A
squared-error regressor on a zero-inflated target learns a conditional
mean, which is positive almost everywhere; it cannot express "no rain."
That single defect is enough to account for losing to persistence: the
dry-day error alone contributes 0.778mm of Experiment 1's 4.3351 MAE,
larger than its entire 0.4719 deficit to persistence.

So the change under test is the FORMULATION, not the model, the
features, or the data:

    Stage 1  P(rain at T+1 > threshold)   xgboost binary:logistic
    Stage 2  E[rainfall at T+1 | it rains] xgboost reg:squarederror,
             trained on TRAIN-split wet days only
    Combine  P(wet) <= 0.5 -> exactly 0.0mm, else stage-2 amount

Stage 2 deliberately reuses EXPERIMENT 1's feature set (rainfall lags +
calendar), not Experiment 2's: adding MaxT/humidity lags measurably hurt
(MAE 4.3351 -> 4.8090, RMSE 10.2868 -> 12.9822). Keeping Experiment 1's
features means exactly one thing differs from Experiment 1, so any
change is attributable to the formulation alone.

No hyperparameters were tuned. The 0.5 decision threshold is the
standard probability boundary, fixed a priori — not selected against the
test set, and not searched at all.

TIMING CONTRACT
---------------
Identical to `ml/features.py`, which builds the frame: a row is indexed
by the forecast date, features are lags k>=1 of rainfall plus calendar
features of the forecast date. This module adds ONE derived column:

    occurrence_target = 1 if target > wet_threshold else 0

which is a function of the target alone, so it introduces no new
information and cannot leak. The wet-day subsetting used to fit stage 2
reads TRAINING targets only; at prediction time the gate uses the
PREDICTED probability and never touches the actual label.
"""
import numpy as np
import pandas as pd

from ml.rainfall_profile import WET_DAY_THRESHOLD_MM

OCCURRENCE_TARGET = "occurrence_target"

# Standard probability decision boundary, fixed in advance. Kept as a
# named constant so it is inspectable and recorded in run metadata, NOT
# so it can be swept — sweeping it against the test window would be
# tuning on the test set.
DECISION_THRESHOLD = 0.5

# Stage-1 params: Experiment 1's tree geometry and learning rate exactly
# (ml/train.py DEFAULT_PARAMS), with only the objective/metric changed
# from regression to binary classification. Nothing is tuned.
STAGE1_PARAMS = {"objective": "binary:logistic", "eval_metric": "logloss"}

# Below this many wet days a stage-2 amount model would be fit on almost
# nothing and its "improvement" would be noise. Same spirit as
# ml.rainfall_profile.MIN_WET_DAYS_TRAIN, applied to the rows stage 2
# actually sees.
MIN_STAGE2_TRAINING_ROWS = 60


def add_occurrence_target(frame: pd.DataFrame, wet_threshold: float = WET_DAY_THRESHOLD_MM) -> pd.DataFrame:
    """Adds the binary occurrence label derived from the existing target.

    Returns a copy — the supervised frame produced by
    `ml.features.build_supervised_frame` is shared with Experiment 1's
    code path and must not be mutated in place.
    """
    if "target" not in frame.columns:
        raise ValueError("frame must contain a 'target' column")

    out = frame.copy()
    out[OCCURRENCE_TARGET] = (out["target"] > wet_threshold).astype("int64")
    return out


def wet_rows(frame: pd.DataFrame, wet_threshold: float = WET_DAY_THRESHOLD_MM) -> pd.DataFrame:
    """The rows stage 2 is fit on: days that actually rained.

    Selection is by the row's OWN target, which is legitimate only
    because this is applied to the training and validation splits — it is
    label-conditional selection of training data, not a feature. Applying
    it to the test split would be scoring a model on cases hand-picked by
    the answer, which the pipeline never does.
    """
    return frame[frame["target"] > wet_threshold]


def combine_stages(wet_probability, amount, decision_threshold: float = DECISION_THRESHOLD) -> np.ndarray:
    """The two-stage prediction rule.

    Where stage 1 says dry, the forecast is EXACTLY 0.0mm — the thing a
    plain squared-error regressor structurally cannot say. Where it says
    wet, the forecast is stage 2's amount, clipped at 0 (a conditional
    amount model has no business emitting negative rainfall; without the
    clip a slightly negative amount would also silently flip a "wet"
    forecast back to a dry one under any downstream threshold test).
    """
    wet_probability = np.asarray(wet_probability, dtype="float64")
    amount = np.asarray(amount, dtype="float64")
    if wet_probability.shape != amount.shape:
        raise ValueError("wet_probability and amount must have the same shape")
    if not (0.0 < decision_threshold < 1.0):
        raise ValueError("decision_threshold must be in (0, 1)")

    return np.where(wet_probability > decision_threshold, np.maximum(amount, 0.0), 0.0)


# ---------------------------------------------------------------------------
# Experiment 6 — Stage 2 target transformation
# ---------------------------------------------------------------------------
# WHY LOG1P
# ---------
# The rainfall amount distribution is strongly right-skewed: most wet days
# carry 0.1–10 mm, but a handful exceed 100 mm (the 2005 event reached
# 553 mm). A squared-error loss function weighs those extremes quadratically,
# so Stage 2 expends most of its capacity reducing error on rare heavy events
# while leaving moderate rain poorly calibrated.
#
# log1p(x) = log(1 + x) compresses the tail without introducing the
# numerical problems of log(x) at x=0 (log1p(0) = 0, which is safe).
# The inverse expm1(y) = exp(y) - 1 recovers exact mm values.
#
# This transformation is applied ONLY to the Stage 2 training TARGET —
# never to features (which are already in mm and carry information about
# regime, not about scale). Stage 1 is completely unaffected.
#
# The back-transformation is applied before combine_stages(), so the
# final forecast is still in mm. The non-negative clip in combine_stages
# then behaves identically to all previous experiments.

def log1p_transform(amounts) -> np.ndarray:
    """log(1 + amount) — Stage 2 target transformation (mm → log-mm).

    Numerically safe at zero: log1p(0) = 0.  Applied only to the Stage 2
    training TARGET and validation TARGET for early stopping.  Never applied
    to features or to Stage 1 targets.

    Args:
        amounts: array-like of non-negative rainfall amounts in mm.

    Returns:
        np.ndarray of the same shape, in log-mm units.
    """
    amounts = np.asarray(amounts, dtype="float64")
    if np.any(amounts < 0):
        raise ValueError(
            "log1p_transform requires non-negative inputs; rainfall amounts "
            f"cannot be negative (min received: {amounts.min():.4f})"
        )
    return np.log1p(amounts)


def expm1_inverse(log_amounts) -> np.ndarray:
    """exp(x) - 1 — exact inverse of log1p_transform (log-mm → mm).

    Recovers rainfall amounts in mm from Stage 2's log-space predictions.
    Applied AFTER Stage 2 predicts and BEFORE combine_stages(), so the
    combined forecast is always in mm — identical unit to all other experiments.

    Args:
        log_amounts: array-like of Stage 2 raw predictions in log-mm units.

    Returns:
        np.ndarray of the same shape, in mm.  Values below zero (possible
        if Stage 2 predicts a log-amount < 0) are NOT clipped here; clipping
        is combine_stages()'s responsibility, matching all other experiments.
    """
    return np.expm1(np.asarray(log_amounts, dtype="float64"))

