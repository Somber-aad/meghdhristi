"""Regression evaluation — plain MAE/RMSE plus a naive-persistence
comparison, so results are reported honestly (a model that can't beat
"tomorrow = today" isn't demonstrating skill) rather than in isolation.

Aggregate MAE/RMSE alone proved insufficient for rainfall: Experiments 1
and 2 were both beaten by persistence on MAE, and the single number gave
no clue why. Segmenting the same errors by rainfall regime, and scoring
rainfall OCCURRENCE separately from rainfall AMOUNT, located the cause
immediately (both models emitted rain on 100% of test days — 77 of 110
of which were dry). Those two views live here so any experiment can be
judged the same way.
"""
import numpy as np

from ml.rainfall_profile import WET_DAY_THRESHOLD_MM

# "Heavy" for segmentation purposes. NOT IMD's official heavy-rainfall
# class (64.5mm/day): in the 110-day test window only ONE day clears
# 64.5mm, which cannot support a metric. 10mm is chosen as the smallest
# threshold that still isolates the high-amount tail with a reportable
# sample (13 days), and the segment's `n` is always reported alongside
# its metrics so a thin sample is visible rather than implied.
HEAVY_RAIN_THRESHOLD_MM = 10.0


def regression_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype="float64")
    y_pred = np.asarray(y_pred, dtype="float64")
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")

    errors = y_pred - y_true
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    return {"mae": round(mae, 4), "rmse": round(rmse, 4), "n": int(y_true.size)}


def naive_persistence_metrics(last_known_values, y_true) -> dict:
    """Metrics for the naive forecast: predict t as equal to t-1 (i.e.
    using the `lag_1` feature directly as the prediction). Always
    computed alongside the trained model's metrics for context.
    """
    return regression_metrics(y_true, last_known_values)


def segmented_regression_metrics(y_true, y_pred, wet_threshold: float = WET_DAY_THRESHOLD_MM,
                                 heavy_threshold: float = HEAVY_RAIN_THRESHOLD_MM) -> dict:
    """The same MAE/RMSE, broken out by the ACTUAL rainfall regime.

    Segments are defined by `y_true`, never by `y_pred` — a segment must
    describe what really happened, otherwise a model could flatter itself
    by relabelling its own errors. Each segment additionally reports
    `bias` (mean signed error, positive = over-prediction), which is what
    separates "noisy" from "systematically wrong": an unbiased segment
    with high MAE is a precision problem, a strongly biased one is a
    calibration problem.

    Segments partition the test set: dry, wet-moderate, and heavy — so
    their `n` sums to the total and no observation is double-counted.
    """
    y_true = np.asarray(y_true, dtype="float64")
    y_pred = np.asarray(y_pred, dtype="float64")
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")

    wet = y_true > wet_threshold
    heavy = y_true >= heavy_threshold
    segments = {
        "all": np.ones(y_true.shape, dtype=bool),
        "dry": ~wet,
        "wet": wet,
        "wet_moderate": wet & ~heavy,
        "heavy": heavy,
    }

    report = {}
    for name, mask in segments.items():
        n = int(mask.sum())
        if n == 0:
            report[name] = {"n": 0, "note": "no observations in this segment"}
            continue
        errors = y_pred[mask] - y_true[mask]
        report[name] = {
            "n": n,
            "mae": round(float(np.mean(np.abs(errors))), 4),
            "rmse": round(float(np.sqrt(np.mean(errors ** 2))), 4),
            "bias": round(float(np.mean(errors)), 4),
            "mean_actual_mm": round(float(np.mean(y_true[mask])), 4),
            "mean_predicted_mm": round(float(np.mean(y_pred[mask])), 4),
        }

    total_abs = float(np.sum(np.abs(y_pred - y_true)))
    report["mae_contribution_share"] = {
        name: (round(float(np.sum(np.abs(y_pred[segments[name]] - y_true[segments[name]])) / total_abs), 4)
               if total_abs > 0 else None)
        for name in ("dry", "wet_moderate", "heavy")
    }
    report["thresholds"] = {"wet_mm": wet_threshold, "heavy_mm": heavy_threshold}
    report["segment_definition"] = (
        "segments are defined by the ACTUAL value: dry = y<=wet_mm, wet = y>wet_mm, "
        "heavy = y>=heavy_mm, wet_moderate = wet and not heavy. dry/wet_moderate/heavy "
        "partition the set; 'wet' is their union minus dry, reported for convenience."
    )
    return report


def occurrence_metrics(y_true, y_pred, wet_threshold: float = WET_DAY_THRESHOLD_MM) -> dict:
    """Scores rainfall OCCURRENCE (did it rain at all?) from continuous
    predictions, by thresholding both sides at `wet_threshold`.

    Applicable to any rainfall forecast, not just a classifier — that is
    the point: a plain regressor still makes an implicit yes/no call
    every day, and this makes it visible. Reports the standard
    meteorological verification triple:

      POD (probability of detection) = TP/(TP+FN) — of the days it rained,
          how many were caught. Blind to false alarms.
      FAR (false alarm ratio)        = FP/(TP+FP) — of the days rain was
          forecast, how many stayed dry.
      CSI (critical success index)   = TP/(TP+FP+FN) — the combined score,
          ignoring correct dry forecasts, which dominate by count and
          would otherwise make everything look good.

    A model that predicts rain every single day scores a perfect POD of
    1.0 while being useless; CSI and FAR are what expose that.
    """
    y_true = np.asarray(y_true, dtype="float64")
    y_pred = np.asarray(y_pred, dtype="float64")
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")

    actual_wet = y_true > wet_threshold
    predicted_wet = y_pred > wet_threshold

    tp = int(np.sum(predicted_wet & actual_wet))
    fp = int(np.sum(predicted_wet & ~actual_wet))
    fn = int(np.sum(~predicted_wet & actual_wet))
    tn = int(np.sum(~predicted_wet & ~actual_wet))

    def ratio(numerator, denominator):
        return round(float(numerator / denominator), 4) if denominator else None

    return {
        "n": int(y_true.size),
        "wet_threshold_mm": wet_threshold,
        "true_positives": tp, "false_positives": fp,
        "false_negatives": fn, "true_negatives": tn,
        "n_actual_wet": tp + fn, "n_actual_dry": fp + tn,
        "n_predicted_wet": tp + fp, "n_predicted_dry": fn + tn,
        "accuracy": ratio(tp + tn, y_true.size),
        "pod": ratio(tp, tp + fn),
        "far": ratio(fp, tp + fp),
        "csi": ratio(tp, tp + fp + fn),
        "frequency_bias": ratio(tp + fp, tp + fn),
    }
