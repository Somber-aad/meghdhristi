"""Read-only Phase 4 analysis: predictions and feature importance for the
run just trained by `python -m ml.cli train rainfall`. Trains nothing;
loads the persisted artifact and the same test split it was evaluated on.
"""
import json

import numpy as np
import pandas as pd
import xgboost as xgb

from ml.dataset import load_variable_timeseries, timeseries_path
from ml.features import build_supervised_frame
from ml.split import chronological_split

RUN_ID = "20260817T172802364843Z"
RUN_DIR = f"data/processed/models/rainfall/{RUN_ID}"

meta = json.load(open(f"{RUN_DIR}/model.meta.json", encoding="utf-8"))
feature_columns = meta["feature_columns"]

series = load_variable_timeseries("rainfall", path=timeseries_path("rainfall"))
frame, cols = build_supervised_frame(series, n_lags=meta["n_lags"])
train_df, val_df, test_df = chronological_split(frame, 0.7, 0.15)

booster = xgb.Booster()
booster.load_model(f"{RUN_DIR}/model.json")

X_test = test_df[feature_columns]
y_test = test_df["target"]
dtest = xgb.DMatrix(X_test, feature_names=feature_columns)
y_pred = booster.predict(dtest)

persistence_pred = X_test["lag_1"].to_numpy()
y_true = y_test.to_numpy()

df = pd.DataFrame({
    "date": test_df.index,
    "actual": y_true,
    "xgb_pred": y_pred,
    "persistence_pred": persistence_pred,
})
df["xgb_abs_err"] = (df["xgb_pred"] - df["actual"]).abs()
df["persistence_abs_err"] = (df["persistence_pred"] - df["actual"]).abs()

WET = 0.1
dry_mask = df["actual"] < WET
wet_mask = ~dry_mask

print("=" * 70)
print(f"TEST WINDOW: {df['date'].min().date()} -> {df['date'].max().date()}  (n={len(df)})")
print("=" * 70)

print(f"\nDry days (actual < {WET}mm): n={dry_mask.sum()}")
print(f"  XGB mean abs err on dry days:         {df.loc[dry_mask,'xgb_abs_err'].mean():.4f}")
print(f"  Persistence mean abs err on dry days: {df.loc[dry_mask,'persistence_abs_err'].mean():.4f}")
print(f"  XGB mean predicted value on dry days: {df.loc[dry_mask,'xgb_pred'].mean():.4f} (0 = perfect)")
print(f"  XGB max predicted value on dry days:  {df.loc[dry_mask,'xgb_pred'].max():.4f}")

print(f"\nWet days (actual >= {WET}mm): n={wet_mask.sum()}")
print(f"  XGB mean abs err on wet days:         {df.loc[wet_mask,'xgb_abs_err'].mean():.4f}")
print(f"  Persistence mean abs err on wet days: {df.loc[wet_mask,'persistence_abs_err'].mean():.4f}")
print(f"  XGB mean predicted on wet days:       {df.loc[wet_mask,'xgb_pred'].mean():.4f}")
print(f"  Actual mean on wet days:              {df.loc[wet_mask,'actual'].mean():.4f}")

print("\nTop 10 largest actual-rainfall days in test window:")
top = df.nlargest(10, "actual")[["date", "actual", "xgb_pred", "persistence_pred"]]
for _, r in top.iterrows():
    print(f"  {r['date'].date()}  actual={r['actual']:8.2f}  xgb_pred={r['xgb_pred']:8.2f}  "
          f"persistence_pred={r['persistence_pred']:8.2f}  xgb_underestimate={'YES' if r['xgb_pred']<r['actual']*0.5 else 'no'}")

print(f"\nCorrelation(actual, xgb_pred): {np.corrcoef(df['actual'], df['xgb_pred'])[0,1]:.4f}")
print(f"Std dev of actual: {df['actual'].std():.4f}   Std dev of xgb_pred: {df['xgb_pred'].std():.4f}")
print(f"(a much smaller pred std than actual std indicates predictions collapsing toward the mean)")

print(f"\nDays where XGB predicted <1mm but actual was >20mm (missed events): "
      f"{((df['xgb_pred']<1) & (df['actual']>20)).sum()} / {wet_mask.sum()} wet days")

# ---- feature importance ----
print("\n" + "=" * 70)
print("FEATURE IMPORTANCE")
print("=" * 70)
for imp_type in ("weight", "gain", "cover"):
    scores = booster.get_score(importance_type=imp_type)
    ordered = sorted(scores.items(), key=lambda kv: -kv[1])
    print(f"\nBy {imp_type}:")
    for name, val in ordered:
        print(f"  {name:15s} {val:12.4f}")
