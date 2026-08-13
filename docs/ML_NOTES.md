# ML Notes

Lightweight record of ML direction. No models are implemented yet.

- **Baseline model:** XGBoost, trained on historical rainfall/flood data
  for Greater Mumbai.
- **Advanced models:** architecture (e.g. ConvLSTM, TFT, CNN-based) will
  be evaluated in Phase 5, after baseline results exist — not chosen now.
- **Training vs. inference:** kept as separate stages/processes; inference
  must not depend on a live training pipeline.
- **Training data:** initial models train on historical data only (no
  live/continuous data feed in the MVP).
- **Retraining:** periodic automatic retraining (e.g. every six months) is
  a future feature, not implemented in the MVP.
