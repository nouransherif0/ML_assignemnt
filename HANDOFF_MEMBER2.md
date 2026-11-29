# Handoff from Member 2 to Member 3

## Files to copy to the team ZIP root
predict.py, model/cairogo_bundle.joblib, holdout_predictions.csv, results.json (Part 1 keys complete),
team_analysis.ipynb, segments.csv (Member 1). Also keep `cleaning.py` and `modeling.py` in the repo (the notebook imports them);
predict.py does NOT need them. Do not put pack_v11/, common/ or validation_predictions.csv in the ZIP.

## What predict.py does
raw request file -> zone-name fix -> est_fare unit fix (value > 1000 is divided by 100) -> features from the saved lookups -> HGB -> p_fail in [0,1].
`from predict import scoredf` gives p_fail for a DataFrame; the service already calls it through the command line.

## Numbers you need for the decision layer
- Holdout: 2,859 requests, mean p_fail 0.182, top-15% cutoff p = 0.4476. Capacity = floor(0.15 * n), budget = 3 EGP * n.
- validation_predictions.csv: 5,442 labelled requests (2026-08-04 -> 2026-08-25), p_fail from a model fitted on the earlier 80% only.
  Use it for calibration, the bootstrap interval for recall_at_15 (validation recall 0.607) and misses by zone type.
  Its failure rate is 0.230, the holdout period is closer to 0.19 (incentive programme), so expect the holdout probabilities to be lower.
- The final model was also fitted on recent_labelled, so there is no clean labelled data for it; use validation_predictions.csv for calibration claims.
- Pickup zone type for the group analysis: join pickup_zone (after the zone-name fix) with zones.csv zone_type.
