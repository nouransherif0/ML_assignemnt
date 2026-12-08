

## kenzi (Tasks 3,3b,5,6,8)

| Task | What was done | Where |
|---|---|---|
| 3 Compare models | Logistic, HistGradientBoosting (hgb), kNN fixed k (scaled and unscaled), MLPClassifier with early stopping (scaled and unscaled), same chronological 80/20 split. HGB beats logistic (AUC 0.943 vs 0.835), kNN uses scaling, NN is not deployed | `team_analysis.ipynb` section 3, `modeling.py`, `results.json` -> validation, knn_scaling, nn_scaling, nn_decision |
| 3b Rank holdout | Final HGB trained on trips + recent_labelled (recent rows weighted 6, `post_period` flag), scored every holdout request | `holdout_predictions.csv`, `model/cairogo_bundle.joblib`, `results.json` -> self_reported_holdout_recall |
| 5 Local-k | From-scratch Local-k (grid of k, leave-one-out error on the local neighbourhood, consensus label, 3 nearest), 5 forward-in-time resamples, claim = worse | `modeling.py`, notebook section 5, `results.json` -> local_k |
| 6 Recent period | Cause: est_fare changed unit (x100) on 2026-08-26. Recall at top 15% on recent_labelled 0.153 before, 0.649 after the repair | notebook section 6, `results.json` -> investigation |
| 8 predict.py | Standalone script with the zone and unit repairs inside, handles new customers/drivers, missing values and unseen categories | `predict.py`, notebook section 6b |

Final model: HistGradientBoostingClassifier (learning rate 0.05, 15 leaves, min 80 samples per leaf, 300 iterations) on request-time features plus driver, customer and zone lookups. No post-request column is used.

Run: `python predict.py --input in.csv --output out.csv`. Needs numpy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0, scipy 1.17.0, joblib 1.5.3 (the model file was saved with these versions).

Handoff files for Member 3: `predict.py`, `model/`, `holdout_predictions.csv`, `validation_predictions.csv` (trip_id, p_fail, request_failed from a model fitted on the 80% train part only), `results.json` with all Part 1 keys, `modeling.py`, `cleaning.py`.

## Hanin (Decision Policy, API and Dashboard)

| Task | What was done | Where |
|---|---|---|
| Decision Policy | Implemented the decision policy with action costs, effectiveness, eligibility rules, capacity and budget limits | `policy.py`, `DECISION_RULES.json` |
| Policy Evaluation | Evaluated the policy and generated decisions and summary results | `policy.py`, `validation_decisions_segment_informed.csv`, `results.json` |
| API Service | Built a FastAPI service with health, prediction and decision endpoints, with Docker support | `service/app.py`, `service/Dockerfile`, `service/requirements.txt` |
| Dashboard | Created a dashboard showing model comparison, prioritized requests, budget, capacity, simulated benefit and customer groups | `dashboard/app.py`, `summary.json`, `dashboard.png` |

## Repository
https://github.com/nouransherif0/ML_assignemnt

## Final Policy

The policy selects actions for high-risk requests while respecting a 15% capacity limit and a budget of 3 EGP per request.

| Action | Cost (EGP) | Effectiveness |
|---|---:|---:|
| NO_ACTION | 0 | 0 |
| CONTACT_CUSTOMER | 5 | 0.15 |
| REASSIGN_DRIVER | 15 | 0.35 |
| OFFER_INCENTIVE | 30 | 0.55 |

REASSIGN_DRIVER is eligible only when the estimated ETA is available and greater than 5 minutes. Requests are ranked by score in descending order, with trip_id used to break ties.
