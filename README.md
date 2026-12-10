# CairoGo - Team 20236111

Repository: https://github.com/nouransherif0/ML_assignemnt

## Team Members & Tasks

### Nouran (Data Foundation & Audit)

- Setup & `cleaning.py`: set up private repo, `results.json` from template, zone-name mapping, `est_fare` unit fix, and leak-free feature list (`team_analysis.ipynb` sections 1-2)
- Task 1a-1d (Data Audit): join loss (`Heliopolis`, `Mohandessin`), `est_fare` unit shift (`2026-08-26`), post-request leakage removal, and `zone_type` confounding (`team_analysis.ipynb` section 1, `results.json`)
- Task 2 (Missingness): missingness share and failure-rate difference for `weather` and `rating_avg` (`informative`)
- Task 4 (Segments): scaled K-means (`k = 4`) customer clustering, silhouette, stability ARI, and cluster interpretations (`segments.csv`, `results.json`)
- Task 7 (Reviews): `MultinomialNB` and `LinearSVC` with TF-IDF on `reviews_labelled.csv` and 5 disagreements (`team_analysis.ipynb` section 7, `results.json`)

### kenzi (Modelling & Prediction)

- Task 3 (Compare models): Logistic, HistGradientBoosting (`hgb`), kNN (scaled and unscaled), MLPClassifier with early stopping (scaled and unscaled) on the same chronological 80/20 split. HGB beats logistic (AUC 0.943 vs 0.835), kNN uses scaling, NN is not deployed (`team_analysis.ipynb` section 3, `modeling.py`, `results.json`)
- Task 3b (Rank holdout): Final HGB trained on trips + recent_labelled (recent rows weighted 6, `post_period` flag), scored every holdout request (`holdout_predictions.csv`, `model/cairogo_bundle.joblib`, `results.json`)
- Task 5 (Local-k): From-scratch Local-k (grid of k, LOO error on local neighbourhood, consensus label, 3 nearest), 5 forward-in-time resamples, claim = worse (`modeling.py`, `team_analysis.ipynb` section 5, `results.json`)
- Task 6 (Recent period): `est_fare` changed unit (x100) on 2026-08-26; recall@15% on recent_labelled improved from 0.1603 to 0.6504 after repair (`team_analysis.ipynb` section 6, `results.json`)
- Task 8 (`predict.py`): Standalone script with zone and unit repairs, handles new customers/drivers, missing values, and unseen categories (`predict.py`, `team_analysis.ipynb` section 6b)

### Hanin (Decisions, API & Dashboard)

- Part 2 (Decision Policy): Implemented `policy.py` using `DECISION_RULES.json`, generated `decisions.csv` and `customer_history.csv`, evaluated holdout baselines, segment test, calibration, and group miss rates (`team_analysis.ipynb` section 8, `results.json`)
- Part 3 (API Service): FastAPI service with `/health`, `/predict`, and `/decide` endpoints plus Dockerfile (`service/app.py`, `service/Dockerfile`, `service/requirements.txt`)
- Part 3 (Dashboard): Streamlit dashboard showing model comparison, prioritized requests, budget/capacity, simulated benefit, and customer groups (`dashboard/app.py`, `dashboard/summary.json`, `dashboard/dashboard.png`)

## Final Model & Policy

Final model: HistGradientBoostingClassifier (learning rate 0.05, 15 leaves, min 80 samples per leaf, 300 iterations) on request-time features plus driver, customer and zone lookups. No post-request column is used.
Run: `python predict.py --input in.csv --output out.csv` (uses numpy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0, scipy 1.17.0, joblib 1.5.3).

The decision policy selects actions for high-risk requests within a 15% capacity limit and a budget of 3 EGP per request:

- `NO_ACTION`: cost 0 EGP, effectiveness 0
- `CONTACT_CUSTOMER`: cost 5 EGP, effectiveness 0.15
- `REASSIGN_DRIVER`: cost 15 EGP, effectiveness 0.35 (eligible only when `eta_estimate_min` is known and > 5)
- `OFFER_INCENTIVE`: cost 30 EGP, effectiveness 0.55

Requests are ranked by score descending, with `trip_id` ascending to break ties.
