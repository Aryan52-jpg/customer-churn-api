# Customer Churn API

A customer churn model served as a real-time Flask API, plus a nightly batch job that scores every customer through that API and logs basic monitoring statistics.

Author: Aryan Gupta · Machine Learning (Oct 2026), Module 8 Assignment

## Project structure

```
customer-churn-api/
├── app/
│   ├── __init__.py        # empty file, makes 'app' a module
│   ├── main.py            # Flask application, run via python -m app.main
│   ├── model.pkl          # trained churn model (Random Forest)
│   ├── transformer.pkl    # preprocessing pipeline (ColumnTransformer)
│   └── utils.py           # helper functions: load artifacts, JSON -> DataFrame, predict, training
├── test_data/
│   ├── sample_input.json  # JSON input for the /predict endpoint
│   └── all_customers.csv  # CSV input for batch scoring
├── batch.py               # batch scoring script
├── requirements.txt       # Python dependencies
├── README.md              # this file
└── .gitignore
```

## Setup

```bash
cd customer-churn-api
python -m venv .venv && source .venv/bin/activate   # optional
pip install -r requirements.txt
```

## 1. Run the real-time API

```bash
python -m app.main
```

The server listens on `localhost:8000`. Send a customer to `POST /predict`:

```bash
curl -X POST http://localhost:8000/predict \
     -H "Content-Type: application/json" \
     --data @test_data/sample_input.json
```

Response:

```json
{"churn_prediction": "Yes", "churn_probability": 0.7521}
```

What happens inside `/predict`:

1. The `"customer"` JSON object becomes a single-row `pandas.DataFrame` with the training columns. Unknown keys (such as `customerID`) are ignored, and missing values are imputed.
2. `TotalCharges` is converted to a number, then the **same** fitted pipeline (`transformer.pkl`) is applied: mean imputation for numeric columns and one-hot encoding for categorical columns (unknown categories are ignored).
3. The transformed row goes to the model (`model.pkl`), which returns the churn probability. A probability of 0.5 or more is labelled `"Yes"`.

Invalid requests (non-JSON body, or no customer fields) get HTTP 400 with an error message. Unexpected errors get HTTP 500 and are logged to `logs/api_log.txt`. `GET /health` returns `{"status": "ok"}`.

## 2. Run the batch scoring job

With the API running, in a second terminal:

```bash
python batch.py --input test_data/all_customers.csv
```

The script sends each row as `{"customer": {...}}` to `http://localhost:8000/predict` and writes **`scored_customers.csv`**: the original columns plus `churn_probability`, `churn_prediction` and `status` (`ok` / `failed`). It logs the following to **`logs/batch_log.txt`** with Python's `logging` module, creating `logs/` if needed:

- total number of requests
- failed predictions (exceptions or non-200 responses), each with the customer ID and error
- average churn probability, plus the share of customers predicted to churn

Example log from the provided 100 customers:

```
INFO: Total requests: 100
INFO: Successful predictions: 100
INFO: Failed predictions: 0
INFO: Average churn probability: 0.3886
INFO: Customers predicted to churn: 37 (37.0%)
```

To run it nightly, schedule it with cron, for example at 02:00: `0 2 * * * cd /path/to/customer-churn-api && python batch.py --input data/active_customers.csv`.

## Model

- **Data:** `gold_churn_data.csv` (7,032 customers, 26.6% churn), prepared with the course preprocessing code: drop `customerID`, convert `TotalCharges` to numeric, map `Churn` Yes/No to 1/0, mean-impute numeric columns, and one-hot encode categorical columns.
- **Model:** `RandomForestClassifier(n_estimators=300, max_depth=10, min_samples_leaf=5, class_weight="balanced")`. I chose it over logistic regression and gradient boosting because it had the best 5-fold cross-validated ROC-AUC (0.847) and F1 (0.634).
- **Hold-out results (20% stratified test set):** accuracy 0.759, precision 0.532, recall 0.770, F1 0.630, ROC-AUC 0.835. The balanced class weights favour recall, because missing a churner costs more than an unnecessary retention offer.
- The deployed artifacts were refit on all 7,032 rows. To retrain them, run `python -m app.utils --train path/to/gold_churn_data.csv`.

## Maintenance plan

### 🧠 Retraining

I will retrain the model **every quarter** on the latest 24 months of customer data, and sooner when monitoring raises an alarm: recall on newly confirmed churners drops below 0.65, or a drift check fails two nights in a row. Labels arrive with a delay, because a customer only counts as churned or retained once their next billing cycle has passed, so each retraining waits until those outcomes are known. The process is: pull fresh data, run the same preprocessing, retrain with the same settings (`python -m app.utils --train ...`), and compare the new model with the current one on the same recent hold-out set. The new model replaces the old one only if its recall and ROC-AUC are at least as good and its precision has not dropped by more than 2 points. Otherwise the current model stays and the result is investigated.

### 📉 Drift detection

Every nightly batch run already logs the request count, failures and average churn probability. On top of that I will track:

- **Prediction drift:** the average probability and the share predicted "Yes". The current baselines are about 0.38 and 37%; a move of more than ±0.05 or ±8 points triggers a review.
- **Data drift:** a Population Stability Index for key inputs (tenure, MonthlyCharges, TotalCharges, Contract, InternetService, PaymentMethod) against the training data. A PSI above 0.2 counts as significant drift. Any never-seen category value also gets logged.
- **Model performance:** each month, compare predictions with real cancellations and track recall, precision and ROC-AUC.
- **Failures:** any failed request, or a missing nightly log, alerts the on-call engineer.

### 🗃 Versioning

The code, `model.pkl` and `transformer.pkl` are always versioned **together**, because a model is only valid with the exact pipeline it was trained with. Each release gets a semantic version tag in Git (for example, `v1.1.0` for a retrain and `v2.0.0` for a change in input features). The tag records the training data snapshot date, the library versions from `requirements.txt` and the hold-out metrics. Releases go through a pull request, and the batch log notes which version produced each scored file. Old versions stay tagged, so rolling back is a single checkout and restart. Library versions are pinned, because a pickle saved with one scikit-learn version may not load correctly with another.
