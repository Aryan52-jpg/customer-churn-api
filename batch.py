"""Nightly batch scoring: send every customer to the /predict API and save the scores.

Usage (with the API running via `python -m app.main`):
    python batch.py --input test_data/all_customers.csv

Outputs:
    scored_customers.csv   one row per customer with churn_probability and churn_prediction
    logs/batch_log.txt     total requests, failures and average churn probability
"""
import argparse
import json
import logging
import math
import os
import time

import pandas as pd
import requests

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(PROJECT_ROOT, "logs")
DEFAULT_URL = "http://localhost:8000/predict"


def setup_logging():
    os.makedirs(LOG_DIR, exist_ok=True)
    logger = logging.getLogger("batch")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s %(levelname)s: %(message)s")
    file_handler = logging.FileHandler(os.path.join(LOG_DIR, "batch_log.txt"))
    file_handler.setFormatter(formatter)
    console = logging.StreamHandler()
    console.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(console)
    return logger


def to_json_value(value):
    """Convert pandas/numpy values to plain JSON values (NaN -> None)."""
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    if hasattr(value, "item"):  # numpy scalar
        value = value.item()
        if isinstance(value, float) and math.isnan(value):
            return None
    return value


def wait_for_api(url, logger, max_wait=60.0):
    """Wait until the API answers (it can take a few seconds to load the model)."""
    health_url = url.rsplit("/", 1)[0] + "/health"
    deadline = time.time() + max_wait
    while time.time() < deadline:
        try:
            if requests.get(health_url, timeout=2).status_code == 200:
                return True
        except requests.RequestException:
            pass
        time.sleep(1)
    logger.warning("API at %s did not answer within %.0f s; trying anyway", health_url, max_wait)
    return False


def post_with_retry(session, url, payload, timeout, retries=1):
    """POST once, retrying a connection error once before giving up."""
    for attempt in range(retries + 1):
        try:
            return session.post(url, json=payload, timeout=timeout)
        except requests.ConnectionError:
            if attempt == retries:
                raise
            time.sleep(1)


def score_customers(input_path, output_path, url, timeout, logger):
    df = pd.read_csv(input_path)
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])  # saved index column
    logger.info("Batch run started: %d customers from %s -> %s", len(df), input_path, url)

    wait_for_api(url, logger)
    session = requests.Session()
    probabilities, predictions, statuses = [], [], []
    failures = 0
    start = time.time()

    for i, row in df.iterrows():
        customer = {col: to_json_value(val) for col, val in row.items() if col != "Churn"}
        customer_id = customer.get("customerID", i)
        try:
            response = post_with_retry(session, url, {"customer": customer}, timeout)
            if response.status_code != 200:
                raise RuntimeError(f"HTTP {response.status_code}: {response.text[:200]}")
            body = response.json()
            probabilities.append(float(body["churn_probability"]))
            predictions.append(body["churn_prediction"])
            statuses.append("ok")
        except Exception as exc:
            failures += 1
            probabilities.append(None)
            predictions.append(None)
            statuses.append("failed")
            logger.error("Prediction failed for customer %s: %s", customer_id, exc)

    scored = df.copy()
    scored["churn_probability"] = probabilities
    scored["churn_prediction"] = predictions
    scored["status"] = statuses
    scored.to_csv(output_path, index=False)

    total = len(df)
    ok_probs = [p for p in probabilities if p is not None]
    avg_prob = sum(ok_probs) / len(ok_probs) if ok_probs else float("nan")
    flagged = sum(1 for p in predictions if p == "Yes")

    logger.info("Total requests: %d", total)
    logger.info("Successful predictions: %d", total - failures)
    logger.info("Failed predictions: %d", failures)
    logger.info("Average churn probability: %.4f", avg_prob)
    logger.info("Customers predicted to churn: %d (%.1f%%)", flagged, 100.0 * flagged / total if total else 0.0)
    logger.info("Batch run finished in %.1f s; results written to %s", time.time() - start, output_path)
    return {"total_requests": total, "failures": failures, "average_probability": avg_prob}


def main():
    parser = argparse.ArgumentParser(description="Score all customers through the churn API")
    parser.add_argument("--input", required=True, help="CSV of customers, e.g. test_data/all_customers.csv")
    parser.add_argument("--output", default=os.path.join(PROJECT_ROOT, "scored_customers.csv"),
                        help="where to write the scored CSV (default: scored_customers.csv)")
    parser.add_argument("--url", default=DEFAULT_URL, help="prediction endpoint")
    parser.add_argument("--timeout", type=float, default=10.0, help="seconds per request")
    args = parser.parse_args()

    logger = setup_logging()
    summary = score_customers(args.input, args.output, args.url, args.timeout, logger)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
