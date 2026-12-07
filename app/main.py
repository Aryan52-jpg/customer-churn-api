"""Real-time churn inference API.

Run from the project root:
    python -m app.main
The server listens on http://localhost:8000 and exposes POST /predict.
"""
import logging
import os

from flask import Flask, jsonify, request

from app.utils import expected_columns, load_artifacts, predict_customer

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG_DIR = os.path.join(PROJECT_ROOT, "logs")
os.makedirs(LOG_DIR, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    handlers=[logging.FileHandler(os.path.join(LOG_DIR, "api_log.txt")), logging.StreamHandler()],
)
logger = logging.getLogger("churn_api")

app = Flask(__name__)

# Load the trained model and the same preprocessing pipeline used in training, once at start-up
model, transformer = load_artifacts()
logger.info("Model and transformer loaded")


@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True)
    if payload is None:
        logger.warning("Rejected request: body is not valid JSON")
        return jsonify({"error": "Request body must be JSON"}), 400

    # Accept {"customer": {...}} as specified; a bare {...} customer object also works
    customer = payload.get("customer", payload) if isinstance(payload, dict) else None
    if not isinstance(customer, dict) or not customer:
        logger.warning("Rejected request: missing 'customer' object")
        return jsonify({"error": "Expected JSON of the form {\"customer\": {...}}"}), 400

    known = set(expected_columns(transformer))
    if not known.intersection(customer):
        logger.warning("Rejected request: no known customer fields")
        return jsonify({"error": "No known customer fields found", "expected_fields": sorted(known)}), 400

    try:
        result = predict_customer(customer, model, transformer)
    except Exception as exc:  # any preprocessing / model error is returned as a 500 and logged
        logger.exception("Prediction failed")
        return jsonify({"error": f"Prediction failed: {exc}"}), 500

    logger.info("Prediction: probability=%.4f label=%s", result["churn_probability"], result["churn_prediction"])
    return jsonify(result), 200


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"}), 200


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000)
