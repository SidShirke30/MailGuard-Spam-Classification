from pathlib import Path
import re
import joblib
import pandas as pd
from flask import Flask, render_template, request, jsonify
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "messages.csv"
MODEL_PATH = BASE_DIR / "spam_model.joblib"

app = Flask(__name__)

def load_dataset():
    """Load normalized CSV data with label,message columns."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "Dataset not found. Run 'python download_dataset.py' or add data/messages.csv."
        )

    data = pd.read_csv(DATA_PATH)
    if not {"label", "message"}.issubset(data.columns):
        raise ValueError("CSV must contain 'label' and 'message' columns.")

    data = data.dropna(subset=["label", "message"]).copy()
    data["label"] = data["label"].astype(str).str.strip().str.lower()
    data["message"] = data["message"].astype(str).str.strip()
    data = data[data["label"].isin(["spam", "ham"]) & (data["message"] != "")]
    data = data.drop_duplicates(subset=["label", "message"]).reset_index(drop=True)

    if data["label"].nunique() != 2:
        raise ValueError("Dataset must contain both 'spam' and 'ham' labels.")
    if data["label"].value_counts().min() < 2:
        raise ValueError("Each class needs at least two examples for a stratified split.")
    return data

def make_pipeline(model_type="naive_bayes"):
    steps = [
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            max_features=10000,
            sublinear_tf=True
        ))
    ]
    if model_type == "logistic_regression":
        steps.append(("classifier", LogisticRegression(
            max_iter=1500,
            class_weight="balanced",
            random_state=42
        )))
    else:
        steps.append(("classifier", MultinomialNB(alpha=0.5)))
    return Pipeline(steps)

def score_model(y_true, predictions):
    return {
        "accuracy": round(accuracy_score(y_true, predictions) * 100, 2),
        "precision": round(precision_score(y_true, predictions, pos_label="spam", zero_division=0) * 100, 2),
        "recall": round(recall_score(y_true, predictions, pos_label="spam", zero_division=0) * 100, 2),
        "f1": round(f1_score(y_true, predictions, pos_label="spam", zero_division=0) * 100, 2)
    }

def train_and_evaluate():
    """
    Compare two algorithms on one stratified held-out test split.
    The displayed test metrics are not used to tune or select the final model.
    The app's production prediction pipeline remains Multinomial Naive Bayes,
    trained on all available labeled rows.
    """
    data = load_dataset()
    X_train, X_test, y_train, y_test = train_test_split(
        data["message"],
        data["label"],
        test_size=0.25,
        random_state=42,
        stratify=data["label"]
    )

    nb_eval = make_pipeline("naive_bayes")
    nb_eval.fit(X_train, y_train)
    nb_predictions = nb_eval.predict(X_test)

    lr_eval = make_pipeline("logistic_regression")
    lr_eval.fit(X_train, y_train)
    lr_predictions = lr_eval.predict(X_test)

    labels = ["ham", "spam"]
    matrix = confusion_matrix(y_test, nb_predictions, labels=labels)
    nb_scores = score_model(y_test, nb_predictions)
    lr_scores = score_model(y_test, lr_predictions)

    report = classification_report(
        y_test, nb_predictions, labels=labels, output_dict=True, zero_division=0
    )

    metrics = {
        **nb_scores,
        "total_samples": int(len(data)),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "ham_samples": int((data["label"] == "ham").sum()),
        "spam_samples": int((data["label"] == "spam").sum()),
        "confusion": {
            "ham_as_ham": int(matrix[0][0]),
            "ham_as_spam": int(matrix[0][1]),
            "spam_as_ham": int(matrix[1][0]),
            "spam_as_spam": int(matrix[1][1])
        },
        "report": report,
        "comparison": {
            "naive_bayes": {"name": "Multinomial Naive Bayes", **nb_scores},
            "logistic_regression": {"name": "Logistic Regression", **lr_scores}
        },
        "dataset_note": (
            "Metrics are calculated from the CSV currently loaded in data/messages.csv. "
            "The app does not infer or certify the dataset's origin."
        ),
        "is_large_dataset": len(data) >= 1000
    }

    # Keep the original NB classifier as the live app model, fitted on all rows.
    final_model = make_pipeline("naive_bayes")
    final_model.fit(data["message"], data["label"])
    joblib.dump(final_model, MODEL_PATH)
    return final_model, metrics

def clean_input(text):
    return re.sub(r"\s+", " ", str(text)).strip()

model, evaluation = train_and_evaluate()

@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    message = clean_input(request.form.get("message", ""))
    if not message:
        return render_template("index.html", error="Please enter a message before checking it.")

    prediction = model.predict([message])[0]
    probabilities = model.predict_proba([message])[0]
    scores = {
        label: round(float(probability) * 100, 1)
        for label, probability in zip(model.classes_, probabilities)
    }
    return render_template(
        "index.html",
        message=message,
        prediction=prediction,
        confidence=scores.get(prediction, 0.0),
        spam_score=scores.get("spam", 0.0),
        ham_score=scores.get("ham", 0.0)
    )

@app.route("/dashboard", methods=["GET"])
def dashboard():
    return render_template("dashboard.html", metrics=evaluation)

@app.route("/api/predict", methods=["POST"])
def api_predict():
    payload = request.get_json(silent=True) or {}
    message = clean_input(payload.get("message", ""))
    if not message:
        return jsonify({"error": "Message is required."}), 400

    prediction = model.predict([message])[0]
    probabilities = model.predict_proba([message])[0]
    scores = {
        label: round(float(probability) * 100, 1)
        for label, probability in zip(model.classes_, probabilities)
    }
    return jsonify({
        "prediction": prediction,
        "confidence": scores.get(prediction, 0.0),
        "scores": scores
    })

if __name__ == "__main__":
    # For production, use a WSGI server (e.g. gunicorn app:app) and disable debug.
    app.run(debug=True)
