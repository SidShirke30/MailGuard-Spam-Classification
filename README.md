# MailGuard — Spam/Ham Classification

A Flask web application that classifies SMS/email text as spam or ham. It uses TF-IDF text features with Multinomial Naive Bayes for live predictions and compares Naive Bayes with Logistic Regression on a held-out test set.

## Features
- Spam/ham message analyzer with probability estimates
- TF-IDF vectorization with unigram and bigram features
- Multinomial Naive Bayes prediction pipeline
- Stratified 75/25 train/test evaluation
- Accuracy, spam precision, spam recall, spam F1-score
- Confusion matrix and per-class classification report
- Side-by-side Logistic Regression comparison
- Responsive performance dashboard at `/dashboard`
- JSON prediction endpoint at `/api/predict`

## Tech stack
Python, Flask, pandas, scikit-learn, joblib, HTML, CSS and JavaScript.

## Setup

```bash
python -m venv venv
```

Windows PowerShell:
```powershell
.\venv\Scripts\Activate.ps1
```

macOS/Linux:
```bash
source venv/bin/activate
```

Install and run:
```bash
pip install -r requirements.txt
python download_dataset.py
python app.py
```

Open:
- Analyzer: http://127.0.0.1:5000
- Evaluation dashboard: http://127.0.0.1:5000/dashboard

## Dataset

The starter CSV contains a small illustrative sample. Run `python download_dataset.py` to download the UCI SMS Spam Collection and convert it into `data/messages.csv`. The script replaces the starter CSV. The app then reports the actual number of usable, unique labeled rows it loads; it does not assume a fixed dataset size or claim provenance based only on row count.

Dataset source: Almeida, T. and Hidalgo, J. (2011), SMS Spam Collection, UCI Machine Learning Repository. https://doi.org/10.24432/C5CC84. See the official dataset page for license and attribution details: https://archive.ics.uci.edu/dataset/228/sms+spam+collection.

## Evaluation methodology

- A stratified 75/25 train/test split uses `random_state=42`.
- Both models are trained on the same training split and evaluated on the same held-out test split.
- The dashboard reports the metrics for Multinomial Naive Bayes and Logistic Regression.
- Logistic Regression uses `class_weight="balanced"` to account for class imbalance.
- The live prediction model remains Multinomial Naive Bayes, retrained on all usable rows after evaluation.
- The test results are descriptive comparisons. They are not used to tune hyperparameters or select the live model. For more rigorous model selection, use cross-validation on training data and keep a final untouched test set.

## API

`POST /api/predict` with JSON:
```json
{"message": "Congratulations! You have won a prize. Claim now."}
```

Prediction confidence is a model probability estimate, not a guarantee. This demo is not a security or phishing protection service.

## Deployment note

For production, disable Flask debug mode and use a WSGI server such as Gunicorn. Do not commit personal data or secrets to the repository.
