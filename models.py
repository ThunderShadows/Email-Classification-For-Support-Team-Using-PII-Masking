"""
models.py - Email classification model: training and inference.

Uses a TF-IDF vectoriser (word + character n-grams) with a LinearSVC
classifier.  The pipeline is serialised to *email_classifier.joblib* so
the same file is used both locally and on Hugging Face Spaces.
"""

import os
import csv
import logging
from typing import Optional

import joblib
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

logger = logging.getLogger(__name__)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "email_classifier.joblib")

# ---------------------------------------------------------------------------
# Label constants
# ---------------------------------------------------------------------------
LABELS = ["Incident", "Request", "Change", "Problem"]


# ---------------------------------------------------------------------------
# Pipeline factory
# ---------------------------------------------------------------------------

def _build_pipeline() -> Pipeline:
    """
    Build a TF-IDF + LinearSVC pipeline.

    Two TF-IDF vectorisers are combined:
      - word unigrams / bigrams  (handles semantics)
      - character 3–5 grams      (handles multilingual / noisy text)
    """
    from sklearn.pipeline import FeatureUnion  # noqa: PLC0415

    word_tfidf = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        max_features=50_000,
        sublinear_tf=True,
        min_df=2,
        strip_accents="unicode",
    )
    char_tfidf = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        max_features=50_000,
        sublinear_tf=True,
        min_df=2,
    )
    features = FeatureUnion(
        [("word", word_tfidf), ("char", char_tfidf)]
    )
    svc = LinearSVC(max_iter=2000, C=1.0, class_weight="balanced")
    calibrated_svc = CalibratedClassifierCV(svc, cv=3)

    return Pipeline([("features", features), ("clf", calibrated_svc)])


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(csv_path: str, model_path: str = MODEL_PATH) -> None:
    """
    Train the classification model on *csv_path* (columns: email, type).
    Saves the fitted pipeline to *model_path*.
    """
    texts, labels = [], []
    with open(csv_path, encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            email_body = row.get("email", "").strip()
            label = row.get("type", "").strip()
            if email_body and label in LABELS:
                texts.append(email_body)
                labels.append(label)

    logger.info("Loaded %d samples", len(texts))

    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.15, random_state=42, stratify=labels
    )

    pipeline = _build_pipeline()
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    # Use sorted labels to match sklearn's internal class ordering
    sorted_labels = sorted(set(y_train))
    report = classification_report(y_test, y_pred, labels=sorted_labels)
    logger.info("Classification report:\n%s", report)
    print(report)

    joblib.dump(pipeline, model_path)
    logger.info("Model saved to %s", model_path)


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

_pipeline: Optional[Pipeline] = None


def load_model(model_path: str = MODEL_PATH) -> Pipeline:
    """Load (and cache) the serialised pipeline."""
    global _pipeline  # noqa: PLW0603
    if _pipeline is None:
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model file not found: {model_path}. "
                "Run train_model.py to generate it."
            )
        _pipeline = joblib.load(model_path)
        logger.info("Model loaded from %s", model_path)
    return _pipeline


def predict(text: str, model_path: str = MODEL_PATH) -> str:
    """
    Classify a single email body.

    Args:
        text: raw or masked email content
        model_path: path to the saved joblib pipeline

    Returns:
        One of: "Incident", "Request", "Change", "Problem"
    """
    pipeline = load_model(model_path)
    prediction = pipeline.predict([text])[0]
    return str(prediction)
