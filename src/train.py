"""
Training Pipeline for Phishing Email Detection Model.

Pipeline:
1. Load & clean data/raw/Phishing_Email.csv (see src/data_loader.py)
2. Stratified 80/20 train/test split (random_state=42)
3. Extract TF-IDF text features (fitted ONLY on training set)
4. Extract URL/security heuristic features (see src/feature_engineering.py)
5. Combine text + URL features into one model input
6. Train a Logistic Regression baseline classifier
7. Evaluate ONLY on the held-out test set:
   Accuracy, Precision, Recall, F1-Score, ROC-AUC, Confusion Matrix
8. Save model + preprocessing components to models/
9. Generate confusion matrix image (models/confusion_matrix.png)
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # non-interactive backend (safe for scripts)
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

from src.data_loader import load_and_preprocess_dataset, split_dataset
from src.feature_engineering import build_url_feature_dataframe

# Default paths
DEFAULT_CSV_PATH = "data/raw/Phishing_Email.csv"
DEFAULT_OUTPUT_DIR = "models"


def train_and_evaluate(
    csv_path: str = DEFAULT_CSV_PATH,
    output_dir: str = DEFAULT_OUTPUT_DIR,
    test_size: float = 0.20,
    random_state: int = 42,
) -> dict:
    """
    Runs the complete training & evaluation pipeline.

    Returns a dictionary with all evaluation metrics and metadata.
    """
    os.makedirs(output_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Load & clean the dataset
    # ------------------------------------------------------------------
    print("=" * 60)
    print("STEP 1: Loading and cleaning dataset")
    print("=" * 60)
    df, stats = load_and_preprocess_dataset(csv_path)
    print(f"Initial rows            : {stats['initial_rows']}")
    print(f"Missing text removed    : {stats['missing_text_removed']}")
    print(f"Duplicates removed      : {stats['duplicates_removed']}")
    print(f"Cleaned rows            : {stats['cleaned_rows']}")
    print(f"Class distribution      : {stats['class_distribution']} "
          f"(0=Safe, 1=Phishing)")

    # ------------------------------------------------------------------
    # 2. Stratified 80/20 train/test split
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("STEP 2: Stratified 80/20 train/test split (random_state=42)")
    print("=" * 60)
    X_train, X_test, y_train, y_test = split_dataset(
        df, test_size=test_size, random_state=random_state
    )
    print(f"Train set: {len(X_train)} samples")
    print(f"Test set : {len(X_test)} samples")
    print(f"Train class distribution: {y_train.value_counts().sort_index().to_dict()}")
    print(f"Test class distribution : {y_test.value_counts().sort_index().to_dict()}")

    # ------------------------------------------------------------------
    # 3. TF-IDF text features (fit ONLY on training set)
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("STEP 3: Extracting TF-IDF text features")
    print("=" * 60)
    tfidf = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        analyzer="word",
        ngram_range=(1, 2),       # unigrams + bigrams
        max_features=5000,        # keep the pipeline fast & memory-friendly
        sublinear_tf=True,        # use 1 + log(tf) for better weighting
        stop_words="english",
    )
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf = tfidf.transform(X_test)
    print(f"TF-IDF vocabulary size : {len(tfidf.vocabulary_)}")
    print(f"Train TF-IDF shape     : {X_train_tfidf.shape}")
    print(f"Test TF-IDF shape      : {X_test_tfidf.shape}")

    # ------------------------------------------------------------------
    # 4. URL / security heuristic features
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("STEP 4: Extracting URL / security features")
    print("=" * 60)
    train_df = pd.DataFrame({"text": X_train})
    test_df = pd.DataFrame({"text": X_test})

    url_train = build_url_feature_dataframe(train_df, "text")
    url_test = build_url_feature_dataframe(test_df, "text")

    # Scale URL features (fit ONLY on training set)
    scaler = StandardScaler()
    url_train_scaled = scaler.fit_transform(url_train)
    url_test_scaled = scaler.transform(url_test)

    print(f"URL feature columns    : {list(url_train.columns)}")
    print(f"Train URL shape        : {url_train_scaled.shape}")
    print(f"Test URL shape         : {url_test_scaled.shape}")

    # ------------------------------------------------------------------
    # 5. Combine text + URL features into one model input
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("STEP 5: Combining text + URL features")
    print("=" * 60)
    X_train_combined = hstack([X_train_tfidf, url_train_scaled])
    X_test_combined = hstack([X_test_tfidf, url_test_scaled])
    print(f"Combined train shape   : {X_train_combined.shape}")
    print(f"Combined test shape    : {X_test_combined.shape}")

    # ------------------------------------------------------------------
    # 6. Train Logistic Regression baseline
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("STEP 6: Training Logistic Regression baseline")
    print("=" * 60)
    model = LogisticRegression(random_state=random_state, max_iter=1000)
    model.fit(X_train_combined, y_train)
    print("Training complete.")

    # ------------------------------------------------------------------
    # 7. Evaluate ONLY on the held-out test set
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("STEP 7: Evaluating on held-out test set")
    print("=" * 60)
    y_pred = model.predict(X_test_combined)
    y_prob = model.predict_proba(X_test_combined)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_prob)
    cm = confusion_matrix(y_test, y_pred)

    tn, fp, fn, tp = cm.ravel()

    metrics = {
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1_score": float(f1),
        "roc_auc": float(roc_auc),
        "confusion_matrix": {
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
            "TP": int(tp),
            "matrix": cm.tolist(),
        },
        "dataset": stats,
        "train_size": int(len(y_train)),
        "test_size": int(len(y_test)),
        "tfidf_vocab_size": int(len(tfidf.vocabulary_)),
        "url_feature_count": int(url_train.shape[1]),
        "total_feature_count": int(X_train_combined.shape[1]),
    }

    # ------------------------------------------------------------------
    # 8. Save model + preprocessing components
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("STEP 8: Saving model artifacts")
    print("=" * 60)
    classifier_path = os.path.join(output_dir, "classifier.joblib")
    tfidf_path = os.path.join(output_dir, "tfidf_vectorizer.joblib")
    scaler_path = os.path.join(output_dir, "scaler.joblib")
    metrics_path = os.path.join(output_dir, "metrics.json")

    joblib.dump(model, classifier_path)
    joblib.dump(tfidf, tfidf_path)
    joblib.dump(scaler, scaler_path)

    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"Classifier       : {classifier_path}")
    print(f"TF-IDF vectorizer: {tfidf_path}")
    print(f"URL scaler       : {scaler_path}")
    print(f"Metrics JSON     : {metrics_path}")

    # ------------------------------------------------------------------
    # 9. Generate & save confusion matrix image
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("STEP 9: Generating confusion matrix image")
    print("=" * 60)
    cm_path = os.path.join(output_dir, "confusion_matrix.png")
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Safe (0)", "Phishing (1)"],
        yticklabels=["Safe (0)", "Phishing (1)"],
    )
    plt.title("Phishing Email Detection - Logistic Regression Confusion Matrix")
    plt.ylabel("Actual Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(cm_path, dpi=300)
    plt.close()
    print(f"Confusion matrix image: {cm_path}")

    # ------------------------------------------------------------------
    # Print final results
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("      FINAL EVALUATION RESULTS (TEST SET)")
    print("=" * 60)
    print(f"Accuracy  : {acc:.6f}")
    print(f"Precision : {prec:.6f}")
    print(f"Recall    : {rec:.6f}")
    print(f"F1-Score  : {f1:.6f}")
    print(f"ROC-AUC   : {roc_auc:.6f}")
    print("\nConfusion Matrix:")
    print(f"  True Negatives  (TN): {tn}")
    print(f"  False Positives (FP): {fp}")
    print(f"  False Negatives (FN): {fn}")
    print(f"  True Positives  (TP): {tp}")
    print("=" * 60)

    return metrics


if __name__ == "__main__":
    import sys

    csv_in = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_CSV_PATH
    train_and_evaluate(csv_in)