# Task 3: Phishing Email Detection Model

Educational Phishing Email Detection System built using Python, `scikit-learn`, `pandas`, `numpy`, `matplotlib`, `seaborn`, `joblib`, and `streamlit`.

> [!NOTE]
> This system is designed as an educational phishing detection machine learning pipeline. It is not a replacement for enterprise email security software.

---

## 1. Project Overview

This project builds a **machine learning pipeline** that classifies emails as **Phishing** or **Safe** using a combination of:

1. **Text features** — TF-IDF vectorization (unigrams + bigrams, up to 5,000 features)
2. **URL / security heuristic features** — URL count, IP-address URLs, suspicious keywords, HTTP/HTTPS info, URL length, `@` symbol detection, and suspicious/urgent keyword counts

The model is a **Logistic Regression** baseline classifier trained on the `Phishing_Email.csv` dataset.

---

## 2. Dataset Information

| Property | Value |
|---|---|
| **Source** | `data/raw/Phishing_Email.csv` |
| **Rows** | 18,650 |
| **Columns** | `Unnamed: 0` (index), `Email Text`, `Email Type` |
| **Missing Email Text** | 16 rows |
| **Labels** | `Safe Email` (11,322), `Phishing Email` (7,328) |
| **Cleaned rows** | 17,537 (after removing missing text & duplicates) |

### Cleaning Steps
1. Removed the unnecessary `Unnamed: 0` index column
2. Dropped 16 rows with missing email text
3. Removed 1,097 duplicate email entries
4. Mapped labels: `Safe Email` → `0`, `Phishing Email` → `1`

---

## 3. Architecture

```
Task 3 email/
├── app.py                        # Streamlit UI
├── requirements.txt              # Dependencies
├── README.md                     # This file
├── data/
│   ├── raw/
│   │   └── Phishing_Email.csv    # Original dataset (18,650 rows)
│   └── processed/                # (reserved for cleaned data)
├── models/                       # Serialized model artifacts
│   ├── classifier.joblib         # Trained Logistic Regression
│   ├── tfidf_vectorizer.joblib   # Fitted TF-IDF vectorizer
│   ├── scaler.joblib             # Fitted StandardScaler for URL features
│   ├── metrics.json              # Evaluation metrics
│   └── confusion_matrix.png      # Confusion matrix image
├── samples/
│   └── test_emails.json          # Sample emails for testing (NOT used in training)
└── src/
    ├── __init__.py
    ├── data_loader.py            # Data loading, cleaning, splitting
    ├── feature_engineering.py    # URL/security feature extraction
    ├── train.py                  # Training pipeline
    └── predictor.py              # Inference API
```

### Pipeline Flow

```
Phishing_Email.csv
       │
       ▼
┌──────────────────┐
│  data_loader.py  │  Load, clean, split (80/20 stratified, random_state=42)
└────────┬─────────┘
         │
         ▼
┌──────────────────────────┐
│  feature_engineering.py  │  URL/security features (7 features)
└────────┬─────────────────┘
         │
         ▼
┌──────────────────────────┐
│  TfidfVectorizer         │  Text features (up to 5,000)
└────────┬─────────────────┘
         │
         ▼
┌──────────────────────────┐
│  Combine features        │  hstack([tfidf, url_features])
└────────┬─────────────────┘
         │
         ▼
┌──────────────────────────┐
│  LogisticRegression      │  Baseline classifier
└────────┬─────────────────┘
         │
         ▼
┌──────────────────────────┐
│  Evaluate on test set    │  Accuracy, Precision, Recall, F1, ROC-AUC, CM
└──────────────────────────┘
```

---

## 4. Installation

### Prerequisites
- Python 3.9+
- pip

### Setup

```bash
# 1. Clone the repository (or navigate to the project directory)
cd "Task 3 email"

# 2. (Recommended) Create a virtual environment
python -m venv venv
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
# source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## 5. Training

### Quick Start

```bash
# Train the model (uses data/raw/Phishing_Email.csv by default)
python -m src.train
```

### Custom Dataset Path

```bash
python -m src.train path/to/your/dataset.csv
```

### What Happens During Training

1. **Loads** `data/raw/Phishing_Email.csv`
2. **Cleans** the data (removes index column, missing text, duplicates)
3. **Splits** into 80% train / 20% test (stratified, `random_state=42`)
4. **Extracts** TF-IDF text features (fit on training set only)
5. **Extracts** URL/security features (7 features, scaled with StandardScaler)
6. **Combines** text + URL features
7. **Trains** a Logistic Regression classifier
8. **Evaluates** on the held-out test set
9. **Saves** all artifacts to `models/`

### Outputs

| File | Description |
|---|---|
| `models/classifier.joblib` | Trained Logistic Regression model |
| `models/tfidf_vectorizer.joblib` | Fitted TF-IDF vectorizer |
| `models/scaler.joblib` | Fitted StandardScaler for URL features |
| `models/metrics.json` | All evaluation metrics |
| `models/confusion_matrix.png` | Confusion matrix visualization |

---

## 6. Running the Prediction Interface

### Option A: Streamlit Web UI (Recommended)

```bash
streamlit run app.py
```

Then open your browser at `http://localhost:8501`.

### Option B: Python API

```python
from src.predictor import predict_email

result = predict_email(
    subject="URGENT: Verify your account",
    body="Your account is locked. Update at http://192.168.1.100/login"
)

print(result)
# {
#   "prediction": "Phishing",
#   "confidence": 0.9854,
#   "phishing_probability": 0.9854,
#   "safe_probability": 0.0146,
#   "indicators": {
#     "url_count": 1,
#     "has_ip_url": 1,
#     "suspicious_url_keyword_count": 2,
#     "non_https_count": 1,
#     "max_url_length": 34,
#     "has_at_symbol": 0,
#     "suspicious_keyword_count": 3,
#     "detected_indicators": [
#       "Email contains 1 URL(s)",
#       "URL uses a raw IP address: http://192.168.1.100/login",
#       "Suspicious/urgent keywords detected: account, login, verify"
#     ]
#   }
# }
```

---

## 7. Sample Emails

Sample emails for testing are in `samples/test_emails.json`. These are **NOT** used during training.

| # | Description | Expected |
|---|---|---|
| 1 | Urgent credential update phishing attempt | Phishing |
| 2 | Legitimate workplace meeting invitation | Safe |
| 3 | Phishing with suspicious URL keywords | Phishing |
| 4 | Legitimate newsletter email | Safe |
| 5 | Phishing with @ symbol URL redirection | Phishing |
| 6 | Legitimate personal email from a friend | Safe |

---

## 8. Evaluation Results

> **Note:** These are the actual results from training the model on `data/raw/Phishing_Email.csv` with the current codebase.

### Test Set Performance (20% held-out, 3,508 samples)

| Metric | Value |
|---|---|
| **Accuracy** | 0.9823 |
| **Precision** | 0.9815 |
| **Recall** | 0.9710 |
| **F1-Score** | 0.9762 |
| **ROC-AUC** | 0.9978 |

### Confusion Matrix

```
                    Predicted
                 Safe    Phishing
Actual Safe      2172        24
Actual Phishing    38      1274
```

- **True Negatives (Safe correctly classified):** 2,172
- **False Positives (Safe misclassified as Phishing):** 24
- **False Negatives (Phishing misclassified as Safe):** 38
- **True Positives (Phishing correctly classified):** 1,274

### Dataset Split

| Split | Safe | Phishing | Total |
|---|---|---|---|
| Train (80%) | 8,783 | 5,246 | 14,029 |
| Test (20%) | 2,196 | 1,312 | 3,508 |
| **Total** | **10,979** | **6,558** | **17,537** |

---

## 9. Feature Engineering Details

### Text Features (TF-IDF)
- **Vectorizer:** `TfidfVectorizer`
- **N-gram range:** (1, 2) — unigrams + bigrams
- **Max features:** 5,000
- **Sublinear TF:** Yes (`1 + log(tf)`)
- **Stop words:** English

### URL / Security Features (7 features)

| Feature | Description |
|---|---|
| `url_count` | Total number of URLs in the email |
| `has_ip_url` | Whether any URL uses a raw IP address as host |
| `suspicious_url_keyword_count` | Count of phishing keywords inside URLs |
| `non_https_count` | Number of unencrypted (`http://`) links |
| `max_url_length` | Length of the longest URL |
| `has_at_symbol` | Whether any URL contains `@` (redirection trick) |
| `suspicious_keyword_count` | Count of suspicious/urgent words in the email text |

---

## 10. Project Structure

```
Task 3 email/
├── app.py                        # Streamlit UI
├── requirements.txt              # Dependencies
├── README.md                     # This file
├── data/
│   └── raw/
│       └── Phishing_Email.csv    # Original dataset
├── models/                       # Serialized model artifacts
│   ├── classifier.joblib
│   ├── tfidf_vectorizer.joblib
│   ├── scaler.joblib
│   ├── metrics.json
│   └── confusion_matrix.png
├── samples/
│   └── test_emails.json          # Sample emails for testing
└── src/
    ├── __init__.py
    ├── data_loader.py
    ├── feature_engineering.py
    ├── train.py
    └── predictor.py
```

---

## 11. Troubleshooting

### `ModuleNotFoundError: No module named 'streamlit'`

```bash
pip install -r requirements.txt
```

### Model artifacts not found

```bash
python -m src.train
```

### Port 8501 already in use

```bash
streamlit run app.py --server.port 8502
```

---

## 12. License

Educational purposes only. Not for production use.