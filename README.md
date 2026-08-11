# 🛡️ Phishing Email Detection System

An educational machine-learning system that analyzes email text and identifies whether an email is likely to be **Phishing** or **Safe**.

The project combines **TF-IDF text features** with **URL/security heuristic features** and uses **Logistic Regression** for classification. A **Streamlit web interface** allows users to paste an email and receive a prediction, confidence score, and detected phishing indicators.

> ⚠️ **Educational project:** This system is intended for learning and demonstration purposes. It is not a replacement for enterprise-grade email security software.

---

## 🚀 Features

- 📧 Analyze email subject and body
- 🤖 Machine-learning based phishing classification
- 📝 TF-IDF text feature extraction
- 🔗 URL and security heuristic analysis
- 🔍 Detection of suspicious URLs and keywords
- 📊 Phishing probability and confidence score
- ⚠️ Detailed phishing indicators
- 🌐 Interactive Streamlit web interface
- 💾 Serialized trained model and preprocessing artifacts
- 🧪 Sample emails for testing

---

## 🧠 Machine Learning Pipeline

The system uses two types of features:

### 1. Text Features

Email text is converted into numerical features using:

- `TfidfVectorizer`
- Unigrams + bigrams
- Maximum 5,000 features
- Sublinear TF
- English stop-word removal

### 2. URL / Security Features

The system extracts seven additional features:

| Feature | Description |
|---|---|
| `url_count` | Number of URLs detected in the email |
| `has_ip_url` | Whether a URL contains a raw IP address |
| `suspicious_url_keyword_count` | Number of suspicious keywords found inside URLs |
| `non_https_count` | Number of unencrypted HTTP URLs |
| `max_url_length` | Length of the longest URL |
| `has_at_symbol` | Whether a URL contains an `@` symbol |
| `suspicious_keyword_count` | Number of suspicious/urgent keywords in the email |

These features are combined with the TF-IDF representation before classification.

### Pipeline

```text
                 Email Subject + Body
                         │
                         ▼
                 Text Preprocessing
                         │
              ┌──────────┴──────────┐
              ▼                     ▼
        TF-IDF Features       URL/Security Features
        (up to 5,000)               (7)
              │                     │
              └──────────┬──────────┘
                         ▼
                 Feature Combination
                         │
                         ▼
                Logistic Regression
                         │
                         ▼
                 ┌───────┴───────┐
                 ▼               ▼
              Phishing          Safe
                 │
                 ▼
        Probability + Indicators
```

---

## 📊 Dataset

The project uses the **Phishing_Email.csv** dataset.

### Dataset characteristics

| Property | Value |
|---|---:|
| Original rows | 18,650 |
| Columns | 3 |
| Missing email text | 16 |
| Safe emails | 11,322 |
| Phishing emails | 7,328 |
| Cleaned rows | 17,537 |

### Dataset columns

```text
Unnamed: 0
Email Text
Email Type
```

### Data cleaning

The training pipeline:

1. Removes the unnecessary `Unnamed: 0` column.
2. Removes rows with missing email text.
3. Removes duplicate email entries.
4. Converts labels:
   - `Safe Email` → `0`
   - `Phishing Email` → `1`
5. Performs an 80/20 stratified train/test split.
6. Uses `random_state=42` for reproducibility.

### Dataset availability

The original dataset is **intentionally excluded from this GitHub repository** because of its size and distribution considerations.

After cloning the repository, place the dataset at:

```text
data/raw/Phishing_Email.csv
```

The directory structure should look like:

```text
data/
└── raw/
    └── Phishing_Email.csv
```

The dataset is required only if you want to retrain the model. The repository already contains the trained model artifacts required to run the prediction interface.

---

## 🏗️ Project Structure

```text
Phishing-Email-Detection/
│
├── app.py
├── requirements.txt
├── README.md
│
├── data/
│   ├── raw/
│   │   └── Phishing_Email.csv      # Local dataset, not committed
│   │
│   └── processed/
│
├── models/
│   ├── classifier.joblib
│   ├── tfidf_vectorizer.joblib
│   ├── scaler.joblib
│   ├── metrics.json
│   └── confusion_matrix.png
│
├── samples/
│   └── test_emails.json
│
└── src/
    ├── __init__.py
    ├── data_loader.py
    ├── feature_engineering.py
    ├── train.py
    └── predictor.py
```

### Main files

| File | Purpose |
|---|---|
| `app.py` | Streamlit web application |
| `src/data_loader.py` | Dataset loading and cleaning |
| `src/feature_engineering.py` | URL/security feature extraction |
| `src/train.py` | Model training and evaluation |
| `src/predictor.py` | Email prediction/inference |
| `models/classifier.joblib` | Trained Logistic Regression model |
| `models/tfidf_vectorizer.joblib` | Fitted TF-IDF vectorizer |
| `models/scaler.joblib` | Feature scaler |
| `models/metrics.json` | Evaluation metrics |
| `models/confusion_matrix.png` | Confusion matrix visualization |
| `samples/test_emails.json` | Demonstration emails |

---

## ⚙️ Installation

### Requirements

- Python 3.9+
- pip

### 1. Clone the repository

```bash
git clone https://github.com/inzamam123456/Phishing-Email-Detection.git
cd Phishing-Email-Detection
```

### 2. Create a virtual environment

#### Windows

```powershell
python -m venv venv
venv\Scripts\activate
```

#### macOS / Linux

```bash
python -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## 🌐 Running the Web Application

The easiest way to use the project is through the Streamlit interface.

Run:

```bash
streamlit run app.py
```

Then open:

```text
http://localhost:8501
```

The interface allows you to:

1. Enter an email subject.
2. Paste the email body.
3. Click **Analyze Email**.
4. View the classification result.
5. View phishing probability.
6. View detected security indicators.

---

## 🧪 Testing the Application

Sample emails are provided in:

```text
samples/test_emails.json
```

The sample set contains both phishing and legitimate emails.

| # | Description | Expected |
|---:|---|---|
| 1 | Urgent credential update attempt | Phishing |
| 2 | Legitimate workplace meeting | Safe |
| 3 | Suspicious URL phishing email | Phishing |
| 4 | Legitimate newsletter | Safe |
| 5 | Suspicious `@` URL redirection | Phishing |
| 6 | Legitimate personal email | Safe |

These samples are for demonstration/testing and are **not used for model training**.

---

## 📈 Model Evaluation

The Logistic Regression model was evaluated using a held-out 20% test set.

### Results

| Metric | Score |
|---|---:|
| Accuracy | **98.23%** |
| Precision | **98.15%** |
| Recall | **97.10%** |
| F1-Score | **97.62%** |
| ROC-AUC | **99.78%** |

### Confusion Matrix

```text
                    Predicted
                 Safe    Phishing
Actual Safe      2172        24
Actual Phishing    38      1274
```

### Interpretation

- **True Negatives:** 2,172
- **False Positives:** 24
- **False Negatives:** 38
- **True Positives:** 1,274

The model correctly classified the large majority of emails in the held-out test set while maintaining a high ROC-AUC score.

> These results are dataset-specific and should not be interpreted as guaranteed real-world phishing detection performance.

---

## 🔬 Training the Model

If the dataset has been placed at:

```text
data/raw/Phishing_Email.csv
```

the model can be retrained with:

```bash
python -m src.train
```

### Training process

```text
1. Load dataset
       ↓
2. Clean email data
       ↓
3. Remove duplicates/missing text
       ↓
4. Stratified 80/20 train-test split
       ↓
5. Fit TF-IDF on training data
       ↓
6. Extract URL/security features
       ↓
7. Scale numerical features
       ↓
8. Combine feature matrices
       ↓
9. Train Logistic Regression
       ↓
10. Evaluate on test data
       ↓
11. Save model artifacts
```

### Generated artifacts

Training produces:

```text
models/
├── classifier.joblib
├── tfidf_vectorizer.joblib
├── scaler.joblib
├── metrics.json
└── confusion_matrix.png
```

---

## 🐍 Python API

The prediction functionality can also be used directly from Python.

```python
from src.predictor import predict_email

result = predict_email(
    subject="URGENT: Verify your account",
    body="""
    Your account has been temporarily locked.
    Please verify your information immediately at
    http://192.168.1.100/login
    """
)

print(result)
```

The prediction result contains information such as:

```text
Prediction
Confidence
Phishing probability
Safe probability
Detected indicators
URL/security feature values
```

---

## 🔍 Example Detection Indicators

The system can identify indicators such as:

```text
Email contains 1 URL(s)

URL uses a raw IP address

URL is not encrypted (HTTP)

Suspicious URL keywords detected

Suspicious/urgent keywords detected
```

These indicators provide additional context alongside the machine-learning prediction.

---

## 🛡️ Security Considerations

This project is designed as an educational demonstration.

The system should **not** be used as the sole security mechanism for real email accounts because:

- Phishing techniques continuously evolve.
- Legitimate emails can contain suspicious-looking characteristics.
- Attackers can deliberately evade heuristic features.
- Model performance depends on the training dataset.
- The reported metrics are based on a specific dataset and test split.

For real-world deployment, additional security layers, reputation services, sandboxing, authentication analysis, attachment scanning, and continuously updated threat intelligence would be required.

---

## 🧰 Technologies Used

- **Python**
- **scikit-learn**
- **pandas**
- **NumPy**
- **Matplotlib**
- **Seaborn**
- **Joblib**
- **Streamlit**

### Machine Learning

- TF-IDF
- Logistic Regression
- StandardScaler
- Stratified train/test split
- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC
- Confusion Matrix

---

## 📌 Project Status

**Status: Completed**

Implemented components:

- [x] Dataset loading and cleaning
- [x] Feature engineering
- [x] TF-IDF text representation
- [x] URL/security feature extraction
- [x] Logistic Regression classifier
- [x] Model evaluation
- [x] Model serialization
- [x] Prediction API
- [x] Streamlit web interface
- [x] Sample email testing
- [x] Documentation
- [x] Git/GitHub repository

---

## 📄 License

This project is provided for **educational and internship purposes**.

The project should not be considered production-grade enterprise email security software.

---

## 👤 Author

**Syed Inzamam**

GitHub:  
https://github.com/inzamam123456
