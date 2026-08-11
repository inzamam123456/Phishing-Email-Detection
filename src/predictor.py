"""
Inference API for Phishing Email Detection.

Provides a clean, modular `predict_email(subject, body)` function that:
1. Loads the serialized model artifacts from models/
2. Combines subject + body into one text
3. Extracts TF-IDF text features and URL/security heuristic features
4. Returns:
   - prediction: "Phishing" or "Safe"
   - confidence / probabilities
   - useful detected indicators (URLs, IP links, suspicious keywords, etc.)

Decoupled from email fetching so it can be reused by a Streamlit UI
or a future Gmail OAuth integration.
"""

import os
import re
import joblib
import pandas as pd
from scipy.sparse import hstack
from typing import Dict, Any, List

from src.feature_engineering import (
    extract_url_features,
    build_url_feature_dataframe,
    extract_urls,
    SUSPICIOUS_EMAIL_KEYWORDS,
    SUSPICIOUS_URL_KEYWORDS,
)


class PhishingPredictor:
    """Loads trained artifacts and provides a predict() method."""

    def __init__(self, model_dir: str = "models"):
        self.model_path = os.path.join(model_dir, "classifier.joblib")
        self.tfidf_path = os.path.join(model_dir, "tfidf_vectorizer.joblib")
        self.scaler_path = os.path.join(model_dir, "scaler.joblib")

        self.model = None
        self.tfidf = None
        self.scaler = None

        self._load_artifacts()

    def _load_artifacts(self):
        """Loads serialized model, TF-IDF vectorizer, and URL feature scaler."""
        missing = [
            p for p in (self.model_path, self.tfidf_path, self.scaler_path)
            if not os.path.exists(p)
        ]
        if missing:
            raise FileNotFoundError(
                f"Model artifacts not found: {missing}. "
                "Please run `python -m src.train` first to train and save the model."
            )

        self.model = joblib.load(self.model_path)
        self.tfidf = joblib.load(self.tfidf_path)
        self.scaler = joblib.load(self.scaler_path)

    def _detect_indicators(self, text: str) -> Dict[str, Any]:
        """
        Builds a human-readable list of detected phishing indicators
        from the email text (URLs, IP links, suspicious keywords, etc.).
        """
        text_lower = text.lower()
        urls = extract_urls(text)

        indicators: List[str] = []

        # URL-related indicators
        if urls:
            indicators.append(f"Email contains {len(urls)} URL(s)")
            for url in urls:
                if re.search(r"https?://\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}", url.lower()):
                    indicators.append(f"URL uses a raw IP address: {url}")
                if "@" in url:
                    indicators.append(f"URL contains '@' redirection trick: {url}")
                if url.lower().startswith("http://"):
                    indicators.append(f"URL is unencrypted (HTTP): {url}")
                for kw in SUSPICIOUS_URL_KEYWORDS:
                    if kw in url.lower():
                        indicators.append(f"URL contains suspicious keyword '{kw}': {url}")
                        break

        # Suspicious / urgent keyword indicators in the email text
        found_keywords = [kw for kw in SUSPICIOUS_EMAIL_KEYWORDS if kw in text_lower]
        if found_keywords:
            indicators.append(
                f"Suspicious/urgent keywords detected: {', '.join(sorted(set(found_keywords)))}"
            )

        return {
            "url_count": len(urls),
            "detected_indicators": indicators,
        }

    def predict(self, subject: str, body: str) -> Dict[str, Any]:
        """
        Analyzes subject and body strings.

        Returns:
            {
                "prediction": "Phishing" | "Safe",
                "confidence": float,
                "phishing_probability": float,
                "safe_probability": float,
                "indicators": {
                    "url_count": int,
                    "detected_indicators": [str, ...],
                    # plus the raw URL/security feature values
                }
            }
        """
        # Combine subject and body
        combined_text = f"{subject} {body}".strip()

        # 1. Extract TF-IDF text features
        text_vector = self.tfidf.transform([combined_text])

        # 2. Extract and scale URL/security features
        raw_df = pd.DataFrame({"text": [combined_text]})
        url_df = build_url_feature_dataframe(raw_df, "text")
        url_scaled = self.scaler.transform(url_df)

        # 3. Fuse features (same order as training: TF-IDF then URL features)
        X_combined = hstack([text_vector, url_scaled])

        # 4. Infer prediction & probabilities
        probs = self.model.predict_proba(X_combined)[0]  # [prob_safe, prob_phishing]
        pred_class = self.model.predict(X_combined)[0]

        phishing_prob = float(probs[1])
        confidence = float(max(probs))
        label = "Phishing" if pred_class == 1 or phishing_prob >= 0.5 else "Safe"

        # 5. Extract useful detected indicators
        url_indicators = extract_url_features(combined_text)
        detected = self._detect_indicators(combined_text)

        return {
            "prediction": label,
            "confidence": round(confidence, 4),
            "phishing_probability": round(phishing_prob, 4),
            "safe_probability": round(float(probs[0]), 4),
            "indicators": {
                **url_indicators,
                **detected,
            },
        }


# Module-level convenience function
def predict_email(subject: str, body: str, model_dir: str = "models") -> Dict[str, Any]:
    """Convenience wrapper: loads the predictor and returns a prediction."""
    predictor = PhishingPredictor(model_dir=model_dir)
    return predictor.predict(subject, body)


if __name__ == "__main__":
    import json

    # Quick sanity test on sample schema
    test_subj = "URGENT: Verify your account password immediately"
    test_body = (
        "Your account is locked. Go to http://192.168.1.1/login to update "
        "your credentials now."
    )
    print("Testing predictor interface (requires trained model in models/):")
    try:
        res = predict_email(test_subj, test_body)
        print(json.dumps(res, indent=2))
    except FileNotFoundError as e:
        print("Expected note:", e)