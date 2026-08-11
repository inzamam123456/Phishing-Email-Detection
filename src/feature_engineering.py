"""
Feature Engineering Module for Phishing Email Detection.

Extracts two groups of features:
1. Text features: TF-IDF vectorization (done in train.py using TfidfVectorizer)
2. URL / security heuristic features (this module):
   - url_count: total number of URLs in the email
   - has_ip_url: whether any URL uses a raw IP address as host
   - suspicious_url_keyword_count: count of phishing keywords inside URLs
   - non_https_count: number of unencrypted (http://) links
   - max_url_length: length of the longest URL
   - has_at_symbol: whether any URL contains '@' (redirection trick)
   - suspicious_keyword_count: count of suspicious/urgent words in the email text
"""

import re
import pandas as pd
from typing import Dict, Any, List

# Keywords commonly found inside phishing URLs
SUSPICIOUS_URL_KEYWORDS = [
    "login", "verify", "update", "account", "banking", "secure",
    "signin", "paypal", "password", "confirm", "credential", "security",
    "webmail", "admin", "service", "billing", "wallet", "verification",
]

# Suspicious / urgent words commonly used in phishing email bodies
SUSPICIOUS_EMAIL_KEYWORDS = [
    "urgent", "immediately", "suspended", "locked", "verify", "verify your",
    "password", "credential", "account", "bank", "paypal", "login",
    "click", "update", "confirm", "security", "unauthorized", "unusual activity",
    "act now", "expire", "expired", "limited", "restore", "reactivate",
    "billing", "invoice", "payment", "reward", "prize", "winner", "free",
    "congratulations", "claim", "wire", "transfer", "ssn", "social security",
]


def extract_urls(text: str) -> List[str]:
    """Extract all HTTP/HTTPS/www URLs from a text string using regex."""
    if not isinstance(text, str):
        return []
    url_pattern = r"https?://[^\s<>\"']+|www\.[^\s<>\"']+"
    return re.findall(url_pattern, text)


def extract_url_features(text: str) -> Dict[str, Any]:
    """
    Extracts high-signal security heuristic metrics from URLs inside email text.

    Returns a dictionary with the following keys:
    - url_count
    - has_ip_url
    - suspicious_url_keyword_count
    - non_https_count
    - max_url_length
    - has_at_symbol
    - suspicious_keyword_count
    """
    urls = extract_urls(text)

    url_count = len(urls)
    has_ip = 0
    suspicious_url_kw_count = 0
    non_https_count = 0
    max_length = 0
    has_at_symbol = 0

    ip_pattern = r"https?://\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}"

    for url in urls:
        url_lower = url.lower()

        # Check IP address presence
        if re.search(ip_pattern, url_lower):
            has_ip = 1

        # Count suspicious keywords inside the URL
        for kw in SUSPICIOUS_URL_KEYWORDS:
            if kw in url_lower:
                suspicious_url_kw_count += 1

        # Check unencrypted HTTP
        if url_lower.startswith("http://"):
            non_https_count += 1

        # Track max URL length
        if len(url) > max_length:
            max_length = len(url)

        # Check @ symbol in URL (redirection trick)
        if "@" in url:
            has_at_symbol = 1

    # Count suspicious/urgent keywords in the full email text
    text_lower = text.lower() if isinstance(text, str) else ""
    suspicious_kw_count = 0
    for kw in SUSPICIOUS_EMAIL_KEYWORDS:
        if kw in text_lower:
            suspicious_kw_count += 1

    return {
        "url_count": url_count,
        "has_ip_url": has_ip,
        "suspicious_url_keyword_count": suspicious_url_kw_count,
        "non_https_count": non_https_count,
        "max_url_length": max_length,
        "has_at_symbol": has_at_symbol,
        "suspicious_keyword_count": suspicious_kw_count,
    }


def build_url_feature_dataframe(df: pd.DataFrame, text_column: str) -> pd.DataFrame:
    """Computes the URL/security feature DataFrame for an entire pandas Series of email text."""
    features_list = df[text_column].apply(extract_url_features).tolist()
    return pd.DataFrame(features_list)