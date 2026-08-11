"""
Data Loader and Preprocessing Module for Phishing Email Detection.

Handles:
- Loading the raw Phishing_Email.csv dataset
- Removing unnecessary index columns (e.g. "Unnamed: 0")
- Handling missing email text
- Removing duplicate email entries
- Converting labels to binary (Safe Email = 0, Phishing Email = 1)
- Performing a reproducible stratified 80/20 train/test split (random_state=42)
"""

import os
import pandas as pd
from typing import Tuple, Dict, Any
from sklearn.model_selection import train_test_split

# Column names used by the Phishing_Email.csv dataset
TEXT_COLUMN = "Email Text"
LABEL_COLUMN = "Email Type"

# Label mapping: original string label -> binary integer
LABEL_MAPPING = {
    "Safe Email": 0,
    "Phishing Email": 1,
}


def load_and_preprocess_dataset(
    csv_path: str,
    text_col: str = TEXT_COLUMN,
    label_col: str = LABEL_COLUMN,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Loads the raw CSV dataset and returns a cleaned DataFrame plus metadata.

    Cleaning steps:
    1. Removes the unnecessary "Unnamed: 0" index column if present.
    2. Drops rows with missing email text (16 rows in the raw dataset).
    3. Removes duplicate email entries (based on the email text).
    4. Converts labels to binary: Safe Email -> 0, Phishing Email -> 1.

    Returns:
        df: cleaned DataFrame with columns [text, label]
        stats: dictionary with dataset metadata (row counts, duplicates removed, etc.)
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Dataset file not found at path: {csv_path}. "
            "Please provide a valid dataset CSV file."
        )

    df = pd.read_csv(csv_path)
    initial_count = len(df)

    # 1. Remove unnecessary index columns (e.g. "Unnamed: 0")
    index_cols = [c for c in df.columns if c.startswith("Unnamed:")]
    if index_cols:
        df = df.drop(columns=index_cols)

    # 2. Handle missing email text (drop rows with no text)
    missing_text_before = int(df[text_col].isna().sum())
    df = df.dropna(subset=[text_col])
    missing_text_removed = missing_text_before

    # 3. Remove duplicate email entries
    df = df.drop_duplicates(subset=[text_col])
    duplicates_removed = initial_count - len(df) - missing_text_removed

    # 4. Convert labels to binary
    df = df[df[label_col].isin(LABEL_MAPPING.keys())].copy()
    df["label"] = df[label_col].map(LABEL_MAPPING)
    df = df.rename(columns={text_col: "text"})
    df = df[["text", "label"]].reset_index(drop=True)

    cleaned_count = len(df)

    # Class distribution after cleaning
    class_distribution = df["label"].value_counts().sort_index().to_dict()

    stats = {
        "initial_rows": initial_count,
        "missing_text_removed": missing_text_removed,
        "duplicates_removed": duplicates_removed,
        "cleaned_rows": cleaned_count,
        "class_distribution": class_distribution,
        "columns": list(df.columns),
    }

    return df, stats


def split_dataset(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """
    Performs a reproducible stratified 80/20 train/test split.

    Stratification preserves the Safe/Phishing class ratio in both splits.
    random_state=42 guarantees the same split every run (no data leakage).
    """
    X = df["text"]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    return X_train, X_test, y_train, y_test