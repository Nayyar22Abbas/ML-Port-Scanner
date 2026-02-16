"""
Data preprocessing module for banner text vectorization.

Handles text cleaning, TF-IDF vectorization, and label encoding.
"""

import csv
import logging
import re
import string
from pathlib import Path
from typing import Tuple, List, Optional

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder

logger = logging.getLogger(__name__)


def clean_banner_text(text: Optional[str]) -> str:
    """
    Clean banner text for ML feature extraction.
    
    Args:
        text (Optional[str]): Raw banner text
    
    Returns:
        str: Cleaned banner text
    """
    if not text or not isinstance(text, str):
        return ""
    
    # Lowercase
    text = text.lower()
    
    # Remove non-printable characters
    text = ''.join(char for char in text if char.isprintable())
    
    # Remove multiple spaces/tabs/newlines
    text = re.sub(r'\s+', ' ', text)
    
    # Remove leading/trailing whitespace
    text = text.strip()
    
    return text


def load_dataset(csv_path: str) -> pd.DataFrame:
    """
    Load banners dataset from CSV.
    
    Expected columns: port, banner, timestamp, service_label
    
    Args:
        csv_path (str): Path to CSV file
    
    Returns:
        pd.DataFrame: Loaded dataset
    
    Raises:
        FileNotFoundError: If CSV file doesn't exist
        ValueError: If required columns are missing
    """
    csv_file = Path(csv_path)
    
    if not csv_file.exists():
        raise FileNotFoundError(f"Dataset file not found: {csv_path}")
    
    try:
        df = pd.read_csv(csv_file)
    except Exception as e:
        raise ValueError(f"Error reading CSV file: {e}")
    
    # Validate required columns
    required_cols = ['port', 'banner', 'service_label']
    missing_cols = [col for col in required_cols if col not in df.columns]
    
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    
    logger.info(f"Loaded {len(df)} samples from {csv_path}")
    
    return df


def remove_empty_labels(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove rows with missing service_label or banner.
    
    Args:
        df (pd.DataFrame): Dataset
    
    Returns:
        pd.DataFrame: Cleaned dataset
    """
    initial_count = len(df)
    
    # Remove rows with null/empty labels
    df = df[df['service_label'].notna()]
    df = df[df['service_label'].str.strip() != '']
    
    # Remove rows with null/empty banners
    df = df[df['banner'].notna()]
    df = df[df['banner'].astype(str).str.strip() != '']
    
    removed_count = initial_count - len(df)
    
    if removed_count > 0:
        logger.info(f"Removed {removed_count} rows with empty labels or banners")
    
    return df.reset_index(drop=True)


def create_tfidf_vectorizer(
    ngram_range: Tuple[int, int] = (1, 2),
    max_features: int = 5000,
    min_df: int = 2,
    max_df: float = 0.9
) -> TfidfVectorizer:
    """
    Create a configured TF-IDF vectorizer.
    
    Args:
        ngram_range (Tuple[int, int]): N-gram range (default: (1, 2))
        max_features (int): Maximum features (default: 5000)
        min_df (int): Minimum document frequency (default: 2)
        max_df (float): Maximum document frequency (default: 0.9)
    
    Returns:
        TfidfVectorizer: Configured vectorizer
    """
    return TfidfVectorizer(
        ngram_range=ngram_range,
        max_features=max_features,
        min_df=min_df,
        max_df=max_df,
        lowercase=False,  # Pre-lowercased in clean_banner_text()
        token_pattern=r'(?u)\b\w+\b'  # Alphanumeric tokens
    )


def vectorize_banners(
    banners: List[str],
    vectorizer: Optional[TfidfVectorizer] = None,
    fit: bool = True
) -> Tuple:
    """
    Convert banner text to TF-IDF feature vectors.
    
    Args:
        banners (List[str]): List of banner texts
        vectorizer (Optional[TfidfVectorizer]): Pre-fitted vectorizer
        fit (bool): Whether to fit vectorizer (True) or transform (False)
    
    Returns:
        Tuple: (X_tfidf, vectorizer)
    """
    if vectorizer is None:
        vectorizer = create_tfidf_vectorizer()
    
    if fit:
        X_tfidf = vectorizer.fit_transform(banners)
        logger.info(f"TF-IDF vectorized {len(banners)} banners into {X_tfidf.shape[1]} features")
    else:
        X_tfidf = vectorizer.transform(banners)
    
    return X_tfidf, vectorizer


def encode_labels(
    labels: List[str],
    encoder: Optional[LabelEncoder] = None,
    fit: bool = True
) -> Tuple:
    """
    Encode categorical labels to integers.
    
    Args:
        labels (List[str]): List of service labels
        encoder (Optional[LabelEncoder]): Pre-fitted encoder
        fit (bool): Whether to fit encoder (True) or transform (False)
    
    Returns:
        Tuple: (y_encoded, encoder)
    """
    if encoder is None:
        encoder = LabelEncoder()
    
    if fit:
        y_encoded = encoder.fit_transform(labels)
        logger.info(f"Encoded {len(encoder.classes_)} unique service classes: {list(encoder.classes_)}")
    else:
        y_encoded = encoder.transform(labels)
    
    return y_encoded, encoder


def preprocess_dataset(
    csv_path: str,
    vectorizer: Optional[TfidfVectorizer] = None,
    encoder: Optional[LabelEncoder] = None,
    fit: bool = True
) -> Tuple:
    """
    Complete preprocessing pipeline: load, clean, vectorize, encode.
    
    Args:
        csv_path (str): Path to CSV dataset
        vectorizer (Optional[TfidfVectorizer]): Pre-fitted TF-IDF vectorizer
        encoder (Optional[LabelEncoder]): Pre-fitted label encoder
        fit (bool): Whether to fit vectorizer/encoder (True) or transform (False)
    
    Returns:
        Tuple: (X_tfidf, y_encoded, df, vectorizer, encoder)
    """
    # Load dataset
    df = load_dataset(csv_path)
    
    # Remove empty labels and banners
    df = remove_empty_labels(df)
    
    # Clean banner text
    df['banner_clean'] = df['banner'].apply(clean_banner_text)
    
    # Vectorize banners
    X_tfidf, vectorizer = vectorize_banners(df['banner_clean'].tolist(), vectorizer, fit)
    
    # Encode labels
    y_encoded, encoder = encode_labels(df['service_label'].tolist(), encoder, fit)
    
    logger.info(f"Preprocessing complete: {X_tfidf.shape[0]} samples, {X_tfidf.shape[1]} features")
    
    return X_tfidf, y_encoded, df, vectorizer, encoder


def get_label_distribution(df: pd.DataFrame) -> dict:
    """
    Get label distribution statistics.
    
    Args:
        df (pd.DataFrame): Dataset with 'service_label' column
    
    Returns:
        dict: Label counts and percentages
    """
    label_counts = df['service_label'].value_counts()
    total_samples = len(df)
    
    distribution = {
        label: {
            'count': int(count),
            'percentage': float((count / total_samples) * 100)
        }
        for label, count in label_counts.items()
    }
    
    return distribution
