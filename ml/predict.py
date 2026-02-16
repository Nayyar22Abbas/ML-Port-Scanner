"""
Prediction module for service classification.

Load trained models and make predictions with confidence scores.
"""

import logging
from pathlib import Path
from typing import Tuple, Optional

import numpy as np
import joblib
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from xgboost import XGBClassifier

from ml.preprocess import clean_banner_text

logger = logging.getLogger(__name__)


class ServicePredictor:
    """Make predictions on service banners using trained model."""
    
    def __init__(
        self,
        model_path: str,
        vectorizer_path: str,
        encoder_path: str
    ):
        """
        Load trained model and preprocessors.
        
        Args:
            model_path (str): Path to saved XGBoost model
            vectorizer_path (str): Path to saved TF-IDF vectorizer
            encoder_path (str): Path to saved label encoder
        """
        try:
            self.model = joblib.load(model_path)
            self.vectorizer = joblib.load(vectorizer_path)
            self.encoder = joblib.load(encoder_path)
            logger.info(f"Loaded model artifacts from {Path(model_path).parent}")
        except FileNotFoundError as e:
            logger.error(f"Model artifact not found: {e}")
            raise
    
    def predict_single(
        self,
        banner: str
    ) -> Tuple[str, float]:
        """
        Predict service for a single banner with confidence.
        
        Args:
            banner (str): Service banner text
        
        Returns:
            Tuple: (predicted_service, confidence_percentage)
        """
        # Clean banner text
        banner_clean = clean_banner_text(banner)
        
        if not banner_clean:
            return ("<Unknown>", 0.0)
        
        # Vectorize
        X = self.vectorizer.transform([banner_clean])
        
        # Predict probabilities
        y_proba = self.model.predict_proba(X)[0]
        
        # Get top prediction and confidence
        class_idx = np.argmax(y_proba)
        service_name = self.encoder.classes_[class_idx]
        confidence = float(y_proba[class_idx] * 100)
        
        return (service_name, confidence)
    
    def predict_batch(
        self,
        banners: list
    ) -> list:
        """
        Predict services for multiple banners.
        
        Args:
            banners (list): List of banner texts
        
        Returns:
            list: List of (service, confidence) tuples
        """
        results = []
        for banner in banners:
            service, confidence = self.predict_single(banner)
            results.append((service, confidence))
        
        return results
    
    def predict_with_alternatives(
        self,
        banner: str,
        top_n: int = 3
    ) -> dict:
        """
        Get top N predictions with confidence scores.
        
        Args:
            banner (str): Service banner text
            top_n (int): Number of top predictions (default: 3)
        
        Returns:
            dict: {
                'primary': (service, confidence),
                'alternatives': [(service, confidence), ...]
            }
        """
        # Clean banner text
        banner_clean = clean_banner_text(banner)
        
        if not banner_clean:
            return {
                'primary': ("<Unknown>", 0.0),
                'alternatives': []
            }
        
        # Vectorize
        X = self.vectorizer.transform([banner_clean])
        
        # Predict probabilities
        y_proba = self.model.predict_proba(X)[0]
        
        # Get top N predictions
        top_indices = np.argsort(y_proba)[-top_n:][::-1]
        
        predictions = [
            (self.encoder.classes_[idx], float(y_proba[idx] * 100))
            for idx in top_indices
        ]
        
        return {
            'primary': predictions[0],
            'alternatives': predictions[1:],
            'all_probabilities': {
                service: float(y_proba[idx] * 100)
                for idx, service in enumerate(self.encoder.classes_)
            }
        }
    
    def get_service_classes(self) -> list:
        """Get list of all service classes the model can predict."""
        return self.encoder.classes_.tolist()


def predict_service(
    banner: str,
    model_dir: str = 'models'
) -> Tuple[str, float]:
    """
    Simple prediction function: load model and predict.
    
    Args:
        banner (str): Service banner text
        model_dir (str): Directory containing model artifacts
    
    Returns:
        Tuple: (predicted_service, confidence_percentage)
    """
    model_path = Path(model_dir) / 'xgb_model.pkl'
    vectorizer_path = Path(model_dir) / 'tfidf_vectorizer.pkl'
    encoder_path = Path(model_dir) / 'label_encoder.pkl'
    
    predictor = ServicePredictor(
        str(model_path),
        str(vectorizer_path),
        str(encoder_path)
    )
    
    return predictor.predict_single(banner)


def batch_predict(
    banners: list,
    model_dir: str = 'models'
) -> list:
    """
    Batch prediction on multiple banners.
    
    Args:
        banners (list): List of banner texts
        model_dir (str): Directory containing model artifacts
    
    Returns:
        list: List of (service, confidence) tuples
    """
    model_path = Path(model_dir) / 'xgb_model.pkl'
    vectorizer_path = Path(model_dir) / 'tfidf_vectorizer.pkl'
    encoder_path = Path(model_dir) / 'label_encoder.pkl'
    
    predictor = ServicePredictor(
        str(model_path),
        str(vectorizer_path),
        str(encoder_path)
    )
    
    return predictor.predict_batch(banners)


if __name__ == '__main__':
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Example usage
    test_banners = [
        "SSH-2.0-OpenSSH_8.2p1 Ubuntu-4ubuntu0.5",
        "HTTP/1.1 200 OK\r\nServer: Apache/2.4.41",
        "220 mail.example.com ESMTP Postfix",
    ]
    
    try:
        predictor = ServicePredictor('models/xgb_model.pkl', 'models/tfidf_vectorizer.pkl', 'models/label_encoder.pkl')
        
        for banner in test_banners:
            service, confidence = predictor.predict_single(banner)
            print(f"Banner: {banner[:50]}...")
            print(f"  Predicted: {service} ({confidence:.2f}%)\n")
    except FileNotFoundError as e:
        print(f"Models not trained yet: {e}")
