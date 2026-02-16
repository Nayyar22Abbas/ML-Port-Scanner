"""
Model training module for XGBoost service classifier.

Handles train/test split, model training, and cross-validation.
"""

import logging
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from xgboost import XGBClassifier
import joblib

from ml.preprocess import preprocess_dataset

logger = logging.getLogger(__name__)


class ServiceClassifierTrainer:
    """Train XGBoost classifier for service classification."""
    
    def __init__(
        self,
        n_estimators: int = 300,
        max_depth: int = 6,
        learning_rate: float = 0.1,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        random_state: int = 42
    ):
        """
        Initialize trainer with hyperparameters.
        
        Args:
            n_estimators (int): Number of boosting rounds
            max_depth (int): Maximum tree depth
            learning_rate (float): Boosting learning rate
            subsample (float): Subsample ratio of training instances
            colsample_bytree (float): Subsample ratio of features
            random_state (int): Random seed
        """
        self.random_state = random_state
        self.model = XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            objective="multi:softprob",
            eval_metric="mlogloss",
            random_state=random_state,
            verbosity=1,
            n_jobs=-1  # Use all CPU cores
        )
        self.vectorizer = None
        self.encoder = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
    
    def prepare_data(
        self,
        csv_path: str,
        test_size: float = 0.2
    ) -> None:
        """
        Load and prepare training/test data.
        
        Args:
            csv_path (str): Path to labeled banners CSV
            test_size (float): Test set fraction (default: 0.2)
        """
        logger.info(f"Preparing data from {csv_path}")
        
        # Preprocess dataset
        X, y, df, vectorizer, encoder = preprocess_dataset(csv_path, fit=True)
        
        self.vectorizer = vectorizer
        self.encoder = encoder
        
        # Display label distribution
        label_dist = df['service_label'].value_counts()
        logger.info(f"Label distribution:\n{label_dist}")
        
        # Train/test split with stratification
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y,
            test_size=test_size,
            random_state=self.random_state,
            stratify=y
        )
        
        logger.info(
            f"Train set: {self.X_train.shape[0]} samples, "
            f"Test set: {self.X_test.shape[0]} samples"
        )
    
    def train(self, eval_set: bool = True) -> dict:
        """
        Train XGBoost model on prepared data.
        
        Args:
            eval_set (bool): Include eval_metric on test set
        
        Returns:
            dict: Training results/history
        """
        if self.X_train is None:
            raise RuntimeError("Data not prepared. Call prepare_data() first.")
        
        logger.info("Starting XGBoost model training...")
        
        eval_set_data = None
        if eval_set:
            eval_set_data = [(self.X_test, self.y_test)]
        
        self.model.fit(
            self.X_train, self.y_train,
            eval_set=eval_set_data,
            verbose=True
        )
        
        logger.info("Model training complete")
        
        return {
            'n_estimators': self.model.n_estimators,
            'classes': self.encoder.classes_.tolist()
        }
    
    def cross_validate(self, cv: int = 5) -> dict:
        """
        Perform k-fold cross-validation.
        
        Args:
            cv (int): Number of folds (default: 5)
        
        Returns:
            dict: Cross-validation results
        """
        if self.X_train is None:
            raise RuntimeError("Data not prepared. Call prepare_data() first.")
        
        logger.info(f"Running {cv}-fold cross-validation...")
        
        cv_scores = cross_val_score(
            self.model, self.X_train, self.y_train,
            cv=cv,
            scoring='accuracy',
            n_jobs=-1
        )
        
        logger.info(
            f"Cross-validation results:\n"
            f"  Mean accuracy: {cv_scores.mean():.4f}\n"
            f"  Std deviation: {cv_scores.std():.4f}\n"
            f"  Fold scores: {[f'{score:.4f}' for score in cv_scores]}"
        )
        
        return {
            'mean_accuracy': float(cv_scores.mean()),
            'std_accuracy': float(cv_scores.std()),
            'fold_scores': cv_scores.tolist()
        }
    
    def get_train_test_sets(self) -> Tuple:
        """
        Get prepared train/test data.
        
        Returns:
            Tuple: (X_train, X_test, y_train, y_test)
        """
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def get_model(self) -> XGBClassifier:
        """Get trained model."""
        return self.model
    
    def save_artifacts(self, model_dir: str) -> None:
        """
        Save trained model and preprocessors to disk.
        
        Args:
            model_dir (str): Directory to save artifacts
        """
        model_path = Path(model_dir)
        model_path.mkdir(parents=True, exist_ok=True)
        
        files = {
            'xgb_model.pkl': self.model,
            'tfidf_vectorizer.pkl': self.vectorizer,
            'label_encoder.pkl': self.encoder
        }
        
        for filename, obj in files.items():
            filepath = model_path / filename
            joblib.dump(obj, filepath)
            logger.info(f"Saved {filename} to {filepath}")


def train_model(
    csv_path: str,
    model_dir: str,
    test_size: float = 0.2,
    cv_folds: int = 5
) -> dict:
    """
    Complete training pipeline: load, train, validate, save.
    
    Args:
        csv_path (str): Path to labeled dataset CSV
        model_dir (str): Directory to save model artifacts
        test_size (float): Test set fraction
        cv_folds (int): Number of cross-validation folds
    
    Returns:
        dict: Training metrics and results
    """
    logger.info("="*60)
    logger.info("Starting Model Training Pipeline")
    logger.info("="*60)
    
    # Initialize trainer
    trainer = ServiceClassifierTrainer()
    
    # Prepare data
    trainer.prepare_data(csv_path, test_size=test_size)
    
    # Train model
    train_results = trainer.train()
    
    # Cross-validation
    cv_results = trainer.cross_validate(cv=cv_folds)
    
    # Save artifacts
    trainer.save_artifacts(model_dir)
    
    logger.info("="*60)
    logger.info("Training Pipeline Complete")
    logger.info("="*60)
    
    return {
        'train_results': train_results,
        'cv_results': cv_results,
        'trainer': trainer
    }


if __name__ == '__main__':
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    results = train_model(
        csv_path='dataset/banners.csv',
        model_dir='models',
        cv_folds=5
    )
