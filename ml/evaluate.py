"""
Model evaluation module for service classifier.

Computes accuracy, precision, recall, F1-score, and confusion matrix.
"""

import logging
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from ml.preprocess import preprocess_dataset
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    log_loss
)
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

logger = logging.getLogger(__name__)


class ServiceClassifierEvaluator:
    """Evaluate XGBoost service classifier performance."""
    
    def __init__(
        self,
        model: XGBClassifier,
        encoder: LabelEncoder
    ):
        """
        Initialize evaluator.
        
        Args:
            model (XGBClassifier): Trained XGBoost model
            encoder (LabelEncoder): Label encoder mapping
        """
        self.model = model
        self.encoder = encoder
    
    def evaluate(
        self,
        X: np.ndarray,
        y_true: np.ndarray
    ) -> dict:
        """
        Compute classification metrics.
        
        Args:
            X (np.ndarray): Feature matrix (TF-IDF vectors)
            y_true (np.ndarray): True labels (encoded)
        
        Returns:
            dict: Classification metrics
        """
        # Predictions
        y_pred = self.model.predict(X)
        y_pred_proba = self.model.predict_proba(X)
        
        # Compute metrics
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_true, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
        # Calculate mlogloss (same as XGBoost's eval_metric)
        loss = log_loss(y_true, y_pred_proba)
        
        metrics = {
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'f1_score': float(f1),
            'mlogloss': float(loss)
        }
        
        return metrics
    
    def get_confusion_matrix(
        self,
        X: np.ndarray,
        y_true: np.ndarray
    ) -> pd.DataFrame:
        """
        Compute confusion matrix.
        
        Args:
            X (np.ndarray): Feature matrix (TF-IDF vectors)
            y_true (np.ndarray): True labels (encoded)
        
        Returns:
            pd.DataFrame: Confusion matrix with class labels
        """
        y_pred = self.model.predict(X)
        cm = confusion_matrix(y_true, y_pred)
        
        # Create labeled confusion matrix
        class_labels = self.encoder.classes_
        cm_df = pd.DataFrame(
            cm,
            index=[f'True {label}' for label in class_labels],
            columns=[f'Pred {label}' for label in class_labels]
        )
        
        return cm_df
    
    def get_classification_report(
        self,
        X: np.ndarray,
        y_true: np.ndarray
    ) -> str:
        """
        Get detailed classification report.
        
        Args:
            X (np.ndarray): Feature matrix (TF-IDF vectors)
            y_true (np.ndarray): True labels (encoded)
        
        Returns:
            str: Formatted classification report
        """
        y_pred = self.model.predict(X)
        report = classification_report(
            y_true, y_pred,
            target_names=self.encoder.classes_,
            digits=4
        )
        
        return report
    
    def get_feature_importance(self, top_n: int = 20) -> pd.DataFrame:
        """
        Get top N important features.
        
        Args:
            top_n (int): Number of top features to return
        
        Returns:
            pd.DataFrame: Feature importance scores
        """
        importances = self.model.feature_importances_
        indices = np.argsort(importances)[-top_n:][::-1]
        
        importance_df = pd.DataFrame({
            'feature_index': indices,
            'importance': importances[indices]
        })
        
        return importance_df
    
    def print_evaluation_summary(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        metrics_only: bool = False,
        show_confusion_matrix: bool = True,
        show_classification_report: bool = True,
        show_feature_importance: bool = True
    ) -> None:
        """
        Print comprehensive evaluation summary.
        
        Args:
            X_train (np.ndarray): Training features
            y_train (np.ndarray): Training labels
            X_test (np.ndarray): Test features
            y_test (np.ndarray): Test labels
            metrics_only (bool): If True, only show metrics (ignores other flags)
            show_confusion_matrix (bool): Show confusion matrix
            show_classification_report (bool): Show classification report
            show_feature_importance (bool): Show feature importance
        """
        print("\n" + "="*70)
        print("MODEL EVALUATION SUMMARY")
        print("="*70)
        
        # Training metrics
        train_metrics = self.evaluate(X_train, y_train)
        print("\n[TRAINING SET PERFORMANCE]")
        print(f"  Accuracy:  {train_metrics['accuracy']:.4f}")
        print(f"  Precision: {train_metrics['precision']:.4f}")
        print(f"  Recall:    {train_metrics['recall']:.4f}")
        print(f"  F1-Score:  {train_metrics['f1_score']:.4f}")
        print(f"  MLogloss:  {train_metrics['mlogloss']:.4f}")
        
        # Test metrics
        test_metrics = self.evaluate(X_test, y_test)
        print("\n[TEST SET PERFORMANCE]")
        print(f"  Accuracy:  {test_metrics['accuracy']:.4f}")
        print(f"  Precision: {test_metrics['precision']:.4f}")
        print(f"  Recall:    {test_metrics['recall']:.4f}")
        print(f"  F1-Score:  {test_metrics['f1_score']:.4f}")
        print(f"  MLogloss:  {test_metrics['mlogloss']:.4f}")
        
        # Only show metrics if metrics_only flag is True
        if metrics_only:
            print("\n" + "="*70)
            return
        
        # Confusion matrix
        if show_confusion_matrix:
            print("\n[CONFUSION MATRIX (Test Set)]")
            cm_df = self.get_confusion_matrix(X_test, y_test)
            print(cm_df.to_string())
        
        # Classification report
        if show_classification_report:
            print("\n[CLASSIFICATION REPORT (Test Set)]")
            report = self.get_classification_report(X_test, y_test)
            print(report)
        
        # Feature importance
        if show_feature_importance:
            print("[TOP 20 IMPORTANT FEATURES]")
            importance_df = self.get_feature_importance(top_n=20)
            print(importance_df.to_string(index=False))
        
        print("\n" + "="*70)


def evaluate_model(
    model_path: str,
    vectorizer_path: str,
    encoder_path: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray
) -> dict:
    """
    Load model and compute evaluation metrics.
    
    Args:
        model_path (str): Path to saved XGBoost model
        vectorizer_path (str): Path to saved TF-IDF vectorizer
        encoder_path (str): Path to saved label encoder
        X_train (np.ndarray): Training features
        y_train (np.ndarray): Training labels
        X_test (np.ndarray): Test features
        y_test (np.ndarray): Test labels
    
    Returns:
        dict: Evaluation results
    """
    import joblib
    
    model = joblib.load(model_path)
    encoder = joblib.load(encoder_path)
    
    evaluator = ServiceClassifierEvaluator(model, encoder)
    evaluator.print_evaluation_summary(X_train, y_train, X_test, y_test, metrics_only=True)
    
    return {
        'model': model,
        'evaluator': evaluator
    }


if __name__ == '__main__':
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
