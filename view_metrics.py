import numpy as np
import joblib
from pathlib import Path
from ml.preprocess import preprocess_dataset
from ml.evaluate import ServiceClassifierEvaluator
from sklearn.model_selection import train_test_split

# Paths to your saved model files
model_dir = Path('models')
model_path = model_dir / 'xgb_model.pkl'
vectorizer_path = model_dir / 'tfidf_vectorizer.pkl'
encoder_path = model_dir / 'label_encoder.pkl'

# Load model and components
model = joblib.load(model_path)
vectorizer = joblib.load(vectorizer_path)
encoder = joblib.load(encoder_path)

# Load and preprocess data (returns X_tfidf, y_encoded, df, vectorizer, encoder)
X_tfidf, y, df, _, _ = preprocess_dataset('dataset/banners.csv')

# Split into train/test (same way as training)
X_train, X_test, y_train, y_test = train_test_split(
    X_tfidf, y, test_size=0.2, random_state=42
)

# Debug: check prediction probabilities
y_pred_proba_test = model.predict_proba(X_test)
print(f"Test set probabilities shape: {y_pred_proba_test.shape}")
print(f"Min probability: {y_pred_proba_test.min():.6f}")
print(f"Max probability: {y_pred_proba_test.max():.6f}")
print(f"Sample probabilities (first 5 rows):\n{y_pred_proba_test[:5]}")
print()

# View metrics
evaluator = ServiceClassifierEvaluator(model, encoder)
evaluator.print_evaluation_summary(X_train, y_train, X_test, y_test, metrics_only=True)
