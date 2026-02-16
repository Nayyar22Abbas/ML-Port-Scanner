"""
ML CLI Module Entry Point

Run trained models and perform model operations via command line.
"""

import sys
import argparse
import logging
from pathlib import Path

from ml.train import train_model, ServiceClassifierTrainer
from ml.evaluate import evaluate_model, ServiceClassifierEvaluator
from ml.predict import ServicePredictor

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def train_command(args) -> int:
    """Handle training command."""
    try:
        csv_path = Path(args.dataset)
        if not csv_path.exists():
            logger.error(f"Dataset not found: {csv_path}")
            return 1
        
        results = train_model(
            csv_path=str(csv_path),
            model_dir=args.model_dir,
            test_size=args.test_size,
            cv_folds=args.cv
        )
        
        logger.info(f"Model saved to {args.model_dir}/")
        return 0
    except Exception as e:
        logger.error(f"Training failed: {e}")
        return 1


def evaluate_command(args) -> int:
    """Handle evaluation command."""
    try:
        from ml.preprocess import preprocess_dataset
        from ml.train import ServiceClassifierTrainer
        
        model_dir = Path(args.model_dir)
        model_path = model_dir / 'xgb_model.pkl'
        
        if not model_path.exists():
            logger.error(f"Model not found. Train first with: python -m ml train")
            return 1
        
        # Load trained model and data
        trainer = ServiceClassifierTrainer()
        trainer.prepare_data(args.dataset)
        X_train, X_test, y_train, y_test = trainer.get_train_test_sets()
        
        # Evaluate
        evaluator = ServiceClassifierEvaluator(trainer.model, trainer.encoder)
        evaluator.print_evaluation_summary(X_train, y_train, X_test, y_test)
        
        return 0
    except Exception as e:
        logger.error(f"Evaluation failed: {e}")
        return 1


def predict_command(args) -> int:
    """Handle prediction command."""
    try:
        model_dir = Path(args.model_dir)
        model_path = model_dir / 'xgb_model.pkl'
        
        if not model_path.exists():
            logger.error(f"Model not found. Train first with: python -m ml train")
            return 1
        
        predictor = ServicePredictor(
            str(model_dir / 'xgb_model.pkl'),
            str(model_dir / 'tfidf_vectorizer.pkl'),
            str(model_dir / 'label_encoder.pkl')
        )
        
        if args.banner:
            # Single banner prediction
            service, confidence = predictor.predict_single(args.banner)
            print(f"\nBanner: {args.banner[:60]}...")
            print(f"Predicted Service: {service}")
            print(f"Confidence: {confidence:.2f}%\n")
        else:
            # Show available services
            services = predictor.get_service_classes()
            print(f"\nAvailable service classes ({len(services)}):")
            for service in sorted(services):
                print(f"  - {service}")
            print()
        
        return 0
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        return 1


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description='Machine Learning Pipeline for Service Classification',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m ml train                           # Train model with default settings
  python -m ml train --dataset data.csv        # Train on custom dataset
  python -m ml evaluate                        # Evaluate trained model
  python -m ml predict --banner "SSH-2.0"     # Predict single banner
  python -m ml predict                         # List available services
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Command to run')
    
    # Training command
    train_parser = subparsers.add_parser('train', help='Train XGBoost model')
    train_parser.add_argument(
        '--dataset', '-d',
        default='dataset/banners.csv',
        help='Path to labeled banners CSV (default: dataset/banners.csv)'
    )
    train_parser.add_argument(
        '--model-dir', '-m',
        default='models',
        help='Directory to save model artifacts (default: models)'
    )
    train_parser.add_argument(
        '--test-size', '-t',
        type=float,
        default=0.2,
        help='Test set fraction (default: 0.2)'
    )
    train_parser.add_argument(
        '--cv',
        type=int,
        default=5,
        help='Cross-validation folds (default: 5)'
    )
    train_parser.set_defaults(func=train_command)
    
    # Evaluation command
    eval_parser = subparsers.add_parser('evaluate', help='Evaluate trained model')
    eval_parser.add_argument(
        '--dataset', '-d',
        default='dataset/banners.csv',
        help='Path to labeled banners CSV (default: dataset/banners.csv)'
    )
    eval_parser.add_argument(
        '--model-dir', '-m',
        default='models',
        help='Directory with model artifacts (default: models)'
    )
    eval_parser.set_defaults(func=evaluate_command)
    
    # Prediction command
    pred_parser = subparsers.add_parser('predict', help='Make predictions')
    pred_parser.add_argument(
        '--banner', '-b',
        help='Banner text to predict'
    )
    pred_parser.add_argument(
        '--model-dir', '-m',
        default='models',
        help='Directory with model artifacts (default: models)'
    )
    pred_parser.set_defaults(func=predict_command)
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return 0
    
    return args.func(args)


if __name__ == '__main__':
    sys.exit(main())
