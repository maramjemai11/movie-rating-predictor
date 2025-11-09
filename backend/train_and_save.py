"""Train models and save vectorizers + best model to models/saved/.

Usage:
    python train_and_save.py [--tune]

This script is intentionally lightweight so contributors can run it
locally without heavy external datasets. It uses `MovieDataCollector`
to create a small sample dataset if none exists, runs preprocessing,
fits TF-IDF/count vectorizers, trains multiple sklearn models defined
in `ModelTrainer`, optionally runs hyperparameter tuning, and saves
artifacts to `models/saved/` and `models/trained/`.
"""

import argparse
import logging
import os

from app.services.data_collector import MovieDataCollector
from app.services.data_preprocessor import MovieDataPreprocessor
from app.services.feature_extractor import FeatureExtractor
from app.services.model_trainer import ModelTrainer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main(tune: bool = False, data_path: str | None = None):
    # Prepare data
    collector = MovieDataCollector()
    sample_path = os.path.join(collector.raw_dir, "movie_reviews_sample.csv")
    if not os.path.exists(sample_path):
        logger.info("No sample dataset found — creating one...")
        collector.download_sample_dataset()

    # If user provided a custom data path, try to load that first
    if data_path:
        if os.path.exists(data_path):
            logger.info(f"Using provided dataset: {data_path}")
            df = collector.load_dataset(data_path)
        else:
            logger.error(f"Provided data path does not exist: {data_path}")
            return
    else:
        df = collector.load_dataset(sample_path)
    if df.empty:
        logger.error("No data available for training. Exiting.")
        return

    # Preprocess
    preprocessor = MovieDataPreprocessor()
    processed = preprocessor.preprocess_dataset(df)

    # Feature extraction: fit vectorizers on processed data
    extractor = FeatureExtractor(max_features=1000)
    X, tfidf_feats, ling_feats = extractor.extract_all_features(processed)

    # Labels
    y = processed['rating'].values

    # Train models
    trainer = ModelTrainer(models_dir="../../models/trained")
    results = trainer.train_models(X, y)

    # Optional hyperparameter tuning for a chosen model
    if tune:
        # Tune random_forest as an example
        tune_res = trainer.hyperparameter_tuning(X, y, model_name='random_forest')
        logger.info(f"Tuning results: {tune_res}")

    # Save vectorizers and scaler
    extractor.save_vectorizers(save_dir='../../models/saved')

    # Save models
    trainer.save_models()

    # Print summary
    comp = trainer.get_model_comparison()
    logger.info("\nModel performance summary:\n%s", comp)
    logger.info("Best model: %s", trainer.best_model)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--tune', action='store_true', help='Run hyperparameter tuning (long)')
    parser.add_argument('--data', help='Path to a CSV dataset to train on (optional)')
    args = parser.parse_args()

    main(tune=args.tune, data_path=args.data)
