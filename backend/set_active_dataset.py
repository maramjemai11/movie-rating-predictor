"""Set or replace the project's sample dataset.

This script copies a CSV into `data/raw/movie_reviews_sample.csv` so the
project uses it as the default sample for training and demos.

Usage:
    python set_active_dataset.py --source ../data/raw/my_big_dataset.csv

If --preprocess is provided the script will run the preprocessor and write
`data/processed/processed_movie_reviews.csv` as well.
"""

import argparse
import logging
import os
import shutil

from app.services.data_collector import MovieDataCollector
from app.services.data_preprocessor import MovieDataPreprocessor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main(source: str, preprocess: bool = False):
    collector = MovieDataCollector()

    if not os.path.exists(source):
        logger.error("Source file not found: %s", source)
        return

    dest = os.path.join(collector.raw_dir, 'movie_reviews_sample.csv')
    shutil.copy2(source, dest)
    logger.info("Copied %s -> %s", source, dest)

    if preprocess:
        logger.info("Running preprocessing and saving processed dataset...")
        pre = MovieDataPreprocessor()
        df = pre.preprocess_dataset(pre.processed_df_from_csv(dest) if hasattr(pre, 'processed_df_from_csv') else __import__('pandas').read_csv(dest))
        processed_path = os.path.join(collector.processed_dir, 'processed_movie_reviews.csv')
        df.to_csv(processed_path, index=False)
        logger.info("Processed dataset saved to: %s", processed_path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', '-s', required=True, help='Path to source CSV to set as active sample')
    parser.add_argument('--preprocess', action='store_true', help='Run preprocessing and save processed CSV')
    args = parser.parse_args()

    main(args.source, preprocess=args.preprocess)
