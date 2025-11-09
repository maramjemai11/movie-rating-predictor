"""
Data Collection Service for Movie Rating Prediction
Collects movie reviews from various sources
"""

import pandas as pd
import requests
import time
import os
from bs4 import BeautifulSoup
import json
from typing import List, Dict, Optional
import logging
import shutil
from urllib.parse import urlparse

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MovieDataCollector:
    """Collects movie review data from various sources

    By default the collector uses a project-local `data/` folder (located at the
    repository root). This avoids relative-path confusion when running scripts
    from the `backend/` directory.
    """

    def __init__(self, data_dir: str = None):
        if data_dir is None:
            # Resolve project root relative to this file (backend/app/services/...)
            project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
            data_dir = os.path.join(project_root, 'data')

        self.data_dir = data_dir
        self.raw_dir = os.path.join(data_dir, "raw")
        self.processed_dir = os.path.join(data_dir, "processed")

        # Create directories if they don't exist
        os.makedirs(self.raw_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
    
    def download_sample_dataset(self) -> str:
        """
        Download a sample movie review dataset
        For demo purposes, we'll create a synthetic dataset
        """
        logger.info("Creating sample movie review dataset...")
        
        # Sample movie reviews with ratings (1-10 scale)
        sample_data = [
            {"movie": "The Dark Knight", "review": "Absolutely brilliant! Heath Ledger's Joker is phenomenal. The action sequences are incredible and the story is gripping from start to finish.", "rating": 9, "sentiment": "positive"},
            {"movie": "The Dark Knight", "review": "Overrated. Too dark and depressing. The plot is confusing and the movie drags on forever.", "rating": 4, "sentiment": "negative"},
            {"movie": "The Dark Knight", "review": "Good movie but not as great as everyone says. Decent acting and cinematography.", "rating": 6, "sentiment": "neutral"},
            {"movie": "Inception", "review": "Mind-bending masterpiece! Christopher Nolan at his finest. The concept is brilliant and execution is flawless.", "rating": 9, "sentiment": "positive"},
            {"movie": "Inception", "review": "Too confusing and pretentious. The plot makes no sense and it's just trying to be clever.", "rating": 3, "sentiment": "negative"},
            {"movie": "Inception", "review": "Interesting concept but hard to follow. Good visuals and acting though.", "rating": 7, "sentiment": "neutral"},
            {"movie": "Pulp Fiction", "review": "Tarantino's best work! Amazing dialogue, great characters, and perfect storytelling.", "rating": 10, "sentiment": "positive"},
            {"movie": "Pulp Fiction", "review": "Violent and pointless. The non-linear structure is annoying and the characters are unlikeable.", "rating": 2, "sentiment": "negative"},
            {"movie": "Pulp Fiction", "review": "Classic film with great dialogue. Some scenes are disturbing but overall well made.", "rating": 8, "sentiment": "positive"},
            {"movie": "The Godfather", "review": "Perfect cinema! Marlon Brando and Al Pacino deliver incredible performances. Masterpiece!", "rating": 10, "sentiment": "positive"},
            {"movie": "The Godfather", "review": "Boring and overrated. Too long and slow-paced. Not my cup of tea.", "rating": 3, "sentiment": "negative"},
            {"movie": "The Godfather", "review": "Well-acted crime drama. Good story but a bit slow in parts.", "rating": 7, "sentiment": "neutral"},
            {"movie": "Avatar", "review": "Visually stunning! James Cameron creates an amazing world. The 3D effects are incredible.", "rating": 8, "sentiment": "positive"},
            {"movie": "Avatar", "review": "Beautiful visuals but weak story. The plot is predictable and the characters are flat.", "rating": 5, "sentiment": "neutral"},
            {"movie": "Avatar", "review": "Overhyped garbage. Just a pretty movie with no substance. Waste of time.", "rating": 2, "sentiment": "negative"},
            {"movie": "Titanic", "review": "Epic romance! Leonardo and Kate have amazing chemistry. The ending is heartbreaking.", "rating": 9, "sentiment": "positive"},
            {"movie": "Titanic", "review": "Cheesy love story with bad dialogue. The special effects are good but the story is weak.", "rating": 4, "sentiment": "negative"},
            {"movie": "Titanic", "review": "Good historical drama with romance elements. Well-made but a bit melodramatic.", "rating": 7, "sentiment": "neutral"},
            {"movie": "Star Wars", "review": "Iconic space opera! The original trilogy is pure magic. Great characters and story.", "rating": 9, "sentiment": "positive"},
            {"movie": "Star Wars", "review": "Overrated sci-fi. The special effects are dated and the story is simple.", "rating": 5, "sentiment": "neutral"},
            {"movie": "The Matrix", "review": "Revolutionary sci-fi! The concept is brilliant and the action is mind-blowing.", "rating": 9, "sentiment": "positive"},
            {"movie": "The Matrix", "review": "Confusing and pretentious. Too much philosophy and not enough action.", "rating": 4, "sentiment": "negative"},
            {"movie": "Forrest Gump", "review": "Heartwarming story! Tom Hanks delivers an amazing performance. Touching and inspiring.", "rating": 9, "sentiment": "positive"},
            {"movie": "Forrest Gump", "review": "Sentimental garbage. Too sappy and unrealistic. Not believable at all.", "rating": 3, "sentiment": "negative"},
            {"movie": "The Shawshank Redemption", "review": "Perfect film! Amazing story of hope and friendship. Timeless classic.", "rating": 10, "sentiment": "positive"},
            {"movie": "The Shawshank Redemption", "review": "Boring prison drama. Too slow and depressing. Nothing special about it.", "rating": 4, "sentiment": "negative"},
            {"movie": "Jurassic Park", "review": "Amazing dinosaur movie! Spielberg creates magic. The effects still hold up today.", "rating": 8, "sentiment": "positive"},
            {"movie": "Jurassic Park", "review": "Good effects but weak characters. The story is predictable and the acting is mediocre.", "rating": 6, "sentiment": "neutral"},
            {"movie": "E.T.", "review": "Magical family film! Spielberg's masterpiece. Heartwarming and unforgettable.", "rating": 9, "sentiment": "positive"},
            {"movie": "E.T.", "review": "Childish and boring. The alien looks fake and the story is too simple.", "rating": 3, "sentiment": "negative"}
        ]
        
        # Convert to DataFrame
        df = pd.DataFrame(sample_data)
        
        # Save to CSV
        file_path = os.path.join(self.raw_dir, "movie_reviews_sample.csv")
        df.to_csv(file_path, index=False)
        
        logger.info(f"Sample dataset created with {len(df)} reviews")
        logger.info(f"Dataset saved to: {file_path}")
        
        return file_path

    def import_dataset(self, source_path: str) -> str:
        """Copy a local CSV dataset into the raw data directory and return the new path.

        The function will validate the file exists and has a .csv extension. It does not
        perform content validation beyond attempting to read with pandas.
        """
        try:
            if not os.path.exists(source_path):
                raise FileNotFoundError(f"Source file not found: {source_path}")

            if not source_path.lower().endswith('.csv'):
                raise ValueError("Only CSV files are supported for import at this time.")

            dest_path = os.path.join(self.raw_dir, os.path.basename(source_path))
            shutil.copy2(source_path, dest_path)

            # Quick read to ensure it's parseable
            pd.read_csv(dest_path, nrows=5)

            logger.info(f"Imported dataset to: {dest_path}")
            return dest_path
        except Exception as e:
            logger.error(f"Error importing dataset: {e}")
            raise

    def download_csv(self, url: str, filename: Optional[str] = None, timeout: int = 30) -> str:
        """Download a CSV from a direct URL into the raw directory.

        Note: This supports direct CSV links (e.g., raw GitHub URLs). It does not
        support sites that require scraping or API auth (e.g., Kaggle) unless you
        provide an authenticated URL.
        """
        try:
            if not filename:
                path = urlparse(url).path
                filename = os.path.basename(path) or 'downloaded_dataset.csv'

            dest_path = os.path.join(self.raw_dir, filename)

            logger.info(f"Downloading dataset from {url} to {dest_path}...")
            resp = requests.get(url, stream=True, timeout=timeout)
            resp.raise_for_status()

            with open(dest_path, 'wb') as fh:
                for chunk in resp.iter_content(chunk_size=8192):
                    if chunk:
                        fh.write(chunk)

            # Quick parse check
            pd.read_csv(dest_path, nrows=5)

            logger.info(f"Downloaded dataset to: {dest_path}")
            return dest_path
        except Exception as e:
            logger.error(f"Error downloading CSV: {e}")
            raise
    
    def load_dataset(self, file_path: str) -> pd.DataFrame:
        """Load dataset from file"""
        try:
            df = pd.read_csv(file_path)
            logger.info(f"Loaded dataset with {len(df)} rows")
            return df
        except Exception as e:
            logger.error(f"Error loading dataset: {e}")
            return pd.DataFrame()
    
    def import_imdb_dataset(self, imdb_dir: str = None) -> pd.DataFrame:
        """Import and process the IMDB dataset.
        
        Args:
            imdb_dir: Path to the extracted IMDB dataset directory. If None,
                     looks in the backend directory.
        
        Returns:
            DataFrame containing processed reviews and ratings
        """
        if imdb_dir is None:
            # Look in backend directory by default
            backend_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
            imdb_dir = os.path.join(backend_dir, 'aclImdb')
        
        if not os.path.exists(imdb_dir):
            raise FileNotFoundError(f"IMDB dataset directory not found at: {imdb_dir}")
        
        logger.info("Processing IMDB dataset...")
        reviews = []
        
        # Process training data
        for sentiment in ['pos', 'neg']:
            path = os.path.join(imdb_dir, 'train', sentiment)
            if not os.path.exists(path):
                continue
                
            # Each file in the directory is a review
            for filename in os.listdir(path):
                if not filename.endswith('.txt'):
                    continue
                    
                # Rating is encoded in filename (pattern: '<id>_<rating>.txt').
                # Use rsplit to be robust to IDs containing underscores.
                try:
                    rating_str = filename.rsplit('_', 1)[1].split('.')[0]
                    rating = int(rating_str)
                except Exception:
                    # If parsing fails, set rating to None and continue.
                    rating = None
                
                with open(os.path.join(path, filename), 'r', encoding='utf-8') as f:
                    review = f.read().strip()
                
                reviews.append({
                    'review': review,
                    'rating': rating,
                    'sentiment': 'positive' if sentiment == 'pos' else 'negative',
                    'split': 'train'
                })
        
        # Process test data
        for sentiment in ['pos', 'neg']:
            path = os.path.join(imdb_dir, 'test', sentiment)
            if not os.path.exists(path):
                continue
                
            for filename in os.listdir(path):
                if not filename.endswith('.txt'):
                    continue
                    
                try:
                    rating_str = filename.rsplit('_', 1)[1].split('.')[0]
                    rating = int(rating_str)
                except Exception:
                    rating = None
                
                with open(os.path.join(path, filename), 'r', encoding='utf-8') as f:
                    review = f.read().strip()
                
                reviews.append({
                    'review': review,
                    'rating': rating,
                    'sentiment': 'positive' if sentiment == 'pos' else 'negative',
                    'split': 'test'
                })
        
        df = pd.DataFrame(reviews)
        
        # Save to processed directory
        output_path = os.path.join(self.processed_dir, 'imdb_reviews.csv')
        df.to_csv(output_path, index=False)
        logger.info(f"Saved processed IMDB dataset to: {output_path}")
        logger.info(f"Total reviews processed: {len(df)}")
        
        return df

    def get_dataset_info(self, df: pd.DataFrame) -> Dict:
        """Get basic information about the dataset"""
        info = {
            "total_reviews": len(df),
            "unique_movies": df['movie'].nunique() if 'movie' in df.columns else 0,
            "rating_distribution": df['rating'].value_counts().to_dict() if 'rating' in df.columns else {},
            "sentiment_distribution": df['sentiment'].value_counts().to_dict() if 'sentiment' in df.columns else {},
            "columns": list(df.columns),
            "split_distribution": df['split'].value_counts().to_dict() if 'split' in df.columns else {}
        }
        return info

if __name__ == "__main__":
    # Test the data collector
    collector = MovieDataCollector()
    
    # Create sample dataset
    file_path = collector.download_sample_dataset()
    
    # Load and analyze dataset
    df = collector.load_dataset(file_path)
    info = collector.get_dataset_info(df)
    
    print("\nDataset Information:")
    print(f"Total Reviews: {info['total_reviews']}")
    print(f"Unique Movies: {info['unique_movies']}")
    print(f"Rating Distribution: {info['rating_distribution']}")
    print(f"Sentiment Distribution: {info['sentiment_distribution']}")
    print(f"Columns: {info['columns']}")
    
    print("\nFirst 5 reviews:")
    print(df.head())
