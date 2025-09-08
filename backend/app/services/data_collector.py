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

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MovieDataCollector:
    """Collects movie review data from various sources"""
    
    def __init__(self, data_dir: str = "../../data"):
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
    
    def load_dataset(self, file_path: str) -> pd.DataFrame:
        """Load dataset from file"""
        try:
            df = pd.read_csv(file_path)
            logger.info(f"Loaded dataset with {len(df)} rows")
            return df
        except Exception as e:
            logger.error(f"Error loading dataset: {e}")
            return pd.DataFrame()
    
    def get_dataset_info(self, df: pd.DataFrame) -> Dict:
        """Get basic information about the dataset"""
        info = {
            "total_reviews": len(df),
            "unique_movies": df['movie'].nunique() if 'movie' in df.columns else 0,
            "rating_distribution": df['rating'].value_counts().to_dict() if 'rating' in df.columns else {},
            "sentiment_distribution": df['sentiment'].value_counts().to_dict() if 'sentiment' in df.columns else {},
            "columns": list(df.columns)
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
