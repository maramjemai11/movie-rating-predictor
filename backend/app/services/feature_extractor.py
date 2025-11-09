"""
Feature Extraction Service for Movie Rating Prediction
Implements TF-IDF vectorization and other text features
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import logging
from typing import Tuple, List, Dict
import joblib
import os

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FeatureExtractor:
    """Extracts features from preprocessed text data"""
    
    def __init__(self, max_features: int = 5000, ngram_range: Tuple[int, int] = (1, 2)):
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            stop_words='english',
            lowercase=True,
            min_df=2,
            max_df=0.95
        )
        self.count_vectorizer = CountVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            stop_words='english',
            lowercase=True,
            min_df=2,
            max_df=0.95
        )
        self.scaler = StandardScaler()
        self.is_fitted = False
    
    def extract_text_features(self, texts: List[str]) -> np.ndarray:
        """Extract TF-IDF features from text"""
        try:
            if not self.is_fitted:
                # If the corpus is very small, adjust min_df to avoid errors
                if len(texts) < getattr(self.tfidf_vectorizer, 'min_df', 1):
                    # set min_df to 1 temporarily
                    self.tfidf_vectorizer.min_df = 1
                tfidf_features = self.tfidf_vectorizer.fit_transform(texts)
            else:
                tfidf_features = self.tfidf_vectorizer.transform(texts)

            return tfidf_features.toarray()
        except ValueError as e:
            # Handle common scikit error when min_df > n_samples
            logger.warning(f"TF-IDF extraction failed: {e}; returning empty TF-IDF feature set")
            return np.zeros((len(texts), 0))
    
    def extract_count_features(self, texts: List[str]) -> np.ndarray:
        """Extract count-based features from text"""
        try:
            if not self.is_fitted:
                if len(texts) < getattr(self.count_vectorizer, 'min_df', 1):
                    self.count_vectorizer.min_df = 1
                count_features = self.count_vectorizer.fit_transform(texts)
            else:
                count_features = self.count_vectorizer.transform(texts)

            return count_features.toarray()
        except ValueError as e:
            logger.warning(f"Count-vector extraction failed: {e}; returning empty count feature set")
            return np.zeros((len(texts), 0))
    
    def extract_linguistic_features(self, df: pd.DataFrame) -> np.ndarray:
        """Extract linguistic features from the dataframe"""
        features = []
        
        # Text length features
        features.append(df['text_length'].values.reshape(-1, 1))
        features.append(df['word_count'].values.reshape(-1, 1))
        
        # Sentiment features
        features.append(df['sentiment_positive'].values.reshape(-1, 1))
        features.append(df['sentiment_negative'].values.reshape(-1, 1))
        features.append(df['sentiment_neutral'].values.reshape(-1, 1))
        features.append(df['sentiment_compound'].values.reshape(-1, 1))
        
        # Additional text features
        if 'cleaned_review' in df.columns:
            # Average word length
            avg_word_length = df['cleaned_review'].apply(
                lambda x: np.mean([len(word) for word in x.split()]) if x else 0
            ).values.reshape(-1, 1)
            features.append(avg_word_length)
            
            # Exclamation and question marks
            exclamation_count = df['cleaned_review'].str.count('!').values.reshape(-1, 1)
            question_count = df['cleaned_review'].str.count(r'\?').values.reshape(-1, 1)
            features.append(exclamation_count)
            features.append(question_count)
        
        return np.hstack(features)
    
    def extract_all_features(self, df: pd.DataFrame, text_column: str = 'cleaned_review') -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Extract all features from the dataset"""
        logger.info("Extracting features from dataset...")
        
        # Get text data
        texts = df[text_column].fillna('').astype(str).tolist()
        
        # Extract different types of features
        tfidf_features = self.extract_text_features(texts)
        count_features = self.extract_count_features(texts)
        linguistic_features = self.extract_linguistic_features(df)
        
        # Combine all features
        all_features = np.hstack([tfidf_features, count_features, linguistic_features])
        
        # Scale features
        if not self.is_fitted:
            all_features_scaled = self.scaler.fit_transform(all_features)
            self.is_fitted = True
        else:
            all_features_scaled = self.scaler.transform(all_features)
        
        logger.info(f"Extracted features shape: {all_features_scaled.shape}")
        logger.info(f"TF-IDF features: {tfidf_features.shape}")
        logger.info(f"Count features: {count_features.shape}")
        logger.info(f"Linguistic features: {linguistic_features.shape}")
        
        return all_features_scaled, tfidf_features, linguistic_features
    
    def get_feature_names(self) -> List[str]:
        """Get names of all features"""
        feature_names = []
        
        # TF-IDF feature names
        if hasattr(self.tfidf_vectorizer, 'get_feature_names_out'):
            tfidf_names = self.tfidf_vectorizer.get_feature_names_out().tolist()
        else:
            tfidf_names = [f"tfidf_{i}" for i in range(self.tfidf_vectorizer.max_features)]
        feature_names.extend(tfidf_names)
        
        # Count feature names
        if hasattr(self.count_vectorizer, 'get_feature_names_out'):
            count_names = self.count_vectorizer.get_feature_names_out().tolist()
        else:
            count_names = [f"count_{i}" for i in range(self.count_vectorizer.max_features)]
        feature_names.extend(count_names)
        
        # Linguistic feature names
        linguistic_names = [
            'text_length', 'word_count', 'sentiment_positive', 
            'sentiment_negative', 'sentiment_neutral', 'sentiment_compound',
            'avg_word_length', 'exclamation_count', 'question_count'
        ]
        feature_names.extend(linguistic_names)
        
        return feature_names
    
    def save_vectorizers(self, save_dir: str = "../../models/saved"):
        """Save the fitted vectorizers and scaler"""
        os.makedirs(save_dir, exist_ok=True)
        
        joblib.dump(self.tfidf_vectorizer, os.path.join(save_dir, 'tfidf_vectorizer.pkl'))
        joblib.dump(self.count_vectorizer, os.path.join(save_dir, 'count_vectorizer.pkl'))
        joblib.dump(self.scaler, os.path.join(save_dir, 'feature_scaler.pkl'))
        
        logger.info(f"Vectorizers saved to {save_dir}")
    
    def load_vectorizers(self, save_dir: str = "../../models/saved"):
        """Load the fitted vectorizers and scaler"""
        self.tfidf_vectorizer = joblib.load(os.path.join(save_dir, 'tfidf_vectorizer.pkl'))
        self.count_vectorizer = joblib.load(os.path.join(save_dir, 'count_vectorizer.pkl'))
        self.scaler = joblib.load(os.path.join(save_dir, 'feature_scaler.pkl'))
        self.is_fitted = True
        
        logger.info(f"Vectorizers loaded from {save_dir}")

if __name__ == "__main__":
    # Test the feature extractor
    from data_collector import MovieDataCollector
    from data_preprocessor import MovieDataPreprocessor
    
    # Load processed data
    collector = MovieDataCollector()
    df = collector.load_dataset("../../data/processed/processed_movie_reviews.csv")
    
    if not df.empty:
        # Initialize feature extractor
        extractor = FeatureExtractor(max_features=1000)  # Reduced for demo
        
        # Extract features
        all_features, tfidf_features, linguistic_features = extractor.extract_all_features(df)
        
        print(f"\nFeature Extraction Results:")
        print(f"Total features: {all_features.shape[1]}")
        print(f"TF-IDF features: {tfidf_features.shape[1]}")
        print(f"Linguistic features: {linguistic_features.shape[1]}")
        print(f"Sample feature values: {all_features[0][:10]}")
        
        # Save vectorizers
        extractor.save_vectorizers()
        
        print("\nFeature extraction completed successfully!")
    else:
        print("No data to process. Please run data preprocessing first.")
