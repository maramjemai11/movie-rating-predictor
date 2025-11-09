"""
Data Preprocessing Service for Movie Rating Prediction
Cleans and preprocesses text data for machine learning
"""

import pandas as pd
import numpy as np
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from nltk.sentiment import SentimentIntensityAnalyzer
import logging
from typing import List, Dict, Tuple
import os

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MovieDataPreprocessor:
    """Preprocesses movie review data for machine learning"""
    
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.sentiment_analyzer = SentimentIntensityAnalyzer()
        
        # Download required NLTK data
        try:
            nltk.data.find('tokenizers/punkt')
            nltk.data.find('corpora/stopwords')
            nltk.data.find('vader_lexicon')
            nltk.data.find('corpora/wordnet')
        except LookupError:
            logger.warning("NLTK data not found. Please run: python -c \"import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('vader_lexicon'); nltk.download('wordnet')\"")
        
        self.stop_words = set(stopwords.words('english'))
        
        # Add custom stop words
        self.stop_words.update(['movie', 'film', 'cinema', 'cinematic', 'director', 'actor', 'actress', 'character', 'plot', 'story'])
    
    def clean_text(self, text: str) -> str:
        """
        Clean text by removing noise, special characters, and normalizing
        """
        if pd.isna(text) or text == '':
            return ''
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove HTML tags
        text = re.sub(r'<[^>]+>', '', text)
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove punctuation except for basic sentence structure
        text = re.sub(r'[^\w\s.!?]', '', text)
        
        # Remove extra punctuation
        text = re.sub(r'[.!?]+', '.', text)
        
        return text.strip()
    
    def tokenize_text(self, text: str) -> List[str]:
        """Tokenize text into words"""
        if not text:
            return []
        
        tokens = word_tokenize(text)
        return tokens
    
    def remove_stopwords(self, tokens: List[str]) -> List[str]:
        """Remove stopwords from tokens"""
        return [token for token in tokens if token not in self.stop_words and len(token) > 2]
    
    def lemmatize_tokens(self, tokens: List[str]) -> List[str]:
        """Lemmatize tokens to their root form"""
        return [self.lemmatizer.lemmatize(token) for token in tokens]
    
    def preprocess_text(self, text: str) -> str:
        """
        Complete text preprocessing pipeline
        """
        # Clean text
        cleaned_text = self.clean_text(text)
        
        # Tokenize
        tokens = self.tokenize_text(cleaned_text)
        
        # Remove stopwords
        filtered_tokens = self.remove_stopwords(tokens)
        
        # Lemmatize
        lemmatized_tokens = self.lemmatize_tokens(filtered_tokens)
        
        # Join back to string
        processed_text = ' '.join(lemmatized_tokens)
        
        return processed_text
    
    def get_sentiment_scores(self, text: str) -> Dict[str, float]:
        """
        Get sentiment scores using VADER sentiment analyzer
        """
        scores = self.sentiment_analyzer.polarity_scores(text)
        return scores
    
    def map_sentiment_to_rating(self, sentiment_scores: Dict[str, float]) -> float:
        """
        Map sentiment scores to numerical rating (1-10)
        """
        compound_score = sentiment_scores['compound']
        neg_score = sentiment_scores['neg']
        
        # If there's significant negativity, lower the rating regardless of compound
        if neg_score > 0.3:
            # Strong negative words present, rate very low
            rating = 1 + (1 - neg_score) * 3
        else:
            # Map compound score (-1 to 1) to rating (1 to 10)
            if compound_score >= 0.5:
                # Very positive: 8-10
                rating = 8 + (compound_score - 0.5) * 4
            elif compound_score >= 0.1:
                # Positive: 6-8
                rating = 6 + (compound_score - 0.1) * 5
            elif compound_score >= -0.1:
                # Neutral: 4-6
                rating = 5 + compound_score * 5
            elif compound_score >= -0.5:
                # Negative: 2-4
                rating = 4 + (compound_score + 0.1) * 6
            else:
                # Very negative: 1-2
                rating = 1 + (compound_score + 1)
        
        return max(1, min(10, round(rating, 1)))
    
    def preprocess_dataset(self, df: pd.DataFrame, text_column: str = 'review') -> pd.DataFrame:
        """
        Preprocess entire dataset
        """
        logger.info(f"Preprocessing dataset with {len(df)} rows...")
        
        # Create a copy to avoid modifying original
        processed_df = df.copy()
        
        # Preprocess text
        logger.info("Cleaning and preprocessing text...")
        processed_df['cleaned_review'] = processed_df[text_column].apply(self.preprocess_text)
        
        # Get sentiment scores
        logger.info("Calculating sentiment scores...")
        processed_df['sentiment_scores'] = processed_df['cleaned_review'].apply(self.get_sentiment_scores)
        
        # Extract individual sentiment components
        processed_df['sentiment_positive'] = processed_df['sentiment_scores'].apply(lambda x: x['pos'])
        processed_df['sentiment_negative'] = processed_df['sentiment_scores'].apply(lambda x: x['neg'])
        processed_df['sentiment_neutral'] = processed_df['sentiment_scores'].apply(lambda x: x['neu'])
        processed_df['sentiment_compound'] = processed_df['sentiment_scores'].apply(lambda x: x['compound'])
        
        # Map sentiment to predicted rating
        logger.info("Mapping sentiment to ratings...")
        processed_df['predicted_rating'] = processed_df['sentiment_scores'].apply(self.map_sentiment_to_rating)
        
        # Calculate rating difference
        if 'rating' in processed_df.columns:
            processed_df['rating_difference'] = abs(processed_df['rating'] - processed_df['predicted_rating'])
        
        # Add text length features
        processed_df['text_length'] = processed_df[text_column].str.len()
        processed_df['word_count'] = processed_df['cleaned_review'].str.split().str.len()
        
        logger.info("Preprocessing completed!")
        
        return processed_df
    
    def get_preprocessing_stats(self, df: pd.DataFrame) -> Dict:
        """Get statistics about the preprocessing results"""
        stats = {
            'total_reviews': len(df),
            'avg_text_length': df['text_length'].mean() if 'text_length' in df.columns else 0,
            'avg_word_count': df['word_count'].mean() if 'word_count' in df.columns else 0,
            'avg_sentiment_compound': df['sentiment_compound'].mean() if 'sentiment_compound' in df.columns else 0,
            'avg_predicted_rating': df['predicted_rating'].mean() if 'predicted_rating' in df.columns else 0,
        }
        
        if 'rating' in df.columns and 'predicted_rating' in df.columns:
            stats['avg_rating_difference'] = df['rating_difference'].mean()
            stats['rating_correlation'] = df['rating'].corr(df['predicted_rating'])
        
        return stats

if __name__ == "__main__":
    # Test the preprocessor
    from data_collector import MovieDataCollector
    
    # Load sample data
    collector = MovieDataCollector()
    df = collector.load_dataset("../../data/raw/movie_reviews_sample.csv")
    
    if not df.empty:
        # Initialize preprocessor
        preprocessor = MovieDataPreprocessor()
        
        # Preprocess data
        processed_df = preprocessor.preprocess_dataset(df)
        
        # Get stats
        stats = preprocessor.get_preprocessing_stats(processed_df)
        
        print("\nPreprocessing Statistics:")
        for key, value in stats.items():
            print(f"{key}: {value:.3f}" if isinstance(value, float) else f"{key}: {value}")
        
        print("\nFirst 3 processed reviews:")
        print(processed_df[['movie', 'review', 'cleaned_review', 'sentiment_compound', 'predicted_rating']].head(3))
        
        # Save processed data
        output_path = "../../data/processed/processed_movie_reviews.csv"
        processed_df.to_csv(output_path, index=False)
        print(f"\nProcessed data saved to: {output_path}")
    else:
        print("No data to preprocess. Please run data_collector.py first.")
