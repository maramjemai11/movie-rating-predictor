"""
Flask API for Movie Rating Prediction
Main application file with prediction endpoints
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
import logging
import os
import sys

# Add the app directory to the Python path
sys.path.append(os.path.join(os.path.dirname(__file__), 'app'))

from services.data_preprocessor import MovieDataPreprocessor
from services.feature_extractor import FeatureExtractor
from services.model_trainer import ModelTrainer

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)
CORS(app)  # Enable CORS for frontend communication

# Global variables for loaded models and preprocessors
preprocessor = None
feature_extractor = None
model_trainer = None

def load_models():
    """Load the trained models and preprocessors"""
    global preprocessor, feature_extractor, model_trainer
    
    try:
        # Initialize components
        preprocessor = MovieDataPreprocessor()
        feature_extractor = FeatureExtractor(max_features=500)
        model_trainer = ModelTrainer()
        
        # Load the feature extractor vectorizers
        feature_extractor.load_vectorizers()
        
        # Load the best model
        best_model = model_trainer.load_model('ridge_regression')
        if best_model:
            model_trainer.best_model = 'ridge_regression'
            model_trainer.model_scores = {
                'ridge_regression': {'model': best_model}
            }
        
        logger.info("Models loaded successfully!")
        return True
        
    except Exception as e:
        logger.error(f"Error loading models: {e}")
        return False

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'message': 'Movie Rating Prediction API is running'
    })

@app.route('/predict', methods=['POST'])
def predict_rating():
    """
    Predict movie rating from review text
    Expected JSON: {"review": "movie review text", "movie": "movie title"}
    """
    try:
        # Get request data
        data = request.get_json()
        
        if not data or 'review' not in data:
            return jsonify({
                'error': 'Missing required field: review'
            }), 400
        
        review_text = data['review']
        movie_title = data.get('movie', 'Unknown Movie')
        
        if not review_text.strip():
            return jsonify({
                'error': 'Review text cannot be empty'
            }), 400
        
        logger.info(f"Predicting rating for movie: {movie_title}")
        
        # Create a DataFrame with the review
        review_df = pd.DataFrame({
            'movie': [movie_title],
            'review': [review_text],
            'rating': [0],  # Placeholder
            'sentiment': ['neutral']  # Placeholder
        })
        
        # Preprocess the review
        processed_df = preprocessor.preprocess_dataset(review_df)
        
        # Extract features
        features, _, _ = feature_extractor.extract_all_features(processed_df)
        
        # Get prediction from the best model (heuristic for short texts)
        word_count = int(processed_df.iloc[0]['word_count']) if 'word_count' in processed_df.columns else 0
        if word_count and word_count < 6:
            # Use sentiment-based mapping for very short reviews where feature vectors are sparse
            predicted_rating = preprocessor.map_sentiment_to_rating(processed_df.iloc[0]['sentiment_scores'])
        else:
            predicted_rating = model_trainer.predict_rating(features[0])
        
        # Get sentiment information
        sentiment_scores = processed_df.iloc[0]['sentiment_scores']
        sentiment_compound = processed_df.iloc[0]['sentiment_compound']
        
        # Determine sentiment label
        if sentiment_compound >= 0.1:
            sentiment_label = 'positive'
        elif sentiment_compound <= -0.1:
            sentiment_label = 'negative'
        else:
            sentiment_label = 'neutral'
        
        # Prepare response
        response = {
            'movie': movie_title,
            'review': review_text,
            'predicted_rating': predicted_rating,
            'sentiment': {
                'label': sentiment_label,
                'compound_score': round(sentiment_compound, 3),
                'positive': round(sentiment_scores['pos'], 3),
                'negative': round(sentiment_scores['neg'], 3),
                'neutral': round(sentiment_scores['neu'], 3)
            },
            'confidence': round(abs(sentiment_compound), 3),
            'model_used': model_trainer.best_model
        }
        
        logger.info(f"Prediction completed: {predicted_rating}/10")
        
        return jsonify(response)
        
    except Exception as e:
        logger.error(f"Error in prediction: {e}")
        return jsonify({
            'error': 'Internal server error during prediction',
            'details': str(e)
        }), 500

@app.route('/predict/batch', methods=['POST'])
def predict_batch():
    """
    Predict ratings for multiple reviews
    Expected JSON: {"reviews": [{"review": "text", "movie": "title"}, ...]}
    """
    try:
        data = request.get_json()
        
        if not data or 'reviews' not in data:
            return jsonify({
                'error': 'Missing required field: reviews'
            }), 400
        
        reviews = data['reviews']
        
        if not isinstance(reviews, list) or len(reviews) == 0:
            return jsonify({
                'error': 'Reviews must be a non-empty list'
            }), 400
        
        results = []
        
        for i, review_data in enumerate(reviews):
            if 'review' not in review_data:
                results.append({
                    'index': i,
                    'error': 'Missing review text'
                })
                continue
            
            # Create DataFrame for this review
            review_df = pd.DataFrame({
                'movie': [review_data.get('movie', f'Review {i+1}')],
                'review': [review_data['review']],
                'rating': [0],
                'sentiment': ['neutral']
            })
            
            try:
                # Preprocess and predict
                processed_df = preprocessor.preprocess_dataset(review_df)
                features, _, _ = feature_extractor.extract_all_features(processed_df)
                wc = int(processed_df.iloc[0]['word_count']) if 'word_count' in processed_df.columns else 0
                if wc and wc < 6:
                    predicted_rating = preprocessor.map_sentiment_to_rating(processed_df.iloc[0]['sentiment_scores'])
                else:
                    predicted_rating = model_trainer.predict_rating(features[0])
                
                sentiment_scores = processed_df.iloc[0]['sentiment_scores']
                sentiment_compound = processed_df.iloc[0]['sentiment_compound']
                
                if sentiment_compound >= 0.1:
                    sentiment_label = 'positive'
                elif sentiment_compound <= -0.1:
                    sentiment_label = 'negative'
                else:
                    sentiment_label = 'neutral'
                
                results.append({
                    'index': i,
                    'movie': review_data.get('movie', f'Review {i+1}'),
                    'review': review_data['review'],
                    'predicted_rating': predicted_rating,
                    'sentiment': {
                        'label': sentiment_label,
                        'compound_score': round(sentiment_compound, 3)
                    }
                })
                
            except Exception as e:
                results.append({
                    'index': i,
                    'error': f'Prediction failed: {str(e)}'
                })
        
        return jsonify({
            'results': results,
            'total_processed': len(results),
            'model_used': model_trainer.best_model
        })
        
    except Exception as e:
        logger.error(f"Error in batch prediction: {e}")
        return jsonify({
            'error': 'Internal server error during batch prediction',
            'details': str(e)
        }), 500

@app.route('/models/info', methods=['GET'])
def get_model_info():
    """Get information about the loaded models"""
    try:
        return jsonify({
            'best_model': model_trainer.best_model,
            'available_models': list(model_trainer.models.keys()),
            'feature_extractor': {
                'max_features': feature_extractor.max_features,
                'ngram_range': feature_extractor.ngram_range
            },
            'preprocessor': {
                'sentiment_analyzer': 'VADER',
                'text_cleaning': 'enabled',
                'lemmatization': 'enabled'
            }
        })
    except Exception as e:
        return jsonify({
            'error': 'Error getting model info',
            'details': str(e)
        }), 500

@app.route('/stats', methods=['GET'])
def get_stats():
    """Get basic statistics about the training data"""
    try:
        # Load the processed dataset
        from services.data_collector import MovieDataCollector
        collector = MovieDataCollector()
        df = collector.load_dataset("../../data/processed/processed_movie_reviews.csv")
        
        if df.empty:
            return jsonify({'error': 'No training data available'}), 404
        
        stats = {
            'total_reviews': len(df),
            'unique_movies': df['movie'].nunique(),
            'rating_distribution': df['rating'].value_counts().to_dict(),
            'sentiment_distribution': df['sentiment'].value_counts().to_dict(),
            'average_rating': round(df['rating'].mean(), 2),
            'average_predicted_rating': round(df['predicted_rating'].mean(), 2),
            'rating_correlation': round(df['rating'].corr(df['predicted_rating']), 3)
        }
        
        return jsonify(stats)
        
    except Exception as e:
        return jsonify({
            'error': 'Error getting statistics',
            'details': str(e)
        }), 500

if __name__ == '__main__':
    # Load models on startup
    if load_models():
        logger.info("Starting Movie Rating Prediction API...")
        app.run(debug=True, host='0.0.0.0', port=5000)
    else:
        logger.error("Failed to load models. Exiting...")
        sys.exit(1)
