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
from services.sentiment_predictor import SentimentPredictor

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
sentiment_predictor = None

def load_models():
    """Load the trained models and preprocessors"""
    global preprocessor, feature_extractor, model_trainer, sentiment_predictor
    
    try:
        # Initialize components
        preprocessor = MovieDataPreprocessor()
        feature_extractor = FeatureExtractor(max_features=500)
        model_trainer = ModelTrainer()
        sentiment_predictor = SentimentPredictor()
        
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

@app.route('/predict/sentiment', methods=['POST'])
def predict_sentiment():
    """
    Predict sentiment from review text using TF-IDF + LogReg model.
    Expected JSON: {"text": "review text"}
    """
    try:
        data = request.get_json()
        
        if not data or 'text' not in data:
            return jsonify({
                'error': 'Missing required field: text'
            }), 400
        
        text = data['text']
        
        if not text.strip():
            return jsonify({
                'error': 'Text cannot be empty'
            }), 400
        
        # If sentiment predictor not loaded, return error
        if sentiment_predictor is None:
            return jsonify({
                'error': 'Sentiment model not loaded. Run train_imdb.py first.'
            }), 503
        
        try:
            label, confidence = sentiment_predictor.predict(text)
            
            return jsonify({
                'text': text,
                'sentiment': {
                    'label': label,
                    'confidence': round(confidence, 3)
                },
                'model': 'tfidf_logreg'
            })
            
        except Exception as e:
            logger.error(f"Error predicting sentiment: {e}")
            return jsonify({
                'error': 'Sentiment prediction failed',
                'details': str(e)
            }), 500
            
    except Exception as e:
        logger.error(f"Error in sentiment endpoint: {e}")
        return jsonify({
            'error': 'Internal server error',
            'details': str(e)
        }), 500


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
        # Extract features (may fail or produce no vectorized features if vectorizers are missing)
        try:
            features, _, _ = feature_extractor.extract_all_features(processed_df)
        except Exception as e:
            logger.warning(f"Feature extraction failed, falling back to sentiment-only: {e}")
            features = None

        # Get prediction from the best model (heuristic for short texts or missing models)
        word_count = int(processed_df.iloc[0]['word_count']) if 'word_count' in processed_df.columns else 0

        use_sentiment_fallback = False
        if word_count and word_count < 6:
            use_sentiment_fallback = True

        # If we don't have a trained model or the feature vector is missing, fallback
        if not model_trainer or not getattr(model_trainer, 'model_scores', {}) or features is None:
            use_sentiment_fallback = True

        if use_sentiment_fallback:
            predicted_rating = preprocessor.map_sentiment_to_rating(processed_df.iloc[0]['sentiment_scores'])
        else:
            try:
                predicted_rating = model_trainer.predict_rating(features[0])
            except Exception as e:
                logger.warning(f"Model prediction failed, falling back to sentiment-only: {e}")
                predicted_rating = preprocessor.map_sentiment_to_rating(processed_df.iloc[0]['sentiment_scores'])
        
        # Get sentiment information
        sentiment_scores = processed_df.iloc[0]['sentiment_scores']
        sentiment_compound = processed_df.iloc[0]['sentiment_compound']
        
        # Use TF-IDF sentiment model if available, fallback to compound score
        sentiment_label = 'neutral'
        sentiment_confidence = abs(sentiment_compound)
        
        if sentiment_predictor is not None:
            try:
                sentiment_label, sentiment_confidence = sentiment_predictor.predict(review_text)
            except Exception as e:
                logger.warning(f"TF-IDF sentiment prediction failed, using VADER: {e}")
                # Use VADER compound score for sentiment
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
                'confidence': round(sentiment_confidence, 3),
                'compound_score': round(sentiment_compound, 3),
                'positive': round(sentiment_scores['pos'], 3),
                'negative': round(sentiment_scores['neg'], 3),
                'neutral': round(sentiment_scores['neu'], 3)
            },
            'confidence': round(abs(sentiment_compound), 3),
            'models': {
                'rating': model_trainer.best_model,
                'sentiment': 'tfidf_logreg' if sentiment_predictor is not None else 'vader'
            }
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

                try:
                    features, _, _ = feature_extractor.extract_all_features(processed_df)
                except Exception as e:
                    logger.warning(f"Feature extraction failed for batch item {i}, falling back to sentiment-only: {e}")
                    features = None

                wc = int(processed_df.iloc[0]['word_count']) if 'word_count' in processed_df.columns else 0
                use_sentiment = False
                if wc and wc < 6:
                    use_sentiment = True
                if not model_trainer or not getattr(model_trainer, 'model_scores', {}) or features is None:
                    use_sentiment = True

                if use_sentiment:
                    predicted_rating = preprocessor.map_sentiment_to_rating(processed_df.iloc[0]['sentiment_scores'])
                else:
                    try:
                        predicted_rating = model_trainer.predict_rating(features[0])
                    except Exception as e:
                        logger.warning(f"Prediction failed for batch item {i}, falling back to sentiment-only: {e}")
                        predicted_rating = preprocessor.map_sentiment_to_rating(processed_df.iloc[0]['sentiment_scores'])
                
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
            'rating': {
                'best_model': model_trainer.best_model,
                'available_models': list(model_trainer.models.keys()),
                'feature_extractor': {
                    'max_features': feature_extractor.max_features,
                    'ngram_range': feature_extractor.ngram_range
                }
            },
            'sentiment': {
                'model': 'tfidf_logreg' if sentiment_predictor is not None else None,
                'vectorizer': 'tfidf' if sentiment_predictor is not None else None,
                'max_features': 20000 if sentiment_predictor is not None else None,
                'fallback': 'vader'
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
    # Try to load models on startup. If models or vectorizers are missing
    # we fall back to a sentiment-only heuristic so the API can still run
    # for development and demos.
    if load_models():
        logger.info("Models loaded — starting Movie Rating Prediction API...")
    else:
        logger.warning("Models/vectorizers not fully available. Starting API in degraded mode (sentiment-only fallback).")

    # Start the app regardless of model load success so demo/ping endpoints work.
    app.run(debug=True, host='0.0.0.0', port=5000)
