"""
Sentiment prediction service using trained TF-IDF + LogisticRegression model.

The service loads models trained by train_imdb.py from models/trained:
  - TF-IDF vectorizer (tfidf_vectorizer.joblib)
  - Sentiment classifier (sentiment_tfidf_logreg.joblib)

Usage:
  predictor = SentimentPredictor()
  label, confidence = predictor.predict("Great movie, loved it!")
"""

import os
import logging
import joblib
from typing import Tuple, List, Dict

logger = logging.getLogger(__name__)

class SentimentPredictor:
    """Predict sentiment from raw text using trained TF-IDF + LogisticRegression."""
    
    def __init__(self, models_dir: str = None):
        """Initialize predictor and load trained artifacts.
        
        Args:
            models_dir: Path to directory with trained model artifacts.
                       Defaults to models/trained/ in project root.
        """
        if models_dir is None:
            # Resolve project root relative to this file (backend/app/services/...)
            project_root = os.path.abspath(os.path.join(
                os.path.dirname(__file__), '..', '..', '..'))
            models_dir = os.path.join(project_root, 'models', 'trained')
        
        self.models_dir = models_dir
        self.vectorizer = None
        self.model = None
        self.load_artifacts()
    
    def load_artifacts(self) -> None:
        """Load trained vectorizer and model from disk."""
        try:
            vec_path = os.path.join(self.models_dir, 'tfidf_vectorizer.joblib') 
            model_path = os.path.join(self.models_dir, 'sentiment_tfidf_logreg.joblib')
            
            if not os.path.exists(vec_path) or not os.path.exists(model_path):
                raise FileNotFoundError(
                    'Model artifacts not found. Run train_imdb.py first to train '
                    'and save the TF-IDF vectorizer and sentiment model.')
            
            self.vectorizer = joblib.load(vec_path)
            self.model = joblib.load(model_path)
            logger.info('Loaded TF-IDF vectorizer and sentiment model')
            
        except Exception as e:
            logger.error(f'Error loading sentiment model artifacts: {e}')
            raise
    
    def predict(self, text: str) -> Tuple[str, float]:
        """Predict sentiment label and confidence for input text.
        
        Args:
            text: Raw text string to analyze
            
        Returns:
            Tuple of (sentiment_label, confidence_score)
            Label is 'positive' or 'negative'
            Confidence is float in [0,1]
        """
        # Vectorize text
        X = self.vectorizer.transform([text])
        
        # Get prediction and probability
        label_id = self.model.predict(X)[0] 
        probs = self.model.predict_proba(X)[0]
        
        # Map label ID to string
        label = 'positive' if label_id == 1 else 'negative'
        
        # Get confidence (probability of predicted class)
        confidence = float(probs[label_id])
        
        return label, confidence
    
    def predict_batch(self, texts: List[str]) -> List[Dict]:
        """Predict sentiment for a batch of texts.
        
        Args:
            texts: List of text strings to analyze
            
        Returns:
            List of dicts with keys:
              - label: 'positive' or 'negative'
              - confidence: float confidence score
        """
        # Vectorize all texts
        X = self.vectorizer.transform(texts)
        
        # Get predictions and probabilities
        labels = self.model.predict(X)
        probs = self.model.predict_proba(X)
        
        results = []
        for i, (label_id, prob) in enumerate(zip(labels, probs)):
            label = 'positive' if label_id == 1 else 'negative'
            confidence = float(prob[label_id])
            
            results.append({
                'label': label,
                'confidence': confidence
            })
        
        return results