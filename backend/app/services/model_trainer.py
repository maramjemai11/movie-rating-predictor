"""
Model Training Service for Movie Rating Prediction
Trains various ML models for rating prediction
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.svm import SVR
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
import logging
from typing import Dict, Tuple, List
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ModelTrainer:
    """Trains and evaluates machine learning models for rating prediction"""
    
    def __init__(self, models_dir: str = "../../models/trained"):
        self.models_dir = models_dir
        self.models = {}
        self.model_scores = {}
        self.best_model = None
        self.best_score = -np.inf
        
        # Create models directory
        os.makedirs(models_dir, exist_ok=True)
        
        # Initialize models
        self._initialize_models()
    
    def _initialize_models(self):
        """Initialize different ML models"""
        self.models = {
            'linear_regression': LinearRegression(),
            'ridge_regression': Ridge(alpha=1.0),
            'lasso_regression': Lasso(alpha=0.1),
            'random_forest': RandomForestRegressor(
                n_estimators=100,
                max_depth=10,
                random_state=42,
                n_jobs=-1
            ),
            'gradient_boosting': GradientBoostingRegressor(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=42
            ),
            'svr': SVR(kernel='rbf', C=1.0, gamma='scale')
        }
        
        logger.info(f"Initialized {len(self.models)} models")
    
    def train_models(self, X: np.ndarray, y: np.ndarray, test_size: float = 0.2) -> Dict:
        """
        Train all models and evaluate their performance
        """
        logger.info("Starting model training...")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )
        
        # Scale features for models that need it
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        results = {}
        
        for name, model in self.models.items():
            logger.info(f"Training {name}...")
            
            try:
                # Use scaled features for certain models
                if name in ['ridge_regression', 'lasso_regression', 'svr']:
                    model.fit(X_train_scaled, y_train)
                    y_pred = model.predict(X_test_scaled)
                else:
                    model.fit(X_train, y_train)
                    y_pred = model.predict(X_test)
                
                # Calculate metrics
                mse = mean_squared_error(y_test, y_pred)
                mae = mean_absolute_error(y_test, y_pred)
                r2 = r2_score(y_test, y_pred)
                rmse = np.sqrt(mse)
                
                # Cross-validation score
                if name in ['ridge_regression', 'lasso_regression', 'svr']:
                    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='r2')
                else:
                    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='r2')
                
                results[name] = {
                    'model': model,
                    'mse': mse,
                    'mae': mae,
                    'r2': r2,
                    'rmse': rmse,
                    'cv_mean': cv_scores.mean(),
                    'cv_std': cv_scores.std(),
                    'predictions': y_pred,
                    'actual': y_test
                }
                
                # Update best model
                if r2 > self.best_score:
                    self.best_score = r2
                    self.best_model = name
                
                logger.info(f"{name} - R²: {r2:.4f}, RMSE: {rmse:.4f}, MAE: {mae:.4f}")
                
            except Exception as e:
                logger.error(f"Error training {name}: {e}")
                results[name] = {'error': str(e)}
        
        self.model_scores = results
        logger.info(f"Best model: {self.best_model} with R²: {self.best_score:.4f}")
        
        return results
    
    def hyperparameter_tuning(self, X: np.ndarray, y: np.ndarray, model_name: str = 'random_forest') -> Dict:
        """
        Perform hyperparameter tuning for the best model
        """
        logger.info(f"Performing hyperparameter tuning for {model_name}...")
        
        # Define parameter grids
        param_grids = {
            'random_forest': {
                'n_estimators': [50, 100, 200],
                'max_depth': [5, 10, 15, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            },
            'gradient_boosting': {
                'n_estimators': [50, 100, 200],
                'max_depth': [3, 6, 10],
                'learning_rate': [0.01, 0.1, 0.2],
                'subsample': [0.8, 0.9, 1.0]
            },
            'ridge_regression': {
                'alpha': [0.1, 1.0, 10.0, 100.0]
            },
            'lasso_regression': {
                'alpha': [0.01, 0.1, 1.0, 10.0]
            }
        }
        
        if model_name not in param_grids:
            logger.warning(f"No parameter grid defined for {model_name}")
            return {}
        
        # Get base model
        base_model = self.models[model_name]
        param_grid = param_grids[model_name]
        
        # Perform grid search
        grid_search = GridSearchCV(
            base_model,
            param_grid,
            cv=5,
            scoring='r2',
            n_jobs=-1,
            verbose=1
        )
        
        # Scale features if needed
        if model_name in ['ridge_regression', 'lasso_regression']:
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            grid_search.fit(X_scaled, y)
        else:
            grid_search.fit(X, y)
        
        # Update model with best parameters
        self.models[model_name] = grid_search.best_estimator_
        
        logger.info(f"Best parameters for {model_name}: {grid_search.best_params_}")
        logger.info(f"Best cross-validation score: {grid_search.best_score_:.4f}")
        
        return {
            'best_params': grid_search.best_params_,
            'best_score': grid_search.best_score_,
            'best_estimator': grid_search.best_estimator_
        }
    
    def save_models(self):
        """Save all trained models"""
        logger.info("Saving trained models...")
        
        for name, result in self.model_scores.items():
            if 'model' in result:
                model_path = os.path.join(self.models_dir, f"{name}_model.pkl")
                joblib.dump(result['model'], model_path)
                logger.info(f"Saved {name} to {model_path}")
        
        # Save best model separately
        if self.best_model:
            best_model_path = os.path.join(self.models_dir, "best_model.pkl")
            joblib.dump(self.model_scores[self.best_model]['model'], best_model_path)
            logger.info(f"Saved best model ({self.best_model}) to {best_model_path}")
    
    def load_model(self, model_name: str):
        """Load a specific trained model"""
        model_path = os.path.join(self.models_dir, f"{model_name}_model.pkl")
        if os.path.exists(model_path):
            model = joblib.load(model_path)
            logger.info(f"Loaded {model_name} from {model_path}")
            return model
        else:
            logger.error(f"Model {model_name} not found at {model_path}")
            return None
    
    def predict_rating(self, features: np.ndarray, model_name: str = None) -> float:
        """Predict rating using a trained model"""
        if model_name is None:
            model_name = self.best_model
        
        if model_name not in self.model_scores:
            logger.error(f"Model {model_name} not found")
            return None
        
        model = self.model_scores[model_name]['model']

        # Do not rescale here; features are already scaled by FeatureExtractor
        prediction = model.predict(features.reshape(1, -1))[0]
        
        return max(1, min(10, round(prediction, 1)))
    
    def get_model_comparison(self) -> pd.DataFrame:
        """Get a comparison of all model performances"""
        comparison_data = []
        
        for name, result in self.model_scores.items():
            if 'error' not in result:
                comparison_data.append({
                    'Model': name,
                    'R²': result['r2'],
                    'RMSE': result['rmse'],
                    'MAE': result['mae'],
                    'CV_Mean': result['cv_mean'],
                    'CV_Std': result['cv_std']
                })
        
        return pd.DataFrame(comparison_data).sort_values('R²', ascending=False)

if __name__ == "__main__":
    # Test the model trainer
    from feature_extractor import FeatureExtractor
    from data_collector import MovieDataCollector
    
    # Load processed data
    collector = MovieDataCollector()
    df = collector.load_dataset("../../data/processed/processed_movie_reviews.csv")
    
    if not df.empty:
        # Initialize feature extractor
        extractor = FeatureExtractor(max_features=500)  # Reduced for demo
        
        # Extract features
        X, _, _ = extractor.extract_all_features(df)
        y = df['rating'].values
        
        # Initialize model trainer
        trainer = ModelTrainer()
        
        # Train models
        results = trainer.train_models(X, y)
        
        # Get model comparison
        comparison = trainer.get_model_comparison()
        print("\nModel Performance Comparison:")
        print(comparison)
        
        # Save models
        trainer.save_models()
        
        print(f"\nBest model: {trainer.best_model}")
        print(f"Best R² score: {trainer.best_score:.4f}")
        
    else:
        print("No data to train models. Please run data preprocessing first.")
