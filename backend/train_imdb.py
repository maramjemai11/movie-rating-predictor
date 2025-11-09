"""
Train a TF-IDF + LogisticRegression model on the processed IMDB dataset.

Saves:
 - models/tfidf_vectorizer.joblib
 - models/sentiment_tfidf_logreg.joblib

This script expects the processed CSV at data/processed/imdb_reviews.csv
which is produced by `process_imdb.py`.
"""
import os
import logging
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import train_test_split
import joblib

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    processed_path = os.path.join(project_root, 'data', 'processed', 'imdb_reviews.csv')

    if not os.path.exists(processed_path):
        raise FileNotFoundError(f"Processed IMDB CSV not found at: {processed_path}. Run process_imdb.py first.")

    df = pd.read_csv(processed_path)
    logger.info(f"Loaded processed dataset with {len(df)} rows")

    # Use the sentiment column as the label (positive/negative)
    if 'sentiment' not in df.columns:
        raise ValueError("Processed dataset must contain 'sentiment' column")

    X = df['review'].fillna('').astype(str)
    y = df['sentiment'].map({'negative': 0, 'positive': 1})

    # Respect original split if available
    if 'split' in df.columns:
        train_mask = df['split'] == 'train'
        X_train = X[train_mask]
        y_train = y[train_mask]
        X_test = X[~train_mask]
        y_test = y[~train_mask]
    else:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    logger.info(f"Training on {len(X_train)} samples, evaluating on {len(X_test)} samples")

    # TF-IDF vectorizer
    vectorizer = TfidfVectorizer(max_features=20000, ngram_range=(1,2), stop_words='english')
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    # Logistic Regression (binary sentiment)
    clf = LogisticRegression(max_iter=1000, solver='liblinear')
    clf.fit(X_train_tfidf, y_train)

    preds = clf.predict(X_test_tfidf)
    acc = accuracy_score(y_test, preds)
    logger.info(f"Test Accuracy: {acc:.4f}")
    logger.info("Classification report:\n" + classification_report(y_test, preds, target_names=['negative','positive']))

    # Save artifacts
    models_dir = os.path.join(project_root, 'models', 'trained')
    os.makedirs(models_dir, exist_ok=True)

    vec_path = os.path.join(models_dir, 'tfidf_vectorizer.joblib')
    model_path = os.path.join(models_dir, 'sentiment_tfidf_logreg.joblib')

    joblib.dump(vectorizer, vec_path)
    joblib.dump(clf, model_path)

    logger.info(f"Saved vectorizer to: {vec_path}")
    logger.info(f"Saved model to: {model_path}")


if __name__ == '__main__':
    main()
