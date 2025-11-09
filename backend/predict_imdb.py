"""
Load the trained TF-IDF vectorizer and sentiment model and provide a simple
predict function for raw review text.

Usage (from backend/):
  python predict_imdb.py "This movie was fantastic and I loved it"

"""
import os
import sys
import logging
import joblib

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_artifacts():
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    models_dir = os.path.join(project_root, 'models', 'trained')
    vec_path = os.path.join(models_dir, 'tfidf_vectorizer.joblib')
    model_path = os.path.join(models_dir, 'sentiment_tfidf_logreg.joblib')

    if not os.path.exists(vec_path) or not os.path.exists(model_path):
        raise FileNotFoundError('Model artifacts not found. Run train_imdb.py first.')

    vectorizer = joblib.load(vec_path)
    model = joblib.load(model_path)
    return vectorizer, model


def predict_text(text, vectorizer, model):
    X = vectorizer.transform([text])
    pred = model.predict(X)[0]
    prob = model.predict_proba(X)[0]
    label = 'positive' if pred == 1 else 'negative'
    confidence = float(prob[pred])
    return label, confidence


def main():
    if len(sys.argv) < 2:
        print("Usage: python predict_imdb.py \"Some review text here\"")
        sys.exit(1)

    text = sys.argv[1]
    vectorizer, model = load_artifacts()
    label, conf = predict_text(text, vectorizer, model)
    print(f"Predicted sentiment: {label} (confidence={conf:.3f})")


if __name__ == '__main__':
    main()
