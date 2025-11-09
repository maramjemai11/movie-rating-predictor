"""Small demo script that runs a sentiment-only prediction locally.

This script does not require trained models. It shows how to use the
MovieDataPreprocessor to map a short review to a rating using the
sentiment heuristic. Useful for quick local demos before training models.
"""

from app.services.data_preprocessor import MovieDataPreprocessor


def demo(review_text: str):
    pre = MovieDataPreprocessor()
    cleaned = pre.preprocess_text(review_text)
    scores = pre.get_sentiment_scores(cleaned)
    rating = pre.map_sentiment_to_rating(scores)

    print("Review:", review_text)
    print("Cleaned:", cleaned)
    print("Sentiment scores:", scores)
    print("Predicted rating (heuristic):", rating)


if __name__ == '__main__':
    sample_reviews = [
        "An absolute masterpiece — charming and powerful.",
        "Meh. Not great, not terrible.",
        "Terrible plot, wasted potential."
    ]

    for r in sample_reviews:
        demo(r)
        print('-' * 40)
