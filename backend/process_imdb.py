"""
Script to process the IMDB dataset and save it to the project's data directory.
"""

from app.services.data_collector import MovieDataCollector
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def main():
    # Initialize data collector
    collector = MovieDataCollector()
    
    try:
        # Import and process IMDB dataset
        df = collector.import_imdb_dataset()
        
        # Get dataset info
        info = collector.get_dataset_info(df)
        
        # Print summary
        print("\nIMDB Dataset Information:")
        print(f"Total Reviews: {info['total_reviews']}")
        print(f"Rating Distribution: {info['rating_distribution']}")
        print(f"Sentiment Distribution: {info['sentiment_distribution']}")
        print(f"Train/Test Split: {info['split_distribution']}")
        
        print("\nFirst few reviews:")
        print(df.head())
        
    except Exception as e:
        logger.error(f"Error processing IMDB dataset: {e}")
        raise

if __name__ == "__main__":
    main()