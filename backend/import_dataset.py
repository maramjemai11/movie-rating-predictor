r"""CLI helper to import a real dataset into the project's data/raw folder.

Supports:
- --file <path-to-local-csv> : copies the CSV into data/raw
- --url <direct-csv-url>    : downloads a direct CSV link into data/raw

Examples:
    python import_dataset.py --file C:/Users/you/Downloads/imdb_reviews.csv
    python import_dataset.py --url https://raw.githubusercontent.com/.../dataset.csv
"""

import argparse
import logging
import os

from app.services.data_collector import MovieDataCollector

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--file', '-f', help='Local CSV file to import')
    parser.add_argument('--url', '-u', help='Direct CSV URL to download')
    args = parser.parse_args()

    collector = MovieDataCollector()

    try:
        if args.file:
            path = collector.import_dataset(args.file)
            logger.info(f'Imported dataset at: {path}')
        elif args.url:
            path = collector.download_csv(args.url)
            logger.info(f'Downloaded dataset at: {path}')
        else:
            parser.print_help()
    except Exception as e:
        logger.error(f'Failed to import dataset: {e}')


if __name__ == '__main__':
    main()
