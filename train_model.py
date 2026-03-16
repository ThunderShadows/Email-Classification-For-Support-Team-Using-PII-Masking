"""
train_model.py - Script to train and save the email classification model.

Usage:
    python train_model.py [--csv path/to/data.csv] [--model output.joblib]

The trained model is saved as email_classifier.joblib in the same directory.
"""

import argparse
import logging
import os

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)

DEFAULT_CSV = os.path.join(
    os.path.dirname(__file__), "combined_emails_with_natural_pii.csv"
)
DEFAULT_MODEL = os.path.join(
    os.path.dirname(__file__), "email_classifier.joblib"
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the email classifier.")
    parser.add_argument(
        "--csv",
        default=DEFAULT_CSV,
        help="Path to training CSV (columns: email, type)",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="Output path for the serialised model",
    )
    args = parser.parse_args()

    from models import train  # noqa: PLC0415

    logging.info("Training on: %s", args.csv)
    train(csv_path=args.csv, model_path=args.model)
    logging.info("Done. Model saved to: %s", args.model)


if __name__ == "__main__":
    main()
