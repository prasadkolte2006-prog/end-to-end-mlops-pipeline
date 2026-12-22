import os
import sys
from dataclasses import dataclass
import pandas as pd
from sklearn.model_selection import train_test_split

from src.exception import CustomException
from src.logger import logging

# Project root resolution for robust absolute path handling
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@dataclass
class DataIngestionConfig:
    train_data_path: str = os.path.join(PROJECT_ROOT, "artifacts", "train.csv")
    test_data_path: str = os.path.join(PROJECT_ROOT, "artifacts", "test.csv")
    raw_data_path: str = os.path.join(PROJECT_ROOT, "artifacts", "raw.csv")


class DataIngestion:
    def __init__(self):
        self.ingestion_config = DataIngestionConfig()

    def initiate_data_ingestion(self):
        """
        Reads raw data, performs train-test split, and saves datasets in artifacts.
        """
        logging.info("Initiating data ingestion component")
        try:
            dataset_path = os.path.join(PROJECT_ROOT, "Notebook", "data", "cars_dataset.csv")

            if not os.path.exists(dataset_path):
                dataset_path = os.path.join("Notebook", "data", "cars_dataset.csv")

            if not os.path.exists(dataset_path):
                raise FileNotFoundError(f"Source dataset not found at {dataset_path}")

            df = pd.read_csv(dataset_path)
            logging.info(f"Dataset loaded successfully with shape: {df.shape}")

            # Validate target column
            if "selling_price" not in df.columns:
                raise ValueError("Target column 'selling_price' not found in dataset.")

            artifacts_dir = os.path.join(PROJECT_ROOT, "artifacts")
            os.makedirs(artifacts_dir, exist_ok=True)

            # Save raw copy
            df.to_csv(self.ingestion_config.raw_data_path, index=False, header=True)
            logging.info(f"Raw data saved at {self.ingestion_config.raw_data_path}")

            # Train-test split
            logging.info("Splitting dataset into train and test sets (80/20)")
            train_set, test_set = train_test_split(df, test_size=0.2, random_state=42)

            train_set.to_csv(self.ingestion_config.train_data_path, index=False, header=True)
            test_set.to_csv(self.ingestion_config.test_data_path, index=False, header=True)
            logging.info("Data ingestion completed successfully")

            return (
                self.ingestion_config.train_data_path,
                self.ingestion_config.test_data_path
            )

        except Exception as e:
            logging.exception("Exception occurred during data ingestion")
            raise CustomException(e, sys) from e


if __name__ == "__main__":
    try:
        obj = DataIngestion()
        train_data, test_data = obj.initiate_data_ingestion()
        print("\n" + "=" * 50)
        print("DATA INGESTION COMPLETED SUCCESSFULLY")
        print("=" * 50)
        print(f"Train Data Path: {train_data}")
        print(f"Test Data Path : {test_data}")
        print("=" * 50 + "\n")

    except Exception as e:
        logging.exception(f"Data ingestion failed: {e}")
        print(f"\nData ingestion failed:\n{e}")