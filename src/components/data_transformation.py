import os
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.exception import CustomException
from src.logger import logging
from src.utils import save_object

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@dataclass
class DataTransformationConfig:
    preprocessor_obj_file_path: str = os.path.join(PROJECT_ROOT, "artifacts", "preprocessor.pkl")


class DataTransformation:
    # Numerical features
    NUMERICAL_COLUMNS = [
        "vehicle_age",
        "km_driven",
        "mileage",
        "engine",
        "max_power",
        "seats",
        "km_per_year"
    ]

    # Categorical features
    CATEGORICAL_COLUMNS = [
        "brand",
        "model",
        "seller_type",
        "fuel_type",
        "transmission_type"
    ]

    TARGET_COLUMN = "selling_price"

    def __init__(self):
        self.data_transformation_config = DataTransformationConfig()

    @classmethod
    def prepare_dataframe(cls, dataframe: pd.DataFrame, is_train: bool = True) -> pd.DataFrame:
        """
        Cleans data types and performs feature engineering (km_per_year).
        Handles both training datasets and inference datasets cleanly.
        """
        try:
            df = dataframe.copy()

            # Required feature columns (excluding target during inference)
            feature_columns = cls.NUMERICAL_COLUMNS[:-1] + cls.CATEGORICAL_COLUMNS
            if is_train:
                required_columns = feature_columns + [cls.TARGET_COLUMN]
            else:
                required_columns = feature_columns

            missing_columns = [col for col in required_columns if col not in df.columns]
            if missing_columns:
                raise ValueError(f"Missing required columns in dataframe: {missing_columns}")

            # Convert numeric columns
            numeric_cols = ["vehicle_age", "km_driven", "mileage", "engine", "max_power", "seats"]
            if is_train and cls.TARGET_COLUMN in df.columns:
                numeric_cols.append(cls.TARGET_COLUMN)

            for col in numeric_cols:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors="coerce")

            # Feature engineering: km_per_year
            safe_vehicle_age = df["vehicle_age"].replace(0, np.nan)
            df["km_per_year"] = df["km_driven"] / safe_vehicle_age
            df.replace([np.inf, -np.inf], np.nan, inplace=True)

            return df

        except Exception as e:
            logging.exception("Error in prepare_dataframe")
            raise CustomException(e, sys) from e

    def get_data_transformer_object(self) -> ColumnTransformer:
        """
        Creates numerical and categorical transformation pipelines.
        """
        try:
            # Numerical Pipeline
            numerical_pipeline = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler())
                ]
            )

            # Categorical Pipeline
            try:
                encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
            except TypeError:
                encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)

            categorical_pipeline = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("one_hot_encoder", encoder)
                ]
            )

            logging.info(f"Numerical columns for pipeline: {self.NUMERICAL_COLUMNS}")
            logging.info(f"Categorical columns for pipeline: {self.CATEGORICAL_COLUMNS}")

            preprocessor = ColumnTransformer(
                transformers=[
                    ("numerical", numerical_pipeline, self.NUMERICAL_COLUMNS),
                    ("categorical", categorical_pipeline, self.CATEGORICAL_COLUMNS)
                ],
                remainder="drop"
            )

            return preprocessor

        except Exception as e:
            logging.exception("Error creating preprocessor object")
            raise CustomException(e, sys) from e

    def initiate_data_transformation(self, train_path: str, test_path: str):
        """
        Applies preprocessing transformations, fits on train data, and saves preprocessor artifact.
        """
        try:
            logging.info("Reading train and test datasets for transformation")
            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)

            logging.info("Applying feature engineering and cleaning")
            train_df = self.prepare_dataframe(train_df, is_train=True)
            test_df = self.prepare_dataframe(test_df, is_train=True)

            input_feature_train_df = train_df.drop(columns=[self.TARGET_COLUMN, "car_name"], errors="ignore")
            target_feature_train_df = train_df[self.TARGET_COLUMN]

            input_feature_test_df = test_df.drop(columns=[self.TARGET_COLUMN, "car_name"], errors="ignore")
            target_feature_test_df = test_df[self.TARGET_COLUMN]

            logging.info("Obtaining preprocessing object")
            preprocessing_obj = self.get_data_transformer_object()

            logging.info("Fitting preprocessor on training data and transforming train & test sets")
            input_feature_train_arr = preprocessing_obj.fit_transform(input_feature_train_df)
            input_feature_test_arr = preprocessing_obj.transform(input_feature_test_df)

            # Ensure dense numpy array format
            if hasattr(input_feature_train_arr, "toarray"):
                input_feature_train_arr = input_feature_train_arr.toarray()
            if hasattr(input_feature_test_arr, "toarray"):
                input_feature_test_arr = input_feature_test_arr.toarray()

            train_target_arr = np.array(target_feature_train_df)
            test_target_arr = np.array(target_feature_test_df)

            os.makedirs(os.path.dirname(self.data_transformation_config.preprocessor_obj_file_path), exist_ok=True)
            save_object(
                file_path=self.data_transformation_config.preprocessor_obj_file_path,
                obj=preprocessing_obj
            )
            logging.info("Preprocessor artifact saved successfully")

            return (
                input_feature_train_arr,
                input_feature_test_arr,
                train_target_arr,
                test_target_arr,
                self.data_transformation_config.preprocessor_obj_file_path
            )

        except Exception as e:
            logging.exception("Exception occurred during data transformation")
            raise CustomException(e, sys) from e


if __name__ == "__main__":
    try:
        transformer = DataTransformation()
        train_csv = os.path.join(PROJECT_ROOT, "artifacts", "train.csv")
        test_csv = os.path.join(PROJECT_ROOT, "artifacts", "test.csv")

        X_train, X_test, y_train, y_test, pre_path = transformer.initiate_data_transformation(
            train_csv, test_csv
        )
        print("\nData Transformation Completed Successfully!")
        print(f"X_train Shape: {X_train.shape} | X_test Shape: {X_test.shape}")
        print(f"Preprocessor Path: {pre_path}")

    except Exception as e:
        print(f"\nData transformation failed: {e}")