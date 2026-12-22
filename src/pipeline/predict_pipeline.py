import os
import sys
import numpy as np
import pandas as pd

from src.exception import CustomException
from src.logger import logging
from src.utils import load_object


class PredictPipeline:
    def __init__(self):
        pass

    def predict(self, features: pd.DataFrame):
        """
        Takes a prepared features DataFrame, transforms it using the saved preprocessor,
        and generates price predictions using the saved trained model.
        """
        try:
            # Locate artifacts relative to project root or current working dir
            model_path = os.path.join("artifacts", "model.pkl")
            preprocessor_path = os.path.join("artifacts", "preprocessor.pkl")

            if not os.path.exists(model_path) or not os.path.exists(preprocessor_path):
                base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
                model_path = os.path.join(base_dir, "artifacts", "model.pkl")
                preprocessor_path = os.path.join(base_dir, "artifacts", "preprocessor.pkl")

            logging.info(f"Loading model from {model_path} and preprocessor from {preprocessor_path}")
            model = load_object(file_path=model_path)
            preprocessor = load_object(file_path=preprocessor_path)

            logging.info("Transforming input features with preprocessor")
            data_transformed = preprocessor.transform(features)

            logging.info("Generating predictions with loaded model")
            preds = model.predict(data_transformed)

            return preds

        except Exception as e:
            logging.exception("Exception occurred in PredictPipeline")
            raise CustomException(e, sys) from e


class CustomData:
    def __init__(
        self,
        brand: str,
        model: str,
        vehicle_age: int,
        km_driven: int,
        seller_type: str,
        fuel_type: str,
        transmission_type: str,
        mileage: float,
        engine: float,
        max_power: float,
        seats: float
    ):
        self.brand = brand
        self.model = model
        self.vehicle_age = int(vehicle_age)
        self.km_driven = float(km_driven)
        self.seller_type = seller_type
        self.fuel_type = fuel_type
        self.transmission_type = transmission_type
        self.mileage = float(mileage)
        self.engine = float(engine)
        self.max_power = float(max_power)
        self.seats = float(seats)

    def get_data_as_data_frame(self) -> pd.DataFrame:
        """
        Formats custom inputs into a pandas DataFrame ready for transformation and inference.
        """
        try:
            custom_data_input_dict = {
                "brand": [self.brand],
                "model": [self.model],
                "seller_type": [self.seller_type],
                "fuel_type": [self.fuel_type],
                "transmission_type": [self.transmission_type],
                "vehicle_age": [self.vehicle_age],
                "km_driven": [self.km_driven],
                "mileage": [self.mileage],
                "engine": [self.engine],
                "max_power": [self.max_power],
                "seats": [self.seats]
            }

            df = pd.DataFrame(custom_data_input_dict)

            # Feature Engineering: km_per_year
            safe_vehicle_age = df["vehicle_age"].replace(0, np.nan)
            df["km_per_year"] = df["km_driven"] / safe_vehicle_age
            df.replace([np.inf, -np.inf], np.nan, inplace=True)

            logging.info(f"Custom data converted to DataFrame with shape: {df.shape}")
            return df

        except Exception as e:
            logging.exception("Exception occurred in CustomData get_data_as_data_frame")
            raise CustomException(e, sys) from e
