import os
import sys
from dataclasses import dataclass

from catboost import CatBoostRegressor

from sklearn.ensemble import (
    AdaBoostRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor
)

from sklearn.linear_model import (
    LinearRegression,
    Ridge,
    Lasso
)

from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor

from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

from xgboost import XGBRegressor

from src.exception import CustomException
from src.logger import logging
from src.utils import save_object, evaluate_models


PROJECT_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )
)


@dataclass
class ModelTrainerConfig:

    trained_model_file_path: str = os.path.join(
        PROJECT_ROOT,
        "artifacts",
        "model.pkl"
    )


class ModelTrainer:

    def __init__(self):

        self.model_trainer_config = (
            ModelTrainerConfig()
        )

    def initiate_model_trainer(
        self,
        X_train,
        X_test,
        y_train,
        y_test
    ):

        try:

            logging.info(
                "Starting model training and hyperparameter tuning"
            )

            # ==========================================
            # MODELS
            # ==========================================

            models = {

                "Linear Regression":
                    LinearRegression(),

                "Ridge":
                    Ridge(),

                "Lasso":
                    Lasso(),

                "KNN":
                    KNeighborsRegressor(),

                "Decision Tree":
                    DecisionTreeRegressor(
                        random_state=42
                    ),

                "Random Forest":
                    RandomForestRegressor(
                        random_state=42,
                        n_jobs=-1
                    ),

                "Gradient Boosting":
                    GradientBoostingRegressor(
                        random_state=42
                    ),

                "AdaBoost":
                    AdaBoostRegressor(
                        random_state=42
                    ),

                "XGBoost":
                    XGBRegressor(
                        random_state=42,
                        n_jobs=-1
                    ),

                "CatBoost":
                    CatBoostRegressor(
                        verbose=False,
                        random_state=42,
                        allow_writing_files=False
                    )
            }

            # ==========================================
            # HYPERPARAMETERS
            # ==========================================

            params = {

                "Linear Regression": {},

                "Ridge": {
                    "alpha": [
                        0.01,
                        0.1,
                        1.0,
                        10.0,
                        100.0
                    ]
                },

                "Lasso": {
                    "alpha": [
                        0.0001,
                        0.001,
                        0.01,
                        0.1,
                        1.0
                    ]
                },

                "KNN": {
                    "n_neighbors": [
                        3,
                        5,
                        7,
                        9,
                        11
                    ],

                    "weights": [
                        "uniform",
                        "distance"
                    ],

                    "p": [
                        1,
                        2
                    ]
                },

                "Decision Tree": {
                    "max_depth": [
                        None,
                        5,
                        10,
                        15,
                        20,
                        30
                    ],

                    "min_samples_split": [
                        2,
                        5,
                        10
                    ],

                    "min_samples_leaf": [
                        1,
                        2,
                        4
                    ]
                },

                "Random Forest": {
                    "n_estimators": [
                        100,
                        200,
                        300
                    ],

                    "max_depth": [
                        None,
                        10,
                        20,
                        30
                    ],

                    "min_samples_split": [
                        2,
                        5,
                        10
                    ],

                    "min_samples_leaf": [
                        1,
                        2,
                        4
                    ],

                    "max_features": [
                        "sqrt",
                        "log2",
                        1.0
                    ]
                },

                "Gradient Boosting": {
                    "n_estimators": [
                        100,
                        200,
                        300
                    ],

                    "learning_rate": [
                        0.01,
                        0.05,
                        0.1
                    ],

                    "max_depth": [
                        2,
                        3,
                        5
                    ],

                    "subsample": [
                        0.8,
                        0.9,
                        1.0
                    ]
                },

                "AdaBoost": {
                    "n_estimators": [
                        50,
                        100,
                        200
                    ],

                    "learning_rate": [
                        0.01,
                        0.05,
                        0.1,
                        0.5
                    ]
                },

                "XGBoost": {
                    "n_estimators": [
                        100,
                        200,
                        300
                    ],

                    "learning_rate": [
                        0.01,
                        0.05,
                        0.1
                    ],

                    "max_depth": [
                        3,
                        5,
                        7
                    ],

                    "subsample": [
                        0.8,
                        0.9,
                        1.0
                    ],

                    "colsample_bytree": [
                        0.8,
                        0.9,
                        1.0
                    ]
                },

                "CatBoost": {
                    "iterations": [
                        100,
                        200,
                        300
                    ],

                    "depth": [
                        4,
                        6,
                        8,
                        10
                    ],

                    "learning_rate": [
                        0.01,
                        0.05,
                        0.1
                    ],

                    "l2_leaf_reg": [
                        1,
                        3,
                        5,
                        7
                    ]
                }
            }

            # ==========================================
            # HYPERPARAMETER TUNING + EVALUATION
            # ==========================================

            model_report = evaluate_models(
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                models=models,
                params=params
            )

            # ==========================================
            # FIND BEST MODEL
            # ==========================================

            best_model_name = max(
                model_report,
                key=model_report.get
            )

            best_model_score = (
                model_report[best_model_name]
            )

            best_model = models[
                best_model_name
            ]

            logging.info(
                f"Best model: {best_model_name}"
            )

            logging.info(
                f"Best Test R2: {best_model_score:.4f}"
            )

            # ==========================================
            # CHECK MODEL
            # ==========================================

            if best_model_score < 0.60:

                raise ValueError(
                    f"Best R2 score is only "
                    f"{best_model_score:.4f}"
                )

            # ==========================================
            # FINAL PREDICTION
            # ==========================================

            predicted = best_model.predict(
                X_test
            )

            # ==========================================
            # METRICS
            # ==========================================

            mae = mean_absolute_error(
                y_test,
                predicted
            )

            mse = mean_squared_error(
                y_test,
                predicted
            )

            rmse = mse ** 0.5

            r2 = r2_score(
                y_test,
                predicted
            )

            # ==========================================
            # SAVE MODEL
            # ==========================================

            save_object(
                file_path=(
                    self.model_trainer_config
                    .trained_model_file_path
                ),
                obj=best_model
            )

            logging.info(
                "Best tuned model saved successfully"
            )

            # ==========================================
            # RESULT
            # ==========================================

            print("\n")
            print("=" * 55)
            print("FINAL MODEL RESULT")
            print("=" * 55)

            print(
                f"Best Model : {best_model_name}"
            )

            print(
                f"MAE        : {mae:.4f}"
            )

            print(
                f"RMSE       : {rmse:.4f}"
            )

            print(
                f"R2 Score   : {r2:.4f}"
            )

            print(
                f"Model Path : "
                f"{self.model_trainer_config.trained_model_file_path}"
            )

            print("=" * 55)

            return r2

        except Exception as e:

            logging.exception(
                "Exception during model training"
            )

            raise CustomException(
                e,
                sys
            ) from e