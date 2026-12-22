import os
import sys
import pickle

from sklearn.metrics import r2_score
from sklearn.model_selection import RandomizedSearchCV

from src.exception import CustomException


def save_object(file_path, obj):
    try:
        os.makedirs(os.path.dirname(file_path), exist_ok=True)

        with open(file_path, "wb") as file_obj:
            pickle.dump(obj, file_obj)

    except Exception as e:
        raise CustomException(e, sys) from e


def load_object(file_path):
    try:
        with open(file_path, "rb") as file_obj:
            return pickle.load(file_obj)

    except Exception as e:
        raise CustomException(e, sys) from e


def evaluate_models(
    X_train,
    y_train,
    X_test,
    y_test,
    models,
    params
):
    try:
        report = {}

        for model_name, model in models.items():

            print(f"\nTuning: {model_name}")

            param_grid = params.get(model_name, {})

            # Models without hyperparameters
            if not param_grid:
                best_model = model
                best_model.fit(X_train, y_train)

            else:
                search = RandomizedSearchCV(
                    estimator=model,
                    param_distributions=param_grid,
                    n_iter=5,
                    cv=3,
                    scoring="r2",
                    random_state=42,
                    n_jobs=-1,
                    error_score="raise"
                )

                search.fit(X_train, y_train)

                best_model = search.best_estimator_

                print(
                    f"Best Parameters: "
                    f"{search.best_params_}"
                )

            # Predictions
            train_pred = best_model.predict(X_train)
            test_pred = best_model.predict(X_test)

            train_r2 = r2_score(
                y_train,
                train_pred
            )

            test_r2 = r2_score(
                y_test,
                test_pred
            )

            print(
                f"Train R2: {train_r2:.4f} | "
                f"Test R2: {test_r2:.4f}"
            )

            # IMPORTANT:
            # Store the fitted/tuned model
            models[model_name] = best_model

            report[model_name] = test_r2

        return report

    except Exception as e:
        raise CustomException(e, sys) from e