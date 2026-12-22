import sys
from src.exception import CustomException
from src.logger import logging
from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer


class TrainPipeline:
    def __init__(self):
        pass

    def run_pipeline(self) -> float:
        """
        Executes the full end-to-end training pipeline:
        1. Ingests raw data and creates train/test split.
        2. Applies transformations, fits preprocessor, and transforms data.
        3. Trains multiple models, tunes hyperparameters, and saves best model.
        """
        try:
            logging.info(">>>>>> STARTING TRAINING PIPELINE <<<<<<")

            logging.info("Step 1: Data Ingestion")
            data_ingestion = DataIngestion()
            train_data_path, test_data_path = data_ingestion.initiate_data_ingestion()

            logging.info("Step 2: Data Transformation")
            data_transformation = DataTransformation()
            (
                X_train,
                X_test,
                y_train,
                y_test,
                preprocessor_path
            ) = data_transformation.initiate_data_transformation(
                train_data_path,
                test_data_path
            )

            logging.info("Step 3: Model Training")
            model_trainer = ModelTrainer()
            r2_score_val = model_trainer.initiate_model_trainer(
                X_train,
                X_test,
                y_train,
                y_test
            )

            logging.info(
                f">>>>>> TRAINING PIPELINE COMPLETED SUCCESSFULLY (R2 = {r2_score_val:.4f}) <<<<<<"
            )
            return r2_score_val

        except Exception as e:
            logging.exception("Exception occurred in TrainPipeline")
            raise CustomException(e, sys) from e


if __name__ == "__main__":
    try:
        pipeline = TrainPipeline()
        score = pipeline.run_pipeline()
        print(f"\nTraining pipeline finished successfully! Best Test R2 Score: {score:.4f}")
    except Exception as e:
        print(f"\nTraining pipeline failed: {e}")
