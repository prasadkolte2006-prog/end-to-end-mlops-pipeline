import os
from flask import Flask, request, render_template, jsonify
from src.pipeline.predict_pipeline import CustomData, PredictPipeline
from src.logger import logging
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler


application = Flask(__name__)


@application.route("/")
def index():
    return render_template("index.html")


@application.route("/predictdata", methods=["GET", "POST"])
def predict_datapoint():
    if request.method == "GET":
        return render_template("home.html")
    else:
        try:
            data = CustomData(
                brand=request.form.get("brand"),
                model=request.form.get("model"),
                seller_type=request.form.get("seller_type"),
                fuel_type=request.form.get("fuel_type"),
                transmission_type=request.form.get("transmission_type"),
                vehicle_age=request.form.get("vehicle_age"),
                km_driven=request.form.get("km_driven"),
                mileage=request.form.get("mileage"),
                engine=request.form.get("engine"),
                max_power=request.form.get("max_power"),
                seats=request.form.get("seats")
            )

            pred_df = data.get_data_as_data_frame()
            logging.info(f"Form submission DataFrame:\n{pred_df}")

            predict_pipeline = PredictPipeline()
            results = predict_pipeline.predict(pred_df)
            predicted_price = float(results[0])

            # Ensure non-negative price formatting
            predicted_price = max(0.10, predicted_price)

            return render_template(
                "home.html",
                results=f"{predicted_price:.2f}",
                form_data=request.form
            )

        except Exception as e:
            logging.exception(f"Prediction failed in web interface: {e}")
            return render_template(
                "home.html",
                error_message=f"Prediction error: {str(e)}",
                form_data=request.form
            )


@application.route("/api/predict", methods=["POST"])
def api_predict():
    try:
        json_data = request.get_json(force=True)
        data = CustomData(
            brand=json_data.get("brand"),
            model=json_data.get("model"),
            seller_type=json_data.get("seller_type"),
            fuel_type=json_data.get("fuel_type"),
            transmission_type=json_data.get("transmission_type"),
            vehicle_age=json_data.get("vehicle_age"),
            km_driven=json_data.get("km_driven"),
            mileage=json_data.get("mileage"),
            engine=json_data.get("engine"),
            max_power=json_data.get("max_power"),
            seats=json_data.get("seats")
        )
        pred_df = data.get_data_as_data_frame()
        predict_pipeline = PredictPipeline()
        results = predict_pipeline.predict(pred_df)
        predicted_price = max(0.10, float(results[0]))

        return jsonify({
            "status": "success",
            "predicted_price_lakhs": round(predicted_price, 2),
            "currency": "INR Lakhs"
        })

    except Exception as e:
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 400

app = application

if __name__ == "__main__":
    application.run(host="0.0.0.0", port=5000, debug=True)
