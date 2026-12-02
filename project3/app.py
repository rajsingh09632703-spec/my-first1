from flask import Flask, request, jsonify
from flask_cors import CORS

import pandas as pd
import numpy as np
import joblib
import os

# APP CONFIGURATION

app = Flask(__name__)

CORS(app)

# MODEL PATH

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "depression_model.pkl"
)

# LOAD MODEL

try:

    model = joblib.load(MODEL_PATH)

    print("========================================")
    print("MODEL LOADED SUCCESSFULLY")
    print("========================================")

except Exception as e:

    print("MODEL LOADING ERROR:")
    print(e)

    model = None

# HOME

@app.route("/", methods=["GET"])
def home():

    return jsonify({
        "status": "success",
        "message": "MindCare AI API is running",
        "model_loaded": model is not None
    })

# HEALTH CHECK

@app.route("/api/health", methods=["GET"])
def health():

    return jsonify({
        "status": "healthy",
        "model_loaded": model is not None
    })


# FEATURE ENGINEERING


def prepare_features(data):

    # Basic values

    age = float(data["age"])
    academic_pressure = float(
        data["academic_pressure"]
    )

    work_pressure = float(
        data["work_pressure"]
    )

    cgpa = float(data["cgpa"])

    study_satisfaction = float(
        data["study_satisfaction"]
    )

    job_satisfaction = float(
        data["job_satisfaction"]
    )

    work_study_hours = float(
        data["work_study_hours"]
    )

    financial_stress = float(
        data["financial_stress"]
    )

    # CGPA ROUND
    # IMPORTANT

    cgpa_round = round(cgpa)

    # Create DataFrame

    person = pd.DataFrame({

        "Gender": [
            data["gender"]
        ],

        "Age": [
            age
        ],

        "City": [
            data["city"]
        ],

        "Profession": [
            data["profession"]
        ],

        "Academic Pressure": [
            academic_pressure
        ],

        "Work Pressure": [
            work_pressure
        ],

        "CGPA": [
            cgpa
        ],

        "Study Satisfaction": [
            study_satisfaction
        ],

        "Job Satisfaction": [
            job_satisfaction
        ],

        "Sleep Duration": [
            data["sleep_duration"]
        ],

        "Dietary Habits": [
            data["dietary_habits"]
        ],

        "Degree": [
            data["degree"]
        ],

        "Have you ever had suicidal thoughts ?": [
            data["suicidal_thoughts"]
        ],

        "Work/Study Hours": [
            work_study_hours
        ],

        "Financial Stress": [
            financial_stress
        ],

        "Family History of Mental Illness": [
            data["family_history"]
        ],

        # IMPORTANT
        "CGPA_Round": [
            cgpa_round
        ]
    })

    # ENGINEERED FEATURES

    person["Total_Pressure"] = (
        person["Academic Pressure"]
        +
        person["Work Pressure"]
    )


    person["Total_Satisfaction"] = (
        person["Study Satisfaction"]
        +
        person["Job Satisfaction"]
    )


    person["Stress_Index"] = (
        person["Academic Pressure"]
        +
        person["Work Pressure"]
        +
        person["Financial Stress"]
    )


    person["Pressure_Satisfaction_Ratio"] = (
        person["Total_Pressure"]
        /
        (
            person["Total_Satisfaction"]
            + 1
        )
    )


    return person

# VALIDATE INPUT

def validate_input(data):
    required_fields = [
        "gender",
        "age",
        "city",
        "profession",
        "academic_pressure",
        "work_pressure",
        "cgpa",
        "study_satisfaction",
        "job_satisfaction",
        "sleep_duration",
        "dietary_habits",
        "degree",
        "suicidal_thoughts",
        "work_study_hours",
        "financial_stress",
        "family_history"
    ]


    missing = []
    for field in required_fields:

        if field not in data:

            missing.append(field)

    if missing:

        return False, (
            "Missing fields: "
            +
            ", ".join(missing)
        )

    # Numeric validation

    try:

        age = float(data["age"])
        cgpa = float(data["cgpa"])

        academic_pressure = float(
            data["academic_pressure"]
        )

        work_pressure = float(
            data["work_pressure"]
        )

        study_satisfaction = float(
            data["study_satisfaction"]
        )

        job_satisfaction = float(
            data["job_satisfaction"]
        )

        work_study_hours = float(
            data["work_study_hours"]
        )

        financial_stress = float(
            data["financial_stress"]
        )

    except ValueError:

        return False, (
            "Numeric fields contain invalid values."
        )


    # Range validation

    if not 10 <= age <= 100:

        return False, "Age must be between 10 and 100."


    if not 0 <= cgpa <= 10:

        return False, "CGPA must be between 0 and 10."


    if not 0 <= academic_pressure <= 5:

        return False, "Academic pressure must be 0-5."


    if not 0 <= work_pressure <= 5:

        return False, "Work pressure must be 0-5."


    if not 0 <= study_satisfaction <= 5:

        return False, "Study satisfaction must be 0-5."


    if not 0 <= job_satisfaction <= 5:

        return False, "Job satisfaction must be 0-5."


    if not 0 <= work_study_hours <= 24:

        return False, "Work/study hours must be 0-24."


    if not 0 <= financial_stress <= 5:

        return False, "Financial stress must be 0-5."


    return True, "Valid"

# PREDICTION API
@app.route(
    "/api/predict",
    methods=["POST"]
)
def predict():
    try:
        # Check model
        if model is None:
            return jsonify({

                "status": "error",

                "message":
                    "ML model is not loaded. "
                    "Run train_model.py first."

            }), 500

        # Get JSON
        data = request.get_json(
            silent=True
        )
        if data is None:

            return jsonify({

                "status": "error",

                "message":
                    "Invalid JSON data."

            }), 400

        # Validate

        valid, message = validate_input(
            data
        )


        if not valid:

            return jsonify({

                "status": "error",

                "message": message

            }), 400


        # Prepare features
        person = prepare_features(
            data
        )
        print("\nIncoming data:")
        print(person)
        # Prediction
        prediction = model.predict(
            person
        )[0]
        # Probability
        probability = model.predict_proba(
            person
        )[0][1]
        probability_percentage = round(
            float(probability * 100),
            2
        )


        # Risk level

        if probability_percentage < 30:

            risk_level = "Low"

            risk_class = "low"

            icon = "😊"

        elif probability_percentage < 60:

            risk_level = "Moderate"

            risk_class = "moderate"

            icon = "😐"


        else:

            risk_level = "High"

            risk_class = "high"

            icon = "⚠️"


        # --------------------------------------------------
        # Prediction label
        # --------------------------------------------------

        if int(prediction) == 1:

            prediction_label = (
                "Higher predicted depression risk"
            )

        else:

            prediction_label = (
                "Lower predicted depression risk"
            )

        # Response

        response = {

            "status": "success",

            "prediction": int(
                prediction
            ),

            "prediction_label":
                prediction_label,

            "probability":
                probability_percentage,

            "risk_level":
                risk_level,

            "risk_class":
                risk_class,

            "icon":
                icon,

            "features": {

                "total_pressure":
                    float(
                        person["Total_Pressure"].iloc[0]
                    ),

                "total_satisfaction":
                    float(
                        person["Total_Satisfaction"].iloc[0]
                    ),

                "stress_index":
                    float(
                        person["Stress_Index"].iloc[0]
                    ),

                "pressure_satisfaction_ratio":
                    round(
                        float(
                            person[
                                "Pressure_Satisfaction_Ratio"
                            ].iloc[0]
                        ),
                        2
                    )

            },

            "message":
                "This result is an ML-based "
                "screening estimate and is not "
                "a medical diagnosis."

        }


        print("\n========================================")
        print("PREDICTION RESULT")
        print("========================================")
        print(
            "Prediction:",
            prediction
        )
        print(
            "Probability:",
            probability_percentage,
            "%"
        )
        print(
            "Risk:",
            risk_level
        )
        print("========================================")


        return jsonify(
            response
        )


    except Exception as e:

        print("\nPREDICTION ERROR:")
        print(e)

        return jsonify({

            "status": "error",

            "message":
                "Prediction failed: "
                + str(e)

        }), 500


# START SERVER

if __name__ == "__main__":

    print("\n========================================")
    print("       MINDCARE AI BACKEND")
    print("========================================")
    print("Server: http://127.0.0.1:5000")
    print("API:    http://127.0.0.1:5000/api/predict")
    print("========================================\n")

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )

