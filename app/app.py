import os
import pickle
import pandas as pd
from flask import Flask, request, render_template

# -------------------------------
# PATH CONFIG (robust structure)
# -------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "templates"),
    static_folder=os.path.join(BASE_DIR, "static")
)

# -------------------------------
# LOAD MODEL
# -------------------------------
MODEL_PATH = os.path.join(BASE_DIR, "models", "model.pkl")

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

# -------------------------------
# HOME
# -------------------------------
@app.route("/")
def home():
    return render_template("index.html")

# -------------------------------
# PREDICT
# -------------------------------
@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = {
            "Area": float(request.form["area"]),
            "Bedrooms": int(request.form["bedrooms"]),
            "Bathrooms": int(request.form["bathrooms"]),
            "Age": int(request.form["age"]),
            "Location": request.form["location"],
            "Property_Type": request.form["property_type"]
        }

        input_df = pd.DataFrame([data])

        prediction = model.predict(input_df)[0]

        return render_template(
            "results.html",
            prediction_text=f"₹ {round(prediction, 2):,}"
        )

    except Exception as e:
        return render_template(
            "results.html",
            prediction_text="Something went wrong. Please check inputs."
        )

# -------------------------------
# RUN APP
# -------------------------------
if __name__ == "__main__":
    app.run(debug=True)