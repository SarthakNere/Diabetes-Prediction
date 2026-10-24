import hmac
import os
import secrets
from functools import lru_cache
from math import isfinite
from pathlib import Path

import pandas as pd
from flask import Flask, abort, render_template, request, session
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "diabetes.csv"
FEATURES = (
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
)
FIELD_DEFINITIONS = (
    ("Pregnancies", "Pregnancies", "1", "Number of previous pregnancies.", "e.g. 2"),
    ("Age", "Age", "1", "Age in years.", "e.g. 35"),
    ("Glucose", "Glucose", "any", "Glucose measurement (mg/dL).", "e.g. 120"),
    ("BloodPressure", "Blood pressure", "any", "Diastolic pressure (mm Hg).", "e.g. 70"),
    ("SkinThickness", "Skin thickness", "any", "Triceps skinfold measurement (mm).", "e.g. 20"),
    ("Insulin", "Insulin", "any", "Insulin measurement (mu U/ml).", "e.g. 80"),
    ("BMI", "Body mass index (BMI)", "any", "BMI value (kg/m²).", "e.g. 25.5"),
    ("DiabetesPedigreeFunction", "Diabetes pedigree function", "any", "A value from the supplied dataset.", "e.g. 0.35"),
)

app = Flask(
    __name__,
    template_folder=str(BASE_DIR / "templates"),
    static_folder=str(BASE_DIR / "static"),
)
app.config["SECRET_KEY"] = os.environ.get("FLASK_SECRET_KEY") or secrets.token_hex(32)


def _form_fields(values=None, errors=None):
    values = values or {}
    errors = errors or {}
    return [
        {
            "name": name,
            "label": label,
            "step": step,
            "help_text": help_text,
            "placeholder": placeholder,
            "value": values.get(name, ""),
            "error": errors.get(name, ""),
        }
        for name, label, step, help_text, placeholder in FIELD_DEFINITIONS
    ]


def _csrf_token():
    token = session.get("_csrf_token")
    if token is None:
        token = secrets.token_urlsafe(32)
        session["_csrf_token"] = token
    return token


@lru_cache(maxsize=1)
def _get_model():
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Prediction data was not found at {DATA_PATH}.")

    data = pd.read_csv(DATA_PATH)
    required_columns = set(FEATURES) | {"Outcome"}
    missing_columns = required_columns.difference(data.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"The diabetes.csv file is missing required columns: {missing}.")
    if data.empty or data.loc[:, FEATURES].isnull().any().any() or data["Outcome"].isnull().any():
        raise ValueError("The diabetes.csv file must contain complete, non-empty feature and Outcome values.")
    if data["Outcome"].nunique() < 2:
        raise ValueError("The Outcome column must contain both 0 and 1 labels.")

    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(data.loc[:, FEATURES], data["Outcome"])
    return model


@app.get("/")
def home():
    return render_template("home.html", active_page="home")


@app.get("/predict/")
def predict():
    return render_template(
        "predict.html",
        active_page="predict",
        fields=_form_fields(),
        has_dataset=DATA_PATH.is_file(),
        csrf_token=_csrf_token(),
    )


@app.get("/about/")
def about():
    return render_template("about.html", active_page="about")


@app.post("/predict/result")
def result():
    expected_token = session.get("_csrf_token", "")
    submitted_token = request.form.get("csrf_token", "")
    if not expected_token or not hmac.compare_digest(expected_token, submitted_token):
        abort(400, description="Your form session expired. Reload the health check page and try again.")

    values = {name: request.form.get(name, "").strip() for name in FEATURES}
    field_errors = {}
    parsed_values = {}
    for name, value in values.items():
        if not value:
            field_errors[name] = "Enter a value."
            continue
        try:
            number = float(value)
        except ValueError:
            field_errors[name] = "Enter a valid number."
            continue
        if not isfinite(number) or number < 0:
            field_errors[name] = "Enter a finite, non-negative number."
            continue
        if name in {"Pregnancies", "Age"} and not number.is_integer():
            field_errors[name] = "Enter a whole number."
            continue
        parsed_values[name] = int(number) if name in {"Pregnancies", "Age"} else number

    context = {
        "active_page": "predict",
        "fields": _form_fields(values, field_errors),
        "has_dataset": DATA_PATH.is_file(),
        "csrf_token": _csrf_token(),
    }
    if field_errors:
        context["error"] = "Please check the highlighted fields and try again."
        return render_template("predict.html", **context), 400

    try:
        model = _get_model()
    except FileNotFoundError:
        context["error"] = "The prediction dataset is not installed. Add diabetes.csv beside application.py before requesting a result."
        context["has_dataset"] = False
        return render_template("predict.html", **context), 503
    except (ValueError, pd.errors.ParserError) as error:
        context["error"] = f"The diabetes.csv dataset could not be used: {error}"
        return render_template("predict.html", **context), 503

    features = pd.DataFrame([parsed_values], columns=FEATURES)
    flagged = int(model.predict(features)[0]) == 1
    context.update(
        prediction_flagged=flagged,
        prediction_title=(
            "Positive screening indication"
            if flagged
            else "No positive pattern indicated"
        ),
        prediction_message=(
            "The model returned a positive indication based on patterns in its training data. Consider discussing this result with a healthcare professional."
            if flagged
            else "The model did not return a positive indication for these inputs. This does not rule out diabetes or replace clinical testing."
        ),
    )
    return render_template("predict.html", **context)


if __name__ == "__main__":
    app.run(debug=False)
