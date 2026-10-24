<div align="center">

# 🩺 Diabetes Prediction

**An educational web app that provides an informational diabetes screening indication from health measurements.**

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-000000?style=flat-square&logo=flask&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white)

</div>

---

## 📖 Overview

This project provides a web-based educational screening experience. Users enter eight health measurements and receive an indication from a machine-learning model trained on the supplied dataset.

The Flask app validates submitted values, scales features with `StandardScaler`, and uses a scikit-learn `LogisticRegression` classifier. The model is fitted from `diabetes.csv` when a prediction is requested.

> ⚠️ **Disclaimer:** This tool is for educational purposes only. It is not a medical diagnostic tool and cannot diagnose or rule out diabetes. Consult a qualified healthcare professional about health concerns.

## 🧾 Dataset requirements

Place a `diabetes.csv` file beside `application.py` to enable predictions. It must contain these feature columns and an `Outcome` target column:

| Column | Description |
|---|---|
| `Pregnancies` | Number of previous pregnancies |
| `Glucose` | Glucose measurement (mg/dL) |
| `BloodPressure` | Diastolic blood pressure (mm Hg) |
| `SkinThickness` | Triceps skinfold measurement (mm) |
| `Insulin` | Insulin measurement (mu U/ml) |
| `BMI` | Body mass index |
| `DiabetesPedigreeFunction` | Diabetes pedigree function value |
| `Age` | Age in years |
| `Outcome` | Training label: `1` or `0` |

## 🧪 How it works

The app checks that the dataset is present, contains all required columns, has complete values, and includes both outcome labels. It standardizes the eight input features with `StandardScaler` and fits a logistic regression model using the dataset. The repository does not publish validated performance metrics.

## 🛠️ Tech Stack

- **Backend:** Python, Flask
- **Machine learning and data:** Scikit-learn, Pandas
- **Frontend:** Jinja templates, HTML, CSS

## 📂 Project Structure

```
Diabetes-Prediction/
├── application.py     # Flask routes and prediction model
├── diabetes.csv       # Required training dataset (not included)
├── requirements.txt
├── templates/         # Jinja pages
└── static/
    └── DiabetesPrediction/
        ├── css/style.css
        └── images/     # Page imagery
```

## 🚀 Getting Started

```bash
git clone https://github.com/SarthakNere/Diabetes-Prediction.git
cd Diabetes-Prediction
pip install -r requirements.txt
```

Add a `diabetes.csv` dataset beside `application.py`, then start the Flask app:

```bash
python application.py
```

Open http://127.0.0.1:5000 in your browser. The home and about pages work without the dataset; prediction requests require it.

### Dataset format

The CSV header must include all columns below. Each row should contain the eight feature values followed by its training label:

```csv
Pregnancies,Glucose,BloodPressure,SkinThickness,Insulin,BMI,DiabetesPedigreeFunction,Age,Outcome
2,120,70,25,80,28.5,0.45,35,0
```

## 👤 Author

**Sarthak Nere**
- GitHub: [@SarthakNere](https://github.com/SarthakNere)
- LinkedIn: [linkedin.com/in/sarthaknere](https://linkedin.com/in/sarthaknere)
