from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load the trained model and scaler
model = joblib.load("model/loan_model.pkl")
scaler = joblib.load("model/scaler.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    income = float(request.form["income"])
    employment_years = float(request.form["employment_years"])
    loan_amount = float(request.form["loan_amount"])
    credit_score = float(request.form["credit_score"])
    debt_ratio = float(request.form["debt_ratio"])
    age = float(request.form["age"])

    data = np.array([[income, employment_years, loan_amount,
                      credit_score, debt_ratio, age]])

    data = scaler.transform(data)

    prediction = model.predict(data)

    if prediction[0] == 1:
        result = "⚠️ Loan Default Risk"
    else:
        result = "✅ Loan Approved"

    return render_template("index.html", prediction=result)

if __name__ == "__main__":
    app.run(debug=True)