from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Load trained models and preprocessing
logistic_model = joblib.load("logistic.pkl")
knn_model = joblib.load("knn.pkl")
decision_tree_model = joblib.load("decisiontree.pkl")
scaler = joblib.load("scaler.pkl")
label_encoders = joblib.load("label_encoders.pkl")

# List of features your model expects
FEATURES = [
    "Country","Age","Gender","BMI","Smoking_Status","Alcohol_Consumption",
    "Family_History_Cancer","Genetic_Mutations","Chronic_Diseases",
    "Physical_Activity_Level","Diet_Type","Radiation_Exposure",
    "Previous_Cancers","Blood_Pressure","Cholesterol_Level",
    "White_Blood_Cell_Count","Red_Blood_Cell_Count","Platelet_Count",
    "Tumor_Markers","Symptom_Severity","Diagnosis_Delay_Days",
    "Treatment_Type","Survival_Years_After_Diagnosis"
]

@app.route("/")
def home():
    return render_template("interface.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = {}
    for feature in FEATURES:
        val = request.form.get(feature)
        if val is None or val == "":
            return f"Missing value for {feature}", 400 

        # Convert numeric fields
        try:
            val = float(val)
        except ValueError:
            pass 
        # Encode categorical fields
        if feature in label_encoders:
            le = label_encoders[feature]
            if val not in le.classes_:
                return f"Invalid value for {feature}: {val}", 400
            val = le.transform([val])[0]

        data[feature] = val

    # Reorder columns exactly as training data
    df = pd.DataFrame([data])
    df = df[scaler.feature_names_in_]  

    # Scale numeric values
    df_scaled = scaler.transform(df)

    # Prediction
    def interpret(pred): 
        return "Cancer Detected" if pred == 1 else "No Cancer"

    results = {
        "Logistic": interpret(logistic_model.predict(df_scaled)[0]),
        "KNN": interpret(knn_model.predict(df_scaled)[0]),
        "DecisionTree": interpret(decision_tree_model.predict(df_scaled)[0])
    }

    return render_template("interface.html", results=results)

app.run()
