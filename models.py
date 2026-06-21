# models.py
import pandas as pd
import numpy as np
import joblib 
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

df = pd.read_csv("appendix_cancer_prediction_dataset.csv")

#drop id column
df = df.drop("Patient_ID", axis=1)

#label encode
label_encoders ={}
for col in df.columns:
    if df[col].dtype == "object":
        df[col] = df[col].fillna("None")  # replace missing with 'None'
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        label_encoders[col] = le


target = "Appendix_Cancer_Prediction"
X = df.drop(target, axis=1)
y = df[target]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

#logistic regression
logistic_model = LogisticRegression(max_iter=3000,class_weight="balanced")
logistic_model.fit(X_train, y_train)

#knn
knn_model = KNeighborsClassifier(n_neighbors=20)
knn_model.fit(X_train, y_train)

#decision tree
decision_tree_model = DecisionTreeClassifier(max_depth=6, criterion="entropy")
decision_tree_model.fit(X_train, y_train)

#prediction for flask
def predict_all(input_dict):
    """
    input_dict = {
        "Age": 35,
        "Smoking": "Yes",
        ...
    }
    """

    new_df = pd.DataFrame([input_dict])

    for col in new_df.columns:
        if col in label_encoders:
            new_df[col] = label_encoders[col].transform(new_df[col])

    new_scaled = scaler.transform(new_df)

    #predictions
    pred1 = logistic_model.predict(new_scaled)[0]
    pred2 = knn_model.predict(new_scaled)[0]
    pred3 = decision_tree_model.predict(new_scaled)[0]

    return {
        "Logistic Regression": int(pred1),
        "KNN": int(pred2),
        "Decision Tree": int(pred3)
    }

joblib.dump(logistic_model, "logistic.pkl")
joblib.dump(knn_model, "knn.pkl")
joblib.dump(decision_tree_model, "decisiontree.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(label_encoders, "label_encoders.pkl")
 