import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix

data = pd.read_csv("credit_risk_dataset.csv")
X = data.drop(columns=["default"])
y = data["default"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

mlflow.set_experiment("Credit_Risk_Experiment")

with mlflow.start_run() as run:
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]
    accuracy = accuracy_score(y_test, predictions)
    auc = roc_auc_score(y_test, probabilities)
    matrix = confusion_matrix(y_test, predictions)

    mlflow.log_param("model", "LogisticRegression")
    mlflow.log_param("max_iter", 1000)
    mlflow.log_param("test_size", 0.2)
    mlflow.log_param("random_state", 42)
    mlflow.log_metric("accuracy", accuracy)
    mlflow.log_metric("roc_auc", auc)
    mlflow.sklearn.log_model(model, "credit_risk_model")

    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))
    print("Accuracy:", accuracy)
    print("ROC-AUC:", auc)
    print("Confusion matrix:\n", matrix)
    print("Experiment completed successfully.")
    print("MLflow run ID:", run.info.run_id)
