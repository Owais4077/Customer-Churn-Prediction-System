import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
import joblib
import os

from data_preprocessing import preprocess_data, get_preprocessor

def train_and_evaluate():
    # Load data
    print("Loading data...")
    try:
        df = pd.read_csv('data/telco_customer_churn.csv')
    except FileNotFoundError:
        print("Error: data/telco_customer_churn.csv not found.")
        print("Please make sure you have downloaded the dataset and placed it in the 'data' directory.")
        return

    # Preprocess data
    print("Preprocessing data...")
    X, y = preprocess_data(df)
    
    # Split data
    print("Splitting data into training and testing sets...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # Get preprocessor
    preprocessor = get_preprocessor()

    # --- Logistic Regression ---
    print("Training Logistic Regression model...")
    lr_pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                                  ('classifier', LogisticRegression(random_state=42, max_iter=1000))])
    lr_pipeline.fit(X_train, y_train)
    lr_preds = lr_pipeline.predict(X_test)
    lr_accuracy = accuracy_score(y_test, lr_preds)
    print(f"Logistic Regression Accuracy: {lr_accuracy:.4f}")

    # --- XGBoost ---
    print("Training XGBoost model...")
    xgb_pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                                   ('classifier', XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='logloss'))])
    xgb_pipeline.fit(X_train, y_train)
    xgb_preds = xgb_pipeline.predict(X_test)
    xgb_accuracy = accuracy_score(y_test, xgb_preds)
    print(f"XGBoost Accuracy: {xgb_accuracy:.4f}")

    # --- Save the best model ---
    if xgb_accuracy > lr_accuracy:
        best_model = xgb_pipeline
        model_name = "XGBoost"
    else:
        best_model = lr_pipeline
        model_name = "Logistic Regression"
        
    print(f"Saving the best model ({model_name}) to models/churn_model.joblib")
    
    # Create models directory if it doesn't exist
    if not os.path.exists('models'):
        os.makedirs('models')
        
    joblib.dump(best_model, 'models/churn_model.joblib')
    print("Model saved successfully.")

if __name__ == '__main__':
    train_and_evaluate()
