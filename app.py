from flask import Flask, request, render_template
import joblib
import pandas as pd
import sys
import os

# Add src directory to Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))

from data_preprocessing import preprocess_single

app = Flask(__name__)

# Load the trained model
try:
    model = joblib.load('models/churn_model.joblib')
except FileNotFoundError:
    print("Error: models/churn_model.joblib not found.")
    print("Please train the model first by running: python src/train_model.py")
    model = None

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return render_template('index.html', prediction_text='Model not loaded. Please train the model first.')

    # Get form data
    input_data = {
        'gender': request.form['gender'],
        'SeniorCitizen': int(request.form['SeniorCitizen']),
        'Partner': request.form['Partner'],
        'Dependents': request.form['Dependents'],
        'tenure': int(request.form['tenure']),
        'PhoneService': request.form['PhoneService'],
        'MultipleLines': request.form['MultipleLines'],
        'InternetService': request.form['InternetService'],
        'OnlineSecurity': request.form['OnlineSecurity'],
        'OnlineBackup': request.form['OnlineBackup'],
        'DeviceProtection': request.form['DeviceProtection'],
        'TechSupport': request.form['TechSupport'],
        'StreamingTV': request.form['StreamingTV'],
        'StreamingMovies': request.form['StreamingMovies'],
        'Contract': request.form['Contract'],
        'PaperlessBilling': request.form['PaperlessBilling'],
        'PaymentMethod': request.form['PaymentMethod'],
        'MonthlyCharges': float(request.form['MonthlyCharges']),
        'TotalCharges': request.form.get('TotalCharges')
    }
    
    # Handle empty TotalCharges
    if not input_data['TotalCharges']:
        input_data['TotalCharges'] = None
    else:
        input_data['TotalCharges'] = float(input_data['TotalCharges'])


    # Preprocess the input data
    input_df = preprocess_single(input_data)
    
    # Make prediction
    prediction = model.predict(input_df)
    prediction_proba = model.predict_proba(input_df)

    # Display result
    churn_status = 'Yes' if prediction[0] == 1 else 'No'
    churn_probability = prediction_proba[0][1] * 100
    
    prediction_text = f'Customer will churn: {churn_status} (Probability: {churn_probability:.2f}%)'

    return render_template('index.html', prediction_text=prediction_text)

if __name__ == '__main__':
    # Check if the model exists before running the app
    if model is None:
        print("Exiting: Model not found. Please train the model by running 'python src/train_model.py'")
    else:
        print("Starting Flask server...")
        app.run(debug=True)
