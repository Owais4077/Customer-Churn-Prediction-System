# Customer Churn Prediction System

This project predicts whether a telecom customer will churn (leave the service) using a machine learning model. The web interface is built with Flask.

## Project Structure

```
Customer_Churn_Prediction_System/
│
├── app/
│   ├── app.py
│   └── templates/
│       └── index.html
│
├── src/
│   ├── train_model.py
│   ├── data_preprocessing.py
│   └── __init__.py
│
├── models/
│   └── churn_model.joblib
│
├── data/
│   └── telco_customer_churn.csv
│
├── requirements.txt
└── README.md
```

## How to Use

### 1. Install Dependencies

First, make sure you have Python installed. Then, install the required packages using pip:

```bash
pip install -r requirements.txt
```

### 2. Train the Model

To train the machine learning model, run the following command in your terminal from the project root directory:

```bash
python src/train_model.py
```

This script will load the dataset, preprocess it, train both a Logistic Regression and an XGBoost model, and save the best-performing model to the `models/` directory as `churn_model.joblib`.

### 3. Run the Flask App

Once the model is trained and saved, you can start the Flask web application:

```bash
python app/app.py
```

### 4. Access the Application

Open your web browser and navigate to the following URL:

[http://127.0.0.1:5000/](http://127.0.0.1:5000/)

You will see a form where you can input customer details. Fill out the form and click "Predict Churn" to see the prediction.
