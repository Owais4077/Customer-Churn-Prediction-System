import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import numpy as np

from sklearn.impute import SimpleImputer

def get_preprocessor():
    # Define categorical and numerical features
    categorical_features = ['gender', 'SeniorCitizen', 'Partner', 'Dependents', 'PhoneService', 'MultipleLines', 
                            'InternetService', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 
                            'TechSupport', 'StreamingTV', 'StreamingMovies', 'Contract', 
                            'PaperlessBilling', 'PaymentMethod']
    numerical_features = ['tenure', 'MonthlyCharges', 'TotalCharges']

    # Create preprocessing pipelines for both numerical and categorical data
    numerical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='mean')),
        ('scaler', StandardScaler())
    ])
    categorical_transformer = OneHotEncoder(handle_unknown='ignore')

    # Create a column transformer to apply different transformations to different columns
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numerical_transformer, numerical_features),
            ('cat', categorical_transformer, categorical_features)
        ],
        remainder='passthrough'
    )
    return preprocessor

def preprocess_data(df):
    # Drop customerID
    if 'customerID' in df.columns:
        df = df.drop('customerID', axis=1)

    # Handle missing values in TotalCharges
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'] = df['TotalCharges'].fillna(df['TotalCharges'].median())
    
    # Convert SeniorCitizen to object
    df['SeniorCitizen'] = df['SeniorCitizen'].astype(object)

    # Separate features and target
    X = df.drop('Churn', axis=1)
    y = df['Churn'].apply(lambda x: 1 if x == 'Yes' else 0)
    
    return X, y

def preprocess_single(input_dict):
    # Convert input dict to a DataFrame
    input_df = pd.DataFrame([input_dict])

    # Handle TotalCharges missing value for single prediction
    if 'TotalCharges' not in input_dict or pd.isna(input_dict['TotalCharges']):
        # Estimate TotalCharges based on tenure and MonthlyCharges
        # This is a simple estimation, a more complex model could be used
        tenure = input_dict.get('tenure', 0)
        monthly_charges = input_dict.get('MonthlyCharges', 0)
        input_df['TotalCharges'] = tenure * monthly_charges
    else:
        input_df['TotalCharges'] = pd.to_numeric(input_df['TotalCharges'], errors='coerce')

    # Convert SeniorCitizen to object
    input_df['SeniorCitizen'] = input_df['SeniorCitizen'].astype(object)
    
    # Ensure all categorical columns are present and in the correct order
    categorical_features = ['gender', 'Partner', 'Dependents', 'PhoneService', 'MultipleLines', 
                            'InternetService', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 
                            'TechSupport', 'StreamingTV', 'StreamingMovies', 'Contract', 
                            'PaperlessBilling', 'PaymentMethod']
    
    for col in categorical_features:
        if col not in input_df.columns:
            input_df[col] = 'No' # or some other default value

    return input_df
