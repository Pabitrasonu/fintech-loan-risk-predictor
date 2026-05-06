import pandas as pd
import numpy as np
import joblib
import os
import logging
import shap

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def load_artifacts(filepath=None):
    """
    Safely loads the model and preprocessing artifacts.
    """
    if filepath is None:
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        filepath = os.path.join(base_dir, 'models', 'model.pkl')
        
    if not os.path.exists(filepath):
        logging.error(f"Model file {filepath} not found.")
        return None
    try:
        artifacts = joblib.load(filepath)
        return artifacts
    except Exception as e:
        logging.error(f"Error loading model: {e}")
        return None

def preprocess_single_record(data, artifacts):
    """
    Applies the exact same transformations as the training pipeline.
    data: dictionary of input features
    """
    # Convert dictionary to DataFrame
    df = pd.DataFrame([data])
    
    df_proc = df.copy()
    
    numeric_cols = list(artifacts['medians'].keys())
    cat_cols = list(artifacts['modes'].keys())

    # Handle missing values using training medians and modes
    for col in numeric_cols:
        if col in df_proc.columns:
            # Replace empty strings with NaN first
            df_proc[col] = pd.to_numeric(df_proc[col], errors='coerce')
            df_proc[col] = df_proc[col].fillna(artifacts['medians'][col])
        else:
            df_proc[col] = artifacts['medians'][col]

    for col in cat_cols:
        if col in df_proc.columns:
            # If value is empty or None, replace with mode
            df_proc[col] = df_proc[col].replace('', np.nan)
            df_proc[col] = df_proc[col].fillna(artifacts['modes'][col])
        else:
            df_proc[col] = artifacts['modes'][col]

    # Feature Engineering
    app_inc = df_proc['ApplicantIncome']
    coapp_inc = df_proc['CoapplicantIncome']
    df_proc['TotalIncome'] = app_inc + coapp_inc
    
    loan_amt = df_proc['LoanAmount']
    loan_term = df_proc['Loan_Amount_Term']
    df_proc['LoanPerTerm'] = np.where(loan_term == 0, 0, loan_amt / loan_term)
    
    df_proc['Log_TotalIncome'] = np.log1p(df_proc['TotalIncome'])
    df_proc['Log_LoanAmount'] = np.log1p(df_proc['LoanAmount'])
    
    df_proc['DebtToIncome'] = np.where(df_proc['TotalIncome'] == 0, 0, loan_amt / df_proc['TotalIncome'])

    # Encoding
    for col in cat_cols:
        if col in artifacts['encoders']:
            le = artifacts['encoders'][col]
            known_classes = le.classes_
            val = str(df_proc[col].iloc[0])
            if val not in known_classes:
                val = artifacts['modes'][col]
            df_proc[col] = le.transform([val])

    # Ensure column order matches training
    feature_names = artifacts['feature_names']
    
    # Only keep expected features in correct order
    # Fill missing with 0 just in case
    for col in feature_names:
        if col not in df_proc.columns:
            df_proc[col] = 0
            
    df_final = df_proc[feature_names]
    
    # Scaling
    scaler = artifacts['scaler']
    scaled_data = scaler.transform(df_final)
    
    return scaled_data

def make_prediction(data, model_name="Random Forest"):
    """
    Orchestrates loading, preprocessing, and prediction.
    Returns: label, prob_approve, prob_reject
    """
    artifacts = load_artifacts()
    if artifacts is None:
        return "Error", 0.0, 0.0
        
    try:
        processed_data = preprocess_single_record(data, artifacts)
        
        # Access the selected model
        if 'models' in artifacts and model_name in artifacts['models']:
            model = artifacts['models'][model_name]
        elif 'model' in artifacts:
            # Fallback for old artifacts
            model = artifacts['model']
        else:
            logging.error(f"Model {model_name} not found in artifacts.")
            return "Error", 0.0, 0.0
        
        # Predict
        prediction = model.predict(processed_data)[0]
        probabilities = model.predict_proba(processed_data)[0]
        
        # probabilities array: [prob_class_0, prob_class_1]
        # class_0 usually means N (Rejected), class_1 means Y (Approved)
        prob_reject = probabilities[0] * 100
        prob_approve = probabilities[1] * 100
        
        label = "Approved" if prediction == 1 else "Rejected"
        
        return label, prob_approve, prob_reject
    except Exception as e:
        logging.error(f"Prediction failed: {e}")
        return "Error", 0.0, 0.0

def get_shap_explanation(data, model_name="Random Forest"):
    """
    Calculates SHAP values for a single record to explain the prediction.
    Returns: list of tuples (feature_name, shap_value) sorted by absolute impact
    """
    artifacts = load_artifacts()
    if artifacts is None:
        return []
        
    try:
        processed_data = preprocess_single_record(data, artifacts)
        feature_names = artifacts['feature_names']
        
        if 'models' in artifacts and model_name in artifacts['models']:
            model = artifacts['models'][model_name]
        elif 'model' in artifacts:
            model = artifacts['model']
        else:
            return []

        # Choose explainer based on model type
        if model_name in ["Random Forest", "XGBoost"]:
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(processed_data)
            
            # TreeExplainer might return a list of arrays for multi-class or a single array
            if isinstance(shap_values, list):
                # We explain the 'Approved' class (index 1)
                idx = 1 if len(shap_values) > 1 else 0
                vals = shap_values[idx][0]
            else:
                # For XGBoost it's often a single array representing log odds
                vals = shap_values[0]
                # If the shape has 2 dimensions for classes, take class 1
                if len(vals.shape) > 0 and vals.shape[-1] == 2:
                    vals = vals[:, 1]
        elif model_name == "Logistic Regression":
            explainer = shap.LinearExplainer(model, processed_data) # Ideally background data, but taking shortcut
            shap_values = explainer.shap_values(processed_data)
            vals = shap_values[0]
        else:
            return []

        # Flatten just in case
        vals = np.array(vals).flatten()
        
        # Map values to feature names
        feature_impacts = list(zip(feature_names, vals))
        
        # Sort by absolute impact (descending)
        feature_impacts.sort(key=lambda x: abs(x[1]), reverse=True)
        
        return feature_impacts
    except Exception as e:
        logging.error(f"SHAP calculation failed: {e}")
        return []
