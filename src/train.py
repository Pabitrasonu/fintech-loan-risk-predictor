import pandas as pd
import numpy as np
import joblib
import logging
import os
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def load_data(filepath):
    logging.info(f"Loading data from {filepath}")
    df = pd.read_csv(filepath)
    return df

def preprocess_and_engineer(df, is_training=True, artifacts=None):
    """
    Handles missing values, feature engineering, and encoding.
    Returns processed dataframe and updated artifacts (encoders, medians, modes).
    """
    logging.info("Starting preprocessing and feature engineering")
    df_proc = df.copy()
    
    if artifacts is None:
        artifacts = {}

    # Drop Loan_ID if present
    if 'Loan_ID' in df_proc.columns:
        df_proc = df_proc.drop('Loan_ID', axis=1)

    # Separate numeric and categorical columns
    numeric_cols = df_proc.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df_proc.select_dtypes(include=['object']).columns.tolist()
    
    # Remove target if present from features lists
    if 'Loan_Status' in numeric_cols: numeric_cols.remove('Loan_Status')
    if 'Loan_Status' in cat_cols: cat_cols.remove('Loan_Status')

    # Handle missing values
    if is_training:
        artifacts['medians'] = {}
        artifacts['modes'] = {}
        
        for col in numeric_cols:
            median_val = df_proc[col].median()
            artifacts['medians'][col] = median_val
            df_proc[col] = df_proc[col].fillna(median_val)
            
        for col in cat_cols:
            mode_val = df_proc[col].mode()[0]
            artifacts['modes'][col] = mode_val
            df_proc[col] = df_proc[col].fillna(mode_val)
    else:
        # Use training medians/modes
        for col in numeric_cols:
            if col in artifacts['medians']:
                df_proc[col] = df_proc[col].fillna(artifacts['medians'][col])
            else:
                df_proc[col] = df_proc[col].fillna(0) # Fallback
                
        for col in cat_cols:
            if col in artifacts['modes']:
                df_proc[col] = df_proc[col].fillna(artifacts['modes'][col])
            else:
                df_proc[col] = df_proc[col].fillna('Unknown')

    # Feature Engineering
    logging.info("Applying feature engineering")
    # TotalIncome = ApplicantIncome + CoapplicantIncome
    app_inc = df_proc['ApplicantIncome'] if 'ApplicantIncome' in df_proc.columns else 0
    coapp_inc = df_proc['CoapplicantIncome'] if 'CoapplicantIncome' in df_proc.columns else 0
    df_proc['TotalIncome'] = app_inc + coapp_inc
    
    # LoanPerTerm = LoanAmount / Loan_Amount_Term
    loan_amt = df_proc['LoanAmount'] if 'LoanAmount' in df_proc.columns else 0
    loan_term = df_proc['Loan_Amount_Term'] if 'Loan_Amount_Term' in df_proc.columns else 1
    # Avoid division by zero
    df_proc['LoanPerTerm'] = np.where(loan_term == 0, 0, loan_amt / loan_term)
    
    # Log transformations
    df_proc['Log_TotalIncome'] = np.log1p(df_proc['TotalIncome'])
    df_proc['Log_LoanAmount'] = np.log1p(df_proc['LoanAmount']) if 'LoanAmount' in df_proc.columns else 0
    
    # DebtToIncome = LoanAmount / TotalIncome
    df_proc['DebtToIncome'] = np.where(df_proc['TotalIncome'] == 0, 0, loan_amt / df_proc['TotalIncome'])

    # Encoding categorical features
    logging.info("Encoding categorical features")
    if is_training:
        artifacts['encoders'] = {}
        for col in cat_cols:
            le = LabelEncoder()
            # Convert to string to avoid mixed type issues
            df_proc[col] = df_proc[col].astype(str)
            df_proc[col] = le.fit_transform(df_proc[col])
            artifacts['encoders'][col] = le
    else:
        for col in cat_cols:
            if col in artifacts['encoders']:
                le = artifacts['encoders'][col]
                # Handle unseen labels by mapping them to a known class or a default (e.g. mode)
                known_classes = le.classes_
                df_proc[col] = df_proc[col].astype(str).apply(lambda x: x if x in known_classes else artifacts['modes'][col])
                df_proc[col] = le.transform(df_proc[col])
            else:
                df_proc[col] = 0

    return df_proc, artifacts

def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    filepath = os.path.join(base_dir, 'data', 'loan_train.csv')
    if not os.path.exists(filepath):
        logging.error(f"Dataset {filepath} not found. Please ensure it exists in the current directory.")
        return

    df = load_data(filepath)
    
    # Preprocess features
    df_features, artifacts = preprocess_and_engineer(df.drop('Loan_Status', axis=1) if 'Loan_Status' in df.columns else df)
    
    # Preprocess target
    if 'Loan_Status' in df.columns:
        if df['Loan_Status'].dtype == 'object':
            y = df['Loan_Status'].map({'Y': 1, 'N': 0}).fillna(0)
        else:
            y = df['Loan_Status'].fillna(0)
    else:
        logging.error("Target column 'Loan_Status' not found.")
        return

    # Scaling
    logging.info("Applying StandardScaler")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_features)
    artifacts['scaler'] = scaler
    artifacts['feature_names'] = df_features.columns.tolist()

    # Train Test Split
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y)

    # Model Training & Hyperparameter Tuning
    logging.info("Training Models: RandomForest, XGBoost, Logistic Regression")
    
    models = {}
    best_params = {}
    train_accs = {}
    test_accs = {}

    # 1. Random Forest
    logging.info("Training Random Forest...")
    rf_param_grid = {
        'n_estimators': [50, 100],
        'max_depth': [None, 5, 10],
        'min_samples_split': [2, 10]
    }
    rf = RandomForestClassifier(random_state=42)
    rf_grid = GridSearchCV(estimator=rf, param_grid=rf_param_grid, cv=5, scoring='accuracy', n_jobs=-1)
    rf_grid.fit(X_train, y_train)
    models['Random Forest'] = rf_grid.best_estimator_
    best_params['Random Forest'] = rf_grid.best_params_
    
    # 2. XGBoost
    logging.info("Training XGBoost...")
    xgb_param_grid = {
        'n_estimators': [50, 100],
        'max_depth': [3, 5, 7],
        'learning_rate': [0.01, 0.1]
    }
    xgb = XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='logloss')
    xgb_grid = GridSearchCV(estimator=xgb, param_grid=xgb_param_grid, cv=5, scoring='accuracy', n_jobs=-1)
    xgb_grid.fit(X_train, y_train)
    models['XGBoost'] = xgb_grid.best_estimator_
    best_params['XGBoost'] = xgb_grid.best_params_
    
    # 3. Logistic Regression
    logging.info("Training Logistic Regression...")
    lr_param_grid = {
        'C': [0.1, 1.0, 10.0],
        'solver': ['liblinear', 'lbfgs']
    }
    lr = LogisticRegression(random_state=42, max_iter=1000)
    lr_grid = GridSearchCV(estimator=lr, param_grid=lr_param_grid, cv=5, scoring='accuracy', n_jobs=-1)
    lr_grid.fit(X_train, y_train)
    models['Logistic Regression'] = lr_grid.best_estimator_
    best_params['Logistic Regression'] = lr_grid.best_params_

    artifacts['models'] = models

    # Evaluate
    for name, model in models.items():
        train_acc = model.score(X_train, y_train)
        test_acc = model.score(X_test, y_test)
        train_accs[name] = train_acc
        test_accs[name] = test_acc
        logging.info(f"[{name}] Best Params: {best_params[name]}")
        logging.info(f"[{name}] Train Acc: {train_acc:.4f} | Test Acc: {test_acc:.4f}")

    # Save artifacts
    model_path = os.path.join(base_dir, 'models', 'model.pkl')
    joblib.dump(artifacts, model_path)
    logging.info(f"Model and artifacts saved successfully to {model_path}")

if __name__ == "__main__":
    main()
