# 🏦 Fintech Loan Risk Predictor

> An end-to-end Machine Learning application for intelligent loan approval prediction, built with Streamlit, powered by Random Forest, XGBoost, and Logistic Regression, with SHAP explainability and a rich professional UI.

![Python](https://img.shields.io/badge/Python-3.11-blue?style=for-the-badge&logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.57-FF4B4B?style=for-the-badge&logo=streamlit)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.8-orange?style=for-the-badge&logo=scikit-learn)
![XGBoost](https://img.shields.io/badge/XGBoost-3.2-green?style=for-the-badge)
![SHAP](https://img.shields.io/badge/SHAP-Explainability-purple?style=for-the-badge)

---

## ✨ Features

### 🤖 ML & Data Science
| Feature | Description |
|---|---|
| **Multi-Model Training** | Train & compare Random Forest, XGBoost, Logistic Regression |
| **Hyperparameter Tuning** | Grid Search CV for all three models |
| **Feature Engineering** | TotalIncome, DebtToIncome, Log transforms, LoanPerTerm |
| **SHAP Explainability** | Per-prediction feature importance via SHAP TreeExplainer & LinearExplainer |
| **Batch Prediction** | Upload a CSV and get bulk predictions with download |

### 🎨 UI/UX & Application
| Feature | Description |
|---|---|
| **🔐 Login System** | Role-based access (Admin & User) via session state |
| **📊 EDA Dashboard** | Interactive data visualizations with Seaborn & Matplotlib |
| **📉 Plotly Gauge Chart** | Circular risk gauge replacing plain progress bars |
| **🏆 Eligibility Score** | 0-100 score with Excellent / Moderate / Risky classification |
| **🧮 EMI Calculator** | Standalone page to calculate monthly EMI, total interest & repayment |
| **📄 PDF Report Export** | One-click downloadable assessment report with full applicant profile + SHAP factors |

---

## 🗂️ Project Structure

```
fintech-loan-risk-predictor/
│
├── app.py                      # Main Streamlit application (with login)
├── requirements.txt            # All Python dependencies
│
├── data/
│   └── loan_train.csv          # Training dataset
│
├── models/
│   └── model.pkl               # Trained model artifacts (auto-generated)
│
├── src/
│   ├── __init__.py
│   ├── train.py                # Model training pipeline (RF + XGBoost + LR)
│   ├── predict.py              # Inference + SHAP explanation logic
│   └── report.py               # PDF report generator
│
└── pages/
    ├── 1_📊_EDA.py             # Exploratory Data Analysis page
    ├── 2_📁_Batch_Predict.py   # Batch CSV prediction page
    └── 3_🧮_EMI_Calculator.py  # Standalone EMI calculator
```

---

## 🚀 Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/Pabitrasonu/fintech-loan-risk-predictor.git
cd fintech-loan-risk-predictor
```

### 2. Create a virtual environment
```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Train the models
```bash
python src/train.py
```
This will train all three models (Random Forest, XGBoost, Logistic Regression) using Grid Search CV and save the artifacts to `models/model.pkl`.

### 5. Run the application
```bash
streamlit run app.py
```

Open your browser at **http://localhost:8501**

---

## 🔐 Login Credentials

| Role | Username | Password |
|------|----------|----------|
| Admin | `admin` | `admin123` |
| User | `user` | `user123` |

---

## 🧮 EMI Formula Used

$$EMI = \frac{P \cdot r \cdot (1+r)^n}{(1+r)^n - 1}$$

Where:
- **P** = Principal loan amount
- **r** = Monthly interest rate (Annual rate / 12)
- **n** = Loan term in months

---

## 📦 Tech Stack

- **Frontend:** Streamlit, Plotly, Seaborn, Matplotlib
- **ML Models:** Scikit-Learn (Random Forest, Logistic Regression), XGBoost
- **Explainability:** SHAP
- **PDF Export:** FPDF2
- **Data:** Pandas, NumPy

---

## 🎯 ML Pipeline

```
Raw CSV Data
     ↓
Preprocessing (fill NaN, encode categoricals)
     ↓
Feature Engineering (TotalIncome, DebtToIncome, Log transforms)
     ↓
Standard Scaling
     ↓
Grid Search CV (3 models in parallel)
     ↓
Model Evaluation & Artifact Saving
     ↓
Real-time Prediction + SHAP Explanation
```

---

## 👤 Author

**Pabitra Sonu**  
GitHub: [@Pabitrasonu](https://github.com/Pabitrasonu)

---

## 📄 License

This project is for educational and demonstration purposes.
