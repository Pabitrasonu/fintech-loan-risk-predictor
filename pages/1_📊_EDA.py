import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os

st.set_page_config(page_title="EDA", page_icon="📊", layout="wide")

st.title("📊 Exploratory Data Analysis")
st.markdown("Analyze the historical training data used for the Loan Approval model.")

@st.cache_data
def load_data():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    filepath = os.path.join(base_dir, 'data', 'loan_train.csv')
    if os.path.exists(filepath):
        return pd.read_csv(filepath)
    return None

df = load_data()

if df is not None:
    st.subheader("Data Overview")
    st.dataframe(df.head())
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Loan Status Distribution")
        fig, ax = plt.subplots()
        sns.countplot(data=df, x='Loan_Status', palette="Set2", ax=ax)
        st.pyplot(fig)
        
    with col2:
        st.subheader("Applicant Income Distribution")
        fig, ax = plt.subplots()
        sns.histplot(data=df, x='ApplicantIncome', bins=30, kde=True, color='skyblue', ax=ax)
        st.pyplot(fig)
        
    st.subheader("Loan Amount vs Applicant Income")
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.scatterplot(data=df, x='ApplicantIncome', y='LoanAmount', hue='Loan_Status', palette="Set1", ax=ax)
    st.pyplot(fig)
else:
    st.error("Data file not found. Please check `data/loan_train.csv`.")
