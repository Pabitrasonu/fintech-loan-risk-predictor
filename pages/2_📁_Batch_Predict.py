import streamlit as st
import pandas as pd
import io
from src.predict import make_prediction

st.set_page_config(page_title="Batch Prediction", page_icon="📁", layout="wide")

st.title("📁 Batch Loan Prediction")
st.markdown("Upload a CSV file containing multiple applicant records to get predictions in bulk.")

st.info("The CSV should contain the same columns as the training data, without the 'Loan_Status' column.")

uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.subheader("Uploaded Data Preview")
    st.dataframe(df.head())
    
    if st.button("Run Batch Prediction 🚀", type="primary"):
        with st.spinner("Processing records..."):
            predictions = []
            confidences = []
            
            for index, row in df.iterrows():
                # Convert row to dict
                data_dict = row.to_dict()
                label, prob_approve, prob_reject = make_prediction(data_dict)
                predictions.append(label)
                if label == "Approved":
                    confidences.append(prob_approve)
                else:
                    confidences.append(prob_reject)
                    
            df['Prediction'] = predictions
            df['Confidence (%)'] = confidences
            
        st.success("Batch Prediction Complete!")
        st.subheader("Results")
        
        # Color coding
        def color_pred(val):
            color = '#2e8b57' if val == 'Approved' else '#8b2e2e'
            return f'background-color: {color}'
            
        st.dataframe(df.style.map(color_pred, subset=['Prediction']))
        
        # Download button
        csv_buffer = io.StringIO()
        df.to_csv(csv_buffer, index=False)
        st.download_button(
            label="Download Predictions as CSV 📥",
            data=csv_buffer.getvalue(),
            file_name="loan_predictions.csv",
            mime="text/csv",
        )
