import streamlit as st
import pandas as pd
from src.predict import make_prediction, get_shap_explanation
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from src.report import generate_pdf_report
# Configure page
st.set_page_config(
    page_title="Loan Approval AI",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Dark Theme CSS injection
st.markdown("""
<style>
    /* Main background */
    .stApp {
        background-color: #121212;
        color: #FFFFFF;
    }
    
    /* Result Cards */
    .result-card-approved {
        background: linear-gradient(135deg, #1e3c2f 0%, #0b2217 100%);
        border: 1px solid #2e8b57;
        border-radius: 10px;
        padding: 20px;
        text-align: center;
        box-shadow: 0 4px 15px rgba(46, 139, 87, 0.2);
        margin-bottom: 20px;
    }
    .result-card-rejected {
        background: linear-gradient(135deg, #3c1e1e 0%, #220b0b 100%);
        border: 1px solid #8b2e2e;
        border-radius: 10px;
        padding: 20px;
        text-align: center;
        box-shadow: 0 4px 15px rgba(139, 46, 46, 0.2);
        margin-bottom: 20px;
    }
    
    /* Metric typography */
    .metric-value {
        font-size: 2.5rem;
        font-weight: 700;
        margin: 10px 0;
    }
    .metric-label {
        font-size: 1.1rem;
        color: #a0a0a0;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    /* Progress bar overrides */
    .stProgress > div > div > div > div {
        background-color: #2e8b57;
    }
    
    /* Section headers */
    h2, h3 {
        color: #e0e0e0;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

def login_page():
    st.markdown("<h2 style='text-align: center; margin-top: 50px;'>🔐 Secure Login</h2>", unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 1.5, 1])
    with col2:
        with st.container(border=True):
            st.markdown("### Welcome to Loan Approval AI")
            username = st.text_input("Username (admin or user)")
            password = st.text_input("Password (admin123 or user123)", type="password")
            
            if st.button("Login", type="primary", use_container_width=True):
                if username == "admin" and password == "admin123":
                    st.session_state['logged_in'] = True
                    st.session_state['role'] = "Admin"
                    st.rerun()
                elif username == "user" and password == "user123":
                    st.session_state['logged_in'] = True
                    st.session_state['role'] = "User"
                    st.rerun()
                else:
                    st.error("Invalid username or password")

def main():
    st.title("🏦 Loan Approval AI")
    st.markdown("### Smart Loan Approval Prediction System")
    st.markdown("Enter the applicant's details below to get an AI-powered assessment of their loan application.")

    with st.sidebar:
        st.markdown(f"**👤 Logged in as:** {st.session_state.get('role', 'User')}")
        if st.button("Logout", use_container_width=True):
            st.session_state['logged_in'] = False
            st.rerun()
        
        st.divider()
        st.header("About Model")
        st.info("""
        This prediction system is powered by multiple models.
        Select your preferred model below:
        """)
        
        model_name = st.selectbox("🤖 Selected Model", ["Random Forest", "XGBoost", "Logistic Regression"])
        
        st.divider()
        st.markdown("Made with ❤️ using Streamlit")

    # Layout: Two main columns for Input and Output
    col_input, col_output = st.columns([1.5, 1])

    with col_input:
        st.subheader("📝 Application Form")
        
        with st.expander("👤 Personal Information", expanded=True):
            col1, col2 = st.columns(2)
            with col1:
                gender = st.selectbox("Gender", ["Male", "Female"])
                married = st.selectbox("Marital Status", ["Yes", "No"])
            with col2:
                dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
                education = st.selectbox("Education", ["Graduate", "Not Graduate"])
                
        with st.expander("💼 Financial Information", expanded=True):
            col1, col2 = st.columns(2)
            with col1:
                self_employed = st.selectbox("Self Employed", ["No", "Yes"])
                applicant_income = st.number_input("Applicant Income ($)", min_value=0, value=5000, step=500)
            with col2:
                coapplicant_income = st.number_input("Coapplicant Income ($)", min_value=0, value=0, step=500)
                credit_history = st.selectbox("Credit History Meets Guidelines", [1.0, 0.0], format_func=lambda x: "Yes (1.0)" if x == 1.0 else "No (0.0)")

        with st.expander("🏠 Loan Details", expanded=True):
            col1, col2 = st.columns(2)
            with col1:
                loan_amount = st.number_input("Loan Amount (in thousands $)", min_value=0, value=150, step=10)
                loan_term = st.selectbox("Loan Term (Months)", [360.0, 180.0, 480.0, 300.0, 84.0, 240.0, 120.0, 36.0, 60.0, 12.0])
            with col2:
                property_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])

        predict_btn = st.button("Analyze Application 🚀", type="primary", use_container_width=True)

    # Process prediction
    if predict_btn:
        with st.spinner("Analyzing profile..."):
            # Prepare data
            input_data = {
                'Gender': gender,
                'Married': married,
                'Dependents': dependents,
                'Education': education,
                'Self_Employed': self_employed,
                'ApplicantIncome': applicant_income,
                'CoapplicantIncome': coapplicant_income,
                'LoanAmount': loan_amount,
                'Loan_Amount_Term': loan_term,
                'Credit_History': credit_history,
                'Property_Area': property_area
            }
            
            # Predict
            label, prob_approve, prob_reject = make_prediction(input_data, model_name)
            
            # Get SHAP explanation
            shap_impacts = get_shap_explanation(input_data, model_name)
            
        with col_output:
            st.subheader("📊 Assessment Results")
            
            if label == "Error":
                st.error("Model artifacts missing or prediction failed. Please ensure the model is trained.")
            else:
                # Plotly Gauge Chart
                st.markdown("#### Approval Probability")
                fig = go.Figure(go.Indicator(
                    mode = "gauge+number",
                    value = prob_approve,
                    domain = {'x': [0, 1], 'y': [0, 1]},
                    gauge = {
                        'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "white"},
                        'bar': {'color': "#4CAF50" if label == "Approved" else "#F44336"},
                        'bgcolor': "rgba(0,0,0,0)",
                        'borderwidth': 2,
                        'bordercolor': "gray",
                        'steps': [
                            {'range': [0, 49], 'color': "rgba(244, 67, 54, 0.3)"},
                            {'range': [50, 79], 'color': "rgba(255, 193, 7, 0.3)"},
                            {'range': [80, 100], 'color': "rgba(76, 175, 80, 0.3)"}],
                    }
                ))
                fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", font={'color': "white"}, height=220, margin=dict(l=20, r=20, t=30, b=20))
                st.plotly_chart(fig, use_container_width=True)
                
                # Eligibility Score
                score = int(prob_approve)
                
                if score >= 80:
                    score_text = "Excellent"
                    score_color = "#4CAF50"
                elif score >= 50:
                    score_text = "Moderate"
                    score_color = "#FFC107"
                else:
                    score_text = "Risky"
                    score_color = "#F44336"
                    
                st.markdown(f"""
                <div style="text-align: center; padding: 20px; border: 2px solid {score_color}; border-radius: 10px; margin-bottom: 20px;">
                    <div style="font-size: 3rem; font-weight: bold; color: {score_color};">{score}/100</div>
                    <div style="font-size: 1.5rem; color: #e0e0e0;">{score_text}</div>
                </div>
                """, unsafe_allow_html=True)
                
                # Result Card
                if label == "Approved":
                    st.markdown(f"""
                    <div class="result-card-approved">
                        <div class="metric-label">Final Status</div>
                        <div class="metric-value" style="color: #4CAF50;">✅ APPROVED</div>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="result-card-rejected">
                        <div class="metric-label">Final Status</div>
                        <div class="metric-value" style="color: #F44336;">❌ REJECTED</div>
                    </div>
                    """, unsafe_allow_html=True)
                
                # SHAP Explainability
                if shap_impacts:
                    st.markdown("### 🧠 Top Factors Influencing Decision")
                    
                    # Take top 5 impacts
                    top_impacts = shap_impacts[:5]
                    
                    # Create horizontal bar chart
                    features = [x[0] for x in top_impacts]
                    impacts = [x[1] for x in top_impacts]
                    colors = ['#4CAF50' if x > 0 else '#F44336' for x in impacts]
                    
                    fig, ax = plt.subplots(figsize=(6, 4))
                    ax.barh(features, impacts, color=colors)
                    ax.axvline(0, color='white', linewidth=0.8)
                    ax.set_xlabel('Impact on Approval (+ is Good, - is Bad)')
                    
                    # Dark theme adjustments for the plot
                    fig.patch.set_facecolor('#121212')
                    ax.set_facecolor('#121212')
                    ax.tick_params(axis='x', colors='white')
                    ax.tick_params(axis='y', colors='white')
                    ax.xaxis.label.set_color('white')
                    ax.spines['bottom'].set_color('white')
                    ax.spines['top'].set_visible(False)
                    ax.spines['right'].set_visible(False)
                    ax.spines['left'].set_color('white')
                    
                    plt.tight_layout()
                    st.pyplot(fig)
                    
                # PDF Report Download
                st.divider()
                st.markdown("### 📄 Export Results")
                try:
                    pdf_bytes = generate_pdf_report(input_data, label, prob_approve, score, score_text, shap_impacts, model_name)
                    st.download_button(
                        label="Download Assessment Report (PDF)",
                        data=pdf_bytes,
                        file_name="loan_assessment_report.pdf",
                        mime="application/pdf",
                        type="primary",
                        use_container_width=True
                    )
                except Exception as e:
                    st.error(f"Could not generate PDF: {e}")
                    
    else:
        with col_output:
            st.info("👈 Fill out the form and click 'Analyze Application' to see the results.")

if __name__ == "__main__":
    if 'logged_in' not in st.session_state:
        st.session_state['logged_in'] = False
        
    if not st.session_state['logged_in']:
        login_page()
    else:
        main()
