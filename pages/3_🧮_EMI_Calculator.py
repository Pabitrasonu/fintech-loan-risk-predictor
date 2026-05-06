import streamlit as st

st.set_page_config(page_title="EMI Calculator", page_icon="🧮", layout="centered")

st.title("🧮 Loan EMI Calculator")
st.markdown("Calculate your Monthly Equated Installment (EMI) independently.")

with st.container():
    st.markdown("""
    <style>
    .emi-card {
        background-color: #1e1e1e;
        border: 1px solid #333;
        border-radius: 10px;
        padding: 20px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3);
    }
    </style>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    
    with col1:
        loan_amount = st.number_input("Loan Amount ($)", min_value=1000, value=150000, step=1000)
        interest_rate = st.number_input("Annual Interest Rate (%)", min_value=0.1, max_value=30.0, value=8.5, step=0.1)
        loan_term_months = st.number_input("Loan Term (Months)", min_value=12, max_value=480, value=360, step=12)
        
    with col2:
        st.markdown("### Repayment Summary")
        
        # Calculate EMI
        p = loan_amount
        r = (interest_rate / 100) / 12
        n = loan_term_months
        
        if r > 0 and n > 0:
            emi = p * r * ((1 + r) ** n) / (((1 + r) ** n) - 1)
            total_payment = emi * n
            total_interest = total_payment - p
        else:
            emi = p / n if n > 0 else 0
            total_payment = p
            total_interest = 0
            
        st.markdown(f"""
        <div class="emi-card">
            <h4 style='color: #a0a0a0; margin-bottom: 5px;'>Monthly EMI</h4>
            <h2 style='color: #4CAF50; margin-top: 0;'>${emi:,.2f}</h2>
            <hr style='border-color: #333;'/>
            <p><strong>Principal Amount:</strong> ${p:,.2f}</p>
            <p><strong>Total Interest:</strong> ${total_interest:,.2f}</p>
            <p><strong>Total Repayment:</strong> ${total_payment:,.2f}</p>
        </div>
        """, unsafe_allow_html=True)
        
st.info("💡 **Formula used:** `EMI = P × r × (1 + r)^n / ((1 + r)^n - 1)`")
