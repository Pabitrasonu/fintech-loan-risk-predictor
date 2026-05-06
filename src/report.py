import os
import io
from fpdf import FPDF
from datetime import datetime

class PDFReport(FPDF):
    def header(self):
        # Logo could be added here
        self.set_font('Helvetica', 'B', 20)
        self.cell(0, 10, 'Loan Approval AI', 0, 1, 'C')
        self.set_font('Helvetica', 'I', 12)
        self.cell(0, 10, 'Assessment Report', 0, 1, 'C')
        self.ln(10)

    def footer(self):
        self.set_y(-15)
        self.set_font('Helvetica', 'I', 8)
        self.cell(0, 10, f'Page {self.page_no()}', 0, 0, 'C')

def generate_pdf_report(input_data, decision, probability, score, score_text, shap_impacts, model_name):
    """
    Generates a PDF report for the loan assessment.
    Returns: bytearray of the PDF.
    """
    pdf = PDFReport()
    pdf.add_page()
    
    # Date and Model Info
    pdf.set_font('Helvetica', '', 12)
    pdf.cell(0, 10, f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", 0, 1)
    pdf.cell(0, 10, f"Model Used: {model_name}", 0, 1)
    pdf.ln(5)
    
    # Assessment Result
    pdf.set_font('Helvetica', 'B', 16)
    pdf.cell(0, 10, 'Assessment Result', 0, 1)
    pdf.set_font('Helvetica', 'B', 14)
    
    # Color based on decision
    if decision == 'Approved':
        pdf.set_text_color(46, 139, 87) # Green
    else:
        pdf.set_text_color(244, 67, 54) # Red
        
    pdf.cell(0, 10, f"Final Decision: {decision.upper()}", 0, 1)
    pdf.set_text_color(0, 0, 0) # Reset
    
    pdf.set_font('Helvetica', '', 12)
    pdf.cell(0, 10, f"Confidence Probability: {probability:.1f}%", 0, 1)
    pdf.cell(0, 10, f"Eligibility Score: {score}/100 ({score_text})", 0, 1)
    pdf.ln(10)
    
    # Applicant Profile
    pdf.set_font('Helvetica', 'B', 16)
    pdf.cell(0, 10, 'Applicant Profile', 0, 1)
    pdf.set_font('Helvetica', '', 12)
    
    # Create a nice format for the input data
    for key, value in input_data.items():
        # Make the key more readable
        display_key = key.replace('_', ' ')
        pdf.cell(100, 8, f"{display_key}:", 0, 0)
        pdf.cell(0, 8, f"{value}", 0, 1)
        
    pdf.ln(10)
    
    # Top Influencing Factors
    if shap_impacts:
        pdf.set_font('Helvetica', 'B', 16)
        pdf.cell(0, 10, 'Top Factors Influencing Decision', 0, 1)
        pdf.set_font('Helvetica', '', 12)
        
        pdf.cell(0, 8, 'Feature Contribution (Positive = Approved, Negative = Rejected)', 0, 1)
        pdf.ln(5)
        
        for i, (feature, impact) in enumerate(shap_impacts[:5]):
            impact_type = "Positive" if impact > 0 else "Negative"
            pdf.cell(100, 8, f"{i+1}. {feature.replace('_', ' ')}", 0, 0)
            pdf.cell(40, 8, f"{impact_type}", 0, 0)
            pdf.cell(0, 8, f"({impact:.4f})", 0, 1)
            
    # Output to bytes via BytesIO buffer
    buffer = io.BytesIO()
    pdf.output(buffer)
    buffer.seek(0)
    return buffer.getvalue()
