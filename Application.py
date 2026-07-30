import streamlit as st

st.title("💳 BehaviourIQ")

st.markdown("""
### Welcome

This application demonstrates an end-to-end behavioural credit intelligence system that evaluates customer creditworthiness
using financial behaviour rather than relying solely on traditional credit scores.
Navigate through the pages using the sidebar to explore customer behaviour, credit risk predictions, and model performance.
""")

st.subheader("📂Explore the Application")
st.markdown("""
### Dashboard
View key statistics, behavioural score distribution, customer segments, and an overview of the dataset.

### Customer Analytics
Analyse behavioural clusters, PCA visualisations, spending patterns, and financial characteristics of different customer groups.

### Credit Risk Prediction
Select an individual customer to predict default risk, view lending decisions, confidence scores, SHAP explanations, and personalised recommendations.

### Model Insights
Evaluate the XGBoost model using performance metrics, feature importance, confusion matrix, and fairness analysis.
""")

st.divider()

st.write("Select a module to explore:")

col1, col2 = st.columns(2)

with col1:
    if st.button("Dashboard", use_container_width=True):
        st.switch_page("pages/1_dashboard.py")

    if st.button("Customer Analytics", use_container_width=True):
        st.switch_page("pages/2_customer_analytics.py")

with col2:
    if st.button("Credit Risk Prediction", use_container_width=True):
        st.switch_page("pages/3_credit_risk_prediction.py")

    if st.button("Model Insights", use_container_width=True):
        st.switch_page("pages/4_model_insights.py")

st.subheader("About This Project")
st.markdown("""
This project combines behavioural feature engineering, customer segmentation, machine learning, and explainable AI 
to create a transparent and data-driven credit risk assessment system.
The objective is to support more informed lending decisions by analysing how customers manage their finances over time.
""")

st.divider()
st.caption("Behavioural Credit Intelligence System | Developed using Python, Scikit-learn, XGBoost, SHAP and Streamlit")