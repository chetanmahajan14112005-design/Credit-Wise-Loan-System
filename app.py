
import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load model
model = joblib.load("naive_bayes_model.pkl")
scaler = joblib.load("scaler.pkl")
model_columns = joblib.load("model_columns.pkl")

st.title("Credit Wise Loan Approval System")

st.subheader("Applicant Information")

# Numerical inputs
Credit_Score = st.number_input("Credit Score", 0, 1000, 650)
Applicant_Income = st.number_input("Applicant Income", 0, 10000000, 30000)
Collateral_Value = st.number_input("Collateral Value", 0, 10000000, 50000)
Coapplicant_Income = st.number_input("Coapplicant Income", 0, 10000000, 0)
Savings = st.number_input("Savings", 0, 10000000, 10000)
Age = st.number_input("Age", 18, 100, 25)
Dependents = st.number_input("Dependents", 0, 20, 0)
Existing_Loans = st.number_input("Existing Loans", 0, 20, 0)
Loan_Term = st.number_input("Loan Term", 1, 480, 120)
Loan_Amount = st.number_input("Loan Amount", 0, 10000000, 100000)
DTI_Ratio = st.number_input("DTI Ratio", 0.0, 1.0, 0.3)

# Categorical inputs
Employer_Category = st.selectbox(
    "Employer Category",
    ["MNC", "Private", "Government", "Unemployed"]
)

Loan_Purpose = st.selectbox(
    "Loan Purpose",
    ["Personal", "Home", "Education", "Car"]
)

Property_Area = st.selectbox(
    "Property Area",
    ["Urban", "Semiurban"]
)

Employment_Status = st.selectbox(
    "Employment Status",
    ["Self-employed", "Salaried", "Unemployed"]
)

Marital_Status = st.selectbox(
    "Marital Status",
    ["Single", "Married"]
)

Gender = st.selectbox("Gender", ["Male", "Female"])


Education_level = st.selectbox(
    "Education Level",
    ["Graduate", "Not Graduate"]
)

# Prediction
if st.button("Predict Loan Approval"):

    input_data = pd.DataFrame([{
        "Credit_Score": Credit_Score,
        "Applicant_Income": Applicant_Income,
        "Employer_Category_MNC": int(Employer_Category == "MNC"),
        "Loan_Purpose_Personal": int(Loan_Purpose == "Personal"),
        "Marital_Status_Single": int(Marital_Status == "Single"),
        "Property_Area_Urban": int(Property_Area == "Urban"),
        "Collateral_Value": Collateral_Value,
        "Coapplicant_Income": Coapplicant_Income,
        "Loan_Purpose_Home": int(Loan_Purpose == "Home"),
        "Employment_Status_Self-employed": int(Employment_Status == "Self-employed"),
        "Employer_Category_Private": int(Employer_Category == "Private"),
        "Property_Area_Semiurban": int(Property_Area == "Semiurban"),
        "Savings": Savings,
        "Loan_Purpose_Education": int(Loan_Purpose == "Education"),
        "Employer_Category_Unemployed": int(Employer_Category == "Unemployed"),
        "Age": Age,
        "Dependents": Dependents,
        "Existing_Loans": Existing_Loans,
        "Employer_Category_Government": int(Employer_Category == "Government"),
        "Employment_Status_Salaried": int(Employment_Status == "Salaried"),
        "Employment_Status_Unemployed": int(Employment_Status == "Unemployed"),
        "Education_Level": Education_level,
        "Gender_Male": int(Gender == "Male"),
        "Loan_Purpose_Car": int(Loan_Purpose == "Car"),
        "Loan_Term": Loan_Term,
        "Loan_Amount": Loan_Amount,
        "DTI_Ratio": DTI_Ratio
    }])

    # Feature transformation
    input_data["DTI_Ratio_sq"] = input_data["DTI_Ratio"] ** 2

    input_data["Credit_Score_sq"] = input_data["Credit_Score"] ** 2

    input_data["Applicant_Income_log"] = np.log1p(
        input_data["Applicant_Income"]
    )

    # Remove original columns
    input_data = input_data.drop(columns=[
        "Credit_Score",
        "DTI_Ratio",
        "Applicant_Income"
    ])

    # Match training columns
    input_data = input_data.reindex(
        columns=model_columns,
        fill_value=0
    )


    # Scale input data
    input_scaled = scaler.transform(input_data)
 
     # Prediction
    prediction = model.predict(input_scaled)

    if prediction[0] == 1:
        st.success("Loan Approved ✅")
    else:
        st.error("Loan Not Approved ❌")


