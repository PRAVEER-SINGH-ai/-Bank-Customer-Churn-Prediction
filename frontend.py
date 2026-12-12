import streamlit as st
import requests

# Configure the web page title and layout
st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="🏦",
    layout="centered"
)

# API endpoint URL (make sure your FastAPI server is running!)
API_URL = "http://127.0.0.1:8000/predict"

st.title("🏦 Bank Customer Churn Prediction")
st.write("Enter customer details below to predict whether they are likely to stay or leave the bank.")

# Create an input form so the API is only called when the user clicks Submit
with st.form("churn_form"):
    st.subheader("Customer Profile")
    
    col1, col2 = st.columns(2)
    
    with col1:
        credit_score = st.number_input("Credit Score (300 - 850)", min_value=300, max_value=850, value=650, step=1)
        geography = st.selectbox("Geography", options=["France", "Germany", "Spain"])
        gender = st.selectbox("Gender", options=["Male", "Female"])
        age = st.number_input("Age", min_value=18, max_value=120, value=38, step=1)
        tenure = st.number_input("Tenure (Years with Bank)", min_value=0, max_value=50, value=5, step=1)

    with col2:
        balance = st.number_input("Account Balance (€)", min_value=0.0, value=60000.0, step=500.0, format="%.2f")
        num_of_products = st.selectbox("Number of Products", options=[1, 2, 3, 4], index=1)
        has_cr_card = st.selectbox("Has Credit Card?", options=[1, 0], format_func=lambda x: "Yes (1)" if x == 1 else "No (0)")
        is_active_member = st.selectbox("Is Active Member?", options=[1, 0], format_func=lambda x: "Yes (1)" if x == 1 else "No (0)")
        estimated_salary = st.number_input("Estimated Salary (€)", min_value=0.0, value=50000.0, step=1000.0, format="%.2f")

    submitted = st.form_submit_button("Predict Churn", use_container_width=True)

# Handle form submission
if submitted:
    # Build JSON payload matching UserInput in app.py
    payload = {
        "CreditScore": int(credit_score),
        "Geography": geography,
        "Gender": gender,
        "Age": int(age),
        "Tenure": int(tenure),
        "Balance": float(balance),
        "NumOfProducts": int(num_of_products),
        "HasCrCard": int(has_cr_card),
        "IsActiveMember": int(is_active_member),
        "EstimatedSalary": float(estimated_salary)
    }

    with st.spinner("Analyzing customer data..."):
        try:
            response = requests.post(API_URL, json=payload)

            if response.status_code == 200:
                result = response.json()
                prob = result["churn_probability"]
                will_exit = result["will_exit"]
                label = result["prediction_label"]

                st.divider()
                st.subheader("Prediction Result")

                # Display visual alert based on prediction
                if will_exit == 1:
                    st.error(f"⚠️ **High Churn Risk ({label})** — Probability: **{prob * 100:.2f}%**")
                else:
                    st.success(f"✅ **Likely to Stay ({label})** — Churn Probability: **{prob * 100:.2f}%**")

                # Show a visual probability progress bar
                st.progress(min(max(prob, 0.0), 1.0))

            else:
                st.error(f"API Error ({response.status_code}): {response.text}")

        except requests.exceptions.ConnectionError:
            st.error("❌ Could not connect to the FastAPI backend. Make sure `uvicorn app:app --reload` is running in another terminal!")
            