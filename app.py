import joblib
import pandas as pd
import streamlit as st


st.set_page_config(page_title="Used Vehicle Price Estimator", page_icon="🚗", layout="centered")

# Cache the model so it loads once instead of reloading on every button click
@st.cache_resource
def load_bundle():
    return joblib.load("vehicle_price_model.joblib")

bundle = load_bundle()
model = bundle["model"]
model_columns = bundle["columns"]
opts = bundle["options"]

st.title("🚗 Used Vehicle Fair Value Calculator")
st.caption("Created by ASINGH (R² = 0.798 )")

with st.form("car_details_form"):
    col1, col2 = st.columns(2)

    with col1:
        manufacturer = st.selectbox("Manufacturer", opts["manufacturer"], index=opts["manufacturer"].index("toyota") if "toyota" in opts["manufacturer"] else 0)
        model_grouped = st.selectbox("Model (Top 150 or Other)", opts["model_grouped"], index=opts["model_grouped"].index("camry") if "camry" in opts["model_grouped"] else 0)
        year = st.slider("Model Year", min_value=1990, max_value=2026, value=2018)
        odometer = st.number_input("Odometer (Miles)", min_value=100, max_value=500000, value=65000, step=1000)
        condition = st.selectbox("Condition", opts["condition"])

    with col2:
        fuel = st.selectbox("Fuel Type", opts["fuel"])
        transmission = st.selectbox("Transmission", opts["transmission"])
        drive = st.selectbox("Drivetrain", opts["drive"])
        body_type = st.selectbox("Body Type", opts["type"])
        cylinders = st.selectbox("Cylinders", opts["cylinders"])
        state = st.selectbox("State", opts["state"])

    submitted = st.form_submit_button("Predict Fair Market Price", use_container_width=True)

if submitted:
    # 1. Build a 1-row DataFrame matching training feature names
    input_df = pd.DataFrame([{
        "year": year,
        "odometer": odometer,
        "manufacturer": manufacturer,
        "model_grouped": model_grouped,
        "fuel": fuel,
        "transmission": transmission,
        "drive": drive,
        "type": body_type,
        "condition": condition,
        "cylinders": cylinders,
        "state": state,
    }])

    # 2. One-hot encode and align columns with X_v2
    input_encoded = pd.get_dummies(input_df).reindex(columns=model_columns, fill_value=0)

    # 3. Generate prediction
    predicted_price = model.predict(input_encoded)[0]
    low_est = max(500, predicted_price - 3538)
    high_est = predicted_price + 3538

    st.success(f"### Estimated Fair Market Price: ${predicted_price:,.0f}")
    st.info(f"**Expected Market Range (±$3,538 MAE):** ${low_est:,.0f} – ${high_est:,.0f}")