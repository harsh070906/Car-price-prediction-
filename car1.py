import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder

st.set_page_config(page_title="Car Price Prediction", page_icon="🚗")
st.title("🚗 Car Price Prediction")

# Load and prepare dataset
df = pd.read_csv("car1data.csv").dropna()
fuel_enc, brand_enc = LabelEncoder(), LabelEncoder()
df["Fuel"] = fuel_enc.fit_transform(df["Fuel_Type"].astype(str).str.strip())
df["Brand"] = brand_enc.fit_transform(df["Car_Brand"].astype(str).str.strip())

features = ["Year", "Kms_Driven", "Fuel", "Brand", "Total_Owner"]
model = LinearRegression().fit(df[features], df["Selling_Price"])

# User inputs
year = st.number_input("Manufacturing Year", 2000, 2026, 2020)
kms = st.number_input("Kilometers Driven", min_value=0, value=20000, step=1000)
fuel = st.selectbox("Fuel Type", sorted(fuel_enc.classes_))
brand = st.selectbox("Car Brand", sorted(brand_enc.classes_))
owner = st.selectbox("Total Owner", [1, 2, 3, 4])

if st.button("✨ Predict Car Price"):
    values = [[year, kms, fuel_enc.transform([fuel])[0],
               brand_enc.transform([brand])[0], owner]]
    price = max(0, model.predict(values)[0] * 100000)
    st.success("Prediction Completed!")
    st.metric("Estimated Car Price", f"₹ {price:,.0f}")