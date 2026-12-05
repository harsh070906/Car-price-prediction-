import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

st.set_page_config(page_title="Car Price Prediction", page_icon="🚗")
st.title("🚗 Car Price Prediction")

# Load and prepare dataset
df = pd.read_csv("car1data.csv").dropna()
fuel_enc, brand_enc = LabelEncoder(), LabelEncoder()
df["Fuel"] = fuel_enc.fit_transform(df["Fuel_Type"].astype(str).str.strip())
df["Brand"] = brand_enc.fit_transform(df["Car_Brand"].astype(str).str.strip())

features = ["Year", "Kms_Driven", "Fuel", "Brand", "Total_Owner"]

# Train / test split (80% / 20%) to measure accuracy on unseen data
X_train, X_test, y_train, y_test = train_test_split(
    df[features], df["Selling_Price"], test_size=0.2, random_state=42
)
eval_model = LinearRegression().fit(X_train, y_train)
accuracy = r2_score(y_test, eval_model.predict(X_test)) * 100  # R2 score in %

# Final model trained on the full dataset for predictions
model = LinearRegression().fit(df[features], df["Selling_Price"])

# Model information cards
c1, c2 = st.columns(2)
c1.metric("Model Accuracy (R² Score)", f"{accuracy:.2f} %")
c2.metric("Total Dataset Records", f"{len(df)}")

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
