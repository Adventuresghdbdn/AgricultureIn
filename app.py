import os
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px

st.set_page_config(page_title="Crop Yield Prediction", layout="wide")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ------------------ SAFE MODEL LOAD ------------------
@st.cache_resource
def load_model():
    try:
        model_path = os.path.join(BASE_DIR, "pipeline.pkl")
        return joblib.load(model_path)
    except Exception as e:
        st.error(f"Model load error: {e}")
        return None

pipeline = load_model()

if pipeline is None:
    st.stop()


st.title("🌾 Crop Yield Prediction System")

# ================== SIDEBAR ==================
with st.sidebar:
    st.header("⚙️ Advanced Filters")
    yield_range = st.slider("Expected Yield Range", 0, 10, (2, 8))

# ================== INPUT SECTION ==================
st.header("🧾 Input Parameters")

col1, col2 = st.columns(2)

with col1:
    N = st.slider("Nitrogen (N)", 0, 200, 100)
    P = st.slider("Phosphorus (P)", 0, 100, 50)
    K = st.slider("Potassium (K)", 0, 100, 50)
    soil_ph = st.slider("Soil pH", 0, 14, 7)
    soil_moisture = st.slider("Soil Moisture", 0, 100, 50)
    organic_carbon = st.slider("Organic Carbon", 0.0, 1.0, 0.5)
    temperature = st.slider("Temperature", 0, 50, 25)

with col2:
    humidity = st.slider("Humidity", 0, 100, 50)
    rainfall = st.slider("Rainfall", 0, 5000, 1000)
    sunlight = st.slider("Sunlight Hours", 0, 15, 8)
    wind_speed = st.slider("Wind Speed", 0, 50, 10)
    altitude = st.slider("Altitude", 0, 3000, 500)
    fertilizer = st.slider("Fertilizer Used", 0, 500, 100)
    pesticide = st.slider("Pesticide Used", 0, 100, 20)

# ------------------ CATEGORICAL ------------------
st.subheader("🌍 Farm Details")

col3, col4 = st.columns(2)

with col3:
    soil_type = st.selectbox("Soil Type", ['Loamy','Sandy','Silt','Clay'])
    region = st.selectbox("Region", ['North','South','East','West','Central'])

with col4:
    season = st.selectbox("Season", ['Rabi','Kharif','Zaid'])
    crop_type = st.selectbox("Crop Type", ['Rice','Wheat','Potato','Cotton','Maize','Sugarcane'])
    irrigation = st.selectbox("Irrigation Type", ['Drip','Canal','Rainfed','Sprinkler'])

# ------------------ INPUT DATAFRAME ------------------
input_data = pd.DataFrame([{
    "N": N, "P": P, "K": K,
    "Soil_pH": soil_ph,
    "Soil_Moisture": soil_moisture,
    "Soil_Type": soil_type,
    "Organic_Carbon": organic_carbon,
    "Temperature": temperature,
    "Humidity": humidity,
    "Rainfall": rainfall,
    "Sunlight_Hours": sunlight,
    "Wind_Speed": wind_speed,
    "Region": region,
    "Altitude": altitude,
    "Season": season,
    "Crop_Type": crop_type,
    "Irrigation_Type": irrigation,
    "Fertilizer_Used": fertilizer,
    "Pesticide_Used": pesticide
}])



# ================== FERTILIZER FUNCTION ==================
def recommend_fertilizer(n, p, k, crop, soil_type, organic_carbon):
    recommendation = []

    if n < 50:
        recommendation.append("Add Urea")
    elif n > 120:
        recommendation.append("Reduce Nitrogen")

    if p < 40:
        recommendation.append("Add DAP")

    if k < 40:
        recommendation.append("Add MOP")

    if organic_carbon < 0.5:
        recommendation.append("Add Compost")

    if crop == "Rice":
        recommendation.append("Use NPK 20-10-10")
    elif crop == "Wheat":
        recommendation.append("Use Urea in split doses")

    if soil_type == "Sandy":
        recommendation.append("Frequent small doses")
    elif soil_type == "Clay":
        recommendation.append("Ensure drainage")

    return recommendation

# ================== PREDICTION ==================
st.divider()

if st.button("🌱 Predict Yield"):

    prediction = pipeline.predict(input_data)[0]

    # -------- RESULT --------
    st.header("📊 Prediction Result")
    st.metric("Predicted Yield", f"{prediction:.2f} ton/hectare")

    if prediction < 2:
        st.error("Low Yield ⚠️")
    elif prediction < 5:
        st.warning("Moderate Yield ⚡")
    else:
        st.success("High Yield 🌾")

    # -------- FILTER CHECK --------
    if prediction < yield_range[0] or prediction > yield_range[1]:
        st.warning("⚠️ Outside selected yield range")

    # -------- INPUT SUMMARY --------
    st.subheader("📋 Input Summary")
    st.write(input_data)

    # ================== REGION INSIGHTS ==================
    st.divider()
    st.header("🗺️ Region-Based Insights")

    if region == "North":
        st.info("🌾 Wheat, Mustard, Potato")

    elif region == "South":
        st.info("🌴 Rice, Coconut, Sugarcane")

    elif region == "East":
        st.info("🌧️ Rice, Jute, Potato")

    elif region == "West":
        st.info("🌵 Cotton, Bajra, Sugarcane")

    elif region == "Central":
        st.info("🌽 Maize, Soybean, Sugarcane")

    if prediction < 2:
        st.warning("Low Yield for region")
    elif prediction < 5:
        st.info("Average Yield")
    else:
        st.success("Good Yield")

    # -------- WEATHER ALERT --------
    if rainfall < 200:
        st.warning("Low rainfall risk")
    elif rainfall > 3000:
        st.warning("Flood risk")



    # ================== FERTILIZER ==================
    st.divider()
    st.header("🌿 Fertilizer Suggestions")

    fert_list = recommend_fertilizer(N, P, K, crop_type, soil_type, organic_carbon)

    if not fert_list:
        st.success("Balanced soil ✅")
    else:
        for f in fert_list:
            st.write(f"✔️ {f}")

# ================== VISUALIZATION ==================
st.divider()
st.header("📈 Analysis Dashboard")

# -------- Rainfall vs Yield --------
if st.button("📊 Rainfall vs Yield"):
    rainfall_range = np.linspace(0, 5000, 50)
    yields = []

    for r in rainfall_range:
        temp = input_data.copy()
        temp["Rainfall"] = r
        yields.append(pipeline.predict(temp)[0])

    df_plot = pd.DataFrame({"Rainfall": rainfall_range, "Yield": yields})

    fig = px.line(df_plot, x="Rainfall", y="Yield", title="Rainfall vs Yield")
    st.plotly_chart(fig)

# -------- NPK Analysis --------
if st.button("📊 Yield vs NPK"):
    N_range = np.linspace(0, 200, 30)
    yields = []

    for n in N_range:
        temp = input_data.copy()
        temp["N"] = n
        yields.append(pipeline.predict(temp)[0])

    df_plot = pd.DataFrame({"N": N_range, "Yield": yields})

    fig = px.scatter(df_plot, x="N", y="Yield", title="Yield vs Nitrogen")
    st.plotly_chart(fig)
