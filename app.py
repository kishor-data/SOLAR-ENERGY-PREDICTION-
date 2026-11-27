
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Solar Energy Prediction",
    page_icon="☀️",
    layout="wide"
)

# --------------------------------------------------
# 2. CUSTOM DARK THEME
# --------------------------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #0B1220;
    color: #F8FAFC;
}

header[data-testid="stHeader"] {
    background-color: #0B1220;
}

.block-container {
    padding-top: 2rem;
    max-width: 1400px;
}

h1, h2, h3 {
    color: #F8FAFC;
}

p, label {
    color: #CBD5E1;
}

.stButton > button {
    background: linear-gradient(90deg, #16A34A, #84CC16);
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: bold;
    padding: 0.6rem 1.5rem;
}

.stButton > button:hover {
    background: #15803D;
    color: white;
}

div[data-testid="stMetric"] {
    background-color: #172337;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #26364D;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 3. DASHBOARD HEADER
# --------------------------------------------------

st.markdown("""
<div style="padding: 15px 0 25px 0;">

<h1 style="
    font-size: 38px;
    color: #F8FAFC;
    margin-bottom: 5px;
">
    ☀️ Solar Energy Prediction
</h1>

<p style="
    font-size: 16px;
    color: #94A3B8;
">
    Intelligent Solar Power Analytics & Prediction Dashboard
</p>

<p style="
    font-size: 13px;
    color: #84CC16;
    letter-spacing: 1px;
">
    BUILD BY KISHORE DANDRU
</p>

</div>
""", unsafe_allow_html=True)

st.divider()


# --------------------------------------------------
# 4. LOAD TRAINED MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():
    return joblib.load("solar_energy_prediction.pkl")

model = load_model()


# --------------------------------------------------
# 5. LOAD AND PREPARE PLANT 1 DATA
# --------------------------------------------------

@st.cache_data
def load_data():

    generation_df = pd.read_csv(
        "Plant_1_Generation_Data.csv"
    )

    weather_df = pd.read_csv(
        "Plant_1_Weather_Sensor_Data.csv"
    )

    generation_df["DATE_TIME"] = pd.to_datetime(
        generation_df["DATE_TIME"],
        format="%d-%m-%Y %H:%M"
    )

    weather_df["DATE_TIME"] = pd.to_datetime(
        weather_df["DATE_TIME"],
        format="%Y-%m-%d %H:%M:%S"
    )

    generation_grouped = (
        generation_df.groupby("DATE_TIME")["AC_POWER"]
        .sum()
        .reset_index()
    )

    df = pd.merge(
        generation_grouped,
        weather_df,
        on="DATE_TIME",
        how="inner"
    )

    return df


df = load_data()


# --------------------------------------------------
# 6. DASHBOARD OVERVIEW
# --------------------------------------------------

st.markdown("## ⚡ Solar Plant Overview")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Total Observations",
        f"{len(df):,}"
    )

with col2:
    st.metric(
        "Average AC Power",
        f"{df['AC_POWER'].mean():,.2f}"
    )

with col3:
    st.metric(
        "Average Irradiation",
        f"{df['IRRADIATION'].mean():.4f}"
    )

st.divider()


# --------------------------------------------------
# 7. POWER PREDICTION
# --------------------------------------------------

st.markdown("## ⚡ Solar Power Prediction")

st.write(
    "Enter the solar irradiation value to predict AC power."
)

irradiation = st.number_input(
    "Solar Irradiation (kWh/m²)",
    min_value=0.0,
    max_value=1.5,
    value=0.5,
    step=0.01
)

if st.button("⚡ Predict AC Power"):

    input_data = pd.DataFrame({
        "IRRADIATION": [irradiation]
    })

    prediction = model.predict(input_data)

    st.success("Prediction Completed!")

    st.metric(
        label="Predicted AC Power",
        value=f"{prediction[0]:,.2f}"
    )

st.divider()


# --------------------------------------------------
# 8. ACTUAL VS PREDICTED VALUES
# --------------------------------------------------

st.markdown("## 📊 Actual vs Predicted AC Power")

X = df[["IRRADIATION"]]
y = df["AC_POWER"]

y_pred = model.predict(X)

comparison = pd.DataFrame({
    "Actual AC Power": y.values,
    "Predicted AC Power": y_pred
})

fig, ax = plt.subplots(figsize=(10, 5))

fig.patch.set_facecolor("#0B1220")
ax.set_facecolor("#172337")

ax.scatter(
    comparison["Actual AC Power"],
    comparison["Actual AC Power"],
    color="#84CC16",
    alpha=0.45,
    label="Actual AC Power"
)

ax.scatter(
    comparison["Actual AC Power"],
    comparison["Predicted AC Power"],
    color="#38BDF8",
    alpha=0.45,
    label="Predicted AC Power"
)

ax.set_xlabel(
    "Actual AC Power",
    color="white"
)

ax.set_ylabel(
    "AC Power",
    color="white"
)

ax.set_title(
    "Actual vs Predicted AC Power",
    color="white"
)

ax.tick_params(colors="white")
ax.legend(facecolor="#172337", labelcolor="white")
ax.grid(alpha=0.2)

for spine in ax.spines.values():
    spine.set_color("#475569")

st.pyplot(fig)
plt.close(fig)


# --------------------------------------------------
# 9. IRRADIATION VS AC POWER
# --------------------------------------------------

st.markdown("## ☀️ Irradiation vs AC Power")

fig2, ax2 = plt.subplots(figsize=(10, 5))

fig2.patch.set_facecolor("#0B1220")
ax2.set_facecolor("#172337")

ax2.scatter(
    df["IRRADIATION"],
    df["AC_POWER"],
    color="#84CC16",
    alpha=0.5
)

ax2.set_xlabel(
    "Solar Irradiation (kWh/m²)",
    color="white"
)

ax2.set_ylabel(
    "AC Power",
    color="white"
)

ax2.set_title(
    "Solar Irradiation vs AC Power",
    color="white"
)

ax2.tick_params(colors="white")
ax2.grid(alpha=0.2)

for spine in ax2.spines.values():
    spine.set_color("#475569")

st.pyplot(fig2)
plt.close(fig2)


# --------------------------------------------------
# 10. FOOTER
# --------------------------------------------------

st.divider()

st.markdown("""
<div style="
    text-align: center;
    padding: 20px;
    color: #94A3B8;
">

<p>Solar Energy Prediction | Machine Learning Project</p>

<p style="color: #84CC16;">
    Build By Kishore Dandru
</p>

</div>
""", unsafe_allow_html=True)
