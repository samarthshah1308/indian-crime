import streamlit as st
import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

# -----------------------------------------------
# Streamlit Page Setup
# -----------------------------------------------
st.set_page_config(page_title="Indian Crime Solved Prediction", layout="centered")
st.markdown("<h2 style='text-align:center; color:#003366;'>🔍 Crime Solved Prediction App</h2>", unsafe_allow_html=True)

# -----------------------------------------------
# Dataset Loading (Direct CSV - no upload option)
# -----------------------------------------------
DATA_PATH = "indian crime .csv"

if not os.path.exists(DATA_PATH):
    st.error("❌ Dataset file 'indian crime .csv' not found in this directory!")
    st.stop()

df = pd.read_csv(DATA_PATH)
st.write("### 📊 Dataset Preview")
st.dataframe(df.head())

# -----------------------------------------------
# Data Encoding
# -----------------------------------------------
df_encoded = df.copy()
le = LabelEncoder()

for col in df_encoded.select_dtypes(include=['object']).columns:
    df_encoded[col] = le.fit_transform(df_encoded[col])

# Split data into features and target
X = df_encoded.drop('Crime_Solved', axis=1)
y = df_encoded['Crime_Solved']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Random Forest model
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

st.success("✅ Model trained successfully using Random Forest!")

# -----------------------------------------------
# User Input Section
# -----------------------------------------------
st.sidebar.header("Enter Crime Details for Prediction")

def user_input_features():
    data = {
        'City': st.sidebar.selectbox('City', df['City'].unique()),
        'Year': st.sidebar.slider('Year', int(df['Year'].min()), int(df['Year'].max()), 2018),
        'Month': st.sidebar.slider('Month', 1, 12, 6),
        'DayOfWeek': st.sidebar.selectbox('Day of Week', df['DayOfWeek'].unique()),
        'Location': st.sidebar.selectbox('Location', df['Location'].unique()),
        'Weapon': st.sidebar.selectbox('Weapon', df['Weapon'].unique()),
        'Victim_Age': st.sidebar.number_input('Victim Age', 0, 100, 30),
        'Victim_Gender': st.sidebar.selectbox('Victim Gender', df['Victim_Gender'].unique()),
        'Suspect_Age': st.sidebar.number_input('Suspect Age', 0, 100, 30),
        'Suspect_Gender': st.sidebar.selectbox('Suspect Gender', df['Suspect_Gender'].unique()),
        'Crime_Severity': st.sidebar.selectbox('Crime Severity', df['Crime_Severity'].unique()),
        'Crime_Scene': st.sidebar.selectbox('Crime Scene', df['Crime_Scene'].unique()),
        'Arrest_Time': st.sidebar.text_input('Arrest Time (HH:MM:SS)', '45:00:00'),
        'Police_Response_Time_min': st.sidebar.number_input('Police Response Time (min)', 0, 300, 60),
        'Crime_Type': st.sidebar.selectbox('Crime Type', df['Crime_Type'].unique()),
        'Arrest_Count': st.sidebar.number_input('Arrest Count', 0, 1000, 500)
    }
    return pd.DataFrame(data, index=[0])

input_df = user_input_features()

# Encode input like training data
input_encoded = input_df.copy()
for col in input_encoded.columns:
    if input_encoded[col].dtype == 'object':
        input_encoded[col] = le.fit_transform(input_encoded[col])

# -----------------------------------------------
# Prediction Button
# -----------------------------------------------
if st.button("🔮 Predict Crime Outcome"):
    prediction = model.predict(input_encoded)[0]
    prediction_proba = model.predict_proba(input_encoded)[0]
    prediction_label = "Yes" if prediction == 1 else "No"

    st.markdown("## 🧾 Prediction Result")
    st.write(f"**Will the crime be solved? →** {prediction_label}")
    st.write(f"**Model Confidence:** {round(np.max(prediction_proba) * 100, 2)}%")

    # Accuracy Display
    accuracy = model.score(X_test, y_test)
    st.info(f"📈 Model Accuracy on Test Data: {round(accuracy * 100, 2)}%")
else:
    st.warning("👈 Enter details in sidebar and click **Predict Crime Outcome** to see results.")
