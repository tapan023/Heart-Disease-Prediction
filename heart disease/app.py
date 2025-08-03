import streamlit as st 
import pandas as pd
import numpy as np
import pickle
import os
import base64
import plotly.express as px

# ------------------ DOWNLOAD HELPER ------------------
def get_binary_file_downloader_html(df):
    csv = df.to_csv(index=False)
    b64 = base64.b64encode(csv.encode()).decode()
    href = f'<a href="data:file/csv;base64,{b64}" download="prediction.csv">Download predictions CSV</a>'
    return href

# ------------------ UI ------------------
st.title("Heart Disease Predictor")
tab1, tab2, tab3 = st.tabs(['Predict', 'Bulk Predict', 'Model Information'])

# ------------------ SINGLE PREDICTION ------------------
with tab1:
    age = st.number_input("Age (years)", min_value=0, max_value=150)
    sex = st.selectbox("Sex", ["Male", "Female"])
    chest_pain = st.selectbox("Chest Pain Type", ["Typical Angina", "Atypical Angina", "Non-Anginal Pain", "Asymptomatic"])
    resting_bp = st.number_input("Resting Blood Pressure (mm Hg)", min_value=0, max_value=300)
    cholesterol = st.number_input("Serum Cholesterol (mm/dl)", min_value=0)
    fasting_bs = st.selectbox("Fasting Blood Sugar", ["<= 120 mg/dl", "> 120 mg/dl"])
    resting_ecg = st.selectbox("Resting ECG Results", ["Normal", "ST-T Wave Abnormality", "Left Ventricular Hypertrophy"])
    max_hr = st.number_input("Maximum Heart Rate Achieved", min_value=60, max_value=202)
    exercise_angina = st.selectbox("Exercise-Induced Angina", ["Yes", "No"])
    oldpeak = st.number_input("Oldpeak (ST Depression)", min_value=0.0, max_value=10.0)
    st_slope = st.selectbox("Slope of Peak Exercise ST Segment", ["Upsloping", "Flat", "Downsloping"])

    # Encode inputs
    sex = 0 if sex == "Male" else 1
    chest_pain = ["Typical Angina", "Atypical Angina", "Non-Anginal Pain", "Asymptomatic"].index(chest_pain)
    fasting_bs = 1 if fasting_bs == "> 120 mg/dl" else 0
    resting_ecg = ["Normal", "ST-T Wave Abnormality", "Left Ventricular Hypertrophy"].index(resting_ecg)
    exercise_angina = 1 if exercise_angina == "Yes" else 0
    st_slope = ["Upsloping", "Flat", "Downsloping"].index(st_slope)

    input_data = pd.DataFrame({
        'Age': [age], 'Sex': [sex], 'ChestPainType': [chest_pain], 'RestingBP': [resting_bp],
        'Cholesterol': [cholesterol], 'FastingBS': [fasting_bs], 'RestingECG': [resting_ecg],
        'MaxHR': [max_hr], 'ExerciseAngina': [exercise_angina], 'Oldpeak': [oldpeak], 'ST_Slope': [st_slope]
    })

    algonames = ['Decision Trees', 'Logistic Regression', 'Random Forest']
    modelnames = ['tree.pkl', 'LR1.pkl', 'RFC.pkl']

    def predict_heart_disease(data):
        predictions = []
        for modelname in modelnames:
            try:
                if not os.path.exists(modelname) or os.path.getsize(modelname) == 0:
                    predictions.append(None)
                    continue
                with open(modelname, 'rb') as file:
                    model = pickle.load(file)
                    prediction = model.predict(data)
                    predictions.append(prediction[0])
            except Exception as e:
                predictions.append(None)
        return predictions

    if st.button("Submit"):
        st.subheader('Results...')
        results = predict_heart_disease(input_data)

        for i in range(len(algonames)):
            st.subheader(algonames[i])
            if results[i] is None:
                st.write("⚠️ Model not loaded (missing or corrupted file).")
            elif results[i] == 0:
                st.write("✅ No heart disease detected.")
            else:
                st.write("⚠️ Heart disease detected.")
            st.markdown('---')

# ------------------ BULK PREDICTION ------------------
with tab2:
    st.title("Upload CSV File")
    st.subheader('Instructions before uploading:')
    st.info("""
        1. No NaN values allowed.
        2. Required 11 features in this order:
           'Age', 'Sex', 'ChestPainType', 'RestingBP', 'Cholesterol', 
           'FastingBS', 'RestingECG', 'MaxHR', 'ExerciseAngina', 'Oldpeak', 'ST_Slope'
        3. Ensure correct spelling and valid numeric values.
    """)

    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
    expected_columns = ['Age', 'Sex', 'ChestPainType', 'RestingBP', 'Cholesterol', 
                        'FastingBS', 'RestingECG', 'MaxHR', 'ExerciseAngina', 'Oldpeak', 'ST_Slope']

    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            if set(expected_columns).issubset(df.columns):
                model = pickle.load(open('LR1.pkl', 'rb'))
                df['Prediction_LR'] = model.predict(df[expected_columns])

                st.success("Predictions complete.")
                st.dataframe(df)
                st.markdown(get_binary_file_downloader_html(df), unsafe_allow_html=True)
            else:
                st.warning("Missing required columns. Please check your CSV file.")
        except Exception as e:
            st.error(f"Error processing file: {e}")
    else:
        st.info("Please upload a valid CSV file.")

# ------------------ MODEL INFORMATION ------------------
with tab3:
    st.subheader("Model Accuracy Comparison")
    data = {
        'Decision Trees': 80.97,
        'Logistic Regression': 85.86,
        'Random Forest': 84.23,
        'Support Vector Machine': 82.15
    }
    df = pd.DataFrame(list(data.items()), columns=['Models', 'Accuracies'])
    fig = px.bar(df, x='Models', y='Accuracies', title="Model Accuracy Comparison",
                 labels={'Accuracies': 'Accuracy (%)'}, color='Models')
    fig.update_layout(yaxis_range=[75, 90])
    st.plotly_chart(fig, use_container_width=True)
