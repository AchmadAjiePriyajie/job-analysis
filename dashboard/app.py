# app.py
import streamlit as st
import pandas as pd
import joblib
import numpy as np

st.set_page_config(page_title="Salary Prediction (Load Saved Model)", layout="centered")
st.title("💼 Salary Prediction (Using Pretrained Model)")

# Load pipeline sekali saat app start
@st.cache_resource(show_spinner=False)
def load_pipeline(path="salary_pipeline.joblib"):
    pipeline = joblib.load(path)
    return pipeline

pipeline = load_pipeline("model/salary_pipeline.joblib")

# Untuk membuat pilihan dropdown user-friendly, kita ingin daftar kategori.
# Jika kamu menyimpan training data categories terpisah, pakai itu.
# Alternatif: ekstrak dari data training asli (jika tersedia file)
# Di sini kita coba membaca file data_salary.csv untuk mengambil opsi unik (lebih user-friendly)
try:
    df_ref = pd.read_csv("data/data_output.csv")
    FEATURES = ['career_level', 'experience_level', 'education_level', 'location', 'company_size']
    options = {col: sorted(df_ref[col].dropna().unique().tolist()) for col in FEATURES}
except Exception:
    # fallback: jika referensi tidak ada, gunakan contoh placeholder
    options = {
        'career_level': ["Intern", "Junior", "Mid", "Senior", "Lead"],
        'experience_level': ["Entry", "Intermediate", "Advanced"],
        'education_level': ["High School", "Diploma", "Bachelor", "Master", "PhD"],
        'experience_group': ["0-1", "1-3", "3-5", "5-10", "10+"]
    }

st.sidebar.header("Input untuk Prediksi")
career_level = st.sidebar.selectbox("Career Level", options['career_level'])
experience_level = st.sidebar.selectbox("Experience Level", options['experience_level'])
education_level = st.sidebar.selectbox("Education Level", options['education_level'])
location = st.sidebar.selectbox("Location", options['location'])
company_size = st.sidebar.selectbox("Company Size", options['company_size'])

input_df = pd.DataFrame([{
    'career_level': career_level,
    'experience_level': experience_level,
    'education_level': education_level,
    'location': location,
    'company_size': company_size,
}])

st.subheader("Review Input")
st.table(input_df)

if st.button("🔮 Prediksi Gaji"):
    pred = pipeline.predict(input_df)[0]
    st.success(f"Prediksi Gaji: **Rp {pred:,.0f}**")

# Optional: tampilkan feature importance jika model expose-nya
try:
    model = pipeline.named_steps['model']
    preproc = pipeline.named_steps['preprocessor']
    # Jika model punya feature_importances_
    importances = model.feature_importances_
    features = input_df.columns.tolist()
    st.subheader("📊 Feature Importance (Estimated)")
    fi_df = pd.DataFrame({"feature": features, "importance": importances})
    st.table(fi_df.sort_values("importance", ascending=False).reset_index(drop=True))
except Exception:
    pass

st.markdown("---")
st.caption("Model dilatih terpisah dan dimuat dari 'salary_pipeline.joblib'.")
