import pandas as pd
import streamlit as st

import model as m

st.set_page_config(page_title="PulseCheck", page_icon="🫀", layout="wide")


@st.cache_resource
def trained_model():
    X, y = m.load_data()
    return m.build_model().fit(X, y)


st.title("🫀 PulseCheck")
st.caption(
    "A machine learning demo trained on 302 patients from Cleveland. "
    "It is a learning project, not medical advice."
)

form, result = st.columns([3, 2], gap="large")

with form:
    a, b, c = st.columns(3)
    age = a.slider("Age", 29, 77, 54)
    sex = b.selectbox("Sex", list(m.SEX))
    pain = c.selectbox("Chest pain", list(m.CHEST_PAIN))

    a, b, c = st.columns(3)
    pressure = a.slider("Resting blood pressure", 94, 200, 130)
    cholesterol = b.slider("Cholesterol, mg/dl", 126, 564, 240)
    max_rate = c.slider("Highest heart rate in the test", 71, 202, 150)

    a, b, c = st.columns(3)
    sugar = a.toggle("High fasting sugar", help="Over 120 mg/dl")
    angina = b.toggle("Pain in exercise", help="Chest pain brought on by exercise")
    vessels = c.select_slider("Major vessels seen on the scan", [0, 1, 2, 3])

    a, b, c = st.columns(3)
    ecg = a.selectbox("Resting ECG", list(m.REST_ECG))
    slope = b.selectbox("ST slope at peak exercise", list(m.SLOPE))
    thal = c.selectbox("Thallium scan", list(m.THAL))
    depression = st.slider("ST depression after exercise", 0.0, 6.2, 1.0, 0.1)

patient = pd.DataFrame([{
    "age": age, "sex": m.SEX[sex], "trestbps": pressure, "chol": cholesterol,
    "fbs": int(sugar), "thalach": max_rate, "exang": int(angina),
    "oldpeak": depression, "ca": vessels, "cp": m.CHEST_PAIN[pain],
    "restecg": m.REST_ECG[ecg], "slope": m.SLOPE[slope], "thal": m.THAL[thal],
}])
chance = trained_model().predict_proba(patient)[0, 1]

with result:
    st.subheader("What the model sees")
    st.metric("Looks like the heart disease patients", f"{chance:.0%}")
    st.progress(float(chance))
    if chance >= 0.5:
        st.warning("Closer to the patients who had heart disease.")
    else:
        st.success("Closer to the patients who did not have heart disease.")
    st.caption("If you are worried about your heart, please talk to a doctor.")
