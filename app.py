"""Streamlit app: enter a student's details, get a predicted grade and pass/fail risk.

Run:  streamlit run app.py   (trains the models on first start if they are missing)
"""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODELS = Path(__file__).parent / "models"

st.set_page_config(page_title="Student Performance Predictor", page_icon="🎓")
st.title("🎓 Student Performance Predictor")
st.caption("Early-warning model trained on the UCI Student Performance dataset (Maths). "
           "It uses no exam grades, so it can flag students at the start of the year.")

reg_path = MODELS / "regression_math_no_grades.joblib"
clf_path = MODELS / "classification_math_no_grades.joblib"


@st.cache_resource(show_spinner="First start: downloading data and training the models (about 1 minute)…")
def get_models():
    # On a fresh deployment (e.g. Streamlit Cloud) there are no saved models yet,
    # so train the early-warning models once and reuse them.
    if not (reg_path.exists() and clf_path.exists()):
        from src.train import run
        for task in ("regression", "classification"):
            run(task, "math", use_grades=False)
    return joblib.load(reg_path), joblib.load(clf_path)


reg, clf = get_models()

yes_no = ["yes", "no"]
c1, c2 = st.columns(2)
with c1:
    st.subheader("Study habits")
    studytime = st.select_slider("Weekly study time", [1, 2, 3, 4], value=2,
                                 format_func=lambda v: ["<2 h", "2-5 h", "5-10 h", ">10 h"][v - 1])
    failures = st.number_input("Past class failures", 0, 4, 0)
    absences = st.number_input("Absences", 0, 93, 4)
    higher = st.radio("Wants higher education?", yes_no, horizontal=True)
    paid = st.radio("Extra paid classes?", yes_no, index=1, horizontal=True)
    schoolsup = st.radio("Extra school support?", yes_no, index=1, horizontal=True)
    internet = st.radio("Internet at home?", yes_no, horizontal=True)
with c2:
    st.subheader("Lifestyle (1 = very low, 5 = very high)")
    goout = st.slider("Going out with friends", 1, 5, 3)
    freetime = st.slider("Free time after school", 1, 5, 3)
    dalc = st.slider("Weekday alcohol use", 1, 5, 1)
    walc = st.slider("Weekend alcohol use", 1, 5, 2)
    health = st.slider("Health", 1, 5, 4)
    famrel = st.slider("Family relationship quality", 1, 5, 4)

with st.expander("Background details"):
    b1, b2 = st.columns(2)
    with b1:
        school = st.selectbox("School", ["GP", "MS"])
        sex = st.selectbox("Sex", ["F", "M"])
        age = st.number_input("Age", 15, 22, 17)
        address = st.selectbox("Address", ["U", "R"], format_func={"U": "Urban", "R": "Rural"}.get)
        traveltime = st.select_slider("Travel time to school", [1, 2, 3, 4], value=1,
                                      format_func=lambda v: ["<15 min", "15-30 min", "30-60 min", ">1 h"][v - 1])
        medu = st.slider("Mother's education (0-4)", 0, 4, 3)
        fedu = st.slider("Father's education (0-4)", 0, 4, 2)
    with b2:
        jobs = ["teacher", "health", "services", "at_home", "other"]
        mjob = st.selectbox("Mother's job", jobs, index=4)
        fjob = st.selectbox("Father's job", jobs, index=4)
        reason = st.selectbox("Reason for choosing school", ["course", "home", "reputation", "other"])
        guardian = st.selectbox("Guardian", ["mother", "father", "other"])
        famsize = st.selectbox("Family size", ["GT3", "LE3"], format_func={"GT3": ">3", "LE3": "≤3"}.get)
        pstatus = st.selectbox("Parents", ["T", "A"], format_func={"T": "Together", "A": "Apart"}.get)
        famsup = st.radio("Family study support?", yes_no, horizontal=True)
        activities = st.radio("Extra-curricular activities?", yes_no, horizontal=True)
        nursery = st.radio("Attended nursery?", yes_no, horizontal=True)
        romantic = st.radio("In a relationship?", yes_no, index=1, horizontal=True)

row = pd.DataFrame([{
    "school": school, "sex": sex, "age": age, "address": address, "famsize": famsize,
    "Pstatus": pstatus, "Medu": medu, "Fedu": fedu, "Mjob": mjob, "Fjob": fjob,
    "reason": reason, "guardian": guardian, "traveltime": traveltime,
    "studytime": studytime, "failures": failures, "schoolsup": schoolsup,
    "famsup": famsup, "paid": paid, "activities": activities, "nursery": nursery,
    "higher": higher, "internet": internet, "romantic": romantic, "famrel": famrel,
    "freetime": freetime, "goout": goout, "Dalc": dalc, "Walc": walc,
    "health": health, "absences": absences,
}])

if st.button("Predict", type="primary"):
    grade = float(reg.predict(row)[0])
    p_pass = float(clf.predict_proba(row)[0][1])
    m1, m2 = st.columns(2)
    m1.metric("Predicted final grade", f"{grade:.1f} / 20")
    m2.metric("Chance of passing", f"{p_pass:.0%}")
    if p_pass < 0.5:
        st.warning("⚠️ At risk. This student may need extra support.")
    else:
        st.success("✅ On track.")
    st.caption("This is a prediction from a small dataset (395 students), not a verdict.")
