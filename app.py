import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# -----------------------------
# LOAD MODEL
# -----------------------------
model = joblib.load("models/performance_model.pkl")

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(page_title="Employee Performance System", layout="wide")

st.title("💼 Employee Performance & Promotion System")

st.markdown("""
This AI system predicts employee performance and provides HR recommendations 
for training, monitoring, or promotion decisions.
""")

# -----------------------------
# TOP SECTION (INPUT + RESULTS)
# -----------------------------
col1, col2 = st.columns([1, 1])

# -----------------------------
# LEFT → INPUT
# -----------------------------
with col1:
    st.subheader("📝 Employee Input")

    age = st.slider("Age", 20, 60)
    experience = st.slider("Experience (Years)", 1, 20)
    salary = st.number_input("Salary", 20000, 200000)
    training = st.slider("Training Hours", 1, 100)
    work_hours = st.slider("Work Hours", 30, 60)
    department = st.selectbox("Department", ["HR", "Sales", "IT", "Finance"])

    predict_btn = st.button("Predict Performance")

# -----------------------------
# RIGHT → RESULTS
# -----------------------------
with col2:
    st.subheader("📊 Prediction Output")

    if not predict_btn:
        st.info("👉 Enter employee details and click 'Predict Performance' to see results")

    if predict_btn:

        # Encode department
        dept_map = {"HR":0, "Sales":1, "IT":2, "Finance":3}
        department_encoded = dept_map[department]

        # Prepare input
        input_data = pd.DataFrame([[age, experience, department_encoded, salary, training, work_hours]],
                                  columns=["Age","Experience","Department","Salary","TrainingHours","WorkHours"])

        # Input Summary
        st.markdown("### 📋 Input Summary")
        st.table(pd.DataFrame({
            "Feature": ["Age", "Experience", "Salary", "Training Hours", "Work Hours", "Department"],
            "Value": [age, experience, salary, training, work_hours, department]
        }))

        # Prediction
        prediction = model.predict(input_data)[0]
        labels = ["Low", "Medium", "High"]
        result = labels[prediction]

        probs = model.predict_proba(input_data)[0]
        confidence = round(max(probs) * 100, 2)

        st.markdown("### 📊 Prediction Result")

        if result == "Low":
            st.error("⚠️ Low Performance")
            rec = "Assign Training Program"
        elif result == "Medium":
            st.warning("⚠️ Medium Performance")
            rec = "Provide Mentorship"
        else:
            st.success("✅ High Performance")
            rec = "Eligible for Promotion"

        st.write(f"Model Confidence: {confidence}%")

        st.markdown("### 📌 HR Recommendation")
        st.info(rec)
# -----------------------------
# BOTTOM SECTION
# -----------------------------
st.markdown("---")

col3, col4 = st.columns([1, 1])

# -----------------------------
# FEATURE IMPORTANCE
# -----------------------------
with col3:
    st.subheader("📈 Feature Importance")

    try:
        importances = model.feature_importances_
        features = ["Age","Experience","Department","Salary","TrainingHours","WorkHours"]

        importance_df = pd.DataFrame({
            "Feature": features,
            "Importance": importances
        }).sort_values(by="Importance", ascending=True)

        fig, ax = plt.subplots(figsize=(5,4))
        ax.barh(importance_df["Feature"], importance_df["Importance"])
        ax.set_title("Feature Importance")

        st.pyplot(fig)

    except:
        st.warning("Feature importance not available")

# -----------------------------
# INSIGHTS + CSV
# -----------------------------
with col4:
    st.subheader("📊 Key Insights")

    st.markdown("""
    - Training Hours → Highest impact  
    - Experience → Strong influence  
    - Salary → Moderate effect  
    - HR should invest in training programs  
    """)

    st.subheader("📂 Bulk Prediction")

    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

    if uploaded_file:
        df = pd.read_csv(uploaded_file)

        preds = model.predict(df)
        labels = ["Low", "Medium", "High"]
        df["Predicted Performance"] = [labels[p] for p in preds]

        st.write("### 📊 Prediction Results")
        st.write(df)

# -----------------------------
# FOOTER
# -----------------------------
st.markdown("---")
st.caption("Developed by Varda | AI-Driven HR Analytics Project")