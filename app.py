import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Drug Classification", layout="wide")
st.title("Drug Classification Dashboard")

# Load the files that the notebook saved
try:
    df = pd.read_csv("drug200.csv")
    results = pd.read_csv("Results.csv")
    scaler = joblib.load("scaler.pkl")
    features = joblib.load("features.pkl")
    models = {
        "Decision Tree": joblib.load("decision_tree.pkl"),
        "Random Forest": joblib.load("random_forest.pkl"),
        "SVM": joblib.load("svm.pkl"),
        "Logistic Regression": joblib.load("logistic_reg.pkl"),
        "KNN": joblib.load("knn.pkl"),
    }
except FileNotFoundError as e:
    st.error(f"File not found: {e.filename}. Run the notebook first, in this same folder.")
    st.stop()

tab1, tab2, tab3 = st.tabs(["Data", "Model results", "Predict a drug"])

# ---------- Tab 1: Data ----------
with tab1:
    c1, c2, c3 = st.columns(3)
    c1.metric("Patients", len(df))
    c2.metric("Drug types", df["Drug"].nunique())
    c3.metric("Average age", round(df["Age"].mean()))

    left, right = st.columns(2)
    left.subheader("Patients per drug")
    left.bar_chart(df["Drug"].value_counts())
    right.subheader("Age and Na_to_K by drug")
    right.scatter_chart(df, x="Age", y="Na_to_K", color="Drug")

    st.subheader("Data table")
    st.dataframe(df)

# ---------- Tab 2: Model results ----------
with tab2:
    st.subheader("Scores on test data (1.0 is perfect)")
    st.dataframe(results, hide_index=True)
    st.bar_chart(results.set_index("Model")["Accuracy"])

# ---------- Tab 3: Predict ----------
with tab3:
    name = st.selectbox("Model", list(models))
    age = st.slider("Age", 15, 74, 45)
    sex = st.selectbox("Sex", ["F", "M"])
    bp = st.selectbox("Blood pressure", ["HIGH", "NORMAL", "LOW"])
    chol = st.selectbox("Cholesterol", ["HIGH", "NORMAL"])
    na_to_k = st.number_input("Na_to_K", 6.0, 39.0, 12.0)

    if st.button("Predict drug"):
        # Same steps as the notebook: 0/1 columns, then scaling
        new = pd.DataFrame([{"Age": age, "Sex": sex, "BP": bp,
                             "Cholesterol": chol, "Na_to_K": na_to_k}])
        new = pd.get_dummies(new, columns=["Sex", "BP", "Cholesterol"], dtype=int)
        new = new.reindex(columns=features, fill_value=0)
        num_columns = ["Age", "Na_to_K"]
        new[num_columns] = scaler.transform(new[num_columns])

        st.success(f"Predicted drug: {models[name].predict(new)[0]}")
        st.caption("For learning only. Do not use this to choose real medicine.")
