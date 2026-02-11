# app_streamlit.py (Streamlit dashboard skeleton)
import streamlit as st
import pandas as pd, joblib, os
st.set_page_config(page_title="Workflow Digitization Dashboard", layout="wide")

DATA_PATH = "/Users/jayanthmuthina/Desktop/workflow_digitization_project/data/workflow_event_log.csv"
MODEL_PATH = "/Users/jayanthmuthina/Desktop/workflow_digitization_project/models/workflow_model.pkl"


st.title("AI Workflow Delay Prediction — Dashboard")

if os.path.exists(DATA_PATH):
    df = pd.read_csv(DATA_PATH)
    st.sidebar.subheader("Filters")
    dept = st.sidebar.multiselect("Department", options=sorted(df["department"].unique()), default=sorted(df["department"].unique()))
    act = st.sidebar.multiselect("Activity", options=sorted(df["activity"].unique()), default=sorted(df["activity"].unique()))
    filtered = df[df["department"].isin(dept) & df["activity"].isin(act)]
    st.metric("Total tasks (filtered)", len(filtered))
    st.dataframe(filtered.head(50))
else:
    st.warning("Run pipeline first to create 'output/workflow_event_log.csv'")

st.sidebar.subheader("Predict on a new case")
activity = st.sidebar.selectbox("Activity", options=["Submission","Assignment","Review","Approval","Implementation","QA","Closure"])
department = st.sidebar.selectbox("Department", options=["Procurement","HR","Operations","Engineering","Finance","IT"])
priority = st.sidebar.selectbox("Priority", options=["Low","Medium","High"])
backlog_count = st.sidebar.number_input("Backlog count (dept)", min_value=0, max_value=50, value=3)
created_hour = st.sidebar.slider("Created hour", 8, 17, 10)
base_expected_min = st.sidebar.number_input("Base expected minutes", min_value=1, value=60)

if os.path.exists(MODEL_PATH):
    clf = joblib.load(MODEL_PATH)
    if st.sidebar.button("Predict delay"):
        # build features same way as training (one-hot)
        x = pd.DataFrame([{
            "activity": activity, "department": department, "priority": priority,
            "backlog_count": backlog_count, "created_hour": created_hour, "base_expected_min": base_expected_min
        }])
        X = pd.get_dummies(x)
        # align with model features (fill missing cols)
        # load an example X columns (we assume training X columns saved in feature_importances.csv)
        # simplest: construct full set from training CSV if present
        # For brevity, try predict_proba; if fails, show warning
        try:
            yhat = clf.predict_proba(pd.get_dummies(x).reindex(columns=clf.feature_names_in_, fill_value=0))[:,1]
            st.success(f"Predicted delay probability: {yhat[0]:.2f}")
        except Exception:
            st.error("Model features mismatch. Run the pipeline and restart the app.")
else:
    st.info("Model not found. Run pipeline to train baseline model.")
