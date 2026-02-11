# ============================================================
# workflow_pipeline.py
# Core pipeline for AI Workflow Delay Prediction System
# 1. Generate Synthetic Internal Workflow Dataset
# 2. Perform Basic EDA (stats, bottlenecks)
# 3. Train ML model to predict delays
# 4. Save dataset + model files
# ============================================================

import numpy as np
import pandas as pd
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix

# ---------------------------------------
# STEP 1: Generate synthetic dataset
# ---------------------------------------
def generate_synthetic_workflow(n=3000):
    np.random.seed(42)

    activities = ["Submission","Assignment","Review","Approval","Implementation","QA","Closure"]
    departments = ["Procurement","HR","Operations","Engineering","Finance","IT"]
    resources = [f"res_{i}" for i in range(1,31)]
    priority_choices = ["Low","Medium","High"]

    # Base expected durations (minutes)
    base_durations = {
        "Submission":30,
        "Assignment":20,
        "Review":120,
        "Approval":60,
        "Implementation":240,
        "QA":90,
        "Closure":15
    }

    # Average backlog per department (Poisson lambda)
    dept_lambda = {
        "Procurement":4,
        "HR":2,
        "Operations":6,
        "Engineering":5,
        "Finance":3,
        "IT":3
    }

    activity = np.random.choice(activities, size=n, p=[0.12,0.15,0.15,0.12,0.2,0.18,0.08])
    department = np.random.choice(departments, size=n)
    resource = np.random.choice(resources, size=n)
    priority = np.random.choice(priority_choices, size=n, p=[0.4,0.4,0.2])
    created_hour = np.random.choice(range(8,18), size=n)   # business hours
    created_day = np.random.choice(range(1,29), size=n)    # day of month
    case_id = [f"CASE_{10000+i}" for i in range(n)]

    # Base expected duration vector
    base_vec = np.array([base_durations[a] for a in activity])

    # Simulate backlog count with Poisson(rand)
    backlog_count = np.array([np.random.poisson(lam=dept_lambda[d]) for d in department])

    # Actual duration = base + noise
    durations = np.abs(np.random.normal(loc=base_vec, scale=base_vec * 0.35))

    # Priority effect: High = faster, Low = slower
    priority_mult = np.where(priority=="High", 0.85,
                      np.where(priority=="Low", 1.15, 1.0))
    durations *= priority_mult

    # Backlog effect: each backlog adds +3%
    durations *= (1 + backlog_count * 0.03)

    # Peak hour effect: slower at 9-11 AM
    peak_hours = [9,10,11]
    durations *= np.where(np.isin(created_hour, peak_hours), 1.05, 1.0)

    # Ensure minimum duration 1 min
    durations = np.maximum(1.0, durations).round(1)

    # Delay label: > 25% of base
    delayed = durations > (base_vec * 1.25)

    df = pd.DataFrame({
        "case_id": case_id,
        "activity": activity,
        "department": department,
        "resource": resource,
        "priority": priority,
        "created_day": created_day,
        "created_hour": created_hour,
        "backlog_count": backlog_count,
        "base_expected_min": base_vec,
        "duration_min": durations,
        "delayed": delayed.astype(int)
    })

    return df

# ---------------------------------------
# STEP 2: Save dataset + basic EDA output
# ---------------------------------------
def save_and_eda(df, data_dir="data"):
    os.makedirs(data_dir, exist_ok=True)
    csv_path = os.path.join(data_dir, "workflow_event_log.csv")
    df.to_csv(csv_path, index=False)
    print(f"[DONE] Saved dataset → {csv_path}")

    print("\n--- BASIC EDA ---")
    print("Shape:", df.shape)
    delay_rate = df["delayed"].mean()
    print(f"Overall Delay Rate: {delay_rate:.3f} ({int(delay_rate*100)}%)")

    print("\nAvg duration per activity (bottleneck check):")
    print(df.groupby("activity")["duration_min"].mean().sort_values(ascending=False))

    return csv_path

# ---------------------------------------
# STEP 3: Train ML model to predict delays
# ---------------------------------------
def train_model(df, model_dir="models"):
    os.makedirs(model_dir, exist_ok=True)

    # Features (convert categorical to dummy)
    X = pd.get_dummies(df[[
        "activity","department","priority",
        "backlog_count","created_hour","base_expected_min"
    ]], drop_first=True)

    y = df["delayed"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=150,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:,1]

    print("\n--- MODEL EVALUATION ---")
    print(classification_report(y_test, y_pred))
    print("ROC AUC:", roc_auc_score(y_test, y_proba))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

    model_path = os.path.join(model_dir, "workflow_model.pkl")
    joblib.dump(model, model_path)
    print(f"[DONE] Saved model → {model_path}")

    # Save feature importances
    fi = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
    fi_path = os.path.join(model_dir, "feature_importances.csv")
    fi.to_csv(fi_path, header=True)
    print(f"[DONE] Feature importances → {fi_path}")

    return model_path

# ---------------------------------------
# MAIN SCRIPT
# ---------------------------------------
if __name__ == "__main__":
    print("🚀 Generating synthetic workflow dataset...")
    df = generate_synthetic_workflow(n=3000)

    print("📊 Saving dataset and running basic EDA...")
    save_and_eda(df)

    print("🤖 Training model to predict delays...")
    train_model(df)

    print("\n✅ Pipeline complete! NEXT STEP: Build Streamlit Dashboard")
