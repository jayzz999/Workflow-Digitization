# ⚙️ Workflow Digitization — AI Delay Prediction

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-RandomForest-F7931E?logo=scikit-learn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data-150458?logo=pandas&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

> **AI-powered workflow digitization system that generates synthetic business process data, trains a RandomForest classifier to predict task delays, and provides an interactive Streamlit dashboard.**

**Author:** Jayanth — BITS Pilani Dubai Campus

---

## 🎯 What It Does

Digitizes business workflow processes and predicts which tasks will be delayed using machine learning. Simulates 3,000 workflow events across 6 departments and 7 activity types.

### Key Features

| Feature | Description |
|:--------|:-----------|
| 📊 **Synthetic Data Generation** | 3,000 realistic workflow events across departments |
| 🤖 **Delay Prediction** | RandomForest classifier (150 estimators) |
| 🏢 **Multi-Department** | Procurement, HR, Operations, Engineering, Finance, IT |
| 📈 **Feature Engineering** | 12+ engineered features (backlog, priority, hour effects) |
| 🖥️ **Streamlit Dashboard** | Interactive filtering, stats, and real-time predictions |
| 📋 **Explainability** | Feature importance rankings |

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────┐
│              ML PIPELINE                    │
│                                             │
│  ┌───────────────┐    ┌──────────────────┐  │
│  │ Synthetic Data │───▶│ Feature          │  │
│  │ Generator      │    │ Engineering      │  │
│  │ (3000 events)  │    │ (12+ features)   │  │
│  └───────────────┘    └────────┬─────────┘  │
│                                │             │
│                                ▼             │
│                    ┌───────────────────┐     │
│                    │  RandomForest     │     │
│                    │  Classifier       │     │
│                    │  (150 estimators) │     │
│                    │  80/20 split      │     │
│                    └─────────┬─────────┘     │
│                              │               │
│                              ▼               │
│              ┌───────────────────────────┐   │
│              │  Streamlit Dashboard      │   │
│              │  • Department filters     │   │
│              │  • Task statistics        │   │
│              │  • Real-time predictions  │   │
│              └───────────────────────────┘   │
└─────────────────────────────────────────────┘
```

---

## ⚙️ Tech Stack

| Component | Technology |
|:----------|:-----------|
| **ML** | scikit-learn (RandomForestClassifier) |
| **Data** | pandas, numpy |
| **Dashboard** | Streamlit |
| **Visualization** | matplotlib |
| **Serialization** | joblib |
| **Python** | 3.12 |

---

## 🚀 Quick Start

```bash
# Clone
git clone https://github.com/jayzz999/Workflow-Digitization.git
cd Workflow-Digitization

# Install
pip install -r requirements.txt

# Train model
python src/workflow_pipeline.py

# Launch dashboard
streamlit run app/app_streamlit.py
```

---

## 📁 Project Structure

```
workflow-digitization/
├── app/
│   └── app_streamlit.py          # Interactive dashboard
├── data/
│   └── workflow_event_log.csv    # Generated dataset
├── models/
│   ├── workflow_model.pkl        # Trained RandomForest
│   └── feature_importances.csv   # Feature rankings
├── src/
│   ├── workflow_pipeline.py      # Core ML pipeline
│   ├── config.py                 # Configuration
│   └── utils.py                  # Utilities
├── requirements.txt
└── README.md
```

---

## 📊 Workflow Activities

| Activity | Base Duration | Description |
|:---------|:-------------|:-----------|
| Submission | 30 min | Task submission |
| Assignment | 20 min | Resource allocation |
| Review | 120 min | Technical review |
| Approval | 60 min | Management sign-off |
| Implementation | 240 min | Execution |
| QA | 90 min | Quality assurance |
| Closure | 15 min | Task wrap-up |

---

## 🏢 Departments Covered

Procurement, HR, Operations, Engineering, Finance, IT — each with unique backlog patterns and processing characteristics.

---

> **Digitize workflows. Predict delays. Optimize operations.**
