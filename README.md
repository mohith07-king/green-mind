# 🌿 GreenMind AI
## AI-Powered Building Energy Forecasting, Anomaly Detection, and HVAC Advisory System

GreenMind AI is an intelligent building energy management system that combines Machine Learning, Agentic AI, Retrieval-Augmented Generation (RAG), and Large Language Models (LLMs) to optimize building energy consumption and improve HVAC efficiency.

The system predicts baseline energy consumption using historical building and weather data, continuously monitors deviations between predicted and actual energy usage, and automatically generates explainable recommendations grounded in ASHRAE standards and energy management documentation.

By integrating forecasting, anomaly detection, document retrieval, and AI-powered diagnostics into a single platform, GreenMind enables proactive facility management, reduces energy waste, lowers operational costs, and supports sustainable building operations.

---

# 🚀 Key Features

### 📈 Energy Forecasting
- Predicts building energy consumption using an XGBoost Regression model.
- Utilizes weather and operational features including:
  - Temperature
  - Humidity
  - Wind Speed
  - Sunshine Hours
  - Day of Week
  - Month
  - Hour
  - Previous Day Energy Consumption

---

### 🚨 Anomaly Detection
- Compares actual energy consumption against predicted baseline consumption.
- Automatically detects abnormal energy patterns.
- Severity classification:

| Deviation | Severity |
|-----------|-----------|
| < 20% | Normal |
| 20% - 40% | Warning |
| > 40% | Critical |

---

### 🧠 Retrieval-Augmented Generation (RAG)
- Indexes HVAC and energy management documents.
- Retrieves relevant engineering knowledge from:
  - ASHRAE Standards
  - HVAC Handbooks
  - Energy Management Guidelines
  - EPA Energy Documentation

---

### 🔎 Intelligent Retrieval Pipeline
- FAISS Vector Database
- Sentence Transformers Embeddings
- Cross-Encoder Reranking
- Context Construction Pipeline

---

### 🤖 AI HVAC Advisor
- Powered by IBM Granite 3.1 Dense 8B running locally through Ollama.
- Generates:
  - Possible causes of abnormal energy usage
  - Technical explanations
  - Corrective actions
  - ASHRAE-based recommendations
  - Prioritized maintenance actions

---

### 📊 Interactive Dashboard
- Streamlit-based dashboard for visualization and decision support.
- Displays:
  - Predicted Energy
  - Actual Energy
  - Difference
  - Deviation Percentage
  - Severity Level
  - AI Recommendations
  - Complete Advisory Report

---

# 🏗️ System Architecture

```text
Building Data + Weather Data
              │
              ▼
      Feature Engineering
              │
              ▼
     XGBoost Energy Forecasting
              │
              ▼
     Actual vs Predicted Comparison
              │
              ▼
       Anomaly Detection
              │
              ▼
      Severity Classification
              │
              ▼
     Retrieval-Augmented Generation
              │
              ├── FAISS Vector Search
              ├── Sentence Transformers
              └── CrossEncoder Reranking
              │
              ▼
      IBM Granite 3.1 Dense 8B
              │
              ▼
      AI HVAC Recommendations
              │
              ▼
       Streamlit Dashboard
```

---

# 🛠️ Technologies Used

## Programming Language
- Python

## Machine Learning
- XGBoost
- Scikit-learn
- Pandas
- NumPy

## Explainable AI
- SHAP

## Retrieval-Augmented Generation (RAG)
- FAISS
- Sentence Transformers
- CrossEncoder Reranker

## Large Language Model
- IBM Granite 3.1 Dense 8B
- Ollama

## Visualization
- Streamlit
- Plotly
- Matplotlib

## Documentation Sources
- ASHRAE Standards
- HVAC Engineering Handbooks
- Energy Management Guidelines
- EPA Energy Documentation

---

# 📂 Project Structure

```text
GreenMind/
│
├── agent/
│   ├── __init__.py
│   └── advisor.py
│
├── dashboard/
│   └── app.py
│
├── forecasting/
│   ├── __init__.py
│   ├── predict.py
│   ├── train.py
│   ├── anomaly_detection.py
│   └── evaluate.py
│
├── rag/
│   ├── __init__.py
│   ├── ingest.py
│   ├── retrieve.py
│   ├── router.py
│   ├── generate.py
│   ├── chunks/
│   ├── metadata/
│   ├── docs/
│   └── vectorstore/
│
├── data/
│
├── models/
│   ├── xgboost_model.pkl
│   └── feature_names.pkl
│
├── results/
│
├── requirements.txt
│
└── README.md
```

---

# ⚙️ Installation

## Clone Repository

```bash
git clone https://github.com/mohith07-king/green-mind.git
cd green-mind
```

---

## Create Virtual Environment

### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

### Linux / Mac

```bash
python3 -m venv venv
source venv/bin/activate
```

---

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

# 🤖 Install Ollama

Download and install Ollama:

https://ollama.com/

Pull IBM Granite model:

```bash
ollama pull granite3.1-dense:8b
```

Verify installation:

```bash
ollama list
```

---

# ▶️ Running GreenMind

## Start Dashboard

```bash
streamlit run dashboard/app.py
```

Dashboard will be available at:

```text
http://localhost:8501
```

---

# 🔄 Workflow

### Step 1
Input building and weather parameters.

### Step 2
Predict baseline energy consumption using XGBoost.

### Step 3
Compare actual energy with predicted energy.

### Step 4
Detect anomalies and classify severity.

### Step 5
Retrieve relevant HVAC knowledge from indexed documents.

### Step 6
Generate explainable recommendations using IBM Granite.

### Step 7
Display recommendations and analytics through the dashboard.

---

# 📊 Example Dashboard Outputs

### Normal Scenario
- Severity: Normal
- Recommendations: Not Required

### Warning Scenario
- Severity: Warning
- Recommendations: Generated

### Critical Scenario
- Severity: Critical
- Recommendations: Generated with ASHRAE references

---

# 🌍 Sustainable Development Goals (SDGs)

✅ SDG 7 – Affordable and Clean Energy

✅ SDG 9 – Industry, Innovation and Infrastructure

✅ SDG 11 – Sustainable Cities and Communities

✅ SDG 12 – Responsible Consumption and Production

✅ SDG 13 – Climate Action

---

# 📈 Expected Impact

- Reduce unnecessary building energy consumption.
- Improve HVAC operational efficiency.
- Lower building operational expenditure (OpEx).
- Enable predictive maintenance and fault diagnosis.
- Reduce greenhouse gas emissions and carbon footprint.
- Support data-driven facility management.
- Promote sustainable and intelligent building operations.

---

# 📸 Demo

Add screenshots of:

1. Dashboard Overview
2. Actual vs Predicted Energy Graph
3. Critical Anomaly Detection
4. AI HVAC Advisor Recommendations
5. Full Advisory Report

---

# 🔮 Future Enhancements

- Real-time IoT sensor integration
- Building Management System (BMS) integration
- Multi-building monitoring dashboard
- Automated report generation
- Cloud deployment and APIs
- Predictive maintenance scheduling
- Carbon emission estimation module

---

# 👨‍💻 Author

**Mohith Kumar B**

B.Tech Computer Science and Engineering  
PES University (2024–2028)

GitHub: https://github.com/mohith07-king

---

# 📜 License

This project is developed for academic, research, and educational purposes.
