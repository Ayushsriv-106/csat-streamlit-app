# 🎯 Customer Support CSAT Predictor

## 🧠 Overview
This project predicts **Customer Satisfaction (CSAT)** for customer-support interactions using operational data such as response times, ticket categories, and agent attributes.  
It combines **data analytics**, **machine learning**, and a **Streamlit web app** for live predictions.

---

## 🚀 Key Features
- 📊 **Exploratory Data Analysis (EDA):** visual KPIs on ticket volumes, channels, and CSAT trends.
- 🤖 **Predictive Modeling:** Random Forest with SMOTE to handle class imbalance.
- ⚙️ **Feature Engineering:** derived time-based features (response minutes, order→issue gap, survey delay).
- 💡 **Explainability:** feature importance chart highlights top CSAT drivers.
- 🌐 **Streamlit App:** easy UI for single or batch ticket predictions.
- 🧩 **Compact Deployment Model:** optimized < 100 MB for Streamlit Cloud.

---

## 🧾 Data
**Source:** Customer Support Ticket Data (85,907 records, 20 columns)

| Field | Description |
|-------|--------------|
| `channel_name` | Inbound, Outcall, Email |
| `category`, `sub_category` | Ticket type and subtype |
| `response_minutes` | Time from issue to first response |
| `order_to_issue_minutes` | Time from order date to complaint |
| `survey_delay_days` | Time between resolution and CSAT survey |
| `agent_shift`, `tenure_bucket` | Agent characteristics |
| `csat_score` | 1–5 satisfaction rating |

---

## 🔍 EDA & Insights
- **Median response time:** ~5 minutes  
- **P90 response time:** ~6.6 hours  
- **Fast-response rate:** 66.9 % of tickets within 15 minutes  
- **Average CSAT:** 4.24 / 5  
- **Top low-CSAT categories:** App/Website, Offers & Cashback  
- **Best shifts:** Split shift yields highest CSAT.

---

## 🤖 Model Performance

| Model | Accuracy | Recall (Low CSAT) | F1 (High CSAT) | ROC-AUC |
|-------|-----------|------------------|----------------|---------|
| Logistic Regression | 0.82 | 0.02 | 0.90 | 0.61 |
| Random Forest (Baseline) | 0.80 | 0.11 | 0.88 | 0.64 |
| **Random Forest + SMOTE** | **0.70** | **0.35 – 0.46** | **0.81** | **0.62** |

✅ Recall for low-CSAT tickets tripled after applying SMOTE.  
The model successfully flags dissatisfied customers for proactive follow-up.

---

## 🧠 Top CSAT Drivers
1. **Survey Delay** — shorter feedback windows boost ratings.  
2. **Response Minutes** — quick replies increase satisfaction.  
3. **Order→Issue Gap** — long product-use periods link to lower CSAT.  
4. **Sub-Category** — issue type strongly affects sentiment.  
5. **Tenure Bucket** — experienced agents handle issues better.

---

## 🌐 Streamlit App
Interactive dashboard for real-time scoring.

**Features**
- Form input for ticket details  
- Probability + predicted CSAT class  
- Adjustable decision threshold slider  
- Batch CSV scoring (optional extension)

**Run locally**
```bash
pip install -r requirements.txt
streamlit run app.py
