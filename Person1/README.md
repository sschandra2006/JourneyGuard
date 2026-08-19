# JourneyGuard AI - Person 1 Module
## Data Generation, Journey Reconstruction, Feature Engineering, Friction Detection & ML Abandonment Prediction

This repository contains the complete implementation for **Person 1** on the JourneyGuard AI hackathon team.

---

## 🚀 Overview

Person 1 is responsible for building the foundation of JourneyGuard AI:
1. **Synthetic Data Generation**: 500 realistic e-commerce customer profiles (`C1001` to `C1500`) with event logs across 6 journey scenarios.
2. **Customer Journey Reconstruction**: Chronological event ordering, session duration calculation, and abandonment tagging.
3. **Feature Engineering**: Extraction of the exact 13 behavioral features.
4. **Friction Detection Engine**: Deterministic rule-based categorization (`PAYMENT`, `DELIVERY`, `CHECKOUT`, `PRODUCT_INFORMATION`, `PRICE`, `SUPPORT`, `OTHER`, `NONE`).
5. **ML Abandonment Prediction Model**: `scikit-learn` `LogisticRegression` pipeline with `StandardScaler`.
6. **Person 1 Detection Dataset CSV Export**: Output file `data/journeyguard_500_detection_output.csv` formatted with the agreed 22 core columns.

---

## 📁 Repository Structure

```
├── data/
│   └── journeyguard_500_detection_output.csv  # Final Person 1 deliverable for Person 2
├── models/
│   └── abandonment_pipeline.pkl               # Saved scikit-learn model pipeline
├── src/
│   ├── __init__.py
│   ├── data_generator.py                      # Synthetic data & event log generator
│   ├── journey.py                             # Journey reconstruction & feature extraction
│   ├── friction.py                            # Deterministic friction detection engine
│   ├── ml_model.py                            # ML model training, evaluation & inference
│   ├── pipeline.py                            # End-to-end pipeline & customer analysis
│   ├── realworld_adapter.py                   # Real-world event stream normalization & ingestion
│   └── evaluate_model.py                      # Model evaluation & cross-validation metrics
├── tests/
│   ├── __init__.py
│   ├── test_pipeline.py                       # Pipeline unit & integration tests
│   └── test_realworld_adapter.py              # Real-world adapter tests
├── demo_realworld.py                          # Live real-world session ingestion demo
├── README.md                                  # Documentation & Person 2 Handoff Guide
└── run.py                                     # Main execution entry point
```

---

## 🛠️ Usage Instructions

### 1. Requirements & Dependencies
Ensure Python 3.9+ is installed along with the required libraries:
```bash
pip install pandas numpy scikit-learn joblib
```

### 2. Generate Data, Train Model & Export CSV
Run the main script:
```bash
python run.py
```
This script will:
- Generate 500 synthetic customer profiles and event sequences.
- Extract behavioral features and train the ML Logistic Regression model.
- Print ML evaluation metrics (Accuracy, Precision, Recall, F1, ROC-AUC).
- Run `analyze_customer("C1024")` as a live demo of the test customer.
- Export `data/journeyguard_500_detection_output.csv`.

### 3. Run Customer Analysis for Any Customer ID
```python
from src.pipeline import analyze_customer

res = analyze_customer("C1024")
print(res)
```

### 4. Run Automated Tests
```bash
python -m unittest discover -s tests -p "test_*.py"
```

---

## 📊 Exact CSV Schema (`data/journeyguard_500_detection_output.csv`)

The output CSV contains **EXACTLY 22 core columns**:

| Column Name | Data Type | Description |
|---|---|---|
| `customer_id` | String | Unique ID (`C1001` - `C1500`) |
| `device` | String | Customer device (`mobile`, `desktop`, `tablet`) |
| `customer_type` | String | Customer segment (`new`, `returning`) |
| `cart_value` | Integer | Total cart value in ₹ (1,500 – 150,000) |
| `journey` | JSON String | Chronological event list JSON |
| `session_duration_sec` | Integer | Total session duration in seconds |
| `checkout_duration_sec` | Integer | Time spent in checkout flow in seconds |
| `payment_attempts` | Integer | Count of payment attempts |
| `payment_failures` | Integer | Count of failed payment attempts |
| `delivery_days` | Integer | Estimated delivery time in days |
| `products_viewed` | Integer | Count of product view events |
| `reviews_viewed` | Integer | Count of review view events |
| `specifications_viewed` | Integer | Count of spec view events |
| `comparisons` | Integer | Count of product comparison events |
| `support_contacts` | Integer | Count of customer support contacts |
| `previous_orders` | Integer | Count of past successful orders |
| `discount_pct` | Integer | Applied discount percentage (0 - 30%) |
| `abandoned` | Integer | Target label (`1` = abandoned, `0` = purchased) |
| `friction_type` | String | Categorized friction (`PAYMENT`, `DELIVERY`, `CHECKOUT`, `PRODUCT_INFORMATION`, `PRICE`, `SUPPORT`, `OTHER`, `NONE`) |
| `abandonment_probability` | Float | Predicted probability (0.0 to 1.0) |
| `risk_score` | Integer | Scaled risk score (0 to 100) |
| `risk_level` | String | Risk tier (`LOW`: 0-30, `MEDIUM`: 31-60, `HIGH`: 61-80, `CRITICAL`: 81-100) |

---

## 🤝 Handoff Instructions for Person 2 (Gemini Reasoning Layer)

Person 2 should load `data/journeyguard_500_detection_output.csv` into pandas or FastAPI backend:

```python
import pandas as pd
import json

df = pd.read_csv("data/journeyguard_500_detection_output.csv")

for index, row in df.iterrows():
    journey = json.loads(row["journey"])
    
    # Send row features, journey, friction_type, and risk_score to Gemini prompt to enrich with:
    # - ai_confidence
    # - root_cause
    # - evidence
    # - recommended_action
    # - action_reason
    # - recovery_priority
```

---

## 🏆 Hackathon Acceptance Criteria Checklist

- [x] 500 synthetic customers generated (`C1001` - `C1500`).
- [x] Realistic customer journeys created.
- [x] 13 Core features extracted per customer.
- [x] Target labels (`abandoned` 0/1) created with ~35.8% abandonment rate.
- [x] Deterministic friction detector implemented.
- [x] `LogisticRegression` model trained and evaluated.
- [x] Prediction function generates risk_score and risk_level.
- [x] Demonstration test customer `C1024` included (`PAYMENT` friction, `CRITICAL` risk).
- [x] Final dataset exported to `data/journeyguard_500_detection_output.csv`.
- [x] Exactly 22 columns in final output CSV (No Gemini or Recovery fields).
- [x] Unit test suite passed (6/6 tests OK).
