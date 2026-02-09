# Occupancy Detection from Sensor Data (Data Mining & ML Project)

Group project from **DSCB320 - Data Mining & Grundlagen Maschinelles Lernen 1 (WS 2025/26)**.

Goal: train a classification model that predicts **room occupancy (Anwesenheit: 1/0)** from building sensor measurements and selects a model under a simple business cost/comfort scenario.

> Educational project only.

---

## Problem Context

Buildings consume significant energy for HVAC. A “soft sensor” can infer whether people are present based on measurements such as temperature, humidity and CO2, enabling demand-driven HVAC control.

Dataset columns (high level):
- Timestamp (`Datum`)
- Temperature, Humidity, CO2, Water content
- Target label: `Anwesenheit` (0/1)

---

## Approach (ML Workflow)

1. **Data loading & EDA**: ranges, missing values, correlations, outliers  
2. **Cleaning**: timestamp normalization, outlier handling, missing values  
3. **Feature engineering**
   - time-based features (hour, weekday, working hours, weekend)
   - non-linear terms (e.g., squared terms)
   - short-term dynamics (e.g., CO2 difference over 5 minutes)
4. **Model training (3 models)**
   - Logistic Regression
   - Decision Tree
   - Random Forest
5. **Hyperparameter tuning**
   - `GridSearchCV` with **TimeSeriesSplit** (time-aware cross-validation)
6. **Evaluation**
   - classification metrics (precision/recall/F1)
   - ROC curves / AUC comparison
7. **Business evaluation**
   - HVAC cost: **5 € / hour** when the model predicts occupancy
   - comfort constraint: on average, heating/cooling should not be off during occupancy for more than **~60 minutes/day**
   - threshold tuning and model selection based on cost + comfort trade-off

---

## Key Result (Summary)

In this project, the **Random Forest** variant (with time features, one-hot encoded categorical time features, feature selection and an adjusted decision threshold) provided the best overall trade-off between comfort (low false negatives) and cost.

---



