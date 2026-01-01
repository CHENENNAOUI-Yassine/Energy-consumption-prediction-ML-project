# ⚡ Energy Consumption Prediction using Machine Learning

## 📌 Project Overview
This project focuses on predicting **household energy consumption (kWh)** using machine learning techniques.  
It uses historical household data combined with environmental and behavioral features to build and evaluate regression models.

The project follows a **complete end-to-end ML pipeline**:
- Data loading and inspection
- Feature engineering
- Data visualization
- Model training
- Model evaluation
- Prediction on new data

---

## 🧠 Problem Statement
Accurate prediction of energy consumption is essential for:
- Smart grid management
- Energy efficiency optimization
- Demand forecasting
- Decision support systems

The objective is to predict daily household energy consumption based on:
- Household characteristics
- Temperature
- Usage patterns
- Temporal features

---

## 📊 Dataset
- **Source:** Household Energy Consumption (Kaggle-style dataset)
- **Size:** 90,000 rows
- **Target variable:** `Energy_Consumption_kWh`

### Features Used
| Feature | Description |
|------|------------|
| Household_Size | Number of people in the household |
| Avg_Temperature_C | Daily average temperature |
| Has_AC | Air conditioning availability (0/1) |
| Peak_Hours_Usage_kWh | Energy usage during peak hours |
| Day_of_Week | Day index (0 = Monday) |
| Month | Month number |
| Is_Weekend | Weekend indicator (0/1) |
| Season | Seasonal category (1–4) |

---

## 🛠️ Technologies Used
- **Python 3**
- **Pandas & NumPy** – Data processing
- **Matplotlib & Seaborn** – Visualization
- **Scikit-learn** – Machine learning models & evaluation

---

## 🤖 Machine Learning Models
Two regression models are implemented:

### 1️⃣ Linear Regression
- Used as a baseline model
- Simple and interpretable

### 2️⃣ Random Forest Regressor (Main Model)
- Ensemble of decision trees
- Captures non-linear relationships
- Robust and highly accurate on tabular data

---

## 📈 Model Evaluation
The models are evaluated using:

- **MAE (Mean Absolute Error)**  
- **RMSE (Root Mean Squared Error)**  
- **R² Score (Coefficient of Determination)**  

### Best Results (Random Forest – Test Set)
- **MAE:** ~0.53 kWh  
- **RMSE:** ~0.73 kWh  
- **R²:** ~98%

⚠️ Note: High performance is partly explained by strong correlation between peak-hour usage and total consumption. This is discussed as part of the analysis.

---

## 📂 Project Structure
