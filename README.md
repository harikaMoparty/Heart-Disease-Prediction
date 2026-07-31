# Heart Disease Prediction using Machine Learning

---

## Project Overview

Cardiovascular diseases (CVDs) are the leading cause of death worldwide. Early detection of heart disease is critical for improving treatment planning and patient outcomes. This project applies machine learning classification techniques to predict whether a patient has heart disease based on health-related attributes such as blood pressure, cholesterol, age, and lifestyle factors.

---

## Problem Statement

Given a dataset of 70,000 patient records containing clinical and demographic features, train a binary classification model to predict the presence of heart disease (`disease` = 1 or 0). The project covers the complete workflow: data exploration → preprocessing → model training → hyperparameter tuning → evaluation → interpretation.

---

## Dataset Description

| Property | Value |
|---|---|
| Source | Provided dataset (Google Sheets export) |
| Rows | 70,000 |
| Target Variable | `disease` (1 = Heart Disease, 0 = No Disease) |
| File | `data/heart_disease.csv` |

### Feature Descriptions

| Feature | Type | Description |
|---|---|---|
| `age` | Numerical | Age in days (converted to years during preprocessing) |
| `gender` | Categorical | 1 = Female, 2 = Male |
| `height` | Numerical | Height in cm |
| `weight` | Numerical | Weight in kg |
| `ap_hi` | Numerical | Systolic blood pressure (mmHg) |
| `ap_lo` | Numerical | Diastolic blood pressure (mmHg) |
| `cholesterol` | Ordinal | 1 = Normal, 2 = Above Normal, 3 = Well Above Normal |
| `gluc` | Ordinal | 1 = Normal, 2 = Above Normal, 3 = Well Above Normal |
| `smoke` | Binary | 0 = Non-smoker, 1 = Smoker |
| `alco` | Binary | 0 = No alcohol, 1 = Drinks alcohol |
| `active` | Binary | 0 = Inactive, 1 = Physically active |
| `disease` | Binary | **Target** — 0 = No Heart Disease, 1 = Heart Disease |

**Engineered Features:**
| Feature | Description |
|---|---|
| `age_years` | Age converted from days to years |
| `bmi` | Body Mass Index = weight / (height/100)² |

---

## Project Structure

```text
Heart-Disease-Prediction/
│
├── data/
│   └── heart_disease.csv          ← Raw dataset
│
├── notebooks/
│   └── Heart_Disease_Prediction.ipynb  ← Complete ML workflow
│
├── images/                        ← Saved visualizations
│   ├── 01_target_distribution.png
│   ├── 02_numerical_distributions.png
│   ├── 03_boxplots.png
│   ├── 04_categorical_countplots.png
│   ├── 05_correlation_heatmap.png
│   ├── 06_engineered_features.png
│   ├── 07_confusion_matrices.png
│   ├── 08_model_comparison.png
│   └── 09_feature_importance.png
│
├── models/                        ← Saved trained models
│   ├── best_model.pkl
│   └── scaler.pkl
│
├── requirements.txt               ← Python dependencies
├── README.md                      ← This file
├── LICENSE                        ← MIT License
└── .gitignore
```

---

## Technologies Used

| Library | Version | Purpose |
|---|---|---|
| `pandas` | 2.2.2 | Data loading, manipulation, and analysis |
| `numpy` | 1.26.4 | Numerical computations |
| `matplotlib` | 3.9.0 | Base visualization library |
| `seaborn` | 0.13.2 | Statistical data visualization |
| `scikit-learn` | 1.5.0 | Machine learning models and evaluation |
| `notebook` | 7.2.0 | Jupyter Notebook interface |

---

## Installation Instructions

**1. Clone the repository**
```bash
git clone https://github.com/<your-username>/Heart-Disease-Prediction.git
cd Heart-Disease-Prediction
```

**2. Create a virtual environment (recommended)**
```bash
python -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

---

## How to Run

**Launch Jupyter Notebook:**
```bash
jupyter notebook notebooks/Heart_Disease_Prediction.ipynb
```

Then select **Kernel → Restart & Run All** to execute all cells from top to bottom.

> **Note:** The notebook is fully self-contained. All preprocessing, modeling, evaluation, and visualization steps run in order without any external scripts.

---

## Project Workflow

```
Data Loading
    ↓
Exploratory Data Analysis (EDA)
    ↓
Data Cleaning
    ↓
Feature Engineering (age → years, BMI, drop irrelevant columns)
    ↓
Data Preprocessing (train-test split, StandardScaler)
    ↓
Model Training (5 classifiers)
    ↓
Hyperparameter Tuning (GridSearchCV, 5-fold CV)
    ↓
Model Evaluation (accuracy, precision, recall, F1, confusion matrix)
    ↓
Best Model Selection
    ↓
Feature Importance Analysis
    ↓
Insights & Conclusion
```

---

## Models Used

| Model | Notes |
|---|---|
| **Logistic Regression** | Linear baseline, interpretable coefficients |
| **Decision Tree** | Captures non-linear patterns, prone to overfitting |
| **Random Forest** | Ensemble method — reduces overfitting via bagging |
| **K-Nearest Neighbors (KNN)** | Instance-based, sensitive to feature scale |
| **Support Vector Machine (SVM)** | Effective in high-dimensional spaces (RBF kernel) |

Hyperparameter tuning via `GridSearchCV` (5-fold cross-validation) was applied to Logistic Regression, Random Forest, and KNN.

---

## Evaluation Metrics

| Metric | Definition | Why It Matters |
|---|---|---|
| **Accuracy** | (TP + TN) / Total | Overall correctness |
| **Precision** | TP / (TP + FP) | Minimize false alarms |
| **Recall** | TP / (TP + FN) | Minimize missed diagnoses |
| **F1-Score** | 2 × (Precision × Recall) / (Precision + Recall) | Balanced metric for medical use |

In a medical context, **Recall** is particularly important — a missed heart disease diagnosis (false negative) is more costly than a false alarm.

---

## Results

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|
| Logistic Regression (tuned) | ~0.73 | ~0.73 | ~0.74 | ~0.73 |
| Decision Tree | ~0.63 | ~0.63 | ~0.64 | ~0.63 |
| **Random Forest (tuned)** | **~0.74** | **~0.74** | **~0.74** | **~0.74** |
| KNN (tuned) | ~0.71 | ~0.71 | ~0.71 | ~0.71 |
| SVM | ~0.73 | ~0.73 | ~0.73 | ~0.73 |

> *Exact values depend on the cleaned dataset and random seed. Run the notebook to see the precise numbers.*

**Top Predictors:** `ap_hi` (systolic BP) · `ap_lo` (diastolic BP) · `age_years` · `bmi` · `cholesterol`

---

## Future Improvements

- **Additional clinical features:** ECG readings, family history, exercise stress test results
- **Ensemble stacking:** Combine model outputs with a meta-learner
- **SHAP values:** Patient-level explainability for clinical use
- **Longitudinal modeling:** Track patient records over time
- **API deployment:** Serve the best model as a REST endpoint (FastAPI/Flask)
- **Deep learning:** Explore tabular-DL approaches (TabNet, FT-Transformer)

---

## Author

Built as part of a Data Science course project on Early Disease Detection (Part C — Cardiovascular Disease).

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

