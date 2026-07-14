# Task 2 — End-to-End ML Pipeline with Scikit-learn (Customer Churn Prediction)

DevelopersHub Corporation — AI/ML Engineering Advanced Internship

## Objective
Build a reusable, production-ready machine learning pipeline that predicts telecom customer churn, using scikit-learn's `Pipeline` and `ColumnTransformer` APIs for preprocessing, `GridSearchCV` for hyperparameter tuning, and `joblib` for exporting the final trained pipeline as a single deployable artifact.

## Dataset
Telco Customer Churn dataset (IBM/Kaggle schema): 20 customer attributes (demographics, account info, services subscribed, billing) plus a binary `Churn` label.

> **Note:** This notebook was built in a network-restricted environment, so a synthetic dataset (`data/telco_churn.csv`, 2,000 rows) was generated that exactly reproduces the real Telco Churn dataset's column names, data types, and realistic churn-driving relationships (contract type, tenure, internet service, charges, tech support, etc.). To use the official dataset instead, just replace `data/telco_churn.csv` with the real Kaggle/IBM file — no code changes are required as long as column names match.

## Methodology / Approach
1. **Preprocessing** — `ColumnTransformer` applies `StandardScaler` to numeric features (`tenure`, `MonthlyCharges`, `TotalCharges`) and `OneHotEncoder` to all categorical features.
2. **Pipeline construction** — preprocessing and the classifier are chained together in a single `Pipeline`, so the exact same transformations are guaranteed at both train and inference time.
3. **Models trained** — Logistic Regression and Random Forest, each wrapped in its own pipeline.
4. **Hyperparameter tuning** — `GridSearchCV` (5-fold cross-validation, scored on F1) tunes:
   - Logistic Regression: `C`, `solver`
   - Random Forest: `n_estimators`, `max_depth`, `min_samples_leaf`
5. **Evaluation** — accuracy, F1-score, and full classification report on a held-out 20% stratified test split; confusion matrix and model comparison chart plotted.
6. **Export** — the best-performing pipeline (preprocessing + model together) is exported with `joblib` to `model/churn_pipeline.joblib` for reuse in production/inference.

## Key Results / Observations
| Model | CV Best F1 | Test Accuracy | Test F1 |
|---|---|---|---|
| **Logistic Regression (best)** | 0.594 | **73.75%** | **0.568** |
| Random Forest | 0.553 | 71.00% | 0.509 |

- Logistic Regression was selected as the final pipeline based on the higher test F1-score.
- Because churn is the minority class (~33% of customers), F1-score was prioritized over raw accuracy for model selection.
- Churn is most strongly associated with: month-to-month contracts, shorter tenure, fiber-optic internet service, higher monthly charges, and the absence of tech support / online security add-ons.
- Wrapping preprocessing and the model together in one `Pipeline` object means the exported `.joblib` file can be handed raw, unprocessed customer records at inference time — no separate preprocessing step is needed downstream.

## Repository Structure
```
├── Task2_Customer_Churn_Pipeline.ipynb   # Main notebook (problem statement, EDA, pipeline, tuning, evaluation, export)
├── data/
│   └── telco_churn.csv                   # Dataset used
├── model/
│   └── churn_pipeline.joblib             # Exported production-ready pipeline
├── images/
│   ├── confusion_matrix.png
│   └── model_comparison.png
└── README.md
```

## How to Reproduce
```bash
pip install pandas numpy scikit-learn joblib matplotlib
jupyter notebook Task2_Customer_Churn_Pipeline.ipynb
```

## Loading the Exported Pipeline
```python
import joblib
pipeline = joblib.load("model/churn_pipeline.joblib")
predictions = pipeline.predict(new_customers_df)  # raw dataframe, same columns as training data
```

## Skills Demonstrated
- ML pipeline construction (`Pipeline`, `ColumnTransformer`)
- Hyperparameter tuning with `GridSearchCV`
- Model export and reusability (`joblib`)
- Production-readiness practices
