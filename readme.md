# 📉 Telecom Customer Churn Prediction

![Python](https://img.shields.io/badge/Python-3.8+-3776AB?logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3+-F7931E?logo=scikit-learn&logoColor=white)
![CV ROC-AUC](https://img.shields.io/badge/CV%20ROC--AUC-0.8465-2ea44f)
![Test ROC-AUC](https://img.shields.io/badge/Test%20ROC--AUC-0.8421-2ea44f)
![Recall](https://img.shields.io/badge/Churn%20Recall-79%25-blue)

Leak-free Scikit-learn pipeline predicting customer churn probability on the [IBM Telco Customer Churn dataset](https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv) (`7,043` rows, `~26.5%` churn).

## 🏗️ Pipeline

```text
Raw CSV ─▶ Clean & Impute ─▶ Stratified 80/20 Split ─▶ ColumnTransformer ─▶ GridSearchCV (5-Fold) ─▶ Risk Tiers
            (tenure=0→0.0)     (preserve churn %)       (Scale / One-Hot)     (ROC-AUC, balanced)      (🟢🟡🔴)
```

## ⚙️ Approach

* **Cleaning:** Coerced `TotalCharges` to numeric and imputed `tenure == 0` blanks with `0.0` to retain new customers.
* **Validation:** Stratified 80/20 split with 5-fold `StratifiedKFold` CV; `ColumnTransformer` (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) fit strictly on training folds to prevent leakage.
* **Modeling:** Benchmarked `DummyClassifier`, `LogisticRegression`, and `RandomForestClassifier` with `class_weight="balanced"` and `GridSearchCV` optimizing ROC-AUC.
* **Risk Tiering:** Ranked churn probabilities into actionable buckets: 🟢 **Low** (`< 0.40`) · 🟡 **Medium** (`0.40–0.70`) · 🔴 **High** (`≥ 0.70`).

## 📊 Results

**Test Set (`n = 1,409`, threshold = `0.50`)**

| Model | CV ROC-AUC | Test ROC-AUC | PR-AUC | Recall (Churn) | Precision (Churn) | F1 (Churn) | Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dummy Baseline | 0.5000 | — | — | — | — | 0.00 | — |
| Logistic Regression *(Tuned)* | 0.8462 | 0.8407 | 0.6271 | 0.78 | 0.50 | 0.61 | 0.7381 |
| **🏆 Random Forest *(Tuned)*** | **0.8465** | **0.8421** | **0.6510** | **0.79** | **0.51** | **0.62** | **0.7438** |

> **Best Params:** `LR` (`C=10.0, solver="lbfgs"`) · `RF` (`max_depth=6, min_samples_leaf=2, n_estimators=200` — cured default RF overfitting from `0.8228` → `0.8465` CV ROC-AUC).

## 💡 Key Insights

* **Month-to-month contracts** are the strongest churn driver; incentivizing early migration to annual plans (months 3–6) targets the highest-risk cohort.
* **High monthly charges and fiber optic plans** elevate churn risk, pointing to pricing or service-quality retention opportunities.

## 🚀 Quickstart

```bash
git clone https://github.com/bharatyadav6622-arch/Customer-Churn-Prediction.git
cd Customer-Churn-Prediction
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
jupyter notebook Customer_Churn_Prediction.ipynb
```

## 👤 Author

**Bharat Yadav** — B.Tech in AI & Data Science (2026) · [LinkedIn](https://www.linkedin.com/in/bharat-yadav02) · bharatyadav6622@gmail.com
