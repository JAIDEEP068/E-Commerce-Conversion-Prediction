# E-Commerce Conversion Prediction

A self-driven machine learning project that predicts whether a website visitor converts (makes a purchase), using anonymised demographic and on-site behavioural data. Framed as a binary classification problem and evaluated on F1 score.

**Final model:** XGBoost (tuned) | **OOF CV F1:** 0.5696 | **Held-out Test F1:** 0.5495

---

## Overview

Online retailers capture detailed behavioural and demographic signals for every visitor, but only a small fraction convert. Predicting conversion likelihood at the session level helps prioritise retargeting, tailor on-site offers, and allocate marketing spend more efficiently.

This project builds an end-to-end pipeline — EDA, preprocessing, feature engineering, model comparison, and threshold-tuned final prediction — to solve that problem.

> This project originated as an independent submission to a timed data-science mini-hackathon (AI-coding tools prohibited by the rules), and is restated here in generic terms as a standalone personal project. All code and analysis are self-authored.

## Dataset

Anonymised user-level session data, split into train / public-test / private-test sets.

| Feature | Description |
|---|---|
| User_ID | Unique record identifier |
| Age | Age of the user |
| Income | Estimated annual income |
| City_Tier | City classification (categorical) |
| Device_Type | Device category (mobile / desktop / tablet) |
| Traffic_Source | Acquisition channel (organic, paid, social, etc.) |
| Pages_Viewed | Number of pages viewed in the session |
| Products_Viewed | Number of products viewed |
| Time_On_Site | Session duration |
| Previous_Purchases | Count of historical purchases |
| Discount_Seen | Whether a discount was shown (binary) |
| Browser_Version | Browser version identifier |
| Campaign_Code | Marketing campaign identifier |
| **Converted** | Target — 1 if the user converted, else 0 |

**Metric:** F1 score (chosen for robustness to class imbalance).

## Approach

**1. EDA** — shape/dtypes/nulls/duplicates check, class balance, distribution plots, conversion rate by category, correlation heatmap, missingness-vs-target check.

**2. Preprocessing**
- Median imputation for `Age`, `Income`, `Time_On_Site`
- `Browser_Version` / `Campaign_Code` cast to string (treated as categorical)
- One-hot encoding for low-cardinality categoricals (`City_Tier`, `Device_Type`, `Traffic_Source`)
- Label encoding for higher-cardinality identifiers (fit across all splits to avoid unseen-category errors)
- Column re-alignment across train/public/private test sets

**3. Feature engineering**
- `Products_to_Pages_Ratio`, `Discount_x_Products`, `Log_Previous_Purchases`
- `High_Engagement`, `Discount_Engaged`, `Products_Per_Time`
- Weak/uninformative features (near-identical class means, ~zero importance) dropped before final tuning: `Age`, `Browser_Version`, `Campaign_Code`, one-hot `City_Tier` columns, `Log_Previous_Purchases`, `Device_Type_Tablet`, three `Traffic_Source` dummies

**4. Modelling** — compared Logistic Regression, Random Forest, Gradient Boosting, and XGBoost (each with class-imbalance handling); XGBoost performed best and was carried forward.

**5. Tuning** — grid search (5-fold CV, F1-scored) over `n_estimators`, `max_depth`, `learning_rate`, `subsample`; decision threshold (0.45) selected via 5-fold out-of-fold (OOF) cross-validation rather than a single split, to avoid overfitting the threshold.

## Final Model

| Parameter | Value |
|---|---|
| Algorithm | XGBoost Classifier |
| learning_rate | 0.05 |
| max_depth | 3 |
| n_estimators | 100 |
| subsample | 0.8 |
| Class imbalance handling | `scale_pos_weight` (neg/pos ratio) |
| Decision threshold | 0.45 (OOF-tuned) |

## Results

| Evaluation Set | F1 Score |
|---|---|
| 5-fold OOF cross-validation (train) | 0.5696 |
| Held-out / public test set | 0.5495 |

The small gap between CV and test F1 suggests the model generalised well without significant overfitting. Feature importance consistently pointed to engagement signals (`Products_Viewed`, `Pages_Viewed`, `Time_On_Site`, and the engineered engagement features) as the strongest drivers, while static demographic fields contributed little.

## Tech Stack

`Python` · `pandas` · `NumPy` · `scikit-learn` · `XGBoost` · `seaborn` / `matplotlib`

## Repository Contents

```
.
├── ecommerce-conversion-prediction-xgboost.ipynb   # Full pipeline: EDA → preprocessing → modelling → submission
├── E-Commerce_Conversion_Prediction_Project_Report.pdf  # One-page methodology report
└── README.md
```

## Possible Extensions

- Stack/blend the four trained models instead of picking a single best performer
- Use SHAP values for more rigorous feature attribution
- Target-encode `Browser_Version` / `Campaign_Code` instead of label encoding
- Calibrate predicted probabilities (e.g. isotonic regression) before threshold selection

---

*Built independently as a complete, reproducible ML workflow for tabular binary classification under class imbalance.*
