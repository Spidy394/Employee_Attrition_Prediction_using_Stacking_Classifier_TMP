# Project Title

**Employee Attrition Prediction using Stacking Classifier**

# Brief Problem Statement

Employee turnover drives recruiting, onboarding, and productivity costs alongside lost institutional knowledge. This project builds a **supervised binary classification** pipeline to predict `Attrition = Yes` (left) vs. `No` (stayed) on the IBM HR Analytics dataset (`HR_Employee_Attrition.csv`, 1,470 x 35), benchmarking seven individual classifiers and then combining four diverse base learners in a **`StackingClassifier`** with a Logistic Regression meta-learner.

A shared scikit-learn preprocessing pipeline (median imputation + standardization for numerics, most-frequent imputation + one-hot encoding for categoricals) is fitted inside each model pipeline on training data only. Because only **16.12%** of employees left, evaluation reports Precision, Recall, F1 for the minority `Yes` class and ROC-AUC alongside Accuracy and confusion matrices.

> **Responsible AI note:** predictions are decision-support signals for human-reviewed, supportive retention planning, not automated employment decisions. Protected/sensitive attributes must not be used for discriminatory treatment.

# Summary of Findings

- Dataset: **1,470 rows x 35 columns** (26 `int64`, 9 `str`), **0 missing values**; target **1,233 `No` (83.88%)** vs. **237 `Yes` (16.12%)**.
- Three constant columns dropped (`EmployeeCount`, `Over18`, `StandardHours`) -> (1470, 32). Target encoded `Yes`=1, `No`=0. **Identifier `EmployeeNumber` is retained** among 24 numeric features (a documented caveat).
- Stratified 80:20 split -> **1,176 train / 294 test** (47 `Yes`, 247 `No`).
- Seven base models benchmarked: **SVC** led minority F1 (**0.5185**) and ROC-AUC (**0.8050**); **Gradient Boosting** led Accuracy (**0.8571**).
- **Stacking (RF + GB + SVC + LR -> LR meta, `stack_method='predict_proba'`, 5-fold internal CV)** achieved the best overall test **Accuracy 0.8776** and **ROC-AUC 0.8169**, with **F1 (Yes) 0.4706** (Precision 0.76, Recall 0.34).
- Classification report: class 0 precision 0.89 / recall 0.98 / F1 0.93 (support 247); class 1 precision 0.76 / recall 0.34 / F1 0.47 (support 47). Roughly **16 of 47 leavers caught** (about **31 false negatives** implied by recall 0.34 at the default 0.50 threshold).
- 5-fold stratified CV ROC-AUC: **0.8363 ± 0.0226** (scores 0.8335, 0.8287, 0.8652, 0.8545, 0.7998) - **computed on the full `X, y` (including test rows)**, so it is a stability check rather than a strictly held-out estimate.
- Top printed numeric correlations with binary attrition: `DistanceFromHome` +0.0779, `NumCompaniesWorked` +0.0435, `MonthlyRate` +0.0152, `PerformanceRating` +0.0029; most negative printed: `EnvironmentSatisfaction` -0.1034, `WorkLifeBalance` -0.0639, `TrainingTimesLastYear` -0.0595, `DailyRate` -0.0567.
- Saved visualizations: attrition count/pie, numeric correlation bar chart, base-model comparison bar chart, stacking confusion matrix, ROC curve, and top-20 standalone-RF feature importances (plot only, no printed values).

# Detailed Model Findings

## Dataset Profile

| Item | Value |
| --- | --- |
| Data file | `HR_Employee_Attrition.csv` |
| Raw shape | 1,470 rows x 35 columns (26 `int64`, 9 `str`) |
| Missing values | 0 |
| Target | `Attrition`: No 1,233 (83.88%), Yes 237 (16.12%) |
| Dropped constant columns | `EmployeeCount`, `Over18`, `StandardHours` -> (1470, 32) |
| Modeling features | 31 (24 numeric including `EmployeeNumber`, 7 one-hot categorical) |
| Train / test split | 1,176 (1176, 31) / 294 (294, 31), stratified 80:20, `random_state=42` |

## EDA Highlights (saved outputs)

- Attrition is imbalanced ~5.2:1 (`No` 1,233 vs. `Yes` 237), visualized with a countplot and pie chart.
- Numeric correlations printed for the top 15 (descending): `DistanceFromHome` +0.0779, `NumCompaniesWorked` +0.0435, `MonthlyRate` +0.0152, `PerformanceRating` +0.0029, `HourlyRate` -0.0068, `EmployeeNumber` -0.0106, `PercentSalaryHike` -0.0135, `Education` -0.0314, `YearsSinceLastPromotion` -0.0330, `RelationshipSatisfaction` -0.0459, `DailyRate` -0.0567, `TrainingTimesLastYear` -0.0595, `WorkLifeBalance` -0.0639, `EnvironmentSatisfaction` -0.1034 (plus `Attrition` = 1.0000). These are linear associations, not causal effects; `EmployeeNumber` is an identifier with no meaningful predictive role.

## Preprocessing

| Transformer | Pipeline |
| --- | --- |
| Numeric (24 cols) | `SimpleImputer(strategy='median')` + `StandardScaler` |
| Categorical (7 cols) | `SimpleImputer(strategy='most_frequent')` + `OneHotEncoder(handle_unknown='ignore')` |
| Combiner | `ColumnTransformer` inside `Pipeline(preprocessor, classifier)` |
| Leakage control | Fitted on training data inside each pipeline; stacking internal 5-fold CV builds meta-features from training data |

## Base-Model Benchmark (test set, n=294; 47 `Yes`)

| Model | Accuracy | F1 (Yes) | ROC-AUC |
| --- | ---: | ---: | ---: |
| Gradient Boosting | **0.8571** | 0.3226 | 0.7965 |
| Random Forest | 0.8435 | 0.4103 | 0.7874 |
| KNN | 0.8299 | 0.1379 | 0.6257 |
| SVC | 0.8231 | **0.5185** | **0.8050** |
| Decision Tree | 0.7959 | 0.3617 | 0.6201 |
| Logistic Regression | 0.7449 | 0.4444 | 0.7978 |
| Naive Bayes | 0.6463 | 0.3735 | 0.7025 |

Settings: Logistic Regression, Decision Tree, Random Forest (200), SVC (`probability=True`), and Gradient Boosting use `class_weight='balanced'` where supported (Gradient Boosting does not); KNN and GaussianNB use defaults.

## Stacking Ensemble and Evaluation

| Component | Configuration |
| --- | --- |
| Base estimators | Random Forest (200, balanced), Gradient Boosting, SVC (`probability=True`, balanced), Logistic Regression (`max_iter=1000`, balanced) |
| Meta-learner | `LogisticRegression(max_iter=1000)` |
| Stacking setup | `cv=5`, `stack_method='predict_proba'`, `passthrough=False`, `n_jobs=-1` |
| Test Accuracy | 0.8776 |
| Test F1 (Yes) | 0.4706 |
| Test ROC-AUC | 0.8169 |
| 5-fold CV ROC-AUC | 0.8363 ± 0.0226 (full `X, y`; see Validation Note) |

| Class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| 0 (No / Stay) | 0.89 | 0.98 | 0.93 | 247 |
| 1 (Yes / Leave) | 0.76 | 0.34 | 0.47 | 47 |
| Overall Accuracy | | | 0.88 | 294 |

Stacking improves Accuracy over Gradient Boosting (0.8571 -> 0.8776) and ROC-AUC over SVC (0.8050 -> 0.8169), but its F1 (0.4706) is below SVC's 0.5185 because of low minority recall (0.34, about 16 of 47 leavers caught). If minimizing missed departures matters more than precision, SVC or threshold tuning is preferable.

## Feature Importance and Model Artifact

A standalone Random Forest (same preprocessor, 200 trees, balanced) produces a **top-20 encoded feature-importance bar chart**; no numeric importance table is saved. The notebook writes `stacking_attrition_model.pkl` via `joblib.dump` (`Model saved` output); that artifact is created only when the notebook is run and is not bundled here.

## Validation Note

All quoted numbers come from the saved notebook outputs. Caveats:
- **CV uses the full dataset:** `cross_val_score(stack_pipe, X, y, cv=cv, scoring='roc_auc')` includes test rows, so 0.8363 ± 0.0226 is not a clean held-out CV estimate; rerun on `X_train, y_train`.
- **Identifier included:** `EmployeeNumber` remains in the numeric feature list; drop it and retrain.
- **Low recall on `Yes`:** 0.34 at the default 0.50 threshold; no threshold tuning or probability calibration was performed.
- **No repeated CV or confidence intervals**; no fairness/bias or subgroup audits.
- **Runtime artifact:** model pickle is not committed with the repository.

Next steps: drop `EmployeeNumber`, rerun CV strictly on training data, tune the decision threshold on out-of-fold probabilities, calibrate probabilities, and add explainability (SHAP) plus fairness checks.

# Repository Contents

- `analysis.ipynb` - documented end-to-end notebook (EDA, preprocessing, 7 base models, stacking ensemble, evaluation, CV, RF feature importance, model export) with saved outputs.
- `HR_Employee_Attrition.csv` - IBM HR attrition dataset (1,470 rows x 35 columns).
- `README.md` - project overview and summary of findings.

## Run

Open `analysis.ipynb` in Jupyter with `HR_Employee_Attrition.csv` in the same directory and run all cells. Requires `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, and `joblib`.

# Conclusion

The stacked ensemble is the best overall discriminator on this split (**Accuracy 0.8776, ROC-AUC 0.8169**), edging out the strongest individual models while keeping high precision on flagged departures (**0.76**). Its conservative recall (**0.34**, ~16/47 leavers caught) means it is not automatically the best operational choice; SVC delivered the strongest single-model minority F1 (**0.5185**). Before any real HR use, remove the identifier column, correct CV to training-only, tune the decision threshold to retention capacity, and audit for bias - treating predictions as human-reviewed decision support only.
