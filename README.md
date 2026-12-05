# Maji_ndogo_data_science_and_ML

A full end-to-end data science and machine learning portfolio set in **Maji Ndogo**, structured around core learning modules covering supervised regression and classification, model selection and applied ML, unsupervised learning, and recommendation systems[cite: 8].

## Overview

This repository organizes applied Python modules across four progressive tracks:

- **Supervised Learning 1:** Foundational regression, regularization, diagnostic testing, decision trees, ensembles, logistic regression, class imbalance handling, and decision-threshold tuning[cite: 8].
- **Supervised Learning 2:** Kernel methods (`SVC`), neural networks (`Keras`), multi-model cross-validation, custom scoring functions, image classification, and geospatial mapping[cite: 8].
- **Unsupervised Learning:** Dimensionality reduction (`PCA`, `t-SNE`), soft clustering (`GMM`), anomaly detection (`Isolation Forest`), and model-order selection (`BIC`, silhouette scores)[cite: 8].
- **Recommendation Systems:** Content-based filtering (`TF-IDF`), user-based collaborative filtering (mean-centered cosine similarity), `RMSE` evaluation, and cold-start comparisons[cite: 8].

## Repository Structure

| Path | Role |
|------|------|
| `Predicting_Crop_Yield_in_Maji_Ndogo_A_Simple_Linear_Regression_Baseline.py` | Supervised Learning 1 module (simple linear regression & evaluation metrics)[cite: 8] |
| `Multiple_Linear_Regression.py` | Supervised Learning 1 module (multivariate regression & statistical diagnostics)[cite: 8] |
| `Forecasting_Maji_Ndogo_s_Energy_Shortfall_with_Regularized_Regression.py` | Supervised Learning 1 module (feature pruning, scaling, Ridge/LASSO, model persistence)[cite: 8] |
| `Classifying_Countries_by_Population_Size_with_Decision_Trees_A_Bias-Variance_Study.py` | Supervised Learning 1 module (decision tree classification & bias-variance depth study)[cite: 8] |
| `Random_Forests_and_Logistic_Regression_Model_Stability_and_the_Precision-Recall_Trad.py` | Supervised Learning 1 module (multi-seed stability, logistic regression & threshold tuning)[cite: 8] |
| `Crop_Classification_for_Maji_Ndogo_Multiclass_Models__Class_Imbalance_and_Per-C.py` | Supervised Learning 1 module (multiclass classification, upsampling & per-class metrics)[cite: 8] |
| `Digitizing_Paper_Records_Handwritten_Digit_Recognition_with_Random_Forests.py` | Supervised Learning 2 module (Random Forest image classification on digit records)[cite: 8] |
| `Maji_ndogo_brew_quality_svm.py` | Supervised Learning 2 module (`SVC`, custom log-loss scoring & hyperparameter grid search)[cite: 8] |
| `Maji_ndogo_crop_recommendation.py` | Supervised Learning 2 module (multi-algorithm benchmark with 5-fold stratified cross-validation)[cite: 8] |
| `maji-ndogo-unsupervised-landscape.py` | Unsupervised Learning module (`PCA`, `t-SNE` & `Isolation Forest` anomaly detection)[cite: 8] |
| `maji-ndogo-gmm-zones.py` | Unsupervised Learning module (`GMM` soft clustering, `BIC`/silhouette & `GeoPandas` mapping)[cite: 8] |
| `shamba-ndogo-recommender.py` | Recommendation Systems module (`TF-IDF`, mean-centered cosine similarity & cold-start analysis)[cite: 8] |

## Modules

### 1. Supervised Learning 1

| Module | Techniques |
|--------|------------|
| [`Predicting_Crop_Yield_in_Maji_Ndogo_A_Simple_Linear_Regression_Baseline.py`](./Predicting_Crop_Yield_in_Maji_Ndogo_A_Simple_Linear_Regression_Baseline.py) | Simple linear regression, Pearson correlation, train/test split, R², MAE, RMSE, residual analysis |
| [`Multiple_Linear_Regression.py`](./Multiple_Linear_Regression.py) | Multiple linear regression, Variance Inflation Factor (multicollinearity), Durbin-Watson test, homoscedasticity check |
| [`Forecasting_Maji_Ndogo_s_Energy_Shortfall_with_Regularized_Regression.py`](./Forecasting_Maji_Ndogo_s_Energy_Shortfall_with_Regularized_Regression.py) | Correlation-based feature pruning, StandardScaler, Ridge (L2), LASSO (L1), pickle persistence, test-set predictions scored on RMSE |
| [`Classifying_Countries_by_Population_Size_with_Decision_Trees_A_Bias-Variance_Study.py`](./Classifying_Countries_by_Population_Size_with_Decision_Trees_A_Bias-Variance_Study.py) | `DecisionTreeClassifier`, tree visualization, precision/recall/F1, bias-variance sweep over `max_depth`, pruning validation |
| [`Random_Forests_and_Logistic_Regression_Model_Stability_and_the_Precision-Recall_Trad.py`](./Random_Forests_and_Logistic_Regression_Model_Stability_and_the_Precision-Recall_Trad.py) | Random Forest, feature importance, stability across 30 random seeds, logistic regression, decision-threshold tuning for the precision-recall trade-off |
| [`Crop_Classification_for_Maji_Ndogo_Multiclass_Models__Class_Imbalance_and_Per-C.py`](./Crop_Classification_for_Maji_Ndogo_Multiclass_Models__Class_Imbalance_and_Per-C.py) | Multiclass logistic regression, confusion matrix, class-imbalance upsampling, logistic regression vs Random Forest, per-crop confidence report[cite: 8] |

### 2. Supervised Learning 2

| Module | Techniques |
|--------|------------|
| [`Digitizing_Paper_Records_Handwritten_Digit_Recognition_with_Random_Forests.py`](./Digitizing_Paper_Records_Handwritten_Digit_Recognition_with_Random_Forests.py) | Random Forest image classifier on 35,000 digit images, accuracy, classification report |
| [`Maji_ndogo_brew_quality_svm.py`](./Maji_ndogo_brew_quality_svm.py) | `SVC`, custom log-loss scorer, `GridSearchCV` over `C` and `gamma` |
| [`Maji_ndogo_crop_recommendation.py`](./Maji_ndogo_crop_recommendation.py) | Data cleaning and encoding, Keras neural network, SVM, KNN, AdaBoost, Random Forest and logistic regression compared with 5-fold stratified cross-validation[cite: 8] |

### 3. Unsupervised Learning

| Module | Techniques |
|--------|------------|
| [`maji-ndogo-unsupervised-landscape.py`](./maji-ndogo-unsupervised-landscape.py) | PCA (cumulative explained variance), t-SNE, Isolation Forest |
| [`maji-ndogo-gmm-zones.py`](./maji-ndogo-gmm-zones.py) | Gaussian Mixture Models, soft cluster membership, BIC and silhouette, GeoPandas maps (`EPSG:4326`), boundary-field inspection shortlist[cite: 8] |

### 4. Recommendation Systems

| Module | Techniques |
|--------|------------|
| [`shamba-ndogo-recommender.py`](./shamba-ndogo-recommender.py) | TF-IDF content-based filtering, user-based collaborative filtering with mean-centered cosine similarity, RMSE evaluation, cold-start comparison[cite: 8] |

## Skills Demonstrated

- **Supervised Learning 1:** Simple and multiple linear regression, Ridge and LASSO regularization, VIF and Durbin-Watson diagnostics, residual analysis, model persistence, decision trees, Random Forests, logistic regression, class-imbalance handling, and precision-recall threshold tuning.
- **Supervised Learning 2:** Support vector classification (`SVC`), custom log-loss scoring, `GridSearchCV`, `Keras` neural networks, 5-fold stratified cross-validation, multi-model benchmarking, handwritten digit recognition, and `EPSG:4326` geospatial mapping.
- **Unsupervised Learning:** Dimensionality reduction (`PCA`, `t-SNE`), soft probabilistic clustering (`GMM`), anomaly detection (`Isolation Forest`), and model-order selection (`BIC`, silhouette metrics).
- **Recommendation Systems:** Content-based filtering (`TF-IDF`), user-based collaborative filtering with mean-centered cosine similarity, `RMSE` evaluation, and cold-start comparisons[cite: 8].

## Tech Stack

`Python` · `pandas` · `NumPy` · `scikit-learn` · `TensorFlow/Keras` · `statsmodels` · `SciPy` · `GeoPandas` · `matplotlib` · `seaborn` · `SQLite` · `marimo`[cite: 8]

## Setup & Installation

1. Clone or download this repository into your working directory.
2. Install the required Python packages:

```bash
pip install marimo pandas numpy scikit-learn matplotlib seaborn statsmodels scipy geopandas tensorflow
```[cite: 8]

## Running the Modules

Each module is authored as a [marimo](https://marimo.io) interactive Python script (`.py`)[cite: 8]. Launch any module in edit mode from your terminal:

```bash
marimo edit <module>.py