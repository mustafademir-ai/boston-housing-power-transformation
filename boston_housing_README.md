# Boston Housing Power Transformation & Regression Comparison

A machine learning study on the **Boston Housing dataset** examining how
**Yeo-Johnson** and **Box-Cox** transformations affect regression model
performance.

## Project Overview

This project includes EDA, distribution and skewness analysis, power
transformations, regression model comparison, 5-Fold Cross-Validation,
and hyperparameter tuning.

Models: - Linear Regression - XGBoost - LightGBM

## Dataset

-   506 observations
-   13 input features
-   Target: `MEDV`
-   No missing values

Features: `CRIM`, `ZN`, `INDUS`, `CHAS`, `NOX`, `RM`, `AGE`, `DIS`,
`RAD`, `TAX`, `PTRATIO`, `B`, `LSTAT`.

## Transformations

### Yeo-Johnson

Yeo-Johnson was applied to the input features. Transformation parameters
were learned only from training data to prevent data leakage.

Examples of skewness improvement:

  Feature     Original   Transformed
  --------- ---------- -------------
  CRIM          5.4653        0.5899
  RM            0.5301       -0.0009
  DIS           0.9516        0.0735
  RAD           1.0603        0.0594
  TAX           0.7124        0.0744
  LSTAT         0.9337       -0.0143

### Box-Cox

Box-Cox was applied to the positive `MEDV` target.

Optimal lambda: **0.21748**

Predictions were converted back to the original MEDV scale using Inverse
Box-Cox.

## Linear Regression

  Model                                    MAE         RMSE           R²
  ------------------------------- ------------ ------------ ------------
  Original Linear Regression            3.1891       4.9286       0.6688
  Transformed Linear Regression     **2.6707**   **4.2824**   **0.7499**

Transformation clearly improved Linear Regression.

## XGBoost and LightGBM Test Results

  Model      Data                   MAE         RMSE           R²
  ---------- ------------- ------------ ------------ ------------
  LightGBM   Transformed     **1.8578**   **2.6129**   **0.9069**
  XGBoost    Original            1.9618       2.8001       0.8931
  XGBoost    Transformed         2.0222       2.8367       0.8903
  LightGBM   Original            2.0025       2.8877       0.8863

The best result on the held-out test split was **Transformed LightGBM
(R² = 0.9069)**.

## 5-Fold Cross-Validation

  Model      Data              Mean MAE   Mean RMSE      Mean R²       Std R²
  ---------- ------------- ------------ ----------- ------------ ------------
  XGBoost    Transformed         2.1432      3.1113   **0.8811**       0.0369
  XGBoost    Original        **2.1124**      3.1504       0.8804   **0.0172**
  LightGBM   Transformed         2.1406      3.2166       0.8695       0.0472
  LightGBM   Original            2.1918      3.2854       0.8650       0.0441

Transformed XGBoost achieved the highest mean CV R², although its
advantage over Original XGBoost was very small.

## Hyperparameter Tuning

RandomizedSearchCV was applied to Transformed XGBoost using 50 parameter
combinations and 5-fold CV, for 250 total fits.

Best parameters:

-   `subsample`: 0.6
-   `reg_lambda`: 2.0
-   `reg_alpha`: 0.1
-   `n_estimators`: 1000
-   `min_child_weight`: 1
-   `max_depth`: 4
-   `learning_rate`: 0.01
-   `gamma`: 0.01
-   `colsample_bytree`: 1.0

Best CV R² during tuning: **0.8581**

Final tuned test results:

  Metric      Score
  -------- --------
  MAE        1.9709
  RMSE       2.8676
  R²         0.8879

Tuning did not improve the held-out test performance compared with the
default transformed XGBoost.

## Key Findings

-   Yeo-Johnson substantially reduced skewness for several features.
-   Box-Cox was successfully applied to the positive target variable.
-   Linear Regression benefited strongly from transformation.
-   Transformed LightGBM achieved the best single test-set result: **R²
    = 0.9069**.
-   Transformed XGBoost achieved the highest 5-Fold CV mean R²:
    **0.8811**.
-   Transformation does not improve every model equally.
-   Hyperparameter tuning does not guarantee better performance.
-   Cross-Validation gives a more robust view of model generalization
    than one train-test split.

## Technologies

Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, SciPy,
XGBoost, LightGBM.
