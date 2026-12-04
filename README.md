# Ola Driver Attrition Prediction

## Project Overview

This project focuses on analyzing and predicting driver attrition for Ola using machine learning techniques.

Driver attrition can increase recruitment and onboarding costs and disrupt business operations. The objective of this case study is to identify patterns associated with driver churn and build a predictive model that can help prioritize driver retention efforts.

The project follows an end-to-end data science workflow, covering exploratory data analysis, data preprocessing, feature engineering, ensemble modelling, model evaluation, and business recommendations.

## Business Problem

Ola wants to understand which factors are associated with drivers leaving the platform and identify drivers who may be at risk of attrition.

This analysis uses historical driver information, including demographics, income, performance ratings, grade, and total business value, to predict driver churn.

## Dataset Overview

The original dataset contains:
- 19,104 monthly records
- 2,381 unique drivers
- Driver demographics and employment information
- Income and total business value
- Quarterly performance ratings
- Joining and last working dates

The target variable was derived from `LastWorkingDate`:
- `1` — Driver churned
- `0` — Driver remained active

After driver-level aggregation and excluding records after the last working month, the final modelling dataset contained 2,374 drivers.

## Project Workflow

### 1. Exploratory Data Analysis
- Dataset structure and data quality assessment
- Missing value analysis
- Univariate and bivariate analysis
- Churn distribution analysis
- Correlation analysis

### 2. Data Preprocessing
- KNN imputation for missing numerical values
- Handling date columns and missing target-related dates
- Verification of missing values
- Data type correction

### 3. Feature Engineering
- Aggregation of monthly observations into driver-level records
- Creation of the driver-level churn target
- Quarterly rating improvement indicator
- Income improvement indicator
- Statistical summary and correlation analysis

### 4. Encoding and Data Preparation
- One-hot encoding of categorical variables
- Stratified train-test split
- Numerical feature standardization
- Random oversampling exploration for class imbalance

### 5. Ensemble Model Building
Two ensemble learning algorithms were implemented and tuned using RandomizedSearchCV with five-fold cross-validation:

- Random Forest Classifier (Bagging)
- Gradient Boosting Classifier (Boosting)

Hyperparameter tuning was performed using the original, non-oversampled training data to avoid leakage from duplicated observations across cross-validation folds.

### 6. Model Evaluation
Models were evaluated using:
- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix
- ROC curve and ROC-AUC

### 7. Feature Importance and Business Recommendations
- Extracted and ranked feature importance scores from the selected Random Forest model.
- Visualized the top 15 features.
- Translated model findings into actionable driver retention recommendations.
- Discussed limitations and opportunities for future improvements.

## Model Performance

Random Forest was selected as the preferred model based on its held-out test performance.

| Metric | Random Forest | Gradient Boosting |
|---|---:|---:|
| Accuracy | 67.58% | 65.89% |
| Churn Precision | 62.64% | 61.75% |
| Churn Recall | 75.11% | 70.14% |
| Churn F1-score | 68.31% | 65.68% |
| Test ROC-AUC | 0.7287 | 0.7218 |
| CV ROC-AUC | 0.6979 | 0.7062 |

Random Forest achieved a churn recall of 75.11%, identifying 166 out of 221 churned drivers in the test dataset.

## Key Findings

The most influential features in the Random Forest model were:

| Feature | Importance |
|---|---:|
| Quarterly_Rating_Last | 29.69% |
| Total_Business_Value | 17.06% |
| Quarterly_Rating_Increased | 14.48% |
| Income_Last | 8.36% |
| Income_First | 7.03% |
| Grade | 4.95% |
| Age | 3.98% |

The findings suggest that driver performance ratings, business contribution, and income-related attributes contain useful information for predicting driver attrition.

## Business Recommendations

Based on the analysis, Ola could consider:

- Introducing regular performance feedback and coaching for drivers with low or declining ratings.
- Improving trip allocation and earning opportunities for drivers with consistently low business contribution.
- Reviewing compensation structures and introducing targeted incentives.
- Providing transparent career progression and recognition opportunities.
- Using churn predictions to prioritize proactive retention support.

## Limitations and Future Improvements

The current model is a retrospective churn classification model rather than a fully validated early-warning system.

Potential improvements include:

- Building fixed prediction windows to predict churn over the next 30, 60, or 90 days.
- Using time-based validation to evaluate performance on future observations.
- Implementing leakage-safe preprocessing pipelines.
- Collecting driver feedback, trip-level data, working hours, incentive history, and competitor information.
- Applying SHAP or permutation importance for improved model interpretation.
- Optimizing classification thresholds based on business intervention costs.
- Evaluating retention strategies through controlled experiments.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Imbalanced-learn
- Jupyter Notebook / Google Colab

## Repository Structure

```text
ola-driver-attrition-prediction/
│
├── README.md
├── ola_driver_attrition_analysis.ipynb
└── ola_driver.csv
```

## Conclusion

This project demonstrates an end-to-end application of data science and ensemble machine learning to a real-world driver attrition problem.

Random Forest achieved a test ROC-AUC of 0.7287 and churn recall of 75.11%. The analysis identified quarterly performance ratings, total business value, and income-related attributes as important predictive signals.

The resulting insights can help Ola prioritize driver retention initiatives. Further temporal validation, additional operational data, and real-world experimentation are necessary before deploying the model in a production environment.
