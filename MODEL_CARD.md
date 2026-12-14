# Model Card – Telecom Customer Churn Prediction

## 1. What the Model Does

This project builds a machine learning model to predict whether a telecom customer is likely to leave the service (churn). It compares different classification algorithms and helps identify customers who may need retention support.

The model is designed to support customer retention teams by identifying potential churn risks. It is intended for educational and decision-support purposes, not for making automatic decisions about customers.

## 2. Dataset and Features

The project uses a telecom customer dataset containing **600 cleaned records and 13 columns**.

- **Target variable:** `churned`
- **Input features:** Tenure, monthly fee, average internet speed, outages, support calls, late payments, plan and payment mode.
- **Excluded columns:** Customer ID, area and area type are not used as model input features.

The dataset was cleaned by handling missing values, correcting data types, removing invalid records and duplicate customer records.

## 3. Models and Evaluation Results

Four classification models were evaluated using a stratified train-test split. The test set contains 150 records.

| Model                        | Accuracy | Precision | Recall | F1-score |
| ---------------------------- | -------: | --------: | -----: | -------: |
| Baseline                     |    0.733 |     0.000 |  0.000 |    0.000 |
| Logistic Regression          |    0.800 |     0.750 |  0.375 |    0.500 |
| Balanced Logistic Regression |    0.680 |     0.429 |  0.600 |    0.500 |
| Decision Tree                |    0.747 |     0.571 |  0.200 |    0.296 |

### Selected Model: Balanced Logistic Regression

Balanced Logistic Regression was selected because it achieved a recall of **0.600**, identifying 24 out of 40 actual churn cases in the test set.

Although regular Logistic Regression achieved higher accuracy (0.800) and precision (0.750), its recall was only 0.375, identifying 15 out of 40 churn cases.

Balanced Logistic Regression identifies more potential churners, which can be useful for customer retention activities. However, its lower precision (0.429) means that more non-churning customers may also be incorrectly flagged.

Both Logistic Regression models achieved an F1-score of 0.500, so the selection prioritizes churn detection rather than overall accuracy.

## 4. Fairness Check

The group report compares model performance for Rural and Urban customers.

| Customer Group | Actual Churn Rate | Predicted Churn Rate | Recall |
| -------------- | ----------------: | -------------------: | -----: |
| Rural          |             26.5% |                36.8% |  0.500 |
| Urban          |             26.8% |                37.8% |  0.682 |

The actual churn rates are similar across the two groups, but the model has higher recall for Urban customers than Rural customers.

This difference indicates that the model does not identify churners equally well across both groups. Therefore, group-level performance should be monitored, and further evaluation is required before real-world deployment.

## 5. Data Leakage

The feature `final_bill_raised` was excluded from the main model because it may contain information closely related to the churn outcome.

When this feature was included in the leakage experiment, the model achieved unrealistically high performance. This suggests that it could reveal information about the target rather than provide a genuine prediction using information available beforehand.

Therefore, `final_bill_raised` is not used as an input feature in the main prediction model.

## 6. Limitations and Safe Use

- The model predictions are estimates and may not always be correct.
- The dataset may not represent all telecom customers or future customer behaviour.
- Class imbalance can affect model performance, especially recall and precision.
- Performance may differ across customer groups.
- The model should support human decision-making rather than replace it.

The model must not be used to automatically deny services, penalize customers or make decisions based only on predicted churn. Any retention action should involve human review.

## 7. Future Improvements

- Evaluate the model using larger and more recent customer datasets.
- Tune the classification threshold based on business requirements.
- Monitor model performance and fairness across customer groups.
- Explore additional models and validation techniques to improve generalization.
