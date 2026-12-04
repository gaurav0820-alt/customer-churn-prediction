# 📉 Customer Churn Prediction

Predict which telecom customers are about to cancel, so a retention team can reach them first.

**Problem.** Winning a new customer costs far more than keeping an existing one. This project flags at-risk customers and explains *why* they are at risk.

**Data.** [IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d): 7,043 customers, 20 features (contract, tenure, services, billing), 26.5% churn rate. The script downloads it automatically.

## Approach
1. **Cleaning:** fixed blank `TotalCharges` for new customers, encoded the target.
2. **Feature engineering:** average charge per month, number of subscribed services, tenure bands.
3. **Modeling:** compared Logistic Regression, Random Forest and Gradient Boosting with 5-fold stratified cross-validation (ROC-AUC), using class weighting for the imbalanced target.
4. **Threshold tuning:** picked the decision threshold that maximises F1 on out-of-fold training predictions, so the test set stays untouched.
5. **Business view:** measured how many churners a "call the riskiest 20%" campaign would reach.

## Results (held-out test set, 1,409 customers)
| Metric | Value |
|---|---|
| ROC-AUC | **0.842** |
| Recall on churners | **71%** |
| Precision on churners | 56% |
| Churners reached by contacting the top 20% riskiest | **49%** (2.5× better than random) |

All three models scored within 0.001 CV ROC-AUC of each other, so the simplest and most explainable one (Logistic Regression) was kept.

**Top churn drivers:** short tenure, month-to-month contracts, fiber-optic internet, and no long-term contract.

![ROC and confusion matrix](outputs/roc_confusion.png)
![Feature importance](outputs/feature_importance.png)

## Run it
```bash
pip install -r requirements.txt
python src/train.py          # trains, evaluates, saves model + charts to outputs/
streamlit run app.py         # interactive churn-risk scorer
```

## Project structure
```
src/train.py      data loading, feature engineering, model comparison, evaluation
app.py            Streamlit demo app
outputs/          metrics.json and charts
```

**Tech:** Python, pandas, scikit-learn, matplotlib, Streamlit
