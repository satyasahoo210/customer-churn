# Customer Churn

> A complete machine learning pipeline to predict customer churn using a telecom dataset

### Prerequisites

- [git](https://git-scm.com/install/) (for versioning)
- [uv](https://docs.astral.sh/uv/getting-started/installation/) (to manage python environment)
- libomp (for macos) (Required to install `xgboost` underlying binaries)
  - `brew install libomp`

### Initialization

1. Clone the repo
2. `cd` into the directory.
3. Run `uv sync` to install the dependencies in a separate env

### Start the app

#### 1. To launch jupyter notebook; Run

```bash
  uv run jupyter notebook
```

- then open the `customer-churn.ipynb` file

#### 2. To launch the production app; Run

```bash
  uv run uvicorn main:app
```

### Test the API

> Update the data in the request accordingly

```bash
curl -X 'POST' \
  'http://127.0.0.1:8000/predict' \
  -H 'accept: application_json' \
  -H 'Content-Type: application/json' \
  -d '{
  "tenure": 5,
  "MonthlyCharges": 85.5,
  "total_services": 1,
  "Contract": "Month-to-month",
  "PaymentMethod": "Electronic check",
  "InternetService": "Fiber optic"
}'
```

## Project insights

### Approach

The project follows an end-to-end machine learning lifecycle:

- **Exploratory Data Analysis (EDA)**: Identified key drivers of churn such as contract type, tenure spikes in the first 6 months, and high monthly charges.
- **Feature Engineering**: Created a `total_services` interaction feature to capture "service density" and bucketed tenure to handle non-linear loyalty patterns.
- **Model Selection**: Evaluated Logistic Regression, Random Forest, and XGBoost.
- **Optimization**: Used `RandomizedSearchCV` with a focus on maximizing the F1-score to balance precision and recall given the 26% churn class imbalance.
- **Explainability**: Utilized SHAP to provide transparency into how specific features like "Fiber Optic" service and "Month-to-month" contracts impact individual predictions.
- **Deployment**: Developed a FastAPI endpoint to serve model predictions using a Scikit-Learn pipeline for seamless data preprocessing.

### Assumptions

To ensure model stability and business relevance, the following assumptions were made:

- **Multicollinearity**: `TotalCharges` was excluded from the final feature set due to its high correlation (83%) with `tenure` and `MonthlyCharges`, which could lead to coefficient instability in linear models.
- **Data Consistency**: It is assumed that missing values in `TotalCharges` (for new customers with 0 months tenure) can be safely imputed as 0.
- **Service Impact**: We assumed that all internet-related sub-services (Security, Backup, etc.) contribute equally to "service density" for the `total_services` interaction feature.

### Model Performance

The final model was evaluated on a held-out test set (20%):

- **Best Model**: Random Forest Classifier (Tuned).
- **Key Metric (F1-Score)**: ~0.6371 (achieved by optimizing the classification threshold and using balanced class weights).
- **ROC-AUC**: Indicates strong discriminative power between churners and non-churners.
- **Recall focus**: By setting `class_weight='balanced'`, we prioritized identifying the maximum number of potential churners, which is critical for proactive customer retention strategies.
