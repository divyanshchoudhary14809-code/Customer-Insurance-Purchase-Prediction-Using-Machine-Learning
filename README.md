# Customer Insurance Purchase Prediction Using Machine Learning

A machine learning case study that compares five classification algorithms to estimate whether a customer is likely to respond with a purchase, using **Age** and **Estimated Salary**. The repository includes the project analysis notebook, dataset, project report, presentation, and an interactive Streamlit dashboard.

> **Dataset limitation:** The supplied CSV is named Social_Network_Ads.csv and contains only Age, EstimatedSalary, and Purchased. It does not identify an insurance product or insurer. The project retains the insurance-purchase case-study framing used in its report, but the dataset itself supports a general purchase-response classification task. Results are illustrative and are not validated insurance underwriting or actuarial predictions.

## Dashboard features

- Dataset overview, purchase-response distribution, and age/salary visualisation.
- Comparison of Logistic Regression, K-Nearest Neighbors, Support Vector Machine, Decision Tree, and Random Forest.
- Stratified cross-validation on the training data and a separate holdout test evaluation.
- Confusion matrix and class-level precision, recall, and F1-score for the selected model.
- Interactive customer prediction using values within the observed dataset range.
- Cleaned-data preview and CSV download.

## Dashboard methodology

1. Load and validate Social_Network_Ads.csv.
2. Remove exact duplicate rows. The supplied dataset contains 400 rows before duplicate removal and 367 unique rows afterward.
3. Use Age and EstimatedSalary as input features and Purchased as the binary target (0 = not purchased, 1 = purchased).
4. Split the data into stratified training and test partitions (80% / 20%).
5. Compare five classifiers using stratified cross-validation on the training partition. Imputation and scaling are contained inside each scikit-learn pipeline so preprocessing is fitted within each training fold.
6. Select the model using mean cross-validation F1-score, then evaluate it on the untouched holdout test set.

The dashboard's fixed split is retained for reproducibility (random_state=42). Exact scores can vary with library versions.

## Run the Streamlit dashboard locally

~~~~bash
pip install -r requirements.txt
streamlit run app.py
~~~~

Keep app.py, model_utils.py, and Social_Network_Ads.csv in the repository root.

## Deploy on Streamlit Community Cloud

1. Sign in to Streamlit Community Cloud using your GitHub account.
2. Create a new app and select this repository.
3. Set the branch to main and the app file to app.py.
4. Deploy. Streamlit installs the packages listed in requirements.txt.

## Repository contents

| File | Purpose |
|---|---|
| app.py | Streamlit dashboard and interactive prediction interface |
| model_utils.py | Dataset validation, preprocessing pipelines, cross-validation, and model evaluation |
| requirements.txt | Python dependencies for the dashboard and notebook |
| Social_Network_Ads.csv | Supplied customer purchase-response dataset |
| code.ipynb | Project notebook with revised cross-validation and prediction workflow |
| Project 1.docx | Project report |
| Customer_Insurance_Purchases_Case_Study_Presentation.pptx | Project presentation |

## Important use limitation

This is an educational machine learning demonstration based on two features and a relatively small dataset. Predictions are not causal explanations, calibrated risk estimates, financial advice, or a substitute for customer research and regulatory review. Do not use the output to make real insurance eligibility, pricing, or underwriting decisions.
