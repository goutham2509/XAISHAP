import pandas as pd
import shap
import xgboost as xgb
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

# 1. Load standard UCI German Credit dataset directly
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data"
columns = [
    'checking_status', 'duration', 'credit_history', 'purpose', 'credit_amount',
    'savings_status', 'employment', 'installment_rate', 'personal_status',
    'other_parties', 'residence_since', 'property_magnitude', 'age',
    'other_plan', 'housing', 'existing_credits', 'job', 'num_dependents',
    'telephone', 'foreign_worker', 'credit_risk'
]
df = pd.read_csv(url, sep=' ', header=None, names=columns)

# Map target (1 = Good, 2 = Bad -> 0 = Good, 1 = Bad)
df['credit_risk'] = df['credit_risk'].map({1: 0, 2: 1})

# Separate features & target
X = df.drop(columns=['credit_risk'])
y = df['credit_risk']

# 2. One-hot encode categorical features safely
X_encoded = pd.get_dummies(X, drop_first=True)

# Clean feature names for XGBoost (removes <, [, ])
X_encoded.columns = X_encoded.columns.str.replace(r'[\[\]<]', '_', regex=True)

# 3. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y, test_size=0.2, random_state=42, stratify=y
)

# 4. Fit a proper XGBoost model
model = xgb.XGBClassifier(
    n_estimators=100,
    max_depth=3,
    learning_rate=0.05,
    random_state=42
)
model.fit(X_train, y_train)

# 5. Compute SHAP Values
explainer = shap.TreeExplainer(model)
shap_values = explainer(X_test)

# 6. Save Plots to docs/figures/
plt.figure(figsize=(10, 6))
shap.plots.beeswarm(shap_values, show=False)
plt.title("Global Feature Importance (XGBoost + SHAP)")
plt.tight_layout()
plt.savefig("docs/figures/shap_beeswarm.png", dpi=300)
plt.close()

plt.figure(figsize=(8, 6))
shap.plots.waterfall(shap_values[0], show=False)
plt.title("Local Explanation for Applicant #1")
plt.tight_layout()
plt.savefig("docs/figures/shap_waterfall_applicant_1.png", dpi=300)
plt.close()

print("Success! Realistic SHAP plots generated in 'docs/figures/'.")