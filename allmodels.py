import os
import re
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# Create output directory for figures
os.makedirs("docs/figures/", exist_ok=True)

# ---------------------------------------------------------
# Step 1: Load and Preprocess UCI German Credit Dataset
# ---------------------------------------------------------
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data"
columns = [
    'checking_status', 'duration', 'credit_history', 'purpose', 'credit_amount',
    'savings_status', 'employment', 'installment_rate', 'personal_status',
    'other_parties', 'residence_since', 'property_magnitude', 'age',
    'other_plan', 'housing', 'existing_credits', 'job', 'num_dependents',
    'telephone', 'foreign_worker', 'credit_risk'
]
df = pd.read_csv(url, sep=' ', header=None, names=columns)

# Target encoding (1 = Good -> 0, 2 = Bad -> 1)
df['credit_risk'] = df['credit_risk'].map({1: 0, 2: 1})

X = df.drop(columns=['credit_risk'])
y = df['credit_risk']

# One-hot encoding & feature name cleaning
X_encoded = pd.get_dummies(X, drop_first=True)
regex = re.compile(r'[\[\]<]')
X_encoded.columns = [regex.sub('_', str(col)) for col in X_encoded.columns]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y, test_size=0.2, random_state=42, stratify=y
)

# Standardize features for scale-sensitive models (SVM, KNN, MLP)
scaler = StandardScaler()
X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)
X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)

# ---------------------------------------------------------
# Step 2: Define Models
# ---------------------------------------------------------
models = {
    'GradientBoosting': (
        GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42),
        X_train, X_test, 'tree'
    ),
    'SVM': (
        SVC(kernel='rbf', probability=True, random_state=42),
        X_train_scaled, X_test_scaled, 'kernel'
    ),
    'KNN': (
        KNeighborsClassifier(n_neighbors=7),
        X_train_scaled, X_test_scaled, 'kernel'
    ),
    'NaiveBayes': (
        GaussianNB(),
        X_train, X_test, 'kernel'
    ),
    'MultiLayerPerceptron': (
        MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=500, random_state=42),
        X_train_scaled, X_test_scaled, 'kernel'
    )
}

# Subsample background data & test data for fast KernelExplainer execution
bg_sample = shap.sample(X_train_scaled, 50, random_state=42)
bg_sample_unscaled = shap.sample(X_train, 50, random_state=42)
test_sub = X_test_scaled.iloc[:100]
test_sub_unscaled = X_test.iloc[:100]

# ---------------------------------------------------------
# Step 3: Train Models & Generate SHAP Beeswarm Plots
# ---------------------------------------------------------
for name, (model, train_data, test_data, explainer_type) in models.items():
    print(f"\nTraining {name}...")
    model.fit(train_data, y_train)

    print(f"Computing SHAP values for {name}...")
    if explainer_type == 'tree':
        explainer = shap.TreeExplainer(model)
        shap_vals = explainer(test_data)
        # Handle binary classification 3D tensor if produced
        if len(shap_vals.shape) == 3:
            shap_vals = shap_vals[:, :, 1]
    
    elif explainer_type == 'kernel':
        # Select background dataset & test set based on scaling requirement
        is_scaled = 'scaled' in str(train_data.columns) or name in ['SVM', 'KNN', 'MultiLayerPerceptron']
        bg = bg_sample if is_scaled else bg_sample_unscaled
        eval_test = test_sub if is_scaled else test_sub_unscaled
        
        # KernelExplainer on predicted probability of Class 1 (Bad Risk)
        explainer = shap.KernelExplainer(model.predict_proba, bg)
        raw_shap = explainer.shap_values(eval_test)
        
        # Convert list of arrays output to SHAP Explanation object
        if isinstance(raw_shap, list):
            class_1_shap = raw_shap[1]
        elif len(raw_shap.shape) == 3:
            class_1_shap = raw_shap[:, :, 1]
        else:
            class_1_shap = raw_shap

        base_val = explainer.expected_value[1] if isinstance(explainer.expected_value, (list, np.ndarray)) else explainer.expected_value
        shap_vals = shap.Explanation(
            values=class_1_shap,
            base_values=base_val,
            data=eval_test.values,
            feature_names=eval_test.columns
        )

    # Plot and save
    plt.figure(figsize=(10, 6))
    shap.plots.beeswarm(shap_vals, show=False)
    plt.title(f"Global Feature Importance ({name} + SHAP)")
    plt.tight_layout()
    
    file_name = f"shap_beeswarm_{name.lower()}.png"
    save_path = os.path.join("docs", "figures", file_name)
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Saved: {save_path}")

print("\nFinished! All 5 model SHAP plots generated successfully.")