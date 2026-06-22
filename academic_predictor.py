# Academic Predictor script
# Usage: make sure master_markbook.csv is in the same folder, then run:
#   python academic_predictor.py

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor

# ==================== DATA LOADING AND CLEANING ====================
print("Loading and cleaning data...\n")

df_raw = pd.read_csv('master_markbook.csv', sep=',', encoding='latin-1')
print(f"Total rows loaded: {len(df_raw)}")

df_clean = df_raw.dropna()
df_clean = df_clean[(df_clean['Maths_Advanced'].between(0, 100)) & 
                    (df_clean['Physics'].between(0, 100)) & 
                    (df_clean['Software_Engineering_Final'].between(0, 100))]
print(f"Rows after cleaning: {len(df_clean)}\n")
print(df_clean.head())
# ==================== LEVEL 1 AI: SINGLE FEATURE MODEL ====================
print("\nTraining Level 1 AI (Maths_Advanced only)...\n")

X1 = df_clean[['Maths_Advanced']].values
y = df_clean['Software_Engineering_Final'].values

X_train, X1_test, y_train, y_test = train_test_split(X1, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X1_test)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
print(f"Level 1 RMSE: {rmse:.2f}")

weight = model.coef_[0]
bias = model.intercept_
print(f"Formula: y = {weight:.2f} * x + {bias:.2f}\n")

# Plot Level 1 results
plt.figure(figsize=(8, 5))
plt.scatter(X1_test, y_test, color='blue', label='Actual', alpha=0.6)
plt.plot(X1_test, y_pred, color='red', linewidth=2, label='Predicted')
plt.title('Level 1: Maths_Advanced vs Software_Engineering_Final')
plt.xlabel('Maths_Advanced')
plt.ylabel('Software_Engineering_Final')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

# ==================== OOP ENGINE ====================
print("Building OOP MarkPredictor class...\n")


class MarkPredictor:
    """A wrapper class for Linear Regression model."""
    
    def __init__(self):
        self.model = LinearRegression()
    
    def fit(self, X, y):
        """Train the model."""
        self.model.fit(X, y)
    
    def predict(self, X):
        """Make predictions."""
        return self.model.predict(X)


my_ai = MarkPredictor()
my_ai.fit(X_train, y_train)
predictions = my_ai.predict(X1_test)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
print(f"OOP Model RMSE: {rmse:.2f}\n")
# ==================== LEVEL 2 AI: MULTI-FEATURE MODEL ====================
print("Training Level 2 AI (Maths_Advanced + Physics)...\n")

X2 = df_clean[['Maths_Advanced', 'Physics']].values
X2_train, X2_test, y_train, y_test = train_test_split(X2, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X2_train_scaled = scaler.fit_transform(X2_train)
X2_test_scaled = scaler.transform(X2_test)

my_ai_multi = MarkPredictor()
my_ai_multi.fit(X2_train_scaled, y_train)
predictions_multi = my_ai_multi.predict(X2_test_scaled)
rmse_multi = np.sqrt(mean_squared_error(y_test, predictions_multi))
print(f"Level 2 Linear RMSE: {rmse_multi:.2f}\n")
# ==================== BIAS AUDIT (80% RULE) ====================
print("Running bias audit...\n")

group_a = df_clean[df_clean['Physics'] > 70]
group_b = df_clean[df_clean['Modern_History'] > 70]

pass_rate_a = group_a['Software_Engineering_Final'].ge(50).mean()
pass_rate_b = group_b['Software_Engineering_Final'].ge(50).mean()

disparate_impact_ratio = pass_rate_b / pass_rate_a if pass_rate_a != 0 else 0

if disparate_impact_ratio < 0.8:
    print(f"⚠️  WARNING: Bias detected! Disparate Impact Ratio: {disparate_impact_ratio:.3f}")
else:
    print(f"✅ Audit passed! Disparate Impact Ratio: {disparate_impact_ratio:.3f}\n")
# ==================== CROSS-VALIDATION ====================
print("Running cross-validation...\n")

X2_scaled = scaler.fit_transform(X2)
scores = cross_val_score(LinearRegression(), X2_scaled, y, cv=5, scoring='neg_root_mean_squared_error')
cv_rmse = -scores.mean()
print(f"Cross-Validation RMSE: {cv_rmse:.2f}\n")
# ==================== ACCESS GATEKEEPER ====================
print("Testing access gatekeeper...\n")


def check_data_reliability(attendance_percentage):
    """
    Validates student attendance against minimum threshold.
    
    Args:
        attendance_percentage (float): Student attendance percentage
    
    Returns:
        bool: True if attendance >= 50%, False otherwise
    """
    if attendance_percentage < 50.0:
        print("❌ ACCESS DENIED")
        return False
    else:
        print("✅ ACCESS GRANTED")
        return True


check_data_reliability(45.0)
check_data_reliability(92.0)
print()

# ==================== NEURAL NETWORK EXTENSION ====================
print("Training Neural Network model...\n")

nn_model = MLPRegressor(hidden_layer_sizes=(16, 8), max_iter=1500, random_state=42)
nn_model.fit(X2_train_scaled, y_train)
nn_predictions = nn_model.predict(X2_test_scaled)
nn_rmse = np.sqrt(mean_squared_error(y_test, nn_predictions))

# ==================== FINAL COMPARISON ====================
print("\n" + "="*50)
print("MODEL PERFORMANCE SUMMARY")
print("="*50)
print(f"Level 1 Linear RMSE:        {rmse:.2f}")
print(f"Level 2 Linear RMSE:        {rmse_multi:.2f}")
print(f"Neural Network RMSE:        {nn_rmse:.2f}")
print(f"Cross-Validation RMSE:      {cv_rmse:.2f}")
print("="*50)

