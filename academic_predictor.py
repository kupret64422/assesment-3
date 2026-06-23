"""
Academic Predictor - Refactored with OOP

This script demonstrates using the OOP-based modules:
- DataProcessor for data handling
- MarkPredictor and NeuralNetworkPredictor for ML models
- ModelValidator and BiasAuditor for testing and fairness analysis
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error

from data_processor import DataProcessor
from predictors import MarkPredictor, NeuralNetworkPredictor
from testing_validation import ModelValidator, BiasAuditor

# ==================== DATA LOADING AND CLEANING ====================
print("Loading and cleaning data using DataProcessor...\n")

data_processor = DataProcessor('master_markbook.csv')
df_raw = data_processor.load_data()

# Validate and clean
validation_columns = ['Maths_Advanced', 'Physics', 'Software_Engineering_Final']
validation_report = data_processor.validate_data(validation_columns)
df_clean = data_processor.clean_data(validation_columns)

print(df_clean.head())

# ==================== LEVEL 1 AI: SINGLE FEATURE MODEL ====================
print("\nTraining Level 1 AI (Maths_Advanced only)...\n")

X1, y = data_processor.get_features_and_target(['Maths_Advanced'], 'Software_Engineering_Final')
X_train, X1_test, y_train, y_test = train_test_split(X1, y, test_size=0.2, random_state=42)

model = MarkPredictor()
model.fit(X_train, y_train)

y_pred = model.predict(X1_test)
rmse = ModelValidator.calculate_rmse(y_test, y_pred)
print(f"Level 1 RMSE: {rmse:.4f}")
print(f"Formula: {model.get_formula()}\n")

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

my_ai = MarkPredictor()
my_ai.fit(X_train, y_train)
predictions = my_ai.predict(X1_test)
oop_rmse = ModelValidator.calculate_rmse(y_test, predictions)
print(f"OOP Model RMSE: {oop_rmse:.4f}\n")

# ==================== LEVEL 2 AI: MULTI-FEATURE MODEL ====================
print("Training Level 2 AI (Maths_Advanced + Physics)...\n")

X2, _ = data_processor.get_features_and_target(['Maths_Advanced', 'Physics'], 'Software_Engineering_Final')
X2_train, X2_test, y_train, y_test = train_test_split(X2, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X2_train_scaled = scaler.fit_transform(X2_train)
X2_test_scaled = scaler.transform(X2_test)

my_ai_multi = MarkPredictor()
my_ai_multi.fit(X2_train_scaled, y_train)
predictions_multi = my_ai_multi.predict(X2_test_scaled)
rmse_multi = ModelValidator.calculate_rmse(y_test, predictions_multi)
print(f"Level 2 Linear RMSE: {rmse_multi:.4f}\n")

# ==================== BIAS AUDIT (80% RULE) ====================
print("Running bias audit...\n")

df_clean = data_processor.get_cleaned_dataframe()
group_a = df_clean[df_clean['Physics'] > 70]
group_b = df_clean[df_clean['Modern_History'] > 70]

pass_rate_a = group_a['Software_Engineering_Final'].ge(50).mean()
pass_rate_b = group_b['Software_Engineering_Final'].ge(50).mean()

group1_results = {'pass_rate': pass_rate_a, 'size': len(group_a)}
group2_results = {'pass_rate': pass_rate_b, 'size': len(group_b)}

audit_report = BiasAuditor.audit_fairness(group1_results, group2_results)
BiasAuditor.print_fairness_report(audit_report)

# ==================== CROSS-VALIDATION ====================
print("Running cross-validation...\n")

from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LinearRegression

X2_scaled = scaler.fit_transform(X2)
scores = cross_val_score(LinearRegression(), X2_scaled, y, cv=5, scoring='neg_root_mean_squared_error')
cv_rmse = -scores.mean()
print(f"Cross-Validation RMSE: {cv_rmse:.4f}\n")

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

nn_model = NeuralNetworkPredictor(hidden_layers=(16, 8), max_iterations=1500, random_state=42)
nn_model.fit(X2_train_scaled, y_train)
nn_predictions = nn_model.predict(X2_test_scaled)
nn_rmse = ModelValidator.calculate_rmse(y_test, nn_predictions)

# ==================== FINAL COMPARISON ====================
print("\n" + "="*50)
print("MODEL PERFORMANCE SUMMARY")
print("="*50)
print(f"Level 1 Linear RMSE:        {rmse:.4f}")
print(f"Level 2 Linear RMSE:        {rmse_multi:.4f}")
print(f"Neural Network RMSE:        {nn_rmse:.4f}")
print(f"Cross-Validation RMSE:      {cv_rmse:.4f}")
print("="*50)

