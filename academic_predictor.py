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

# --- code cell ---
print("--- Training OOP Engine ---")

# TODO 1: Write a class called MarkPredictor.
# TODO 2: Create an __init__(self) function that initializes self.model = LinearRegression()
# TODO 3: Create a fit(self, X, y) function that calls self.model.fit(X, y)
# TODO 4: Create a predict(self, X) function that returns self.model.predict(X)
class MarkPredictor:
    def __init__(self):
        self.model = LinearRegression()
    
    def fit(self, X, y):
        self.model.fit(X, y)
    
    def predict(self, X):
        return self.model.predict(X)
# TODO 5: Outside the class, create an instance called my_ai = MarkPredictor()
my_ai = MarkPredictor()
# TODO 6: Train your my_ai object using your X1_train data.
my_ai.fit(X_train, y_train)
# TODO 7: Generate predictions and print the new RMSE to prove your object works.
predictions = my_ai.predict(X1_test)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
print(f"New RMSE: {rmse:.2f}")

# --- code cell ---
print("--- Training Level 2 AI (Multi-Subject) ---")

# TODO 1: Create a new variable X2 that extracts BOTH 'Maths_Advanced' and 'Physics' from df_clean.
X2 = df_clean[['Maths_Advanced', 'Physics']].values
# TODO 2: Run train_test_split() again, this time using X2 and y.
X2_train, X2_test, y_train, y_test = train_test_split(X2, y, test_size=0.2, random_state=42)

# TODO 3: Initialize a StandardScaler()
scaler = StandardScaler()
# TODO 4: Use .fit_transform() to scale your X2_train data.
X2_train_scaled = scaler.fit_transform(X2_train)
# TODO 5: Use ONLY .transform() to scale your X2_test data. (Do not fit on test data!)
X2_test_scaled = scaler.transform(X2_test)

# TODO 6: Create a new MarkPredictor() object.
my_ai_multi = MarkPredictor()
# TODO 7: Train it on the scaled X2_train data.
my_ai_multi.fit(X2_train_scaled, y_train)
# TODO 8: Predict on the scaled X2_test data and print the final Level 2 RMSE.
predictions_multi = my_ai_multi.predict(X2_test_scaled)
rmse_multi = np.sqrt(mean_squared_error(y_test, predictions_multi))
print(f"Level 2 RMSE: {rmse_multi:.2f}")

# --- code cell ---
print("--- Running Bias Audit (80% Rule) ---")

# TODO 1: Create group_a by filtering df_clean for students with 'Physics' > 70
group_a = df_clean[df_clean['Physics'] > 70]
# TODO 2: Create group_b by filtering df_clean for students with 'Modern_History' > 70
group_b = df_clean[df_clean['Modern_History'] > 70]

# TODO 3: Calculate the pass rate for Group A. (Find the mean of rows where Software_Engineering_Final >= 50)
pass_rate_a = group_a['Software_Engineering_Final'].ge(50).mean()

# TODO 4: Calculate the pass rate for Group B in the same way.
pass_rate_b = group_b['Software_Engineering_Final'].ge(50).mean()

# TODO 5: Calculate the Disparate Impact Ratio by dividing the Group B pass rate by the Group A pass rate.
disparate_impact_ratio = pass_rate_b / pass_rate_a if pass_rate_a != 0 else 0

# TODO 6: Write an IF statement: If the ratio is less than 0.8, print a WARNING that bias was detected. Else, print that the audit passed.
if disparate_impact_ratio < 0.8:
    print("WARNING: Bias detected! Disparate Impact Ratio is less than 0.8.")
else:
    print("Audit passed! Disparate Impact Ratio is acceptable.")

# --- code cell ---
print("--- Cross-Validation Check ---")

# TODO 1: Scale your entire X2 dataset using fit_transform()
X2_scaled = scaler.fit_transform(X2)
# TODO 2: Use the cross_val_score() function. Pass in a LinearRegression(), your scaled data, and y. Set cv=5 and scoring='neg_root_mean_squared_error'.
scores = cross_val_score(LinearRegression(), X2_scaled, y, cv=5, scoring='neg_root_mean_squared_error')
# TODO 3: Calculate the mean of the scores (Remember to invert the negative number!)
cv_rmse = -scores.mean()
# TODO 4: Print the Cross-Validation RMSE.
print(f"Cross-Validation RMSE: {cv_rmse:.2f}")

# --- code cell ---
print("--- Logic Gatekeeper ---")

# TODO 1: Define a function called check_data_reliability(attendance_percentage)
def check_data_reliability(attendance_percentage):
    # TODO 2: Inside the function, write an IF statement: if attendance is less than 50.0, print "ACCESS DENIED" and return False.
    if attendance_percentage < 50.0:
        print("ACCESS DENIED")
        return False
    # TODO 3: Write the ELSE statement: print "ACCESS GRANTED" and return True.
    else:
        print("ACCESS GRANTED")
        return True

# TODO 4: Call the function to test a student with 45% attendance.
check_data_reliability(45.0)

# TODO 5: Call the function to test a student with 92% attendance.
check_data_reliability(92.0)

# --- code cell ---
from sklearn.neural_network import MLPRegressor
print("--- Extension: Neural Network Test ---")

# TODO 1: Initialize an MLPRegressor. Set hidden_layer_sizes=(16, 8), max_iter=1500, and random_state=42.
nn_model = MLPRegressor(hidden_layer_sizes=(16, 8), max_iter=1500, random_state=42)
# TODO 2: Train it on your scaled X2_train data.
nn_model.fit(X2_train_scaled, y_train)
# TODO 3: Generate predictions for your scaled X2_test data.
nn_predictions = nn_model.predict(X2_test_scaled)
# TODO 4: Calculate the RMSE for the Neural Network.
nn_rmse = np.sqrt(mean_squared_error(y_test, nn_predictions))
# TODO 5: Print both your Level 2 Linear RMSE and your Neural Network RMSE side-by-side to declare a winner.
print(f"Level 2 Linear RMSE: {rmse_multi:.2f}")
print(f"Neural Network RMSE: {nn_rmse:.2f}")

