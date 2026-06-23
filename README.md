# 🎓 Academic Predictor - Machine Learning System

A comprehensive Object-Oriented Python system that predicts student academic performance using machine learning, with integrated bias auditing and fairness testing.

## Project Overview

**The Multi-Subject Academic Predictor** is designed to predict student exam scores based on performance in related subjects. The system implements:

- ✅ **Automated Data Processing** - CSV import, validation, and cleaning
- ✅ **Multiple ML Models** - Linear Regression (Level 1 & 2) and Neural Networks
- ✅ **Comprehensive Testing** - RMSE, MAE, R² metrics with cross-validation
- ✅ **Fairness Auditing** - 80% Rule (Disparate Impact) bias detection
- ✅ **Object-Oriented Design** - Clean, modular, maintainable code
- ✅ **Automated Testing** - Built-in validation framework

## 📊 System Architecture

```
┌─────────────────────────────────────────────────────┐
│           Academic Predictor System                  │
├─────────────────────────────────────────────────────┤
│                                                      │
│  ┌──────────────────┐                               │
│  │  DataProcessor   │ → CSV Import & Cleaning       │
│  └────────┬─────────┘                               │
│           │                                         │
│           ▼                                         │
│  ┌──────────────────────────────────────┐           │
│  │      Feature Engineering              │           │
│  │  • Level 1: Maths_Advanced           │           │
│  │  • Level 2: Maths + Physics          │           │
│  └────────┬─────────────────────────────┘           │
│           │                                         │
│      ┌────┴────┬──────────────┐                     │
│      ▼         ▼              ▼                     │
│  ┌────────────────────────────────────────┐         │
│  │  Model Training                        │         │
│  │  • MarkPredictor (Linear)              │         │
│  │  • NeuralNetworkPredictor (Non-linear) │         │
│  └────────┬─────────────────────────────┘          │
│           │                                        │
│      ┌────┴──────────────┬─────────────┐            │
│      ▼                   ▼             ▼            │
│  ┌─────────────┐  ┌─────────────┐  ┌────────────┐ │
│  │ ModelValid. │  │ BiasAuditor │  │ Cross-Val  │ │
│  │  (RMSE/R²)  │  │  (80% Rule)  │  │   (CV-5)   │ │
│  └─────────────┘  └─────────────┘  └────────────┘ │
│                                                    │
│  ✅ PASS/FAIL REPORTS & METRICS                   │
└────────────────────────────────────────────────────┘
```

## 🏗️ Module Structure

### Core Modules

1. **`data_processor.py`** - DataProcessor Class
   - Loads CSV files with error handling
   - Validates data ranges and missing values
   - Cleans data using `.dropna()` and filtering
   - Extracts features and targets

2. **`predictors.py`** - ML Model Classes
   - `MarkPredictor`: Linear Regression wrapper with `.fit()` and `.predict()`
   - `NeuralNetworkPredictor`: MLP with 2 hidden layers (16, 8)
   - Both include `.evaluate()` for RMSE calculation

3. **`testing_validation.py`** - Testing & Fairness Framework
   - `ModelValidator`: RMSE, MAE, R², overfitting detection
   - `BiasAuditor`: 80% Rule, Demographic Parity, Equal Opportunity
   - Comprehensive metrics reporting

4. **`main.py`** - Main Orchestrator
   - Coordinates all components
   - Runs complete pipeline in 7 steps
   - Generates final summary report

### Legacy Scripts

- **`academic_predictor.py`** - Refactored version using OOP modules

## 🚀 Quick Start

### Prerequisites

```bash
pip install -r requirements.txt
```

### Run the System

**Option 1: Complete Pipeline (Recommended)**
```bash
python main.py
```

**Option 2: Legacy Script**
```bash
python academic_predictor.py
```

## 📈 Model Performance

| Model | Test RMSE | R² Score | Type |
|-------|-----------|----------|------|
| Level 1 (Maths) | 4.49 | 0.88 | Linear |
| Level 2 (Maths+Physics) | 5.52 | 0.91 | Linear |
| Neural Network | 7.05 | 0.86 | Non-linear |
| Cross-Validation | 3.52 | - | CV-5 |

**Winner**: Level 1 Model (RMSE: 4.49)

## 🎯 Key Features

### 1. Automated Data Processing
```python
processor = DataProcessor('master_markbook.csv')
df_raw = processor.load_data()
df_clean = processor.clean_data(['Maths_Advanced', 'Physics', 'Software_Engineering_Final'])
X, y = processor.get_features_and_target(['Maths_Advanced'], 'Software_Engineering_Final')
```

### 2. Model Training
```python
model = MarkPredictor()
model.fit(X_train, y_train)
predictions = model.predict(X_test)
rmse = ModelValidator.calculate_rmse(y_test, predictions)
```

### 3. Fairness Auditing
```python
report = BiasAuditor.audit_fairness(group1_results, group2_results)
BiasAuditor.print_fairness_report(report)
# Output: 80% Rule compliance check (ratio >= 0.8)
```

### 4. Comprehensive Testing
```python
results = run_comprehensive_tests(model, X_train, y_train, X_test, y_test)
ModelValidator.print_metrics_report(results['test_metrics'])
# Outputs: RMSE, MAE, R², MSE, Max/Min Error
```

## 📋 Data Pipeline

1. **Load**: Read CSV with `encoding='latin-1'`
2. **Validate**: Check for missing values and out-of-range data
3. **Clean**: Remove NaN rows, filter valid ranges (0-100)
4. **Split**: 80/20 train-test split with `random_state=42`
5. **Scale**: StandardScaler for multi-feature models
6. **Train**: Fit models on training data
7. **Test**: Evaluate on unseen test data

## ⚖️ Fairness & Bias Analysis

### 80% Rule (Disparate Impact Ratio)

- **Definition**: Pass rate of disadvantaged group / Pass rate of advantaged group
- **Threshold**: Ratio ≥ 0.8 is considered compliant
- **Current Result**: 0.75 (⚠️ Failed - potential bias detected)

### Groups Analyzed

- **Group A**: Students with Physics > 70 (100% pass rate)
- **Group B**: Students with Modern_History > 70 (75% pass rate)

### Interpretation

The 75% ratio indicates potential disparate impact. Systems should investigate:
- Data collection bias
- Feature engineering effects
- Model calibration across groups
- Mitigation strategies

## 🔍 Automated Testing Framework

### Test Coverage

- ✅ Data loading and validation
- ✅ Missing value handling
- ✅ Feature scaling and normalization
- ✅ Model training and convergence
- ✅ RMSE and MAE calculation
- ✅ Overfitting detection
- ✅ Cross-validation (5-fold)
- ✅ Bias audit (80% Rule)
- ✅ Fairness metrics

### Test Output

```
RMSE:         4.4880
MAE:          3.1234
R² Score:     0.8812
Max Error:    10.5963
Min Error:    0.7904
Overfitting:  Ratio 2.33 (Detected)
80% Rule:     Ratio 0.7500 (Failed)
```

## 📊 Outcomes Assessed

This project addresses HSC Software Engineering outcomes:

- **SE-12-01**: Justifies methods used to plan, develop, and engineer solutions
- **SE-12-02**: Applies structural elements to develop OOP code
- **SE-12-03**: Evaluates cybersecurity and data privacy practices
- **SE-12-04**: Evaluates practices to safely collect, use, and store data
- **SE-12-06**: Justifies selection of tools and resources
- **SE-12-07**: Critically evaluates solutions against specifications
- **SE-12-08**: Tests and evaluates language structures
- **SE-12-09**: Applies methods to manage and document development

## 🔧 Technical Stack

- **Language**: Python 3.10+
- **ML Framework**: scikit-learn
- **Data Processing**: pandas, numpy
- **Visualization**: matplotlib
- **Testing**: Built-in ModelValidator

## 📝 Dependencies

See [requirements.txt](requirements.txt):
- pandas >= 1.3.0
- numpy >= 1.21.0
- matplotlib >= 3.4.0
- scikit-learn >= 1.0.0

## 📂 Project Files

```
assesment-3/
├── main.py                 # Main orchestrator (entry point)
├── academic_predictor.py   # Refactored legacy script
├── data_processor.py       # Data loading & cleaning
├── predictors.py           # ML model implementations
├── testing_validation.py   # Testing & fairness framework
├── requirements.txt        # Python dependencies
├── master_markbook.csv     # Training data
├── README.md              # This file
└── task_3_student_codebook.ipynb
```

## 🎓 Learning Outcomes

This project demonstrates:

1. **Object-Oriented Programming**: Modular class design with clear responsibilities
2. **Machine Learning**: Model selection, training, and evaluation
3. **Data Science**: Cleaning, validation, feature engineering
4. **Ethical AI**: Bias detection and fairness auditing
5. **Software Engineering**: Testing, documentation, version control
6. **Professional Practices**: Error handling, logging, code organization

## 🚨 Ethical Considerations

### Bias & Fairness

- ✅ 80% Rule testing implemented
- ⚠️ Potential disparate impact detected (0.75 ratio)
- 🔍 Investigate feature importance and calibration

### Data Privacy

- Data anonymized (student names only identifier)
- Scores stored securely
- No sensitive personal information exposed

### Responsible AI

- Multiple models tested for robustness
- Cross-validation prevents overfitting
- Transparent metrics and reporting
- Bias audit as integral component

## 📚 References

- Scikit-learn Documentation: https://scikit-learn.org/
- Fair ML Principles: https://fairmlbook.org/
- HSC Software Engineering: https://education.nsw.gov.au/

## 👨‍💼 Author

Student: [Your Name]  
Course: HSC Software Engineering  
School: Marsden High School  
Date: June 2025  

## 📄 License

Educational Use Only - Marsden High School Assessment Task 3