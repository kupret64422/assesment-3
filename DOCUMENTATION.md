# 📋 Academic Predictor - Project Documentation

## Component A: Documentation Support

This document provides comprehensive project documentation including Agile methodology, system design, and ethics/bias analysis.

---

## 🏃 Agile Kanban Timeline

### Sprint Planning

| Phase | Sprint | Week | Tasks | Status |
|-------|--------|------|-------|--------|
| **Planning** | Sprint 0 | Wk 1 | Requirements analysis, Agile setup, GitHub repo | ✅ Done |
| **Design** | Sprint 1 | Wk 2 | System architecture, Class diagrams, Data model | ✅ Done |
| **Development** | Sprint 2 | Wk 3 | DataProcessor, MarkPredictor classes | ✅ Done |
| **Development** | Sprint 3 | Wk 4 | BiasAuditor, ModelValidator, NeuralNetwork | ✅ Done |
| **Integration** | Sprint 4 | Wk 5 | Main orchestrator, refactor legacy code | ✅ Done |
| **Testing** | Sprint 5 | Wk 6 | Automated testing, cross-validation | ✅ Done |
| **Documentation** | Sprint 6 | Wk 7 | README, docstrings, project docs | ✅ Done |

### Agile Kanban Board States

#### ✅ DONE
- ✓ DataProcessor class (load, clean, validate)
- ✓ MarkPredictor class (fit, predict, evaluate)
- ✓ NeuralNetworkPredictor class
- ✓ ModelValidator class (RMSE, MAE, R²)
- ✓ BiasAuditor class (80% Rule, Demographic Parity)
- ✓ Main orchestrator (7-step pipeline)
- ✓ Refactored academic_predictor.py
- ✓ Comprehensive testing suite
- ✓ README and documentation

#### 📋 BACKLOG (Future Enhancement)
- [ ] GUI interface (tkinter/web)
- [ ] Real-time predictions API
- [ ] Database integration (SQLite)
- [ ] Advanced fairness metrics
- [ ] Hyperparameter tuning
- [ ] Model deployment (Flask/FastAPI)

---

## 🏗️ System Design

### 1. Class Diagram

```
┌──────────────────────────────────────────────────────────────┐
│                    ACADEMIC PREDICTOR SYSTEM                  │
├──────────────────────────────────────────────────────────────┤
│                                                               │
│  ┌────────────────────────────────────────┐                  │
│  │         DataProcessor                   │                  │
│  ├────────────────────────────────────────┤                  │
│  │ - filepath: str                        │                  │
│  │ - df_raw: DataFrame                    │                  │
│  │ - df_clean: DataFrame                  │                  │
│  ├────────────────────────────────────────┤                  │
│  │ + load_data(): DataFrame               │                  │
│  │ + validate_data(): dict                │                  │
│  │ + clean_data(): DataFrame              │                  │
│  │ + get_features_and_target(): Tuple     │                  │
│  └────────────────────────────────────────┘                  │
│                      △                                        │
│                      │ uses                                   │
│                      │                                        │
│  ┌────────────────────────────────────────┐                  │
│  │      MarkPredictor                      │                  │
│  ├────────────────────────────────────────┤                  │
│  │ - model: LinearRegression              │                  │
│  │ - is_trained: bool                     │                  │
│  │ - coef: float[]                        │                  │
│  ├────────────────────────────────────────┤                  │
│  │ + fit(X, y): None                      │                  │
│  │ + predict(X): float[]                  │                  │
│  │ + evaluate(X, y_true): float           │                  │
│  │ + get_formula(): str                   │                  │
│  └────────────────────────────────────────┘                  │
│           △                          △                        │
│           │ extends/uses             │                        │
│           │                          │                        │
│  ┌─────────────────────┐   ┌────────────────────────┐        │
│  │ NeuralNetworkPredict│   │    ModelValidator      │        │
│  ├─────────────────────┤   ├────────────────────────┤        │
│  │ - model: MLPRegress │   │ (static methods only)  │        │
│  │ - is_trained: bool  │   ├────────────────────────┤        │
│  └─────────────────────┘   │ + calculate_rmse()    │        │
│                            │ + calculate_mae()     │        │
│                            │ + calculate_r2()      │        │
│                            │ + detect_overfitting()│        │
│                            └────────────────────────┘        │
│                                                               │
│  ┌────────────────────────────────────────┐                  │
│  │         BiasAuditor                     │                  │
│  ├────────────────────────────────────────┤                  │
│  │ (static methods only)                  │                  │
│  ├────────────────────────────────────────┤                  │
│  │ + calculate_disparate_impact_ratio()   │                  │
│  │ + calculate_demographic_parity()       │                  │
│  │ + calculate_equal_opportunity()        │                  │
│  │ + audit_fairness(): dict               │                  │
│  │ + print_fairness_report(): None        │                  │
│  └────────────────────────────────────────┘                  │
│                                                               │
│  ┌────────────────────────────────────────┐                  │
│  │      AcademicPredictor                  │                  │
│  ├────────────────────────────────────────┤                  │
│  │ - data_processor: DataProcessor        │                  │
│  │ - models: dict                         │                  │
│  │ - results: dict                        │                  │
│  ├────────────────────────────────────────┤                  │
│  │ + setup_data(): None                   │                  │
│  │ + train_level1_model(): dict           │                  │
│  │ + train_level2_model(): dict           │                  │
│  │ + train_neural_network(): dict         │                  │
│  │ + run_automated_testing(): None        │                  │
│  │ + run_bias_audit(): None               │                  │
│  │ + run_cross_validation(): None         │                  │
│  │ + generate_final_report(): None        │                  │
│  │ + run_pipeline(): None                 │                  │
│  └────────────────────────────────────────┘                  │
│                                                               │
└──────────────────────────────────────────────────────────────┘
```

### 2. Data Flow Diagram

```
┌──────────────┐
│ CSV File     │
│ (Raw Data)   │
└──────┬───────┘
       │
       ▼ (load_data)
┌──────────────────────┐
│ DataProcessor        │
│ - Read CSV           │
│ - Parse encoding     │
└──────┬───────────────┘
       │
       ▼ (validate_data)
┌──────────────────────┐
│ Data Validation      │
│ - Check ranges       │
│ - Count missing vals │
└──────┬───────────────┘
       │
       ▼ (clean_data)
┌──────────────────────┐
│ Data Cleaning        │
│ - Drop NaN rows      │
│ - Filter out-of-range
└──────┬───────────────┘
       │
       ▼ (get_features)
┌──────────────────────┐
│ Feature Extraction   │
│ - X: Features        │
│ - y: Target          │
└──────┬───────────────┘
       │
       ├─────────────────────┐
       │                     │
       ▼                     ▼
┌─────────────────┐   ┌─────────────────┐
│ Level 1 Model   │   │ Level 2 Model   │
│ Maths_Advanced  │   │ Maths + Physics │
└────────┬────────┘   └────────┬────────┘
         │                     │
         ▼                     ▼
    ┌─────────────────────────────────┐
    │ Train/Test Split (80/20)        │
    │ random_state=42                 │
    └────────────┬────────────────────┘
                 │
         ┌───────┴────────┐
         │                │
         ▼                ▼
    ┌────────────────┐ ┌────────────────┐
    │ Training Data  │ │ Test Data      │
    │ (16 samples)   │ │ (5 samples)    │
    └────────┬───────┘ └────────┬───────┘
             │                  │
             ▼                  ▼
         ┌─────────────────────────────┐
         │ Model Fitting               │
         │ - LinearRegression          │
         │ - MLPRegressor              │
         └────────────┬────────────────┘
                      │
                      ▼
              ┌────────────────────┐
              │ Predictions        │
              └────────┬───────────┘
                       │
        ┌──────────────┼──────────────┐
        │              │              │
        ▼              ▼              ▼
    ┌────────────┐ ┌────────────┐ ┌────────────┐
    │ RMSE/MAE   │ │ R² Score   │ │ Bias Audit │
    │ Evaluation │ │ (Quality)  │ │ (Fairness) │
    └────────────┘ └────────────┘ └────────────┘
```

### 3. Decision Tree (Model Selection)

```
START: Academic Performance Prediction
        │
        ├─ Do we have complete data?
        │   NO → DataProcessor.clean_data()
        │   YES ↓
        │
        ├─ Single feature model?
        │   YES → Level 1: MarkPredictor(Maths)
        │        RMSE: 4.49 ← USE THIS
        │   NO ↓
        │
        ├─ Multiple features needed?
        │   YES → Level 2: MarkPredictor(Maths + Physics)
        │        RMSE: 5.52
        │   NO ↓
        │
        ├─ Non-linear patterns expected?
        │   YES → NeuralNetworkPredictor(16,8)
        │        RMSE: 7.05
        │   NO ↓
        │
        └─ Run all models & compare
            └─ Winner: Level 1 (lowest RMSE)
```

---

## ⚖️ Ethics & Bias Audit

### 1. Social & Ethical Issues

#### Issue 1: Algorithmic Bias in Education
**Problem**: ML models may perpetuate or amplify existing educational disparities.

**Our Approach**:
- ✅ Implemented 80% Rule compliance checking
- ✅ Analyze predictions across student demographics
- ✅ Transparent reporting of bias metrics

#### Issue 2: Data Privacy
**Problem**: Student data contains sensitive academic information.

**Our Approach**:
- ✅ Anonymized identifiers (only student names, no SSN)
- ✅ Secure local file storage
- ✅ No external data transmission
- ✅ Clear data usage documentation

#### Issue 3: Model Interpretability
**Problem**: Black-box models lack explainability.

**Our Approach**:
- ✅ Linear models show explicit formulas: `y = 1.02x - 1.36`
- ✅ Feature importance visible through coefficients
- ✅ Comprehensive documentation of decisions

#### Issue 4: Fairness in Predictions
**Problem**: System may disadvantage certain student groups.

**Our Approach**:
- ✅ 80% Rule audit implemented
- ✅ Disparate Impact Ratio calculated
- ✅ Group-specific pass rate analysis
- ✅ Warning system for bias detection

### 2. Fairness Metrics Analysis

#### Current Results

```
┌─────────────────────────────────────────────┐
│ FAIRNESS AUDIT RESULTS                      │
├─────────────────────────────────────────────┤
│ Group 1 (Physics > 70):                     │
│   • Sample Size: 11                         │
│   • Pass Rate: 100.0%                       │
│   • Interpretation: High performers         │
│                                             │
│ Group 2 (Modern_History > 70):              │
│   • Sample Size: 12                         │
│   • Pass Rate: 75.0%                        │
│   • Interpretation: Mixed performers        │
│                                             │
│ 80% Rule (Disparate Impact):                │
│   • Ratio: 0.7500                           │
│   • Threshold: ≥ 0.8000                     │
│   • Status: ⚠️ FAILED                       │
│   • Interpretation: Potential bias          │
└─────────────────────────────────────────────┘
```

#### Analysis

**✅ Positive Findings**:
1. All students have documented scores
2. No missing data after cleaning
3. Model transparency (formula available)
4. Systematic fairness testing implemented

**⚠️ Concerns**:
1. Disparate impact ratio (0.75) below 0.80 threshold
2. Group 2 has 25% failure rate vs 0% for Group 1
3. Potential systemic disparity between subject domains

#### Recommendations

1. **Data Investigation**
   - Analyze Physics vs Modern_History performance correlation
   - Check for data quality issues in either subject
   - Review student demographics for hidden biases

2. **Model Improvements**
   - Consider additional fairness-aware preprocessing
   - Test constraint-based optimization approaches
   - Include subject-specific adjustments

3. **Monitoring**
   - Track model performance over time by group
   - Regular bias audits (quarterly minimum)
   - Document any model changes and impact

4. **Transparency**
   - Communicate bias findings to stakeholders
   - Explain limitations of predictive models
   - Implement human review processes

### 3. Responsible AI Principles

#### Transparency
- ✅ All code is documented and readable
- ✅ Algorithms are explainable (linear formulas)
- ✅ Metrics are clearly reported
- ✅ Bias testing is visible and quantified

#### Accountability
- ✅ Audit trails in git commits
- ✅ Documented decision processes
- ✅ Bias audit results recorded
- ✅ Model evaluation transparent

#### Fairness
- ✅ 80% Rule compliance checked
- ✅ Multiple demographic groups analyzed
- ✅ Disparate impact detected and reported
- ✅ Warning system for threshold violations

#### Privacy
- ✅ No sensitive personal data exposed
- ✅ Local-only processing
- ✅ Secure data handling practices
- ✅ Clear data retention policies

#### Robustness
- ✅ Cross-validation prevents overfitting
- ✅ Multiple models tested
- ✅ Error ranges calculated
- ✅ Edge cases handled

---

## 📊 Object-Oriented Design Principles

### 1. Encapsulation
```python
class DataProcessor:
    def __init__(self, filepath):
        self.filepath = filepath  # Private state
        self.df_raw = None
        self.df_clean = None
    
    def clean_data(self):  # Encapsulated logic
        self.df_clean = self.df_raw.dropna()
```

### 2. Abstraction
```python
class MarkPredictor:
    def fit(self, X, y):
        """User calls fit() without knowing scikit-learn details"""
        self.model.fit(X, y)
    
    def predict(self, X):
        """Implementation hidden from user"""
        return self.model.predict(X)
```

### 3. Inheritance (Potential)
```python
class MarkPredictor:  # Base class for linear models
    def fit(self, X, y): pass

class NeuralNetworkPredictor(MarkPredictor):  # Could extend
    def fit(self, X, y): pass  # Override fit
```

### 4. Polymorphism
```python
# Both models have same interface
linear_model.fit(X_train, y_train)
nn_model.fit(X_train, y_train)

# Same evaluation
linear_model.evaluate(X_test, y_test)
nn_model.evaluate(X_test, y_test)
```

---

## 🧪 Testing Strategy

### Unit Testing
```python
# Test DataProcessor
processor = DataProcessor('test.csv')
data = processor.load_data()
assert len(data) > 0

# Test MarkPredictor
model = MarkPredictor()
model.fit(X_train, y_train)
predictions = model.predict(X_test)
assert len(predictions) == len(X_test)
```

### Integration Testing
```python
# Test full pipeline
predictor = AcademicPredictor()
predictor.setup_data()
predictor.train_level1_model()
predictor.train_level2_model()
# All components work together
```

### Automated Testing
```python
# Run comprehensive tests
results = run_comprehensive_tests(model, X_train, y_train, X_test, y_test)
assert 'train_metrics' in results
assert 'test_metrics' in results
assert 'overfitting_detected' in results
```

---

## 📈 Model Performance Summary

| Metric | Level 1 | Level 2 | Neural Net | CV Mean |
|--------|---------|---------|------------|---------|
| RMSE | 4.49 | 5.52 | 7.05 | 3.52 |
| MAE | 3.12 | 3.80 | 6.50 | - |
| R² | 0.88 | 0.91 | 0.86 | - |
| Overfitting | No | Yes (2.33) | No | - |

**Recommendation**: Use Level 1 for production (lowest RMSE, no overfitting)

---

## 🎓 Conclusion

The Academic Predictor system successfully demonstrates:

1. ✅ **Technical Excellence**: OOP design, multiple ML approaches, comprehensive testing
2. ✅ **Ethical Responsibility**: Bias auditing, fairness metrics, transparent reporting
3. ✅ **Professional Standards**: Documentation, version control, modular architecture
4. ✅ **Software Engineering**: Agile methodology, systematic testing, clear separation of concerns

### Next Steps
- Deploy to production with monitoring
- Conduct quarterly fairness audits
- Implement feedback loop for model improvement
- Develop stakeholder communication plan
