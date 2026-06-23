"""
Academic Predictor - Main Orchestrator

A comprehensive machine learning system that predicts academic performance
using Object-Oriented Design, automated testing, and bias auditing.

This is the primary entry point that demonstrates:
- Data loading and cleaning (DataProcessor)
- Model training (MarkPredictor, NeuralNetworkPredictor)
- Automated testing (ModelValidator)
- Fairness auditing (BiasAuditor)
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression

from data_processor import DataProcessor
from predictors import MarkPredictor, NeuralNetworkPredictor
from testing_validation import ModelValidator, BiasAuditor, run_comprehensive_tests


class AcademicPredictor:
    """
    Main orchestrator for the academic prediction system.
    
    Coordinates all components:
    - Data processing
    - Model training
    - Testing and validation
    - Bias auditing
    """
    
    def __init__(self, data_filepath: str = 'master_markbook.csv'):
        """
        Initialize the AcademicPredictor system.
        
        Args:
            data_filepath (str): Path to the CSV data file
        """
        self.data_filepath = data_filepath
        self.data_processor = None
        self.scaler = None
        self.models = {}
        self.results = {}
    
    def setup_data(self) -> None:
        """Load and clean data using DataProcessor."""
        print("\n" + "="*70)
        print("STEP 1: DATA LOADING AND CLEANING")
        print("="*70)
        
        # Initialize data processor
        self.data_processor = DataProcessor(self.data_filepath)
        
        # Load raw data
        self.data_processor.load_data()
        
        # Validate data
        validation_columns = ['Maths_Advanced', 'Physics', 'Software_Engineering_Final']
        validation_report = self.data_processor.validate_data(validation_columns)
        print(f"\nValidation Report:")
        print(f"  Total rows: {validation_report['total_rows']}")
        print(f"  Missing values: {validation_report['missing_values']}")
        
        # Clean data
        self.data_processor.clean_data(validation_columns)
    
    def prepare_features(self, feature_set: str = 'multi') -> tuple:
        """
        Prepare features for training.
        
        Args:
            feature_set (str): 'single' (Maths only) or 'multi' (Maths + Physics)
            
        Returns:
            tuple: (X, y) feature and target arrays
        """
        if feature_set == 'single':
            X, y = self.data_processor.get_features_and_target(
                ['Maths_Advanced'],
                'Software_Engineering_Final'
            )
        else:  # multi
            X, y = self.data_processor.get_features_and_target(
                ['Maths_Advanced', 'Physics'],
                'Software_Engineering_Final'
            )
        
        return X, y
    
    def train_level1_model(self) -> dict:
        """
        Train Level 1 Model: Single feature (Maths_Advanced).
        
        Returns:
            dict: Model results and metrics
        """
        print("\n" + "="*70)
        print("STEP 2: LEVEL 1 AI - SINGLE FEATURE MODEL (Maths_Advanced)")
        print("="*70)
        
        X, y = self.prepare_features('single')
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Train model
        level1_model = MarkPredictor()
        level1_model.fit(X_train, y_train)
        
        # Evaluate
        test_rmse = level1_model.evaluate(X_test, y_test)
        
        # Store results
        results = {
            'model': level1_model,
            'X_train': X_train,
            'X_test': X_test,
            'y_train': y_train,
            'y_test': y_test,
            'test_rmse': test_rmse,
            'formula': level1_model.get_formula()
        }
        
        self.models['level1'] = level1_model
        self.results['level1'] = results
        
        print(f"\nFormula: {results['formula']}")
        print(f"Test RMSE: {test_rmse:.4f}")
        
        return results
    
    def train_level2_model(self) -> dict:
        """
        Train Level 2 Model: Multi-feature (Maths_Advanced + Physics).
        
        Returns:
            dict: Model results and metrics
        """
        print("\n" + "="*70)
        print("STEP 3: LEVEL 2 AI - MULTI-FEATURE MODEL (Maths + Physics)")
        print("="*70)
        
        X, y = self.prepare_features('multi')
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Scale features
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train model
        level2_model = MarkPredictor()
        level2_model.fit(X_train_scaled, y_train)
        
        # Evaluate
        test_rmse = level2_model.evaluate(X_test_scaled, y_test)
        
        # Store results
        results = {
            'model': level2_model,
            'X_train_scaled': X_train_scaled,
            'X_test_scaled': X_test_scaled,
            'y_train': y_train,
            'y_test': y_test,
            'test_rmse': test_rmse,
            'formula': level2_model.get_formula()
        }
        
        self.models['level2'] = level2_model
        self.results['level2'] = results
        
        print(f"\nFormula: {results['formula']}")
        print(f"Test RMSE: {test_rmse:.4f}")
        
        return results
    
    def train_neural_network_model(self) -> dict:
        """
        Train Neural Network Model for non-linear patterns.
        
        Returns:
            dict: Model results and metrics
        """
        print("\n" + "="*70)
        print("STEP 4: NEURAL NETWORK MODEL")
        print("="*70)
        
        level2_results = self.results['level2']
        
        # Train neural network on same scaled data
        nn_model = NeuralNetworkPredictor(
            hidden_layers=(16, 8),
            max_iterations=1500,
            random_state=42
        )
        nn_model.fit(level2_results['X_train_scaled'], level2_results['y_train'])
        
        # Evaluate
        test_rmse = nn_model.evaluate(
            level2_results['X_test_scaled'],
            level2_results['y_test']
        )
        
        results = {
            'model': nn_model,
            'test_rmse': test_rmse
        }
        
        self.models['neural_network'] = nn_model
        self.results['neural_network'] = results
        
        print(f"Test RMSE: {test_rmse:.4f}")
        
        return results
    
    def run_automated_testing(self) -> None:
        """Run comprehensive automated tests on all models."""
        print("\n" + "="*70)
        print("STEP 5: AUTOMATED TESTING & VALIDATION")
        print("="*70)
        
        level2_results = self.results['level2']
        
        # Test Level 2 Linear Model
        print("\n📋 Testing Level 2 Linear Model:")
        test_results = run_comprehensive_tests(
            self.models['level2'],
            level2_results['X_train_scaled'],
            level2_results['y_train'],
            level2_results['X_test_scaled'],
            level2_results['y_test']
        )
        
        ModelValidator.print_metrics_report(test_results['train_metrics'])
        ModelValidator.print_metrics_report(test_results['test_metrics'])
        
        if test_results['overfitting_detected']:
            print(f"\n⚠️  Overfitting detected! (Ratio: {test_results['overfitting_ratio']:.2f})")
        else:
            print(f"\n✅ No overfitting detected. (Ratio: {test_results['overfitting_ratio']:.2f})")
        
        # Test Neural Network Model
        print("\n📋 Testing Neural Network Model:")
        nn_test_results = run_comprehensive_tests(
            self.models['neural_network'],
            level2_results['X_train_scaled'],
            level2_results['y_train'],
            level2_results['X_test_scaled'],
            level2_results['y_test']
        )
        
        ModelValidator.print_metrics_report(nn_test_results['train_metrics'])
        ModelValidator.print_metrics_report(nn_test_results['test_metrics'])
        
        self.results['testing'] = {
            'level2': test_results,
            'neural_network': nn_test_results
        }
    
    def run_bias_audit(self) -> None:
        """Run fairness and bias audit."""
        print("\n" + "="*70)
        print("STEP 6: BIAS AUDIT - FAIRNESS ANALYSIS")
        print("="*70)
        
        df_clean = self.data_processor.get_cleaned_dataframe()
        
        # Define groups for fairness analysis
        group_a = df_clean[df_clean['Physics'] > 70]
        group_b = df_clean[df_clean['Modern_History'] > 70]
        
        # Calculate pass rates (score >= 50)
        pass_rate_a = group_a['Software_Engineering_Final'].ge(50).mean()
        pass_rate_b = group_b['Software_Engineering_Final'].ge(50).mean()
        
        # Run fairness audit
        group1_results = {
            'pass_rate': pass_rate_a,
            'size': len(group_a)
        }
        group2_results = {
            'pass_rate': pass_rate_b,
            'size': len(group_b)
        }
        
        audit_report = BiasAuditor.audit_fairness(group1_results, group2_results)
        BiasAuditor.print_fairness_report(audit_report)
        
        self.results['bias_audit'] = audit_report
    
    def run_cross_validation(self) -> None:
        """Run cross-validation testing."""
        print("\n" + "="*70)
        print("STEP 7: CROSS-VALIDATION")
        print("="*70)
        
        X, y = self.prepare_features('multi')
        X_scaled = self.scaler.fit_transform(X)
        
        # Perform 5-fold cross-validation
        scores = cross_val_score(
            LinearRegression(),
            X_scaled,
            y,
            cv=5,
            scoring='neg_root_mean_squared_error'
        )
        
        cv_rmse = -scores.mean()
        cv_std = scores.std()
        
        print(f"\nCross-Validation RMSE: {cv_rmse:.4f} (+/- {cv_std:.4f})")
        print(f"Fold scores: {[-score for score in scores]}")
        
        self.results['cross_validation'] = {
            'cv_rmse': cv_rmse,
            'cv_std': cv_std,
            'fold_scores': -scores
        }
    
    def generate_final_report(self) -> None:
        """Generate and display final comprehensive report."""
        print("\n" + "="*70)
        print("FINAL SUMMARY REPORT")
        print("="*70)
        
        print(f"\n📊 Model Performance Comparison:")
        print(f"{'Model':<30} {'Test RMSE':<15}")
        print("-" * 45)
        print(f"{'Level 1 (Maths)':<30} {self.results['level1']['test_rmse']:<15.4f}")
        print(f"{'Level 2 (Maths+Physics)':<30} {self.results['level2']['test_rmse']:<15.4f}")
        print(f"{'Neural Network':<30} {self.results['neural_network']['test_rmse']:<15.4f}")
        print(f"{'Cross-Validation':<30} {self.results['cross_validation']['cv_rmse']:<15.4f}")
        
        # Determine best model
        rmse_values = {
            'Level 1': self.results['level1']['test_rmse'],
            'Level 2': self.results['level2']['test_rmse'],
            'Neural Network': self.results['neural_network']['test_rmse']
        }
        best_model = min(rmse_values, key=rmse_values.get)
        
        print(f"\n🏆 Best Performing Model: {best_model}")
        print(f"   RMSE: {rmse_values[best_model]:.4f}")
        
        # Fairness status
        audit_result = self.results['bias_audit']
        print(f"\n⚖️  Fairness Status:")
        print(f"   80% Rule (Disparate Impact): {'✅ PASSED' if audit_result['passed_80_rule'] else '⚠️ FAILED'}")
        print(f"   Ratio: {audit_result['disparate_impact_ratio']:.4f}")
        
        print("\n" + "="*70)
    
    def run_pipeline(self) -> None:
        """Execute the complete prediction pipeline."""
        try:
            self.setup_data()
            self.train_level1_model()
            self.train_level2_model()
            self.train_neural_network_model()
            self.run_automated_testing()
            self.run_bias_audit()
            self.run_cross_validation()
            self.generate_final_report()
            
            print("\n✅ PIPELINE COMPLETED SUCCESSFULLY")
            
        except Exception as e:
            print(f"\n❌ ERROR: {str(e)}")
            raise


def main():
    """Main entry point."""
    print("\n" + "🎓 "*35)
    print("ACADEMIC PREDICTOR - MACHINE LEARNING SYSTEM")
    print("Multi-Subject Academic Performance Prediction")
    print("🎓 "*35)
    
    predictor = AcademicPredictor(data_filepath='master_markbook.csv')
    predictor.run_pipeline()


if __name__ == '__main__':
    main()
