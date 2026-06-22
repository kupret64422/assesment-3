"""
Testing and Validation Module

This module provides comprehensive testing and evaluation functions
for the academic prediction system.
"""

import numpy as np
from typing import Dict, Tuple
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error


class ModelValidator:
    """
    Comprehensive model validation and testing framework.
    
    Provides methods for:
    - RMSE calculation
    - Model comparison
    - Overfitting detection
    - Performance metrics
    """
    
    @staticmethod
    def calculate_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Calculate Root Mean Squared Error.
        
        Args:
            y_true (np.ndarray): True values
            y_pred (np.ndarray): Predicted values
            
        Returns:
            float: RMSE value
        """
        return np.sqrt(mean_squared_error(y_true, y_pred))
    
    @staticmethod
    def calculate_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Calculate Mean Absolute Error.
        
        Args:
            y_true (np.ndarray): True values
            y_pred (np.ndarray): Predicted values
            
        Returns:
            float: MAE value
        """
        return mean_absolute_error(y_true, y_pred)
    
    @staticmethod
    def calculate_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Calculate R² (coefficient of determination).
        
        Args:
            y_true (np.ndarray): True values
            y_pred (np.ndarray): Predicted values
            
        Returns:
            float: R² value (0-1, higher is better)
        """
        return r2_score(y_true, y_pred)
    
    @staticmethod
    def detect_overfitting(train_rmse: float, test_rmse: float, 
                          threshold: float = 1.2) -> Tuple[bool, float]:
        """
        Detect if model is overfitting based on train/test RMSE ratio.
        
        Args:
            train_rmse (float): RMSE on training data
            test_rmse (float): RMSE on test data
            threshold (float): Overfitting threshold (test/train ratio)
            
        Returns:
            Tuple[bool, float]: (is_overfitting, ratio)
        """
        ratio = test_rmse / train_rmse if train_rmse > 0 else float('inf')
        is_overfitting = ratio > threshold
        return is_overfitting, ratio
    
    @staticmethod
    def generate_metrics_report(y_true: np.ndarray, 
                               y_pred: np.ndarray,
                               model_name: str = "Model") -> Dict:
        """
        Generate comprehensive metrics report.
        
        Args:
            y_true (np.ndarray): True values
            y_pred (np.ndarray): Predicted values
            model_name (str): Name of the model for reporting
            
        Returns:
            dict: Comprehensive metrics report
        """
        rmse = ModelValidator.calculate_rmse(y_true, y_pred)
        mae = ModelValidator.calculate_mae(y_true, y_pred)
        r2 = ModelValidator.calculate_r2(y_true, y_pred)
        
        report = {
            'model_name': model_name,
            'rmse': rmse,
            'mae': mae,
            'r2': r2,
            'mse': mean_squared_error(y_true, y_pred),
            'residuals': y_true - y_pred,
            'max_error': np.max(np.abs(y_true - y_pred)),
            'min_error': np.min(np.abs(y_true - y_pred))
        }
        
        return report
    
    @staticmethod
    def print_metrics_report(report: Dict) -> None:
        """
        Print formatted metrics report.
        
        Args:
            report (dict): Metrics report from generate_metrics_report
        """
        print(f"\n📊 Model Evaluation Report: {report['model_name']}")
        print("-" * 50)
        print(f"RMSE:         {report['rmse']:.4f}")
        print(f"MAE:          {report['mae']:.4f}")
        print(f"MSE:          {report['mse']:.4f}")
        print(f"R² Score:     {report['r2']:.4f}")
        print(f"Max Error:    {report['max_error']:.4f}")
        print(f"Min Error:    {report['min_error']:.4f}")
        print("-" * 50)


class BiasAuditor:
    """
    Comprehensive bias auditing and fairness testing.
    
    Implements multiple fairness metrics:
    - 80% Rule (Disparate Impact Ratio)
    - Demographic Parity
    - Equal Opportunity
    """
    
    @staticmethod
    def calculate_disparate_impact_ratio(pass_rate_group1: float, 
                                        pass_rate_group2: float) -> float:
        """
        Calculate 80% Rule disparate impact ratio.
        
        Args:
            pass_rate_group1 (float): Pass rate of first group (0-1)
            pass_rate_group2 (float): Pass rate of second group (0-1)
            
        Returns:
            float: Disparate impact ratio (should be >= 0.8 for compliance)
        """
        if pass_rate_group1 == 0:
            return 0.0
        return pass_rate_group2 / pass_rate_group1
    
    @staticmethod
    def calculate_demographic_parity(pred_rate_group1: float,
                                     pred_rate_group2: float) -> float:
        """
        Calculate demographic parity (selection rate difference).
        
        Smaller difference is better (ideal: 0).
        
        Args:
            pred_rate_group1 (float): Prediction rate of first group
            pred_rate_group2 (float): Prediction rate of second group
            
        Returns:
            float: Absolute difference in prediction rates
        """
        return abs(pred_rate_group1 - pred_rate_group2)
    
    @staticmethod
    def calculate_equal_opportunity(tpr_group1: float, 
                                   tpr_group2: float) -> float:
        """
        Calculate equal opportunity (true positive rate difference).
        
        Args:
            tpr_group1 (float): True positive rate of first group
            tpr_group2 (float): True positive rate of second group
            
        Returns:
            float: Absolute difference in true positive rates
        """
        return abs(tpr_group1 - tpr_group2)
    
    @staticmethod
    def audit_fairness(group1_results: Dict, group2_results: Dict,
                      threshold_80_rule: float = 0.8) -> Dict:
        """
        Comprehensive fairness audit.
        
        Args:
            group1_results (dict): Results for group 1 with 'pass_rate', 'size'
            group2_results (dict): Results for group 2 with 'pass_rate', 'size'
            threshold_80_rule (float): Threshold for 80% Rule
            
        Returns:
            dict: Fairness audit report
        """
        dir_ratio = BiasAuditor.calculate_disparate_impact_ratio(
            group1_results['pass_rate'],
            group2_results['pass_rate']
        )
        
        passed_80_rule = dir_ratio >= threshold_80_rule
        
        report = {
            'disparate_impact_ratio': dir_ratio,
            'passed_80_rule': passed_80_rule,
            'group1_size': group1_results['size'],
            'group1_pass_rate': group1_results['pass_rate'],
            'group2_size': group2_results['size'],
            'group2_pass_rate': group2_results['pass_rate'],
        }
        
        return report
    
    @staticmethod
    def print_fairness_report(report: Dict) -> None:
        """
        Print formatted fairness audit report.
        
        Args:
            report (dict): Fairness audit report
        """
        print("\n" + "="*60)
        print("FAIRNESS AUDIT REPORT")
        print("="*60)
        print(f"\nGroup 1:")
        print(f"  Sample Size: {report['group1_size']}")
        print(f"  Pass Rate:   {report['group1_pass_rate']:.1%}")
        
        print(f"\nGroup 2:")
        print(f"  Sample Size: {report['group2_size']}")
        print(f"  Pass Rate:   {report['group2_pass_rate']:.1%}")
        
        print(f"\n80% Rule (Disparate Impact):")
        print(f"  Ratio: {report['disparate_impact_ratio']:.4f}")
        
        if report['passed_80_rule']:
            print(f"  ✅ PASSED (ratio >= 0.8)")
        else:
            print(f"  ⚠️  FAILED (ratio < 0.8)")
        
        print("="*60)


def run_comprehensive_tests(predictor, X_train: np.ndarray, y_train: np.ndarray,
                           X_test: np.ndarray, y_test: np.ndarray) -> Dict:
    """
    Run comprehensive test suite on a model.
    
    Args:
        predictor: Trained predictor model
        X_train (np.ndarray): Training features
        y_train (np.ndarray): Training targets
        X_test (np.ndarray): Test features
        y_test (np.ndarray): Test targets
        
    Returns:
        dict: Complete test results
    """
    # Generate predictions
    y_train_pred = predictor.predict(X_train)
    y_test_pred = predictor.predict(X_test)
    
    # Calculate metrics
    train_report = ModelValidator.generate_metrics_report(
        y_train, y_train_pred, "Training Set"
    )
    test_report = ModelValidator.generate_metrics_report(
        y_test, y_test_pred, "Test Set"
    )
    
    # Detect overfitting
    is_overfitting, ratio = ModelValidator.detect_overfitting(
        train_report['rmse'], test_report['rmse']
    )
    
    return {
        'train_metrics': train_report,
        'test_metrics': test_report,
        'overfitting_detected': is_overfitting,
        'overfitting_ratio': ratio
    }
