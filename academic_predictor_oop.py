"""
Academic Predictor Orchestrator

This module serves as the main orchestrator for the machine learning pipeline,
integrating data processing, model training, and evaluation.
"""

import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from typing import Dict, Tuple, Optional

from data_processor import DataProcessor
from predictors import MarkPredictor, NeuralNetworkPredictor


class AcademicPredictor:
    """
    Main orchestrator for the academic prediction system.
    
    Manages the entire pipeline:
    - Data loading and cleaning
    - Model training with different feature sets
    - Model evaluation and comparison
    - Bias auditing
    - Cross-validation testing
    """
    
    def __init__(self, data_filepath: str):
        """
        Initialize the Academic Predictor.
        
        Args:
            data_filepath (str): Path to the CSV data file
        """
        self.data_processor = DataProcessor(data_filepath)
        self.models = {}
        self.scalers = {}
        self.results = {}
        self.X_data = {}
        self.y_data = None
    
    def load_and_clean_data(self, 
                           validate_cols: list,
                           valid_range: Tuple[int, int] = (0, 100)) -> None:
        """
        Load and clean the dataset.
        
        Args:
            validate_cols (list): Columns to validate for range
            valid_range (Tuple[int, int]): Valid range for marks (0-100)
        """
        self.data_processor.load_data()
        self.data_processor.validate_data(validate_cols, valid_range)
        self.data_processor.clean_data(validate_cols, valid_range)
        self.data_processor.print_summary()
    
    def prepare_level1_model(self, 
                            feature_col: str, 
                            target_col: str,
                            test_size: float = 0.2,
                            random_state: int = 42) -> None:
        """
        Prepare and train Level 1 model (single feature).
        
        Args:
            feature_col (str): Single feature column name
            target_col (str): Target column name
            test_size (float): Test set proportion
            random_state (int): Random seed
        """
        print("\n" + "="*60)
        print("LEVEL 1 MODEL: Single Feature (Maths_Advanced)")
        print("="*60)
        
        X, y = self.data_processor.get_features_and_target([feature_col], target_col)
        self.y_data = y
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        # Train model
        model = MarkPredictor()
        model.fit(X_train, y_train)
        
        # Evaluate
        rmse = model.evaluate(X_test, y_test)
        
        # Store results
        self.models['level1'] = model
        self.X_data['level1_train'] = X_train
        self.X_data['level1_test'] = X_test
        self.results['level1_rmse'] = rmse
        
        print(f"\n✅ Level 1 Model Trained")
        print(f"Formula: {model.get_formula()}")
        print(f"RMSE: {rmse:.4f}")
    
    def prepare_level2_model(self, 
                            feature_cols: list, 
                            target_col: str,
                            test_size: float = 0.2,
                            random_state: int = 42) -> None:
        """
        Prepare and train Level 2 model (multi-feature with scaling).
        
        Args:
            feature_cols (list): List of feature column names
            target_col (str): Target column name
            test_size (float): Test set proportion
            random_state (int): Random seed
        """
        print("\n" + "="*60)
        print("LEVEL 2 MODEL: Multi-Feature (Maths_Advanced + Physics)")
        print("="*60)
        
        X, y = self.data_processor.get_features_and_target(feature_cols, target_col)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        # Scale data
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Train model
        model = MarkPredictor()
        model.fit(X_train_scaled, y_train)
        
        # Evaluate
        rmse = model.evaluate(X_test_scaled, y_test)
        
        # Store results
        self.models['level2'] = model
        self.scalers['level2'] = scaler
        self.X_data['level2_train'] = X_train_scaled
        self.X_data['level2_test'] = X_test_scaled
        self.results['level2_rmse'] = rmse
        
        print(f"\n✅ Level 2 Model Trained")
        print(f"Features scaled and normalized")
        print(f"RMSE: {rmse:.4f}")
    
    def train_neural_network(self, 
                            feature_cols: list, 
                            target_col: str,
                            test_size: float = 0.2,
                            random_state: int = 42) -> None:
        """
        Train a Neural Network model for comparison.
        
        Args:
            feature_cols (list): Feature column names
            target_col (str): Target column name
            test_size (float): Test set proportion
            random_state (int): Random seed
        """
        print("\n" + "="*60)
        print("NEURAL NETWORK MODEL: Multi-Feature")
        print("="*60)
        
        X, y = self.data_processor.get_features_and_target(feature_cols, target_col)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        # Scale data
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Train model
        model = NeuralNetworkPredictor()
        model.fit(X_train_scaled, y_train)
        
        # Evaluate
        rmse = model.evaluate(X_test_scaled, y_test)
        
        # Store results
        self.models['neural_network'] = model
        self.results['neural_network_rmse'] = rmse
        
        print(f"\n✅ Neural Network Trained")
        print(f"Architecture: (16, 8)")
        print(f"RMSE: {rmse:.4f}")
    
    def perform_cross_validation(self, 
                                feature_cols: list,
                                target_col: str,
                                cv_folds: int = 5) -> float:
        """
        Perform cross-validation to assess model generalization.
        
        Args:
            feature_cols (list): Feature column names
            target_col (str): Target column name
            cv_folds (int): Number of cross-validation folds
            
        Returns:
            float: Cross-validation RMSE
        """
        print("\n" + "="*60)
        print(f"CROSS-VALIDATION: {cv_folds}-Fold")
        print("="*60)
        
        X, y = self.data_processor.get_features_and_target(feature_cols, target_col)
        
        # Scale entire dataset
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Perform cross-validation
        scores = cross_val_score(
            LinearRegression(),
            X_scaled,
            y,
            cv=cv_folds,
            scoring='neg_root_mean_squared_error'
        )
        
        # Convert to positive RMSE
        cv_rmse = -scores.mean()
        cv_std = scores.std()
        
        # Store results
        self.results['cross_validation_rmse'] = cv_rmse
        self.results['cross_validation_std'] = cv_std
        
        print(f"\n✅ Cross-Validation Complete")
        print(f"Mean RMSE: {cv_rmse:.4f}")
        print(f"Std Dev: {cv_std:.4f}")
        
        return cv_rmse
    
    def audit_bias(self, 
                   group_col_a: str, 
                   group_threshold_a: float,
                   group_col_b: str, 
                   group_threshold_b: float,
                   target_col: str,
                   pass_threshold: float = 50.0,
                   min_ratio: float = 0.8) -> Dict:
        """
        Perform 80% Rule bias audit on model predictions.
        
        Args:
            group_col_a (str): Column for first group (e.g., 'Physics')
            group_threshold_a (float): Threshold for group A (e.g., 70)
            group_col_b (str): Column for second group (e.g., 'Modern_History')
            group_threshold_b (float): Threshold for group B (e.g., 70)
            target_col (str): Target prediction column
            pass_threshold (float): Score threshold for "pass" (default: 50)
            min_ratio (float): Minimum acceptable ratio (default: 0.8)
            
        Returns:
            dict: Audit report
        """
        print("\n" + "="*60)
        print("BIAS AUDIT: 80% Rule Disparate Impact Analysis")
        print("="*60)
        
        df = self.data_processor.get_cleaned_dataframe()
        
        # Define groups
        group_a = df[df[group_col_a] > group_threshold_a]
        group_b = df[df[group_col_b] > group_threshold_b]
        
        # Calculate pass rates
        pass_rate_a = group_a[target_col].ge(pass_threshold).mean()
        pass_rate_b = group_b[target_col].ge(pass_threshold).mean()
        
        # Calculate disparate impact ratio
        disparate_impact_ratio = pass_rate_b / pass_rate_a if pass_rate_a != 0 else 0
        
        # Audit result
        audit_passed = disparate_impact_ratio >= min_ratio
        
        report = {
            'group_a_size': len(group_a),
            'group_a_pass_rate': pass_rate_a,
            'group_b_size': len(group_b),
            'group_b_pass_rate': pass_rate_b,
            'disparate_impact_ratio': disparate_impact_ratio,
            'audit_passed': audit_passed
        }
        
        # Store results
        self.results['bias_audit'] = report
        
        print(f"\nGroup A ({group_col_a} > {group_threshold_a}): {len(group_a)} students")
        print(f"  Pass Rate: {pass_rate_a:.1%}")
        print(f"\nGroup B ({group_col_b} > {group_threshold_b}): {len(group_b)} students")
        print(f"  Pass Rate: {pass_rate_b:.1%}")
        print(f"\nDisparate Impact Ratio: {disparate_impact_ratio:.4f}")
        
        if audit_passed:
            print(f"✅ AUDIT PASSED (ratio >= {min_ratio})")
        else:
            print(f"⚠️  AUDIT FAILED (ratio < {min_ratio})")
        
        return report
    
    def print_summary(self) -> None:
        """Print comprehensive summary of all results."""
        print("\n" + "="*60)
        print("FINAL MODEL PERFORMANCE SUMMARY")
        print("="*60)
        
        if 'level1_rmse' in self.results:
            print(f"Level 1 RMSE:            {self.results['level1_rmse']:.4f}")
        if 'level2_rmse' in self.results:
            print(f"Level 2 RMSE:            {self.results['level2_rmse']:.4f}")
        if 'neural_network_rmse' in self.results:
            print(f"Neural Network RMSE:     {self.results['neural_network_rmse']:.4f}")
        if 'cross_validation_rmse' in self.results:
            print(f"Cross-Validation RMSE:   {self.results['cross_validation_rmse']:.4f}")
        
        print("="*60)
    
    def get_results(self) -> Dict:
        """Get all results."""
        return self.results

    def run_pipeline(self) -> None:
        """Execute the full academic prediction pipeline."""
        self.load_and_clean_data(
            validate_cols=['Maths_Advanced', 'Physics', 'Software_Engineering_Final'],
            valid_range=(0, 100)
        )

        self.prepare_level1_model(
            feature_col='Maths_Advanced',
            target_col='Software_Engineering_Final'
        )

        self.prepare_level2_model(
            feature_cols=['Maths_Advanced', 'Physics'],
            target_col='Software_Engineering_Final'
        )

        self.train_neural_network(
            feature_cols=['Maths_Advanced', 'Physics'],
            target_col='Software_Engineering_Final'
        )

        self.perform_cross_validation(
            feature_cols=['Maths_Advanced', 'Physics'],
            target_col='Software_Engineering_Final',
            cv_folds=5
        )

        self.audit_bias(
            group_col_a='Physics',
            group_threshold_a=70,
            group_col_b='Modern_History',
            group_threshold_b=70,
            target_col='Software_Engineering_Final',
            pass_threshold=50.0,
            min_ratio=0.8
        )

        self.print_summary()


if __name__ == '__main__':
    predictor = AcademicPredictor('master_markbook.csv')
    predictor.run_pipeline()
