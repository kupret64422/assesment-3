"""
Model Prediction Module for Academic Predictor

This module contains machine learning models and prediction logic.
"""

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error
from typing import Tuple, Optional


class MarkPredictor:
    """
    Base predictor class for linear regression-based academic predictions.
    
    Attributes:
        model: The underlying scikit-learn LinearRegression model
        is_trained: Boolean flag indicating if model has been trained
        coef: Model coefficient (weight)
        intercept: Model intercept (bias)
    """
    
    def __init__(self):
        """Initialize the MarkPredictor with a LinearRegression model."""
        self.model = LinearRegression()
        self.is_trained = False
        self.coef = None
        self.intercept = None
        self.training_rmse = None
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        Train the model on provided data.
        
        Args:
            X (np.ndarray): Feature matrix (shape: n_samples x n_features)
            y (np.ndarray): Target vector (shape: n_samples,)
        """
        self.model.fit(X, y)
        self.is_trained = True
        
        # Store coefficients
        self.coef = self.model.coef_
        self.intercept = self.model.intercept_
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions using the trained model.
        
        Args:
            X (np.ndarray): Feature matrix
            
        Returns:
            np.ndarray: Predictions
            
        Raises:
            ValueError: If model hasn't been trained yet
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        return self.model.predict(X)
    
    def evaluate(self, X: np.ndarray, y_true: np.ndarray) -> float:
        """
        Evaluate model performance using RMSE.
        
        Args:
            X (np.ndarray): Feature matrix
            y_true (np.ndarray): True target values
            
        Returns:
            float: Root Mean Squared Error
        """
        y_pred = self.predict(X)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        return rmse
    
    def get_formula(self) -> str:
        """
        Get the model formula as a string.
        
        Returns:
            str: Model formula in format "y = w*x + b"
        """
        if not self.is_trained:
            raise ValueError("Model must be trained first")
        
        if len(self.coef) == 1:
            # Single feature
            return f"y = {self.coef[0]:.4f}*x + {self.intercept:.4f}"
        else:
            # Multiple features
            formula = "y = "
            for i, coef in enumerate(self.coef):
                formula += f"{coef:.4f}*x{i+1} "
            formula += f"+ {self.intercept:.4f}"
            return formula


class NeuralNetworkPredictor:
    """
    Neural Network-based predictor for more complex patterns.
    
    Uses MLPRegressor (Multi-layer Perceptron) for non-linear predictions.
    """
    
    def __init__(self, hidden_layers: Tuple[int, ...] = (16, 8), 
                 max_iterations: int = 1500, random_state: int = 42):
        """
        Initialize the Neural Network predictor.
        
        Args:
            hidden_layers (Tuple[int, ...]): Architecture of hidden layers
            max_iterations (int): Maximum training iterations
            random_state (int): Random seed for reproducibility
        """
        self.model = MLPRegressor(
            hidden_layer_sizes=hidden_layers,
            max_iter=max_iterations,
            random_state=random_state,
            early_stopping=True,
            validation_fraction=0.2
        )
        self.is_trained = False
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        Train the neural network.
        
        Args:
            X (np.ndarray): Feature matrix
            y (np.ndarray): Target vector
        """
        self.model.fit(X, y)
        self.is_trained = True
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions using the trained network.
        
        Args:
            X (np.ndarray): Feature matrix
            
        Returns:
            np.ndarray: Predictions
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        return self.model.predict(X)
    
    def evaluate(self, X: np.ndarray, y_true: np.ndarray) -> float:
        """
        Evaluate model performance using RMSE.
        
        Args:
            X (np.ndarray): Feature matrix
            y_true (np.ndarray): True target values
            
        Returns:
            float: Root Mean Squared Error
        """
        y_pred = self.predict(X)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        return rmse
