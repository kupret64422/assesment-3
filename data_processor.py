"""
Data Processing Module for Academic Predictor

This module handles data loading, validation, cleaning, and preparation
for the machine learning pipeline.
"""

import pandas as pd
import numpy as np
from typing import Tuple, Optional


class DataProcessor:
    """
    Handles automated data wrangling, cleaning, and validation.
    
    This class manages:
    - CSV data import with error handling
    - Missing/invalid data identification and removal
    - Data validation against specified ranges
    - Train/test split preparation
    """
    
    def __init__(self, filepath: str, encoding: str = 'latin-1'):
        """
        Initialize the DataProcessor.
        
        Args:
            filepath (str): Path to the CSV file
            encoding (str): Encoding for CSV file (default: 'latin-1')
        """
        self.filepath = filepath
        self.encoding = encoding
        self.df_raw = None
        self.df_clean = None
        self.validation_report = {}
        
    def load_data(self) -> pd.DataFrame:
        """
        Load CSV data with error handling.
        
        Returns:
            pd.DataFrame: Raw data loaded from CSV
            
        Raises:
            FileNotFoundError: If file doesn't exist
            pd.errors.ParserError: If CSV parsing fails
        """
        try:
            self.df_raw = pd.read_csv(
                self.filepath, 
                sep=',', 
                encoding=self.encoding
            )
            print(f"✅ Successfully loaded {len(self.df_raw)} rows from {self.filepath}")
            return self.df_raw
        except FileNotFoundError:
            raise FileNotFoundError(f"CSV file not found: {self.filepath}")
        except pd.errors.ParserError as e:
            raise pd.errors.ParserError(f"Error parsing CSV: {e}")
    
    def validate_data(self, 
                     columns: list, 
                     valid_range: Tuple[int, int] = (0, 100)) -> dict:
        """
        Validate that specified columns are within valid range.
        
        Args:
            columns (list): Column names to validate
            valid_range (Tuple[int, int]): Acceptable range (min, max)
            
        Returns:
            dict: Validation report with statistics
        """
        if self.df_raw is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        report = {
            'total_rows': len(self.df_raw),
            'invalid_rows': 0,
            'missing_values': {},
            'out_of_range': {}
        }
        
        # Check for missing values
        for col in columns:
            missing = self.df_raw[col].isna().sum()
            report['missing_values'][col] = missing
        
        # Check for out-of-range values
        for col in columns:
            out_of_range = ((self.df_raw[col] < valid_range[0]) | 
                           (self.df_raw[col] > valid_range[1])).sum()
            report['out_of_range'][col] = out_of_range
        
        self.validation_report = report
        return report
    
    def clean_data(self, 
                   columns_to_validate: list,
                   valid_range: Tuple[int, int] = (0, 100)) -> pd.DataFrame:
        """
        Clean data by removing invalid/missing values.
        
        Args:
            columns_to_validate (list): Columns to check for validity
            valid_range (Tuple[int, int]): Acceptable range (min, max)
            
        Returns:
            pd.DataFrame: Cleaned data
        """
        if self.df_raw is None:
            self.load_data()
        
        print("\n📊 Data Cleaning Process:")
        print(f"Starting rows: {len(self.df_raw)}")
        
        # Remove rows with missing data
        self.df_clean = self.df_raw.dropna()
        print(f"After removing NaN: {len(self.df_clean)}")
        
        # Filter for valid ranges
        for col in columns_to_validate:
            self.df_clean = self.df_clean[
                self.df_clean[col].between(valid_range[0], valid_range[1])
            ]
            print(f"After validating {col}: {len(self.df_clean)}")
        
        print(f"✅ Final cleaned rows: {len(self.df_clean)}\n")
        
        return self.df_clean
    
    def get_features_and_target(self, 
                               feature_cols: list, 
                               target_col: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extract features and target variable.
        
        Args:
            feature_cols (list): Column names for features
            target_col (str): Column name for target variable
            
        Returns:
            Tuple[np.ndarray, np.ndarray]: Features and target arrays
        """
        if self.df_clean is None:
            raise ValueError("Data not cleaned. Call clean_data() first.")
        
        X = self.df_clean[feature_cols].values
        y = self.df_clean[target_col].values
        
        return X, y
    
    def get_cleaned_dataframe(self) -> pd.DataFrame:
        """Get the cleaned dataframe."""
        if self.df_clean is None:
            raise ValueError("Data not cleaned. Call clean_data() first.")
        return self.df_clean
    
    def print_summary(self) -> None:
        """Print summary statistics of cleaned data."""
        if self.df_clean is None:
            raise ValueError("Data not cleaned. Call clean_data() first.")
        
        print("\n📈 Data Summary:")
        print(self.df_clean.describe())
        print(f"\nColumns: {list(self.df_clean.columns)}")

    def get_data_dictionary(self, write_md: Optional[str] = None) -> dict:
        """
        Return a simple data dictionary for the dataset used by the project.

        Args:
            write_md (Optional[str]): If provided, write a markdown file to this path.

        Returns:
            dict: Mapping of column names to short descriptions.
        """
        data_dict = {
            'Maths_Advanced': 'int 0-100 — primary predictor used in Level 1 and Level 2 models',
            'Physics': 'int 0-100 — additional predictor used in Level 2 models',
            'Software_Engineering_Final': 'int 0-100 — target variable to predict',
            'Student_Name': 'string — record identity, excluded from training',
            'Modern_History': 'int 0-100 — kept for audit/fairness checks, not a predictor',
        }

        if write_md:
            try:
                with open(write_md, 'w', encoding='utf-8') as f:
                    f.write('# Data Dictionary\n\n')
                    for col, desc in data_dict.items():
                        f.write(f'- **{col}**: {desc}\n')
            except Exception as e:
                raise IOError(f'Unable to write data dictionary to {write_md}: {e}')

        return data_dict
