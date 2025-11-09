"""
Data Preprocessing Module
Handles data cleaning, validation, and feature engineering
EXACT LOGIC from training notebook
"""

import pandas as pd
import numpy as np
import joblib
from typing import Dict
import os

class DataPreprocessor:
    """
    Comprehensive data preprocessing for lead scoring model
    Replicates exact preprocessing pipeline from training
    """
    
    def __init__(self, models_dir: str = "models"):
        """
        Initialize preprocessor
        
        Args:
            models_dir: Path to directory containing scaler.pkl and label_encoders.pkl
        """
        self.models_dir = models_dir
        self.scaler = None
        self.label_encoders = None
        
        # Define feature groups (from notebook)
        self.num_cols = [
            'usia', 'no_of_depend', 'ocpt_code', 'salary', 'obj_tahun',
            'top', 'principal', 'month_inst', 'grs_dp',
            'inst_salary_ratio', 'dp_principal_ratio'
        ]
        
        # Base categorical columns
        self.base_cat_cols = [
            'buss_unit', 'cust_sex', 'marital_stat', 'edu_type',
            'house_stat', 'cust_kec', 'cust_kel', 'cust_prov',
            'obj_brand', 'bpkb_same_name'
        ]
        
        # Derived categorical features
        self.derived_cat_cols = ['age_group', 'salary_group', 'contract_stage']
        
        # Minimum required columns
        self.required_base_cols = [
            'usia', 'no_of_depend', 'ocpt_code', 'salary', 'obj_tahun',
            'top', 'principal', 'month_inst', 'grs_dp',
            'buss_unit', 'cust_sex', 'marital_stat', 'edu_type',
            'house_stat', 'cust_prov', 'obj_brand', 'bpkb_same_name'
        ]
        
    def load_preprocessors(self):
        """Load saved scaler and label encoders"""
        scaler_path = os.path.join(self.models_dir, "scaler.pkl")
        encoders_path = os.path.join(self.models_dir, "label_encoders.pkl")
        
        # Load scaler
        if os.path.exists(scaler_path):
            self.scaler = joblib.load(scaler_path)
            print("✅ Scaler loaded")
        else:
            raise FileNotFoundError(f"Scaler not found at {scaler_path}")
        
        # Load label encoders
        if os.path.exists(encoders_path):
            self.label_encoders = joblib.load(encoders_path)
            print("✅ Label encoders loaded")
            print(f"   Available encoders: {list(self.label_encoders.keys())}")
        else:
            raise FileNotFoundError(f"Label encoders not found at {encoders_path}")
    
    def validate_data(self, df: pd.DataFrame) -> Dict:
        """
        Validate uploaded data structure and quality
        
        Returns:
            dict: Validation results with status and messages
        """
        validation_results = {
            'status': True,
            'messages': [],
            'warnings': []
        }
        
        # Check required columns
        missing_cols = set(self.required_base_cols) - set(df.columns)
        if missing_cols:
            validation_results['status'] = False
            validation_results['messages'].append(
                f"❌ Missing required columns: {', '.join(missing_cols)}"
            )
        
        # Check data types
        numeric_expected = ['usia', 'salary', 'principal', 'month_inst', 'grs_dp', 
                           'obj_tahun', 'top', 'ocpt_code', 'no_of_depend']
        for col in numeric_expected:
            if col in df.columns:
                if not pd.api.types.is_numeric_dtype(df[col]):
                    validation_results['warnings'].append(
                        f"⚠️ Column '{col}' should be numeric, found {df[col].dtype}"
                    )
        
        # Check missing values
        missing_pct = (df.isnull().sum() / len(df) * 100).round(2)
        high_missing = missing_pct[missing_pct > 10]
        if len(high_missing) > 0:
            validation_results['warnings'].append(
                f"⚠️ High missing values (>10%): {dict(high_missing)}"
            )
        
        # Check data range
        if 'usia' in df.columns:
            valid_age = df['usia'].notna()
            if valid_age.any():
                age_vals = df.loc[valid_age, 'usia']
                if (age_vals < 17).any() or (age_vals > 100).any():
                    validation_results['warnings'].append(
                        "⚠️ Age values outside expected range (17-100)"
                    )
        
        return validation_results
    
    def preprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Full preprocessing pipeline
        
        Args:
            df: Raw input dataframe
            
        Returns:
            Processed dataframe with all features (inference.py will select needed ones)
        """
        df = df.copy()
        
        # 1. Handle missing values FIRST
        df = self._handle_missing_values_initial(df)
        
        # 2. Feature Engineering
        df = self._engineer_features(df)
        
        # 3. Handle outliers
        df = self._handle_outliers(df)
        
        # 4. Handle missing values again
        df = self._handle_missing_values(df)
        
        # 5. Encode categorical features
        df = self._encode_features(df)
        
        # 6. Scale numerical features
        df = self._scale_features(df)
        
        # Return all features - inference.py will select what it needs
        return df
    
    def _handle_missing_values_initial(self, df: pd.DataFrame) -> pd.DataFrame:
        """Handle missing values in base columns before feature engineering"""
        # Numerical base columns
        base_num_cols = ['usia', 'no_of_depend', 'ocpt_code', 'salary', 'obj_tahun',
                         'top', 'principal', 'month_inst', 'grs_dp']
        
        for col in base_num_cols:
            if col in df.columns and df[col].isnull().any():
                median_val = df[col].median()
                df[col].fillna(median_val if not pd.isna(median_val) else 0, inplace=True)
        
        # Categorical base columns
        for col in self.base_cat_cols:
            if col in df.columns and df[col].isnull().any():
                mode_val = df[col].mode()
                fill_val = mode_val[0] if len(mode_val) > 0 else 'UNKNOWN'
                df[col].fillna(fill_val, inplace=True)
        
        return df
    
    def _engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create derived features"""
        # Financial ratios
        if {'month_inst', 'salary'}.issubset(df.columns):
            df['inst_salary_ratio'] = np.where(
                df['salary'] > 0,
                df['month_inst'] / df['salary'],
                0
            )
            df.loc[~np.isfinite(df['inst_salary_ratio']), 'inst_salary_ratio'] = 0
        
        if {'grs_dp', 'principal'}.issubset(df.columns):
            df['dp_principal_ratio'] = np.where(
                df['principal'] > 0,
                df['grs_dp'] / df['principal'],
                0
            )
            df.loc[~np.isfinite(df['dp_principal_ratio']), 'dp_principal_ratio'] = 0
        
        # Age groups
        if 'usia' in df.columns:
            age_cut = pd.cut(
                df['usia'], 
                bins=[0, 25, 35, 45, 55, 100],
                labels=[0, 1, 2, 3, 4],
                include_lowest=True
            )
            df['age_group'] = age_cut.cat.codes.replace(-1, 0).astype(int)
        
        # Salary groups
        if 'salary' in df.columns:
            salary_cut = pd.cut(
                df['salary'],
                bins=[0, 3000000, 5000000, 7000000, np.inf],
                labels=[0, 1, 2, 3],
                include_lowest=True
            )
            df['salary_group'] = salary_cut.cat.codes.replace(-1, 0).astype(int)
        
        # Contract stage
        if 'top' in df.columns:
            contract_cut = pd.cut(
                df['top'],
                bins=[0, 12, 24, 36, np.inf],
                labels=[0, 1, 2, 3],
                include_lowest=True
            )
            df['contract_stage'] = contract_cut.cat.codes.replace(-1, 0).astype(int)
        
        return df
    
    def _handle_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """Handle outliers"""
        cols_ratio = ["inst_salary_ratio", "dp_principal_ratio"]
        cols_money = ["salary", "month_inst", "grs_dp"]
        
        # Floor negative values
        for c in cols_ratio + cols_money:
            if c in df.columns:
                df.loc[df[c] < 0, c] = 0
        
        # Winsorize at p99
        for c in cols_money:
            if c in df.columns:
                cap = df[c].quantile(0.99)
                if not pd.isna(cap) and cap > 0:
                    df[c] = np.minimum(df[c], cap)
        
        return df
    
    def _handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Handle missing values after feature engineering"""
        # Numerical
        all_num_cols = self.num_cols
        for col in all_num_cols:
            if col in df.columns and df[col].isnull().any():
                median_val = df[col].median()
                df[col].fillna(median_val if not pd.isna(median_val) else 0, inplace=True)
        
        # Categorical
        all_cat_cols = self.base_cat_cols + self.derived_cat_cols
        for col in all_cat_cols:
            if col in df.columns and df[col].isnull().any():
                mode_val = df[col].mode()
                fill_val = mode_val[0] if len(mode_val) > 0 else 0
                df[col].fillna(fill_val, inplace=True)
        
        return df
    
    def _encode_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Encode categorical features using saved LabelEncoders"""
        if self.label_encoders is None:
            raise ValueError("Label encoders not loaded")
        
        # Only encode columns that exist in label_encoders
        for col, encoder in self.label_encoders.items():
            if col in df.columns:
                df[col] = df[col].astype(str)
                
                # Handle unseen categories
                unseen_mask = ~df[col].isin(encoder.classes_)
                if unseen_mask.any():
                    most_frequent = encoder.classes_[0]
                    df.loc[unseen_mask, col] = most_frequent
                    print(f"⚠️ '{col}': {unseen_mask.sum()} unseen → '{most_frequent}'")
                
                df[col] = encoder.transform(df[col])
        
        return df
    
    def _scale_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Scale numerical features"""
        if self.scaler is None:
            raise ValueError("Scaler not loaded")
        
        num_cols_present = [c for c in self.num_cols if c in df.columns]
        
        if num_cols_present:
            for col in num_cols_present:
                df[col] = df[col].replace([np.inf, -np.inf], 0).fillna(0)
            
            df[num_cols_present] = self.scaler.transform(df[num_cols_present])
        
        return df