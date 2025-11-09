"""
Model Inference Module
Two-stage XGBoost prediction pipeline
"""

import xgboost as xgb
import pandas as pd
import numpy as np
import json
from pathlib import Path
from typing import Tuple, Dict

class TwoStagePredictor:
    """
    Two-stage prediction system for lead scoring
    Stage 1: Booking Prediction (BOOKING vs NO_BOOKING)
    Stage 2: Channel Recommendation (PHONE vs VISIT)
    """
    
    def __init__(self, models_dir: str = "models"):
        """
        Initialize predictor
        
        Args:
            models_dir: Path to directory containing model artifacts
        """
        self.models_dir = Path(models_dir)
        self.stage1_model = None
        self.stage2_model = None
        self.stage1_meta = None
        self.stage2_meta = None
        
    def load_models(self):
        """Load both stage models and metadata"""
        
        # Load Stage 1
        stage1_path = self.models_dir / "stage1_booking"
        self.stage1_model = xgb.Booster()
        self.stage1_model.load_model(str(stage1_path / "model.json"))
        
        with open(stage1_path / "meta.json", 'r') as f:
            self.stage1_meta = json.load(f)
        
        print(f"✅ Stage 1 model loaded")
        print(f"   - Threshold: {self.stage1_meta.get('threshold', 'N/A')}")
        print(f"   - Features: {len(self.stage1_meta.get('feature_names', []))}")
        
        # Load Stage 2
        stage2_path = self.models_dir / "stage2_channel"
        self.stage2_model = xgb.Booster()
        self.stage2_model.load_model(str(stage2_path / "model.json"))
        
        with open(stage2_path / "meta.json", 'r') as f:
            self.stage2_meta = json.load(f)
        
        print(f"✅ Stage 2 model loaded")
        print(f"   - Threshold: {self.stage2_meta.get('threshold', 'N/A')}")
        print(f"   - Features: {len(self.stage2_meta.get('feature_names', []))}")
    
    def predict_stage1(self, X: pd.DataFrame) -> np.ndarray:
        """
        Stage 1: Predict booking probability
        
        Args:
            X: Preprocessed features (24 columns)
            
        Returns:
            Array of booking probabilities
        """
        # Validate features
        expected_features = self.stage1_meta.get('feature_names', [])
        if expected_features and list(X.columns) != expected_features:
            print("⚠️ Feature mismatch in Stage 1")
            print(f"   Expected: {len(expected_features)} features")
            print(f"   Got: {len(X.columns)} features")
        
        dmatrix = xgb.DMatrix(X)
        proba = self.stage1_model.predict(dmatrix)
        return proba
    
    def predict_stage2(self, X: pd.DataFrame, booking_proba: np.ndarray) -> np.ndarray:
        """
        Stage 2: Predict optimal channel (PHONE vs VISIT)
        
        Args:
            X: Preprocessed features (24 columns)
            booking_proba: Stage 1 predictions (booking probabilities)
            
        Returns:
            Array of channel probabilities (probability of VISIT)
        """
        # Add booking_proba as additional feature
        X_stage2 = X.copy()
        X_stage2['booking_proba'] = booking_proba
        
        # Validate features
        expected_features = self.stage2_meta.get('feature_names', [])
        if expected_features:
            # Reorder columns to match training
            try:
                X_stage2 = X_stage2[expected_features]
            except KeyError as e:
                print(f"⚠️ Missing features in Stage 2: {e}")
        
        dmatrix = xgb.DMatrix(X_stage2)
        proba = self.stage2_model.predict(dmatrix)
        return proba
    
    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Full two-stage prediction pipeline
        
        Args:
            X: Preprocessed feature dataframe (24 columns)
            
        Returns:
            DataFrame with predictions and recommendations
        """
        # Stage 1: Booking prediction
        booking_proba = self.predict_stage1(X)
        
        # Get threshold from metadata
        threshold_stage1 = self.stage1_meta.get('threshold', 0.5)
        booking_pred = (booking_proba >= threshold_stage1).astype(int)
        
        # Stage 2: Channel recommendation
        channel_proba = self.predict_stage2(X, booking_proba)
        
        # Get threshold from metadata
        threshold_stage2 = self.stage2_meta.get('threshold', 0.5)
        channel_pred = (channel_proba >= threshold_stage2).astype(int)
        
        # Create results dataframe
        results = pd.DataFrame({
            'booking_proba': booking_proba,
            'predicted_booking': np.where(booking_pred, 'BOOKING', 'NO_BOOKING'),
            'channel_proba': channel_proba,
            'recommended_channel': np.where(channel_pred, 'VISIT', 'PHONE')
        })
        
        # Calculate priority score (weighted combination)
        results['priority_score'] = self._calculate_priority(
            booking_proba, 
            channel_proba,
            booking_pred
        )
        
        # Assign priority level
        results['priority_level'] = pd.cut(
            results['priority_score'],
            bins=[0, 0.4, 0.7, 1.0],
            labels=['LOW', 'MEDIUM', 'HIGH'],
            include_lowest=True
        )
        
        return results
    
    def _calculate_priority(self, booking_proba, channel_proba, booking_pred):
        """
        Calculate overall priority score
        
        Priority logic:
        - High booking probability = higher priority
        - VISIT channel = slightly higher priority than PHONE
        - Non-booking predictions = lower priority
        """
        # Base priority from booking probability (70% weight)
        priority = booking_proba * 0.7
        
        # Add channel consideration (30% weight)
        priority += channel_proba * 0.3
        
        # Penalize non-booking predictions
        priority = np.where(booking_pred == 0, priority * 0.5, priority)
        
        return priority
    
    def get_capacity_recommendations(self, results: pd.DataFrame, capacity: float = 0.80):
        """
        Get top recommendations based on capacity constraint
        
        Args:
            results: DataFrame with predictions
            capacity: Fraction of total customers to follow up (0-1)
            
        Returns:
            Filtered DataFrame with top priority customers
        """
        n = len(results)
        k = int(np.floor(capacity * n))
        
        # Sort by priority score
        results_sorted = results.sort_values('priority_score', ascending=False).reset_index(drop=True)
        
        # Mark selected customers
        results_sorted['selected_for_execution'] = 0
        results_sorted.loc[:k-1, 'selected_for_execution'] = 1
        
        # Get execution summary
        exec_df = results_sorted[results_sorted['selected_for_execution'] == 1].copy()
        
        summary = {
            'total_customers': n,
            'capacity': capacity,
            'selected_count': k,
            'phone_count': (exec_df['recommended_channel'] == 'PHONE').sum(),
            'visit_count': (exec_df['recommended_channel'] == 'VISIT').sum(),
            'expected_bookings': exec_df['booking_proba'].sum(),
            'avg_booking_proba': exec_df['booking_proba'].mean()
        }
        
        return results_sorted, summary
