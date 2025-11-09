"""
Model Inference Module
Two-stage XGBoost prediction pipeline
Features exactly match training notebook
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
    
    Note: Stage 2 does NOT use booking_proba as feature
    (as per actual training in notebook)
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
        print(f"   Threshold: {self.stage1_meta.get('threshold', 'N/A')}")
        print(f"   Features: {len(self.stage1_meta.get('feature_names', []))}")
        
        # Load Stage 2
        stage2_path = self.models_dir / "stage2_channel"
        self.stage2_model = xgb.Booster()
        self.stage2_model.load_model(str(stage2_path / "model.json"))
        
        with open(stage2_path / "meta.json", 'r') as f:
            self.stage2_meta = json.load(f)
        
        print(f"✅ Stage 2 model loaded")
        print(f"   Threshold: {self.stage2_meta.get('threshold', 'N/A')}")
        print(f"   Features: {len(self.stage2_meta.get('feature_names', []))}")
    
    def predict_stage1(self, X: pd.DataFrame) -> np.ndarray:
        """
        Stage 1: Predict booking probability
        
        Args:
            X: Preprocessed features (all available)
            
        Returns:
            Array of booking probabilities
        """
        # Get expected features from metadata
        expected_features = self.stage1_meta.get('feature_names', [])
        
        if not expected_features:
            raise ValueError("No feature_names found in stage1 metadata")
        
        # Add missing features with 0
        missing_features = set(expected_features) - set(X.columns)
        if missing_features:
            print(f"⚠️ Stage 1 - Adding missing features: {missing_features}")
            X_temp = X.copy()
            for col in missing_features:
                X_temp[col] = 0
        else:
            X_temp = X
        
        # Select and reorder columns to match training EXACTLY
        X_ordered = X_temp[expected_features].copy()
        
        print(f"✅ Stage 1 input: {X_ordered.shape}")
        print(f"   First 5 features: {list(X_ordered.columns[:5])}")
        
        dmatrix = xgb.DMatrix(X_ordered)
        proba = self.stage1_model.predict(dmatrix)
        return proba
    
    def predict_stage2(self, X: pd.DataFrame, booking_proba: np.ndarray = None) -> np.ndarray:
        """
        Stage 2: Predict optimal channel (PHONE vs VISIT)
        
        Args:
            X: Preprocessed features (all available)
            booking_proba: Stage 1 predictions (NOT USED as feature in model)
            
        Returns:
            Array of channel probabilities (probability of VISIT)
        """
        # NOTE: Model was trained WITHOUT booking_proba as feature
        # So we don't add it here
        
        # Get expected features from metadata
        expected_features = self.stage2_meta.get('feature_names', [])
        
        if not expected_features:
            raise ValueError("No feature_names found in stage2 metadata")
        
        # Add missing features with 0
        missing_features = set(expected_features) - set(X.columns)
        if missing_features:
            print(f"⚠️ Stage 2 - Adding missing features: {missing_features}")
            X_temp = X.copy()
            for col in missing_features:
                X_temp[col] = 0
        else:
            X_temp = X
        
        # Select and reorder columns to match training EXACTLY
        X_ordered = X_temp[expected_features].copy()
        
        print(f"✅ Stage 2 input: {X_ordered.shape}")
        print(f"   First 5 features: {list(X_ordered.columns[:5])}")
        
        dmatrix = xgb.DMatrix(X_ordered)
        proba = self.stage2_model.predict(dmatrix)
        return proba
    
    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Full two-stage prediction pipeline
        
        Args:
            X: Preprocessed feature dataframe (all features)
            
        Returns:
            DataFrame with predictions and recommendations
        """
        print("\n" + "="*60)
        print("STARTING TWO-STAGE PREDICTION")
        print("="*60)
        
        # Stage 1: Booking prediction
        print("\n🎯 Stage 1: Booking Prediction")
        booking_proba = self.predict_stage1(X)
        
        threshold_stage1 = self.stage1_meta.get('threshold', 0.5)
        booking_pred = (booking_proba >= threshold_stage1).astype(int)
        
        print(f"   Threshold: {threshold_stage1:.4f}")
        print(f"   Predicted BOOKING: {booking_pred.sum():,} ({booking_pred.sum()/len(booking_pred)*100:.1f}%)")
        
        # Stage 2: Channel recommendation
        print("\n🎯 Stage 2: Channel Recommendation")
        channel_proba = self.predict_stage2(X, booking_proba)
        
        threshold_stage2 = self.stage2_meta.get('threshold', 0.5)
        channel_pred = (channel_proba >= threshold_stage2).astype(int)
        
        print(f"   Threshold: {threshold_stage2:.4f}")
        print(f"   Recommended VISIT: {channel_pred.sum():,} ({channel_pred.sum()/len(channel_pred)*100:.1f}%)")
        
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
        
        print("\n" + "="*60)
        print("PREDICTION COMPLETE")
        print("="*60)
        print(f"Total customers: {len(results):,}")
        print(f"HIGH priority: {(results['priority_level']=='HIGH').sum():,}")
        print(f"MEDIUM priority: {(results['priority_level']=='MEDIUM').sum():,}")
        print(f"LOW priority: {(results['priority_level']=='LOW').sum():,}")
        
        return results
    
    def _calculate_priority(self, booking_proba, channel_proba, booking_pred):
        """
        Calculate overall priority score
        
        Weighted combination:
        - 70% booking probability
        - 30% channel probability
        - Penalty for NO_BOOKING predictions (50% reduction)
        """
        priority = booking_proba * 0.7 + channel_proba * 0.3
        
        # Apply penalty for customers unlikely to book
        priority = np.where(booking_pred == 0, priority * 0.5, priority)
        
        return priority
    
    def get_capacity_recommendations(self, results: pd.DataFrame, capacity: float = 0.80):
        """
        Get top recommendations based on capacity constraint
        
        Args:
            results: DataFrame from predict()
            capacity: Fraction of customers to select (0-1)
            
        Returns:
            Tuple of (filtered_results, summary_dict)
        """
        n = len(results)
        k = int(np.floor(capacity * n))
        
        # Sort by priority score
        results_sorted = results.sort_values('priority_score', ascending=False).reset_index(drop=True)
        
        # Mark selected customers
        results_sorted['selected_for_execution'] = 0
        results_sorted.loc[:k-1, 'selected_for_execution'] = 1
        
        # Get execution subset
        exec_df = results_sorted[results_sorted['selected_for_execution'] == 1].copy()
        
        # Calculate summary statistics
        summary = {
            'total_customers': n,
            'capacity': capacity,
            'selected_count': k,
            'phone_count': (exec_df['recommended_channel'] == 'PHONE').sum(),
            'visit_count': (exec_df['recommended_channel'] == 'VISIT').sum(),
            'expected_bookings': exec_df['booking_proba'].sum(),
            'avg_booking_proba': exec_df['booking_proba'].mean(),
            'high_priority_count': (exec_df['priority_level'] == 'HIGH').sum(),
            'medium_priority_count': (exec_df['priority_level'] == 'MEDIUM').sum(),
            'low_priority_count': (exec_df['priority_level'] == 'LOW').sum()
        }
        
        print("\n" + "="*60)
        print("CAPACITY FILTERING APPLIED")
        print("="*60)
        print(f"Capacity: {capacity*100:.0f}%")
        print(f"Selected: {summary['selected_count']:,} / {summary['total_customers']:,}")
        print(f"PHONE: {summary['phone_count']:,} | VISIT: {summary['visit_count']:,}")
        print(f"Expected bookings: {summary['expected_bookings']:.1f}")
        print("="*60)
        
        return results_sorted, summary