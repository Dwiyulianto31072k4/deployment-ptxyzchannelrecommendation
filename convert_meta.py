"""
Convert PKL metadata to JSON format
"""
import pickle
import json
import os

# Paths
stage1_pkl = 'models/stage1_booking/xgb_stage1_metadata.pkl'
stage2_pkl = 'models/stage2_channel/xgb_stage2_metadata.pkl'

stage1_json = 'models/stage1_booking/meta.json'
stage2_json = 'models/stage2_channel/meta.json'

def convert_pkl_to_json(pkl_path, json_path, stage_name):
    """Convert pickle metadata to JSON"""
    
    # Load PKL
    print(f"📂 Loading {pkl_path}...")
    with open(pkl_path, 'rb') as f:
        meta_pkl = pickle.load(f)
    
    print(f"   Type: {type(meta_pkl)}")
    print(f"   Keys: {list(meta_pkl.keys()) if isinstance(meta_pkl, dict) else 'Not a dict'}")
    
    # Convert to JSON-compatible format
    if isinstance(meta_pkl, dict):
        meta_json = {
            'threshold': float(meta_pkl.get('threshold', 0.5)),
            'feature_names': list(meta_pkl.get('feature_names', [])),
            'model_type': str(meta_pkl.get('model_type', 'XGBoost')),
            'stage': stage_name
        }
    else:
        print(f"⚠️  Warning: PKL is not a dict, creating default meta")
        meta_json = {
            'threshold': 0.5,
            'feature_names': [],
            'model_type': 'XGBoost',
            'stage': stage_name
        }
    
    # Save as JSON
    with open(json_path, 'w') as f:
        json.dump(meta_json, f, indent=2)
    
    print(f"✅ Saved to {json_path}")
    print(f"   Threshold: {meta_json['threshold']}")
    print(f"   Features: {len(meta_json['feature_names'])}")
    print()

# Convert both stages
try:
    print("=" * 60)
    print("STAGE 1: Booking Prediction")
    print("=" * 60)
    convert_pkl_to_json(stage1_pkl, stage1_json, 'booking_prediction')
    
    print("=" * 60)
    print("STAGE 2: Channel Recommendation")
    print("=" * 60)
    convert_pkl_to_json(stage2_pkl, stage2_json, 'channel_prediction')
    
    print("=" * 60)
    print("✅ ALL DONE! Files created:")
    print(f"   - {stage1_json}")
    print(f"   - {stage2_json}")
    print("=" * 60)
    
except FileNotFoundError as e:
    print(f"❌ Error: {e}")
    print("\n💡 Make sure PKL files exist in models/ folders")
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()