"""
Lead Scoring Dashboard - Main Application
Two-Stage ML Prediction System for Sales Optimization
"""

import streamlit as st
import pandas as pd
import numpy as np
import sys
from pathlib import Path
import traceback

# Add project root to path
sys.path.append(str(Path(__file__).parent))

from utils.preprocessing import DataPreprocessor
from utils.inference import TwoStagePredictor
from utils.visualization import (
    plot_booking_distribution,
    plot_channel_distribution,
    plot_priority_distribution,
    plot_channel_by_priority,
    plot_scatter_probabilities,
    create_summary_stats_cards
)

# Page configuration
st.set_page_config(
    page_title="Lead Scoring Dashboard",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 10px;
        color: white;
        margin-bottom: 20px;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .metric-value {
        font-size: 36px;
        font-weight: bold;
        margin: 10px 0;
    }
    .metric-label {
        font-size: 14px;
        opacity: 0.9;
    }
    .success-box {
        padding: 15px;
        background-color: #d4edda;
        border-left: 4px solid #28a745;
        border-radius: 5px;
        margin: 10px 0;
    }
    .warning-box {
        padding: 15px;
        background-color: #fff3cd;
        border-left: 4px solid #ffc107;
        border-radius: 5px;
        margin: 10px 0;
    }
    .error-box {
        padding: 15px;
        background-color: #f8d7da;
        border-left: 4px solid #dc3545;
        border-radius: 5px;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
def init_session_state():
    """Initialize all session state variables"""
    if 'uploaded_data' not in st.session_state:
        st.session_state.uploaded_data = None
    if 'raw_data' not in st.session_state:
        st.session_state.raw_data = None
    if 'preprocessed_data' not in st.session_state:
        st.session_state.preprocessed_data = None
    if 'predictions' not in st.session_state:
        st.session_state.predictions = None
    if 'customer_ids' not in st.session_state:
        st.session_state.customer_ids = None
    if 'models_loaded' not in st.session_state:
        st.session_state.models_loaded = False
    if 'preprocessor' not in st.session_state:
        st.session_state.preprocessor = None
    if 'predictor' not in st.session_state:
        st.session_state.predictor = None

def load_models():
    """Load preprocessor and prediction models"""
    try:
        with st.spinner("🔄 Loading models and preprocessors..."):
            # Initialize preprocessor
            preprocessor = DataPreprocessor(models_dir="models")
            preprocessor.load_preprocessors()
            
            # Initialize predictor
            predictor = TwoStagePredictor(models_dir="models")
            predictor.load_models()
            
            st.session_state.preprocessor = preprocessor
            st.session_state.predictor = predictor
            st.session_state.models_loaded = True
            
            return True
    except FileNotFoundError as e:
        st.error(f"❌ Model files not found: {e}")
        st.warning("""
        **Missing Files:**
        Please ensure the following files exist in the `models/` directory:
        - `scaler.pkl`
        - `label_encoders.pkl`
        - `stage1_booking/model.json`
        - `stage1_booking/meta.json`
        - `stage2_channel/model.json`
        - `stage2_channel/meta.json`
        """)
        return False
    except Exception as e:
        st.error(f"❌ Error loading models: {e}")
        with st.expander("Show error details"):
            st.code(traceback.format_exc())
        return False

def main():
    """Main application"""
    
    # Initialize session state
    init_session_state()
    
    # Header
    st.markdown("""
    <div class="main-header">
        <h1>🎯 Lead Scoring Dashboard</h1>
        <p>Two-Stage ML Prediction System for Sales Optimization</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.image("https://via.placeholder.com/200x80/667eea/ffffff?text=PT+XYZ", width=200)
        st.title("🎯 Navigation")
        
        st.markdown("---")
        
        st.info("""
        ### 📌 Quick Guide
        1. 📖 Read system overview
        2. 📤 Upload customer data
        3. 🤖 Run predictions
        4. 📊 Analyze results
        5. 💾 Download recommendations
        """)
        
        st.markdown("---")
        
        # Model status
        if st.session_state.models_loaded:
            st.success("✅ Models loaded")
        else:
            st.warning("⚠️ Models not loaded")
            if st.button("🔄 Load Models"):
                if load_models():
                    st.rerun()
        
        st.markdown("---")
        st.caption("© 2025 PT XYZ | v1.0.0")
    
    # Main tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📖 Getting Started",
        "📤 Upload Data", 
        "🤖 Run Prediction",
        "📊 Results & Analysis",
        "💾 Download"
    ])
    
    # ==================== TAB 1: GETTING STARTED ====================
    with tab1:
        render_getting_started()
    
    # ==================== TAB 2: UPLOAD DATA ====================
    with tab2:
        render_upload_data()
    
    # ==================== TAB 3: RUN PREDICTION ====================
    with tab3:
        render_run_prediction()
    
    # ==================== TAB 4: RESULTS ====================
    with tab4:
        render_results()
    
    # ==================== TAB 5: DOWNLOAD ====================
    with tab5:
        render_download()

# ============================================================
#                    TAB RENDER FUNCTIONS
# ============================================================

def render_getting_started():
    """Render Getting Started tab"""
    st.header("📖 Welcome to Lead Scoring System")
    
    st.markdown("""
    ### 🎯 What is This System?
    
    Sistem rekomendasi berbasis Machine Learning untuk mengoptimalkan strategi 
    follow-up pelanggan menggunakan **two-stage prediction**:
    
    1. **Stage 1**: Prediksi probabilitas booking (BOOKING vs NO_BOOKING)
    2. **Stage 2**: Rekomendasi channel optimal (PHONE vs VISIT)
    """)
    
    # Architecture
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.info("""
        #### 📤 Upload Data
        CSV dengan customer information
        """)
    
    with col2:
        st.info("""
        #### 📊 Stage 1
        **Booking Prediction**
        - Model: XGBoost
        - Target: BOOKING/NO_BOOKING
        - Recall@80: 92.99%
        """)
    
    with col3:
        st.info("""
        #### 🎯 Stage 2
        **Channel Recommendation**
        - Model: XGBoost
        - Target: PHONE/VISIT
        - Uses Stage 1 output
        """)
    
    with col4:
        st.info("""
        #### ⭐ Output
        **Priority Assignment**
        - High: >0.70 booking prob
        - Medium: 0.40-0.70
        - Low: <0.40
        """)
    
    st.markdown("---")
    
    # Required data format
    with st.expander("📋 Required Data Format", expanded=True):
        st.markdown("""
        Your CSV file must contain these columns:
        
        **Identifiers (at least 1):**
        - `cust_no` (Customer Number) - **Highly Recommended**
        - `appl_no` (Application Number) - Optional
        - `contract_no` (Contract Number) - Optional
        
        **Demographic (5 columns):**
        - `usia`, `no_of_depend`, `cust_sex`, `marital_stat`, `edu_type`
        
        **Financial (4 columns):**
        - `salary`, `principal`, `month_inst`, `grs_dp`
        
        **Asset (3 columns):**
        - `obj_brand`, `obj_tahun`, `bpkb_same_name`
        
        **Business (3 columns):**
        - `ocpt_code`, `buss_unit`, `top`
        
        **Geographic (3 columns):**
        - `cust_prov`, `cust_kec` (optional), `cust_kel` (optional)
        
        **Additional:**
        - `house_stat`
        """)
    
    # Sample CSV download
    st.markdown("### 📥 Download Sample Template")
    
    sample_data = pd.DataFrame({
        'cust_no': [167210001377, 246230002190, 733240000290],
        'appl_no': [16725000046, 24625003470, 73325009790],
        'contract_no': [167900005125, 246000311325, 733000244125],
        'usia': [32, 28, 45],
        'no_of_depend': [2, 1, 3],
        'cust_sex': ['M', 'F', 'M'],
        'marital_stat': ['MARRIED', 'SINGLE', 'MARRIED'],
        'edu_type': ['SMA', 'S1', 'S1'],
        'salary': [5000000, 4500000, 7200000],
        'principal': [45000000, 38000000, 52000000],
        'month_inst': [1500000, 1300000, 1800000],
        'grs_dp': [4500000, 3800000, 5200000],
        'obj_brand': ['HONDA', 'YAMAHA', 'TOYOTA'],
        'obj_tahun': [2020, 2019, 2021],
        'bpkb_same_name': ['Y', 'Y', 'Y'],
        'ocpt_code': [101, 102, 103],
        'buss_unit': ['MOTOR', 'MOTOR', 'MOBIL'],
        'top': [24, 36, 24],
        'cust_prov': ['DKI JAKARTA', 'JAWA BARAT', 'JAWA TENGAH'],
        'house_stat': ['OWNED', 'RENT', 'OWNED']
    })
    
    csv = sample_data.to_csv(index=False)
    st.download_button(
        label="📥 Download Sample CSV",
        data=csv,
        file_name="sample_customer_data.csv",
        mime="text/csv"
    )

def render_upload_data():
    """Render Upload Data tab"""
    st.header("📤 Upload Customer Data")
    
    # Check if models are loaded
    if not st.session_state.models_loaded:
        st.warning("⚠️ Please load models first from the sidebar")
        if st.button("🔄 Load Models Now"):
            if load_models():
                st.rerun()
        return
    
    st.info("📋 Upload your CSV file containing customer data for prediction")
    
    # File uploader
    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=['csv'],
        help="Upload CSV file with required customer data columns"
    )
    
    if uploaded_file is not None:
        try:
            # Read CSV
            df = pd.read_csv(uploaded_file)
            st.session_state.raw_data = df.copy()
            
            # Display file info
            st.success(f"✅ File uploaded successfully: **{uploaded_file.name}**")
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Rows", f"{len(df):,}")
            with col2:
                st.metric("Columns", len(df.columns))
            with col3:
                st.metric("Size", f"{uploaded_file.size / 1024:.1f} KB")
            
            # Check for customer IDs
            id_cols = []
            if 'cust_no' in df.columns:
                id_cols.append('cust_no')
            if 'appl_no' in df.columns:
                id_cols.append('appl_no')
            if 'contract_no' in df.columns:
                id_cols.append('contract_no')
            
            if id_cols:
                st.success(f"✅ Customer IDs found: {', '.join(id_cols)}")
            else:
                st.warning("⚠️ No customer ID columns found. Results will not have customer identifiers.")
            
            # Validate data
            st.markdown("### 🔍 Data Validation")
            
            preprocessor = st.session_state.preprocessor
            validation_results = preprocessor.validate_data(df)
            
            if validation_results['status']:
                st.success("✅ All validation checks passed!")
            else:
                st.error("❌ Validation failed:")
                for msg in validation_results['messages']:
                    st.write(f"- {msg}")
            
            if validation_results['warnings']:
                st.warning("⚠️ Warnings:")
                for msg in validation_results['warnings']:
                    st.write(f"- {msg}")
            
            # Data preview
            st.markdown("### 📋 Data Preview (First 10 Rows)")
            st.dataframe(df.head(10), use_container_width=True)
            
            # Column info
            with st.expander("📊 Column Information"):
                col_info = pd.DataFrame({
                    'Column': df.columns,
                    'Type': df.dtypes,
                    'Non-Null': df.notna().sum(),
                    'Null': df.isna().sum(),
                    'Null %': (df.isna().sum() / len(df) * 100).round(2)
                })
                st.dataframe(col_info, use_container_width=True)
            
            # Statistics
            with st.expander("📈 Basic Statistics"):
                st.dataframe(df.describe(), use_container_width=True)
            
            # Store uploaded data
            st.session_state.uploaded_data = df
            
            # Success message
            if validation_results['status']:
                st.markdown("---")
                st.success("✅ Data ready for prediction! Go to **Run Prediction** tab.")
            
        except Exception as e:
            st.error(f"❌ Error reading file: {e}")
            with st.expander("Show error details"):
                st.code(traceback.format_exc())

def render_run_prediction():
    """Render Run Prediction tab"""
    st.header("🤖 Run Two-Stage Prediction")
    
    # Check prerequisites
    if not st.session_state.models_loaded:
        st.warning("⚠️ Models not loaded. Please load models from sidebar.")
        return
    
    if st.session_state.uploaded_data is None:
        st.warning("⚠️ No data uploaded. Please upload data in **Upload Data** tab.")
        return
    
    # Info box
    st.info("""
    ### 📊 Prediction Process
    
    **Stage 1:** Prediksi booking probability untuk semua customers  
    **Stage 2:** Rekomendasi channel (PHONE/VISIT) berdasarkan Stage 1 output  
    **Output:** Priority scores dan actionable recommendations
    """)
    
    # Configuration
    st.markdown("### ⚙️ Prediction Configuration")
    
    col1, col2 = st.columns(2)
    
    with col1:
        capacity = st.slider(
            "📊 Sales Capacity (%)",
            min_value=50,
            max_value=100,
            value=80,
            step=5,
            help="Percentage of total customers that can be followed up"
        )
    
    with col2:
        st.metric("Customers to Follow Up", 
                 f"{int(len(st.session_state.uploaded_data) * capacity / 100):,}")
    
    st.markdown("---")
    
    # Run prediction button
    if st.button("🚀 Run Prediction", type="primary", use_container_width=True):
        run_prediction_pipeline(capacity / 100)

def run_prediction_pipeline(capacity):
    """Execute the full prediction pipeline"""
    
    try:
        df = st.session_state.uploaded_data.copy()
        
        # Save customer identifiers BEFORE preprocessing
        id_cols = []
        if 'cust_no' in df.columns:
            id_cols.append('cust_no')
        if 'appl_no' in df.columns:
            id_cols.append('appl_no')
        if 'contract_no' in df.columns:
            id_cols.append('contract_no')
        
        customer_ids = df[id_cols].copy() if id_cols else None
        st.session_state.customer_ids = customer_ids
        
        # Progress tracking
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        # Step 1: Preprocessing
        status_text.text("⏳ Step 1/3: Preprocessing data...")
        progress_bar.progress(10)
        
        preprocessor = st.session_state.preprocessor
        df_processed = preprocessor.preprocess(df)
        
        progress_bar.progress(33)
        status_text.text("✅ Step 1/3: Preprocessing complete")
        
        # Step 2: Prediction
        status_text.text("⏳ Step 2/3: Running two-stage prediction...")
        progress_bar.progress(50)
        
        predictor = st.session_state.predictor
        results = predictor.predict(df_processed)
        
        # Add customer IDs back to results
        if customer_ids is not None:
            for col in id_cols:
                results[col] = customer_ids[col].values
        
        progress_bar.progress(66)
        status_text.text("✅ Step 2/3: Prediction complete")
        
        # Step 3: Capacity filtering
        status_text.text("⏳ Step 3/3: Applying capacity constraints...")
        progress_bar.progress(80)
        
        results_final, summary = predictor.get_capacity_recommendations(results, capacity)
        
        progress_bar.progress(100)
        status_text.text("✅ Step 3/3: All done!")
        
        # Store results
        st.session_state.predictions = results_final
        st.session_state.preprocessed_data = df_processed
        
        # Success message
        st.balloons()
        st.success(f"""
        ### ✅ Prediction Completed Successfully!
        
        - **Total Customers:** {summary['total_customers']:,}
        - **Selected for Follow-up:** {summary['selected_count']:,} ({capacity*100:.0f}%)
        - **PHONE Recommendations:** {summary['phone_count']:,}
        - **VISIT Recommendations:** {summary['visit_count']:,}
        - **Expected Bookings:** {summary['expected_bookings']:.1f}
        """)
        
        st.info("📊 View detailed results in **Results & Analysis** tab")
        
    except Exception as e:
        st.error(f"❌ Error during prediction: {e}")
        with st.expander("Show error details"):
            st.code(traceback.format_exc())

def render_results():
    """Render Results & Analysis tab"""
    st.header("📊 Prediction Results & Analysis")
    
    if st.session_state.predictions is None:
        st.warning("⚠️ No predictions available. Please run prediction first.")
        return
    
    results_df = st.session_state.predictions
    
    # Summary statistics
    stats = create_summary_stats_cards(results_df)
    
    st.markdown("### 📈 Summary Statistics")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">Total Customers</div>
            <div class="metric-value">{:,}</div>
        </div>
        """.format(stats['total_customers']), unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">Predicted Bookings</div>
            <div class="metric-value">{:,}</div>
            <div class="metric-label">{:.1f}% of total</div>
        </div>
        """.format(stats['predicted_bookings'], stats['booking_rate']), unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">VISIT Recommended</div>
            <div class="metric-value">{:,}</div>
        </div>
        """.format(stats['visit_recommendations']), unsafe_allow_html=True)
    
    with col4:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">High Priority</div>
            <div class="metric-value">{:,}</div>
        </div>
        """.format(stats['high_priority']), unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Visualizations
    st.markdown("### 📊 Distribution Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig1 = plot_booking_distribution(results_df['booking_proba'].values)
        st.plotly_chart(fig1, use_container_width=True)
    
    with col2:
        fig2 = plot_channel_distribution(results_df)
        st.plotly_chart(fig2, use_container_width=True)
    
    col3, col4 = st.columns(2)
    
    with col3:
        fig3 = plot_priority_distribution(results_df)
        st.plotly_chart(fig3, use_container_width=True)
    
    with col4:
        fig4 = plot_channel_by_priority(results_df)
        st.plotly_chart(fig4, use_container_width=True)
    
    # Scatter plot
    st.markdown("### 🎯 Probability Analysis")
    fig5 = plot_scatter_probabilities(results_df)
    st.plotly_chart(fig5, use_container_width=True)
    
    st.markdown("---")
    
    # Top recommendations table
    st.markdown("### ⭐ Top 20 High Priority Customers")
    
    # Select columns to display
    display_cols = []
    
    # Add ID columns if available
    if 'cust_no' in results_df.columns:
        display_cols.append('cust_no')
    if 'appl_no' in results_df.columns:
        display_cols.append('appl_no')
    if 'contract_no' in results_df.columns:
        display_cols.append('contract_no')
    
    # Add prediction columns
    display_cols.extend([
        'booking_proba', 'channel_proba', 'recommended_channel', 
        'priority_score', 'priority_level'
    ])
    
    top_20 = results_df.nlargest(20, 'priority_score')[display_cols].reset_index(drop=True)
    
    # Format numeric columns
    top_20_display = top_20.copy()
    if 'booking_proba' in top_20_display.columns:
        top_20_display['booking_proba'] = top_20_display['booking_proba'].apply(lambda x: f"{x:.3f}")
    if 'channel_proba' in top_20_display.columns:
        top_20_display['channel_proba'] = top_20_display['channel_proba'].apply(lambda x: f"{x:.3f}")
    if 'priority_score' in top_20_display.columns:
        top_20_display['priority_score'] = top_20_display['priority_score'].apply(lambda x: f"{x:.3f}")
    
    st.dataframe(
        top_20_display,
        use_container_width=True,
        hide_index=False
    )

def render_download():
    """Render Download tab"""
    st.header("💾 Download Prediction Results")
    
    if st.session_state.predictions is None:
        st.warning("⚠️ No predictions available. Please run prediction first.")
        return
    
    results_df = st.session_state.predictions
    
    st.success("✅ Results ready for download!")
    
    # Reorder columns: IDs first, then predictions
    id_cols = [col for col in results_df.columns if col in ['cust_no', 'appl_no', 'contract_no']]
    pred_cols = [col for col in results_df.columns if col not in id_cols]
    ordered_cols = id_cols + pred_cols
    results_ordered = results_df[ordered_cols]
    
    # Download options
    st.markdown("### 📥 Download Options")
    
    col1, col2, col3 = st.columns(3)
    
    # Full results
    with col1:
        st.info(f"""
        #### 📄 Full Results
        - All customers
        - With customer IDs
        - {len(results_ordered):,} rows
        """)
        
        csv_full = results_ordered.to_csv(index=False)
        st.download_button(
            label="📥 Download Full Results",
            data=csv_full,
            file_name="lead_scoring_full_results.csv",
            mime="text/csv",
            use_container_width=True
        )
    
    # High priority only
    with col2:
        high_priority = results_ordered[results_ordered['priority_level'] == 'HIGH']
        st.info(f"""
        #### ⭐ High Priority Only
        - Priority = HIGH
        - With customer IDs
        - {len(high_priority):,} rows
        """)
        
        csv_high = high_priority.to_csv(index=False)
        st.download_button(
            label="📥 Download High Priority",
            data=csv_high,
            file_name="lead_scoring_high_priority.csv",
            mime="text/csv",
            use_container_width=True
        )
    
    # VISIT recommendations
    with col3:
        visit_recs = results_ordered[results_ordered['recommended_channel'] == 'VISIT']
        st.info(f"""
        #### 🚗 VISIT Recommendations
        - Channel = VISIT
        - With customer IDs
        - {len(visit_recs):,} rows
        """)
        
        csv_visit = visit_recs.to_csv(index=False)
        st.download_button(
            label="📥 Download VISIT List",
            data=csv_visit,
            file_name="lead_scoring_visit_recommendations.csv",
            mime="text/csv",
            use_container_width=True
        )
    
    st.markdown("---")
    
    # Preview of columns in download
    st.markdown("### 📋 Column Order in Downloaded Files")
    
    col_preview = pd.DataFrame({
        'Position': range(1, len(ordered_cols) + 1),
        'Column Name': ordered_cols,
        'Description': [
            'Customer Number' if col == 'cust_no' else
            'Application Number' if col == 'appl_no' else
            'Contract Number' if col == 'contract_no' else
            'Booking Probability (0-1)' if col == 'booking_proba' else
            'Predicted Booking Status' if col == 'predicted_booking' else
            'Channel Probability (0-1)' if col == 'channel_proba' else
            'Recommended Channel' if col == 'recommended_channel' else
            'Priority Score (0-1)' if col == 'priority_score' else
            'Priority Level' if col == 'priority_level' else
            'Selected for Execution (1=Yes, 0=No)' if col == 'selected_for_execution' else
            col
            for col in ordered_cols
        ]
    })
    
    st.dataframe(col_preview, use_container_width=True, hide_index=True)
    
    # Export statistics
    st.markdown("### 📊 Export Statistics")
    
    stats = create_summary_stats_cards(results_ordered)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Full Dataset", f"{stats['total_customers']:,} rows")
    with col2:
        st.metric("High Priority", f"{stats['high_priority']:,} rows")
    with col3:
        st.metric("VISIT Recommendations", f"{stats['visit_recommendations']:,} rows")

# ============================================================
#                         MAIN ENTRY
# ============================================================

if __name__ == "__main__":
    main()