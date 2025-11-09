import pandas as pd
import os

# ========================================
# KONFIGURASI
# ========================================
INPUT_FILE = "DISTRIBUSI FM SALES_202506.xlsx"
OUTPUT_FILE = "sample_10pct_sales_data.csv"
SAMPLE_PERCENTAGE = 0.10  # 10%
RANDOM_STATE = 42  # Untuk reproducibility

print("=" * 60)
print("📊 EXCEL SAMPLING TOOL")
print("=" * 60)

# ========================================
# 1. Load Excel
# ========================================
print(f"\n📂 Loading file: {INPUT_FILE}")

if not os.path.exists(INPUT_FILE):
    print(f"❌ Error: File '{INPUT_FILE}' not found!")
    print(f"   Current directory: {os.getcwd()}")
    print(f"   Files available: {os.listdir('.')}")
    exit()

try:
    df = pd.read_excel(INPUT_FILE)
    print(f"✅ File loaded successfully!")
    print(f"   Original shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
    
except Exception as e:
    print(f"❌ Error loading file: {e}")
    exit()

# ========================================
# 2. Random Sampling 10%
# ========================================
print(f"\n🎲 Sampling {SAMPLE_PERCENTAGE*100:.0f}% of data...")

n_sample = int(len(df) * SAMPLE_PERCENTAGE)
df_sample = df.sample(n=n_sample, random_state=RANDOM_STATE)

print(f"✅ Sampling complete!")
print(f"   Sample shape: {df_sample.shape[0]:,} rows × {df_sample.shape[1]} columns")
print(f"   Reduction: {100 - (len(df_sample)/len(df)*100):.1f}%")

# ========================================
# 3. Save to CSV
# ========================================
print(f"\n💾 Saving to: {OUTPUT_FILE}")

df_sample.to_csv(OUTPUT_FILE, index=False)

file_size = os.path.getsize(OUTPUT_FILE) / (1024 * 1024)  # MB
print(f"✅ File saved successfully!")
print(f"   File size: {file_size:.2f} MB")

# ========================================
# 4. Summary
# ========================================
print("\n" + "=" * 60)
print("📋 SUMMARY")
print("=" * 60)
print(f"Input file:      {INPUT_FILE}")
print(f"Output file:     {OUTPUT_FILE}")
print(f"Original rows:   {len(df):,}")
print(f"Sample rows:     {len(df_sample):,}")
print(f"Columns:         {df.shape[1]} (unchanged)")
print(f"Sample rate:     {SAMPLE_PERCENTAGE*100:.0f}%")
print("=" * 60)
print("✅ Done!")

# ========================================
# 5. Preview
# ========================================
print("\n📋 First 5 rows of sample:")
print(df_sample.head())