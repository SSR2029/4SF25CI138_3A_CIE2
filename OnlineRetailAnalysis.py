import os
import glob
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings('ignore')
sns.set_theme(style="whitegrid", context="notebook", font_scale=1.15)

# ==============================================================================
# TASK 1: DATASET SELECTION AND UNDERSTANDING
# ==============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

csv_matches = [
    f for f in glob.glob(os.path.join(BASE_DIR, "*.csv"))
    if "cleaned" not in os.path.basename(f).lower()
]
if not csv_matches:
    raise FileNotFoundError(
        f"No input CSV found in {BASE_DIR}. Files present: {os.listdir(BASE_DIR)}"
    )

csv_path = csv_matches[0]
print(f"Loading dataset from: {csv_path}")
df_raw = pd.read_csv(csv_path)

orig_rows, orig_cols = df_raw.shape
orig_mem_mb = df_raw.memory_usage(deep=True).sum() / (1024 ** 2)

print("\n=== TASK 1: DATASET INSPECTION ===")
print(f"Original Dimensions: {orig_rows:,} rows x {orig_cols} columns")
print(f"Original Memory Usage: {orig_mem_mb:.2f} MB")
print("\nColumn Names & Data Types:\n", df_raw.dtypes)
print("\nSample Records:\n", df_raw.head(5))

# ==============================================================================
# TASK 2: DATA QUALITY ASSESSMENT AND CLEANING
# ==============================================================================
print("\n=== TASK 2: DATA QUALITY ASSESSMENT ===")
print("Missing Values:\n", df_raw.isnull().sum())
print(f"Exact Duplicate Rows: {df_raw.duplicated().sum():,}")
print(f"Cancelled Invoices ('C' prefix): {df_raw['Invoice'].astype(str).str.startswith('C').sum():,}")
print(f"Zero or Negative Quantities: {(df_raw['Quantity'] <= 0).sum():,}")
print(f"Zero or Negative Prices: {(df_raw['Price'] <= 0).sum():,}")

df = df_raw.copy()

# 1. Remove exact duplicate rows
df = df.drop_duplicates().reset_index(drop=True)

# 2. Standardize string fields and inconsistent country labels
df['Invoice'] = df['Invoice'].astype(str).str.strip()
df['StockCode'] = df['StockCode'].astype(str).str.strip().str.upper()
df['Description'] = df['Description'].astype(str).str.strip().str.upper()
df.loc[df['Description'].isin(['NAN', 'NONE', '']), 'Description'] = np.nan
df['Country'] = df['Country'].astype(str).str.strip().replace({
    'EIRE': 'Ireland',
    'RSA': 'South Africa',
    'USA': 'United States',
    'Channel Islands': 'United Kingdom'
})

# 3. Convert InvoiceDate to datetime64
df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'], errors='coerce')

# 4. Remove cancellations, invalid quantities/prices, and non-product service codes
non_product_codes = [
    'POST', 'D', 'M', 'DOT', 'BANK CHARGES', 'ADJUST', 'ADJUST2',
    'AMAZONFEE', 'CRUK', 'C2', 'S', 'PADS', 'B', 'TEST001', 'TEST002'
]
df = df[~df['Invoice'].str.startswith(('C', 'A'))]
df = df[(df['Quantity'] > 0) & (df['Price'] > 0)]
df = df[~df['StockCode'].isin(non_product_codes)]

# 5. Impute missing Description via StockCode mode, then drop unmapped nulls
stock_desc_map = (
    df.dropna(subset=['Description'])
      .groupby('StockCode')['Description']
      .agg(lambda x: x.mode().iloc[0] if not x.mode().empty else np.nan)
)
df['Description'] = df['Description'].fillna(df['StockCode'].map(stock_desc_map))
df = df.dropna(subset=['Description'])

# 6. Handle missing Customer ID without discarding valid guest sales
df['Is_Registered_Customer'] = df['Customer ID'].notnull().astype(int)
df['Customer_ID_Clean'] = (
    df['Customer ID'].fillna(-1).astype(int).astype(str).replace('-1', 'Guest')
)
df = df.drop(columns=['Customer ID'])

# 7. Outlier Detection (IQR) & Extreme Error Filtering
Q1_q, Q3_q = df['Quantity'].quantile([0.25, 0.75])
upper_iqr_q = Q3_q + 1.5 * (Q3_q - Q1_q)
Q1_p, Q3_p = df['Price'].quantile([0.25, 0.75])
upper_iqr_p = Q3_p + 1.5 * (Q3_p - Q1_p)
print(f"IQR Upper Bounds -> Quantity: {upper_iqr_q:.2f}, Price: {upper_iqr_p:.2f}")

# Remove extreme erroneous bulk/test anomalies while retaining legitimate wholesale orders
df = df[(df['Quantity'] <= 10000) & (df['Price'] <= 5000)].reset_index(drop=True)

print("\n--- Post-Cleaning Verification ---")
print(f"Cleaned Dimensions: {df.shape[0]:,} rows x {df.shape[1]} columns")
print("Remaining Missing Values:\n", df.isnull().sum())
print(f"Remaining Duplicates: {df.duplicated().sum()}")

# ==============================================================================
# TASK 4: FEATURE ENGINEERING (14 MEANINGFUL FEATURES)
# ==============================================================================
# 1. Mathematical Feature: Line-item Total Revenue
df['Total_Revenue'] = (df['Quantity'] * df['Price']).round(2)

# 2-5. Date & Time Extractions
df['Invoice_Year'] = df['InvoiceDate'].dt.year
df['Invoice_Month'] = df['InvoiceDate'].dt.month
df['Invoice_DayOfWeek'] = df['InvoiceDate'].dt.day_name()
df['Invoice_Hour'] = df['InvoiceDate'].dt.hour

# 6. Binning: Time of Day
df['Time_Of_Day'] = pd.cut(
    df['Invoice_Hour'],
    bins=[-1, 11, 16, 23],
    labels=['Morning', 'Afternoon', 'Evening']
).astype(str)

# 7. Domain/Temporal Flag: Weekend Indicator
df['Is_Weekend'] = df['InvoiceDate'].dt.dayofweek.isin([5, 6]).astype(int)

# 8. Categorical Standardization: Domestic vs. International Market
df['Region_Group'] = np.where(
    df['Country'] == 'United Kingdom', 'Domestic_UK', 'International'
)

# 9. Binning: Unit Price Tier
df['Price_Tier'] = pd.cut(
    df['Price'],
    bins=[0, 1.50, 5.00, 20.00, np.inf],
    labels=['Budget', 'Standard', 'Premium', 'Luxury']
).astype(str)

# 10. Domain Classification: Retail Single vs. Wholesale Bulk (1+ dozen)
df['Order_Type'] = np.where(df['Quantity'] >= 12, 'Wholesale_Bulk', 'Retail_Single')

# 11-12. Invoice-Level Basket Aggregations
df['Invoice_Total_Value'] = df.groupby('Invoice')['Total_Revenue'].transform('sum').round(2)
df['Invoice_Basket_Size'] = df.groupby('Invoice')['StockCode'].transform('count')

# 13. Mathematical Ratio: Item Share of Invoice Revenue
df['Revenue_Share_In_Invoice'] = np.where(
    df['Invoice_Total_Value'] > 0,
    (df['Total_Revenue'] / df['Invoice_Total_Value']).round(4),
    0.0
)

# 14. Leak-Free Sequential Customer Order Number
df = df.sort_values(['InvoiceDate', 'Invoice']).reset_index(drop=True)
invoice_seq = df[['Invoice', 'Customer_ID_Clean', 'InvoiceDate']].drop_duplicates('Invoice')
invoice_seq['Customer_Order_Seq'] = invoice_seq.groupby('Customer_ID_Clean').cumcount() + 1
invoice_seq.loc[invoice_seq['Customer_ID_Clean'] == 'Guest', 'Customer_Order_Seq'] = 0
df = df.merge(invoice_seq[['Invoice', 'Customer_Order_Seq']], on='Invoice', how='left')

print("\n=== TASK 4: FEATURE ENGINEERING VALIDATION ===")
print(f"Final Dimensions: {df.shape[0]:,} rows x {df.shape[1]} columns")
print("Null Check Across Engineered Dataset:", df.isnull().sum().sum())
print(df[['Total_Revenue', 'Time_Of_Day', 'Region_Group', 'Price_Tier',
          'Order_Type', 'Invoice_Total_Value', 'Customer_Order_Seq']].head(5))

# ==============================================================================
# TASK 3: EXPLORATORY DATA ANALYSIS (EDA) — 6 SEPARATE FULL-PAGE CHARTS
# ==============================================================================
print("\n=== TASK 3: DESCRIPTIVE STATISTICS ===")
print(
    df[['Quantity', 'Price', 'Total_Revenue', 'Invoice_Total_Value', 'Invoice_Basket_Size']]
    .describe()
    .round(2)
)

print("\nCategorical Summary:")
for col in ['Invoice', 'StockCode', 'Description', 'Country', 'Customer_ID_Clean']:
    print(f"{col}: {df[col].nunique():,} unique values | Top: {df[col].mode()[0]}")

# --- CHART 1 (Page 1): Univariate Log-Scaled Line Revenue Distribution ---
fig1, ax1 = plt.subplots(figsize=(12, 7))
sns.histplot(np.log1p(df['Total_Revenue']), bins=45, kde=True, ax=ax1, color='#2b5c8f')
ax1.set_title('1. Line-Item Revenue Distribution (Log-Transformed)', fontsize=16, fontweight='bold', pad=15)
ax1.set_xlabel('Log(1 + Total Revenue GBP)', fontsize=13, labelpad=10)
ax1.set_ylabel('Transaction Line Count', fontsize=13, labelpad=10)
ax1.ticklabel_format(style='plain', axis='y')
fig1.tight_layout()
chart1_path = os.path.join(BASE_DIR, 'chart1_revenue_distribution.png')
fig1.savefig(chart1_path, dpi=300, bbox_inches='tight')

# --- CHART 2 (Page 2): Univariate Top 10 International Markets ---
fig2, ax2 = plt.subplots(figsize=(12, 7))
top_intl = (
    df[df['Country'] != 'United Kingdom']
    .groupby('Country')['Total_Revenue']
    .sum()
    .nlargest(10)
)
sns.barplot(x=top_intl.values / 1e3, y=top_intl.index, ax=ax2, palette='viridis')
ax2.set_title('2. Top 10 International Markets by Revenue (Excluding UK)', fontsize=16, fontweight='bold', pad=15)
ax2.set_xlabel('Total Revenue (GBP Thousands)', fontsize=13, labelpad=10)
ax2.set_ylabel('Country', fontsize=13, labelpad=10)
ax2.set_xlim(0, top_intl.values.max() / 1e3 * 1.15)
for i, v in enumerate(top_intl.values / 1e3):
    ax2.text(v + 8, i, f'£{v:,.0f}k', va='center', fontsize=11, fontweight='bold')
fig2.tight_layout()
chart2_path = os.path.join(BASE_DIR, 'chart2_top_international_markets.png')
fig2.savefig(chart2_path, dpi=300, bbox_inches='tight')

# --- CHART 3 (Page 3): Temporal Monthly Revenue Trend ---
fig3, ax3 = plt.subplots(figsize=(13, 7))
monthly_rev = df.groupby(df['InvoiceDate'].dt.to_period('M'))['Total_Revenue'].sum()
months_str = monthly_rev.index.astype(str)
ax3.plot(
    range(len(months_str)), monthly_rev.values / 1e6,
    marker='o', color='#d95f02', linewidth=2.5, markersize=7
)
ax3.set_title('3. Monthly Revenue Trend (Dec 2009 – Dec 2011)', fontsize=16, fontweight='bold', pad=15)
ax3.set_xlabel('Year-Month', fontsize=13, labelpad=10)
ax3.set_ylabel('Revenue (GBP Millions)', fontsize=13, labelpad=10)
ax3.set_xticks(range(len(months_str)))
ax3.set_xticklabels(months_str, rotation=45, ha='right', fontsize=10)
ax3.set_ylim(0, monthly_rev.values.max() / 1e6 * 1.15)
for i, v in enumerate(monthly_rev.values / 1e6):
    if i % 2 == 0 or v > 1.3:
        ax3.text(i, v + 0.04, f'£{v:.2f}M', ha='center', fontsize=9.5)
fig3.tight_layout()
chart3_path = os.path.join(BASE_DIR, 'chart3_monthly_revenue_trend.png')
fig3.savefig(chart3_path, dpi=300, bbox_inches='tight')

# --- CHART 4 (Page 4): Bivariate Revenue by Day of Week ---
fig4, ax4 = plt.subplots(figsize=(12, 7))
day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
dow_rev = df.groupby('Invoice_DayOfWeek')['Total_Revenue'].sum().reindex(day_order)
sns.barplot(x=dow_rev.index, y=dow_rev.values / 1e6, ax=ax4, palette='Blues_d')
ax4.set_title('4. Total Revenue by Day of Week', fontsize=16, fontweight='bold', pad=15)
ax4.set_xlabel('Day of Week', fontsize=13, labelpad=10)
ax4.set_ylabel('Revenue (GBP Millions)', fontsize=13, labelpad=10)
ax4.set_ylim(0, dow_rev.values.max() / 1e6 * 1.15)
for i, v in enumerate(dow_rev.values / 1e6):
    ax4.text(i, v + 0.08, f'£{v:.2f}M', ha='center', fontsize=11, fontweight='bold')
fig4.tight_layout()
chart4_path = os.path.join(BASE_DIR, 'chart4_revenue_by_weekday.png')
fig4.savefig(chart4_path, dpi=300, bbox_inches='tight')

# --- CHART 5 (Page 5): Bivariate Line Revenue by Price Tier & Order Type ---
fig5, ax5 = plt.subplots(figsize=(12, 7))
sns.boxplot(
    data=df, x='Price_Tier', y='Total_Revenue', hue='Order_Type',
    order=['Budget', 'Standard', 'Premium', 'Luxury'], showfliers=False, ax=ax5
)
ax5.set_title('5. Line Revenue by Price Tier & Order Type (Wholesale vs. Retail)', fontsize=16, fontweight='bold', pad=15)
ax5.set_xlabel('Product Price Tier', fontsize=13, labelpad=10)
ax5.set_ylabel('Line-Item Revenue (GBP)', fontsize=13, labelpad=10)
ax5.legend(title='Order Type', loc='upper left', fontsize=11, title_fontsize=12, frameon=True)
fig5.tight_layout()
chart5_path = os.path.join(BASE_DIR, 'chart5_revenue_by_tier_ordertype.png')
fig5.savefig(chart5_path, dpi=300, bbox_inches='tight')

# --- CHART 6 (Page 6): Multivariate Correlation Heatmap ---
fig6, ax6 = plt.subplots(figsize=(11, 8))
corr_cols = [
    'Quantity', 'Price', 'Total_Revenue',
    'Invoice_Basket_Size', 'Is_Registered_Customer', 'Is_Weekend'
]
clean_labels = ['Quantity', 'Unit Price', 'Line Revenue', 'Basket Size', 'Registered', 'Weekend']
corr_matrix = df[corr_cols].corr()
corr_matrix.index = clean_labels
corr_matrix.columns = clean_labels

sns.heatmap(
    corr_matrix, annot=True, fmt='.2f', cmap='coolwarm',
    center=0, vmin=-1, vmax=1, linewidths=2, linecolor='white',
    annot_kws={'size': 12, 'weight': 'bold'},
    cbar_kws={'shrink': 0.85}, ax=ax6
)
ax6.set_title('6. Multivariate Feature Correlation Matrix', fontsize=16, fontweight='bold', pad=15)
ax6.tick_params(axis='x', rotation=25, labelsize=12)
ax6.tick_params(axis='y', rotation=0, labelsize=12)
fig6.tight_layout()
chart6_path = os.path.join(BASE_DIR, 'chart6_correlation_heatmap.png')
fig6.savefig(chart6_path, dpi=300, bbox_inches='tight')

plt.show()

# ==============================================================================
# TASK 5: FINAL SUMMARY & EXPORT CLEANED / ENGINEERED DATASET
# ==============================================================================
out_file = os.path.join(BASE_DIR, 'cleaned_retail.csv')
df.to_csv(out_file, index=False)

print("\n=== TASK 5: FINAL SUMMARY & EXPORT COMPLETE ===")
print(f"Original Shape : {orig_rows:,} rows x {orig_cols} columns")
print(f"Final Shape    : {df.shape[0]:,} rows x {df.shape[1]} columns")
print(f"Total Revenue  : GBP {df['Total_Revenue'].sum():,.2f}")
print(f"Saved CSV      : {out_file}")
print("Saved 6 Full-Page Charts:")
for p in [chart1_path, chart2_path, chart3_path, chart4_path, chart5_path, chart6_path]:
    print(f"  - {p}")