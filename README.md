# Milestone-2: Exploratory Data Analysis (EDA) and Feature Engineering — Online Retail II

## 1. Project Overview & Objectives
This project performs an end-to-end **Exploratory Data Analysis (EDA)** and **Feature Engineering** pipeline on the **Online Retail II** transactional dataset using Python (`pandas`, `numpy`, `matplotlib`, and `seaborn`). 

**Key Objectives:**
1. Load, inspect, and profile a large-scale real-world e-commerce dataset (`1,067,371` rows).
2. Diagnose and resolve data quality issues (missing values, exact duplicates, incorrect data types, country inconsistencies, cancellations, non-product fees, and extreme outliers).
3. Conduct univariate, bivariate, and multivariate statistical and visual analyses.
4. Engineer **14 domain-relevant, leak-free features** across temporal, mathematical, categorical, binned, basket-aggregation, and sequential dimensions.
5. Export a verified, analysis-ready dataset and reproducible code.

---

## 2. Dataset Selection & Understanding (Task 1)
* **Dataset Name:** Online Retail II (`online_retail_II.csv`)
* **Source:** UCI Machine Learning Repository / Hugging Face (`https://huggingface.co/datasets/attik/Online-Retail-II-UCI/blob/main/online_retail_II.csv`)
* **Domain & Problem Context:** E-commerce and B2B/B2C wholesale giftware transactions recorded by a UK-based non-store online retailer between **December 1, 2009, and December 9, 2011**. The dataset supports customer segmentation (RFM), seasonal demand forecasting, basket affinity analysis, and revenue optimization.
* **Initial Dimensions & Memory Usage:**
  * **Rows:** `1,067,371`
  * **Columns:** `8`
  * **Memory Usage:** `385.80 MB`

### Attribute Dictionary
| Column | Raw Type | Description |
| :--- | :--- | :--- |
| `Invoice` | `object` | Unique 6-digit transaction identifier (`C` prefix indicates cancellations/returns). |
| `StockCode` | `object` | Unique 5-digit product code (plus operational codes such as `POST`, `DOT`, `M`). |
| `Description` | `object` | Product name/description. |
| `Quantity` | `int64` | Units purchased per transaction line (negative values indicate returns). |
| `InvoiceDate` | `object` | Timestamp of transaction generation (`YYYY-MM-DD HH:MM:SS`). |
| `Price` | `float64` | Unit price per item in British Pounds Sterling (£). |
| `Customer ID` | `float64` | Unique 5-digit identifier per registered customer (`NaN` for guest checkouts). |
| `Country` | `object` | Country where the customer resides. |

---

## 3. Data Quality Assessment & Cleaning (Task 2)

| Issue Identified | Scope in Raw Data | Cleaning Action & Justification |
| :--- | :--- | :--- |
| **Missing `Customer ID`** | `243,007` rows (`22.77%`) | Retained rows because they represent legitimate guest checkouts worth `£2.58M`. Created binary flag `Is_Registered_Customer` and labeled missing IDs as `'Guest'` in `Customer_ID_Clean`. |
| **Missing `Description`** | `4,382` rows (`0.41%`) | Mostly tied to zero-price inventory adjustments. After filtering invalid prices, remaining missing descriptions on valid sales were imputed using the mode `Description` per `StockCode`. |
| **Exact Duplicate Rows** | `34,335` rows (`3.22%`) | Removed via `drop_duplicates()` to prevent artificial inflation of unit volumes and revenue. |
| **Incorrect Data Types** | `InvoiceDate`, `Customer ID` | Converted `InvoiceDate` from `object` to `datetime64[ns]`; cast `Customer ID` from `float64` to clean string identifiers. |
| **Categorical Inconsistencies** | `Country` variants | Standardized `EIRE` $\rightarrow$ `Ireland`, `RSA` $\rightarrow$ `South Africa`, `USA` $\rightarrow$ `United States`, and `Channel Islands` $\rightarrow$ `United Kingdom`. |
| **Invalid & Non-Product Records** | `19,494` `'C'` invoices; `22,950` `Quantity <= 0`; `6,207` `Price <= 0`; `5,825` non-product codes | Filtered out cancelled orders, zero/negative quantities and prices, and operational fee codes (`POST`, `DOT`, `M`, `BANK CHARGES`, `ADJUST`, etc.) to isolate genuine product revenue. |
| **Outliers (IQR Analysis)** | `Quantity` IQR upper bound = `28.50`; `Price` IQR upper bound = `8.45` | Because the retailer serves both individual consumers and bulk resellers, standard IQR thresholds flag legitimate wholesale boxes. Removed extreme erroneous test/system anomalies (`Quantity > 10,000` or `Price > 5,000`) while retaining genuine bulk orders. |

**Post-Cleaning Verification:** `1,003,410` rows $\times$ `9` columns, `0` missing values, `0` exact duplicates.

---

## 4. Exploratory Data Analysis — 10 Key Insights (Task 3)

1. **Right-Skewed Retail & Wholesale Distribution:** Median `Quantity` is `4` units (`IQR: 1–12`) while the mean is `10.93` (`SD: 59.44`, `99th percentile: 108`). Median line-item revenue is `£10.08` versus a mean of `£19.33`, confirming a dual B2C retail and B2B wholesale customer base.
2. **UK Domestic Market Dominance:** Across `39,514` valid invoices in `42` countries, total cleaned revenue is **`£19,392,934.99`**, with the **United Kingdom** generating **`85.60%`** (`£16,601,152.67`).
3. **Top International Export Markets:** Outside the UK, revenue is led by **Ireland** (`£623,414.16`), **Netherlands** (`£549,773.41`), **Germany** (`£383,289.00`), and **France** (`£311,090.29`).
4. **Strong Q4 Holiday Seasonality:** Monthly revenue peaks in **November 2011** (`£1,452,115.98`) and **November 2010** (`£1,429,751.84`), nearly triple the post-holiday trough in **February 2011** (`£507,866.54`). *(Note: December 2011 reflects partial data through December 9, 2011).*
5. **Midday Fulfillment Peak:** Transaction activity peaks at **12:00 PM** (`6,369` unique invoices), with over `70%` of daily orders occurring between `10:00 AM` and `3:00 PM`.
6. **Weekday B2B Ordering Cadence:** Revenue peaks on **Thursday** (`£4,010,544.94`) and **Tuesday** (`£3,803,237.81`), drops by over half on **Sunday** (`£1,785,174.11`), and is minimal on **Saturday** (`£9,803.05`).
7. **Registered Account Value:** Registered accounts (`5,852` unique IDs) generate **`86.71%`** of total revenue, while `Guest` checkouts contribute **`13.29%`** (`£2.58M`).
8. **Top-Performing Products:** Out of `4,730` unique stock codes, the highest-grossing items are **REGENCY CAKESTAND 3 TIER** (`£330,590.32`), **WHITE HANGING HEART T-LIGHT HOLDER** (`£260,990.22`), and **PARTY BUNTING** (`£148,318.28`).
9. **Weak Price–Quantity Correlation ($r = -0.0607$):** Unit `Price` and `Quantity` show a very weak negative linear correlation, indicating lower-priced items sell in modestly larger quantities.
10. **Volume-Driven Revenue ($r = 0.4485$ vs. $r = 0.1472$):** Line-item `Total_Revenue` correlates three times more strongly with `Quantity` ($r = 0.4485$) than with `Price` ($r = 0.1472$), showing that order volume is the primary revenue driver.

---

## 5. Feature Engineering (Task 4)

Fourteen validated, non-redundant features were engineered without introducing future-data leakage:

| # | Feature Name | Technique | Business Logic & Predictive Utility |
| :--- | :--- | :--- | :--- |
| 1 | `Total_Revenue` | Mathematical | `Quantity * Price`; core monetary metric per line item. |
| 2 | `Invoice_Year` | Date/Time | Extracted year (`2009–2011`) for year-over-year growth tracking. |
| 3 | `Invoice_Month` | Date/Time | Extracted month (`1–12`) to model seasonal holiday demand. |
| 4 | `Invoice_DayOfWeek` | Date/Time | Day name (`Monday–Sunday`) capturing weekday B2B vs. weekend B2C behavior. |
| 5 | `Invoice_Hour` | Date/Time | Hour of purchase (`0–23`) for warehouse and server load forecasting. |
| 6 | `Time_Of_Day` | Binning | Binned `Invoice_Hour` into `Morning` (`<=11`), `Afternoon` (`12–16`), and `Evening` (`>=17`). |
| 7 | `Is_Weekend` | Domain Flag | Binary indicator (`1` for Sat/Sun, `0` for Mon–Fri). |
| 8 | `Region_Group` | Categorical | Groups `Country` into `Domestic_UK` vs. `International` for shipping/customs segmentation. |
| 9 | `Price_Tier` | Binning | Segments `Price` into `Budget` (`<=£1.50`), `Standard` (`£1.51–£5.00`), `Premium` (`£5.01–£20.00`), and `Luxury` (`>£20.00`). |
| 10 | `Order_Type` | Domain Binning | Classifies line items with `Quantity >= 12` (1+ dozen) as `Wholesale_Bulk` vs. `Retail_Single`. |
| 11 | `Invoice_Total_Value` | Aggregation | Total monetary value of all items within the same `Invoice`. |
| 12 | `Invoice_Basket_Size` | Aggregation | Count of distinct line items within the same `Invoice`. |
| 13 | `Revenue_Share_In_Invoice` | Mathematical Ratio | `Total_Revenue / Invoice_Total_Value`; identifies anchor products in multi-item baskets. |
| 14 | `Customer_Order_Seq` | Leak-Free Temporal | Chronological order sequence (`1, 2, 3...`) per registered customer sorted strictly by `InvoiceDate` (`0` for `Guest`), preventing future leakage. |

---

## 6. Final Dataset Dimensions & Conclusion (Task 5)
* **Original Dimensions:** `1,067,371` rows $\times$ `8` columns (`385.80 MB`)
* **Final Dimensions:** `1,003,410` rows $\times$ `23` columns (`0` nulls, `0` duplicates)
* **Limitations & Assumptions:** Missing `Customer ID` rows are assumed to be valid guest checkouts; December 2011 includes transactions only up to December 9, 2011.
* **Conclusion:** Cleaning removed `63,961` noisy/cancelled/duplicate records (`5.99%`) while preserving `£2.58M` in valid guest sales. The engineered temporal, basket, and customer-sequence features convert raw POS logs into a structured analytical dataset ready for churn modeling, RFM segmentation, and demand forecasting.

---

## 7. Repository Structure & Instructions to Run

```text
USN_SECTION/
├── OnlineRetailAnalysis.py       # Main reproducible EDA & Feature Engineering script
├── online_retail_II.csv          # Original raw dataset
├── cleaned_retail.csv            # Processed dataset with 14 engineered features
├── eda_dashboard.png             # Generated 6-panel EDA visualization dashboard
└── README.md                     # Project documentation