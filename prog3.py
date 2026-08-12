# ============================================================
# RETAIL SALES DATA - EXPLORATORY DATA ANALYSIS
# ============================================================
# Tools:
# Python 3.13
# Pandas
# NumPy
# Matplotlib
# Seaborn
# ============================================================


# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# ============================================================
# 2. PLOT SETTINGS
# ============================================================

sns.set_theme(style="whitegrid")

plt.rcParams["figure.figsize"] = (10, 6)


# ============================================================
# 3. LOAD DATASET
# ============================================================

CSV_FILE = "retail_sales_dataset.csv"

print("=" * 70)
print("RETAIL SALES - EXPLORATORY DATA ANALYSIS")
print("=" * 70)

if not os.path.exists(CSV_FILE):
    print("\nERROR: CSV file not found!")
    print(f"Please place '{CSV_FILE}' in the same folder as prog3.py")
    raise SystemExit

df = pd.read_csv(CSV_FILE)

print("\nDataset loaded successfully!")


# ============================================================
# 4. INITIAL DATASET INSPECTION
# ============================================================

print("\n" + "=" * 70)
print("1. INITIAL DATASET INSPECTION")
print("=" * 70)

print("\nDataset Shape:")
print(df.shape)

print("\nNumber of Rows:", df.shape[0])
print("Number of Columns:", df.shape[1])

print("\nColumn Names:")
print(df.columns.tolist())

print("\nFirst 5 Rows:")
print(df.head())

print("\nData Types:")
print(df.dtypes)

print("\nDataset Information:")
df.info()


# ============================================================
# 5. MISSING VALUE CHECK
# ============================================================

print("\n" + "=" * 70)
print("2. MISSING VALUE CHECK")
print("=" * 70)

missing_values = df.isnull().sum()

print(missing_values)

if missing_values.sum() == 0:
    print("\nNo missing values found.")
else:
    print("\nMissing values found.")


# ============================================================
# 6. DUPLICATE CHECK
# ============================================================

print("\n" + "=" * 70)
print("3. DUPLICATE CHECK")
print("=" * 70)

duplicate_count = df.duplicated().sum()

print("Number of duplicate rows:", duplicate_count)


# ============================================================
# 7. DATA CLEANING
# ============================================================

print("\n" + "=" * 70)
print("4. DATA CLEANING")
print("=" * 70)

# Convert Date column
df["Date"] = pd.to_datetime(
    df["Date"],
    errors="coerce"
)

# Remove rows with missing values
df = df.dropna()

# Remove duplicate rows
df = df.drop_duplicates()

print("Dataset shape after cleaning:", df.shape)


# ============================================================
# 8. DESCRIPTIVE STATISTICS
# ============================================================

print("\n" + "=" * 70)
print("5. DESCRIPTIVE STATISTICS")
print("=" * 70)

numeric_columns = df.select_dtypes(
    include=np.number
).columns.tolist()

print("\nNumerical Columns:")
print(numeric_columns)


# Mean
print("\n--- MEAN ---")

for column in numeric_columns:
    print(
        f"{column}: {df[column].mean():.2f}"
    )


# Median
print("\n--- MEDIAN ---")

for column in numeric_columns:
    print(
        f"{column}: {df[column].median():.2f}"
    )


# Mode
print("\n--- MODE ---")

for column in numeric_columns:

    modes = df[column].mode()

    if len(modes) > 0:
        print(
            f"{column}: {modes.iloc[0]}"
        )


# Standard deviation
print("\n--- STANDARD DEVIATION ---")

for column in numeric_columns:
    print(
        f"{column}: {df[column].std():.2f}"
    )


# Complete statistics
print("\n--- COMPLETE DESCRIPTIVE STATISTICS ---")

print(
    df[numeric_columns].describe()
)


# ============================================================
# 9. CREATE TIME FEATURES
# ============================================================

df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month
df["Month Name"] = df["Date"].dt.strftime("%B")
df["Quarter"] = df["Date"].dt.to_period("Q").astype(str)


# ============================================================
# 10. MONTHLY SALES TREND
# ============================================================

print("\n" + "=" * 70)
print("6. MONTHLY SALES TREND")
print("=" * 70)

monthly_sales = (
    df.groupby(
        df["Date"].dt.to_period("M")
    )["Total Amount"]
    .sum()
    .reset_index()
)

monthly_sales["Date"] = (
    monthly_sales["Date"].dt.to_timestamp()
)

print("\nMonthly Sales:")
print(monthly_sales)


plt.figure(figsize=(14, 6))

plt.plot(
    monthly_sales["Date"],
    monthly_sales["Total Amount"],
    marker="o",
    linewidth=2
)

plt.title(
    "Monthly Sales Trend",
    fontsize=16
)

plt.xlabel("Month")
plt.ylabel("Total Sales")

plt.xticks(rotation=45)

plt.tight_layout()

plt.show()


print("\nObservation:")
print(
    "The monthly sales trend shows how total revenue changes "
    "over time and helps identify high and low sales periods."
)


# ============================================================
# 11. QUARTERLY SALES TREND
# ============================================================

print("\n" + "=" * 70)
print("7. QUARTERLY SALES TREND")
print("=" * 70)

quarterly_sales = (
    df.groupby("Quarter")["Total Amount"]
    .sum()
    .reset_index()
)

print("\nQuarterly Sales:")
print(quarterly_sales)


plt.figure(figsize=(10, 6))

plt.plot(
    quarterly_sales["Quarter"],
    quarterly_sales["Total Amount"],
    marker="o",
    linewidth=2
)

plt.title(
    "Quarterly Sales Trend",
    fontsize=16
)

plt.xlabel("Quarter")
plt.ylabel("Total Sales")

plt.xticks(rotation=45)

plt.tight_layout()

plt.show()


print("\nObservation:")
print(
    "Quarterly sales provide a broader view of business "
    "performance and help identify strong and weak quarters."
)


# ============================================================
# 12. CUSTOMER AGE GROUP ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("8. CUSTOMER AGE GROUP ANALYSIS")
print("=" * 70)

age_bins = [
    0,
    18,
    25,
    35,
    45,
    55,
    65,
    100
]

age_labels = [
    "Under 18",
    "18-25",
    "26-35",
    "36-45",
    "46-55",
    "56-65",
    "65+"
]

df["Age Group"] = pd.cut(
    df["Age"],
    bins=age_bins,
    labels=age_labels,
    include_lowest=True
)

age_counts = (
    df["Age Group"]
    .value_counts()
    .sort_index()
)

print("\nCustomers by Age Group:")
print(age_counts)


plt.figure(figsize=(10, 6))

age_counts.plot(
    kind="bar"
)

plt.title(
    "Customer Distribution by Age Group",
    fontsize=16
)

plt.xlabel("Age Group")
plt.ylabel("Number of Customers")

plt.xticks(rotation=45)

plt.tight_layout()

plt.show()


print("\nObservation:")
print(
    "The age group distribution identifies the major customer "
    "segments and helps businesses target their marketing efforts."
)


# ============================================================
# 13. GENDER BREAKDOWN
# ============================================================

print("\n" + "=" * 70)
print("9. CUSTOMER GENDER BREAKDOWN")
print("=" * 70)

gender_counts = df["Gender"].value_counts()

print("\nGender Distribution:")
print(gender_counts)


plt.figure(figsize=(8, 5))

gender_counts.plot(
    kind="bar"
)

plt.title(
    "Customer Gender Distribution",
    fontsize=16
)

plt.xlabel("Gender")
plt.ylabel("Number of Customers")

plt.tight_layout()

plt.show()


print("\nObservation:")
print(
    "The gender distribution shows the representation of "
    "different customer groups in the dataset."
)


# ============================================================
# 14. TOP 10 BEST-SELLING PRODUCTS/CATEGORIES
# ============================================================

print("\n" + "=" * 70)
print("10. TOP 10 BEST-SELLING PRODUCT CATEGORIES")
print("=" * 70)

top_products = (
    df.groupby("Product Category")["Quantity"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

print("\nTop 10 Product Categories:")
print(top_products)


plt.figure(figsize=(10, 6))

top_products.sort_values().plot(
    kind="barh"
)

plt.title(
    "Top 10 Best-Selling Product Categories",
    fontsize=16
)

plt.xlabel("Quantity Sold")
plt.ylabel("Product Category")

plt.tight_layout()

plt.show()


print("\nObservation:")
print(
    "The top-selling categories indicate which products have "
    "the highest sales volume and should receive sufficient inventory."
)


# ============================================================
# 15. REVENUE BY PRODUCT CATEGORY
# ============================================================

print("\n" + "=" * 70)
print("11. REVENUE BY PRODUCT CATEGORY")
print("=" * 70)

category_revenue = (
    df.groupby("Product Category")["Total Amount"]
    .sum()
    .sort_values(ascending=False)
)

print("\nRevenue by Category:")
print(category_revenue)


plt.figure(figsize=(10, 6))

category_revenue.plot(
    kind="bar"
)

plt.title(
    "Revenue by Product Category",
    fontsize=16
)

plt.xlabel("Product Category")
plt.ylabel("Revenue")

plt.xticks(rotation=45)

plt.tight_layout()

plt.show()


print("\nObservation:")
print(
    "Revenue by category identifies which product categories "
    "contribute most to total business revenue."
)


# ============================================================
# 16. CORRELATION MATRIX
# ============================================================

print("\n" + "=" * 70)
print("12. CORRELATION ANALYSIS")
print("=" * 70)

correlation_columns = [
    "Age",
    "Quantity",
    "Price per Unit",
    "Total Amount"
]

correlation_matrix = df[
    correlation_columns
].corr()

print("\nCorrelation Matrix:")
print(correlation_matrix)


plt.figure(figsize=(9, 7))

sns.heatmap(
    correlation_matrix,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    linewidths=0.5
)

plt.title(
    "Correlation Matrix of Numerical Variables",
    fontsize=16
)

plt.tight_layout()

plt.show()


print("\nObservation:")
print(
    "The correlation heatmap shows relationships between age, "
    "quantity, price per unit, and total amount."
)


# ============================================================
# 17. ADDITIONAL VISUALIZATION
# AGE VS TOTAL SPENDING
# ============================================================

print("\n" + "=" * 70)
print("13. ADDITIONAL VISUALIZATION")
print("=" * 70)

plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=df,
    x="Age",
    y="Total Amount",
    hue="Gender",
    alpha=0.7
)

plt.title(
    "Customer Age vs Total Spending",
    fontsize=16
)

plt.xlabel("Customer Age")
plt.ylabel("Total Amount")

plt.tight_layout()

plt.show()


print("\nObservation:")
print(
    "The scatter plot helps identify whether spending patterns "
    "differ across customer ages and genders."
)


# ============================================================
# 18. REVENUE BY GENDER
# ============================================================

gender_revenue = (
    df.groupby("Gender")["Total Amount"]
    .sum()
    .sort_values(ascending=False)
)

print("\n" + "=" * 70)
print("14. REVENUE BY GENDER")
print("=" * 70)

print(gender_revenue)


plt.figure(figsize=(8, 5))

gender_revenue.plot(
    kind="bar"
)

plt.title(
    "Total Revenue by Gender",
    fontsize=16
)

plt.xlabel("Gender")
plt.ylabel("Revenue")

plt.tight_layout()

plt.show()


# ============================================================
# 19. BUSINESS METRICS
# ============================================================

print("\n" + "=" * 70)
print("15. KEY BUSINESS METRICS")
print("=" * 70)

total_revenue = df["Total Amount"].sum()

total_quantity = df["Quantity"].sum()

average_transaction = df["Total Amount"].mean()

unique_customers = df["Customer ID"].nunique()

print(
    f"Total Revenue: ₹{total_revenue:,.2f}"
)

print(
    f"Total Quantity Sold: {total_quantity:,.0f}"
)

print(
    f"Average Transaction Value: ₹{average_transaction:,.2f}"
)

print(
    f"Unique Customers: {unique_customers:,}"
)


# ============================================================
# 20. FINAL CONCLUSION
# ============================================================

print("\n" + "=" * 70)
print("16. CONCLUSION")
print("=" * 70)

print("""
KEY FINDINGS:

1. Monthly and quarterly sales analysis helps identify high
   and low sales periods.

2. Customer age and gender analysis identifies the major
   customer segments.

3. Product category analysis identifies the categories with
   the highest sales volume.

4. Revenue analysis shows which product categories generate
   the most revenue.

5. Correlation analysis shows relationships between numerical
   variables.

6. Age versus spending analysis provides additional insight
   into customer purchasing behaviour.


ACTIONABLE BUSINESS RECOMMENDATIONS:

1. Maintain sufficient inventory for high-performing product
   categories to reduce stock-out risk.

2. Use customer demographic information to create targeted
   marketing campaigns.

3. Increase promotions and inventory before high-sales
   months and quarters.

4. Investigate low-performing categories to determine whether
   pricing, demand, or marketing is affecting performance.

5. Use bundles, cross-selling, and personalized offers to
   increase average transaction value.
""")


# ============================================================
# 21. FINISHED
# ============================================================

print("=" * 70)
print("EDA COMPLETED SUCCESSFULLY!")
print("=" * 70)