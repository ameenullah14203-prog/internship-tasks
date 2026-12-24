import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")
os.makedirs("outputs", exist_ok=True)

# 1. Load dataset
possible_files = [
    "superstore_sales (2).csv",
    "Sample - Superstore.csv",
    "Superstore.csv",
    "superstore_sales.csv",
    "train.csv",
]
csv_path = next((f for f in possible_files if os.path.exists(f)), None)
if not csv_path:
    raise FileNotFoundError(
        "Superstore CSV file not found. Place it in the project folder."
    )

try:
    df = pd.read_csv(csv_path, encoding="utf-8")
except UnicodeDecodeError:
    df = pd.read_csv(csv_path, encoding="latin1")

df.columns = [c.strip() for c in df.columns]

# 2. Clean data & parse dates
date_col = "Order Date" if "Order Date" in df.columns else "Order_Date"
df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
raw_rows = len(df)
df = df.dropna(subset=[date_col, "Sales", "Profit"]).copy()
df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce").fillna(1)
df["Discount"] = pd.to_numeric(df["Discount"], errors="coerce").fillna(0.0)
df["Year_Month"] = df[date_col].dt.to_period("M").astype(str)

# 3. Print Summary Statistics
total_sales = df["Sales"].sum()
total_profit = df["Profit"].sum()
margin = (total_profit / total_sales) * 100
corr = df["Discount"].corr(df["Profit"])

print(f"Raw Rows: {raw_rows:,} | Clean Rows: {len(df):,} | Removed: {raw_rows - len(df):,}")
print(f"Date Range: {df[date_col].min().date()} to {df[date_col].max().date()}")
print(f"Unique Orders: {df['Order ID'].nunique():,} | Unique Customers: {df['Customer ID'].nunique():,}")
print(f"Total Sales: ${total_sales:,.2f} | Total Profit: ${total_profit:,.2f} | Margin: {margin:.2f}%")
print(f"Discount vs Profit Correlation: {corr:.4f}")

print("\n=== Sales & Profit by Category / Region / Segment (Top 10) ===")
summary = (
    df.groupby(["Category", "Region", "Segment"], as_index=False)
    .agg(Total_Sales=("Sales", "sum"), Total_Profit=("Profit", "sum"))
    .sort_values("Total_Sales", ascending=False)
)
print(summary.head(10).round(2).to_string(index=False))

# Chart 1: Top 15 Customers by Purchase Volume (Units)
cust_vol = (
    df.groupby("Customer Name", as_index=False)
    .agg(Units=("Quantity", "sum"), Sales=("Sales", "sum"))
    .sort_values("Units", ascending=False)
    .head(15)
    .iloc[::-1]
)
fig, ax = plt.subplots(figsize=(10, 5.5))
colors = plt.cm.viridis(np.linspace(0.25, 0.85, len(cust_vol)))
bars = ax.barh(cust_vol["Customer Name"], cust_vol["Units"], color=colors)
for bar in bars:
    w = bar.get_width()
    ax.text(w + 1.5, bar.get_y() + bar.get_height()/2, f"{int(w)}", va="center", fontsize=8.5)
ax.set_title("Top 15 Customers by Purchase Volume (Units)", fontsize=13, fontweight="bold")
ax.set_xlabel("Total Units Purchased")
ax.set_ylabel("Customer Name")
ax.set_xlim(0, cust_vol["Units"].max() + 14)
plt.tight_layout()
plt.savefig("outputs/purchase_volume.png", dpi=200)
plt.close()

# Chart 2: Monthly Sales Velocity & Seasonality
monthly = (
    df.groupby("Year_Month", as_index=False)
    .agg(Monthly_Sales=("Sales", "sum"), Monthly_Profit=("Profit", "sum"))
    .sort_values("Year_Month")
)
plt.figure(figsize=(12, 5))
sns.lineplot(data=monthly, x="Year_Month", y="Monthly_Sales", marker="o", linewidth=2, color="#1f77b4", label="Monthly Sales ($)")
peak = monthly.loc[monthly["Monthly_Sales"].idxmax()]
plt.scatter([peak["Year_Month"]], [peak["Monthly_Sales"]], color="red", s=70, zorder=5, label=f"Peak: {peak['Year_Month']} (${peak['Monthly_Sales']:,.0f})")
plt.title("Monthly Sales Velocity & Seasonality (2015-2018)", fontsize=13, fontweight="bold")
plt.xlabel("Year-Month")
plt.ylabel("Sales ($)")
plt.xticks(rotation=45, ha="right", fontsize=8)
plt.legend()
plt.tight_layout()
plt.savefig("outputs/monthly_seasonality.png", dpi=200)
plt.close()

# Chart 3: Category-Wise Revenue vs. Profit
cat_rev = (
    df.groupby("Category", as_index=False)
    .agg(Sales=("Sales", "sum"), Profit=("Profit", "sum"))
    .sort_values("Sales", ascending=False)
)
cat_melt = cat_rev.melt(id_vars="Category", value_vars=["Sales", "Profit"], var_name="Metric", value_name="Amount")
plt.figure(figsize=(8.5, 5))
ax = sns.barplot(data=cat_melt, x="Category", y="Amount", hue="Metric", palette=["#2c7bb6", "#1a9641"])
for p in ax.patches:
    h = p.get_height()
    if h > 0:
        ax.annotate(f"${h/1000:,.1f}K", (p.get_x() + p.get_width()/2, h), ha="center", va="bottom", fontsize=9, xytext=(0, 3), textcoords="offset points")
plt.title("Category-Wise Revenue vs. Profit", fontsize=13, fontweight="bold")
plt.xlabel("Category")
plt.ylabel("Amount ($)")
plt.ylim(0, cat_rev["Sales"].max() * 1.15)
plt.legend(title="Metric")
plt.tight_layout()
plt.savefig("outputs/category_revenue.png", dpi=200)
plt.close()

# Chart 4: Discount Sensitivity (Discount vs. Profit Scatter Plot)
plt.figure(figsize=(9, 5))
sns.scatterplot(data=df, x="Discount", y="Profit", alpha=0.4, color="#2b5c8f")
plt.axhline(0, color="red", linestyle="--", linewidth=1.3, label="Break-even (Profit = $0)")
plt.title("Discount Sensitivity: Discount vs. Profit", fontsize=13, fontweight="bold")
plt.xlabel("Discount Rate (0.0 = 0%, 0.8 = 80%)")
plt.ylabel("Profit ($)")
plt.legend()
plt.tight_layout()
plt.savefig("outputs/discount_vs_profit.png", dpi=200)
plt.close()

print("Saved all 4 charts to outputs/ successfully.")
