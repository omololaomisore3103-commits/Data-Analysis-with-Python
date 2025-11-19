# =========================================================
# CLIMATE CHANGE & MIGRATION IN RUSSIAN REGIONS
# Full Python Script (10 Visualizations) - FIXED
# =========================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm

sns.set(style="whitegrid")

# ---------------------------------------------------------
# 1. Load Dataset
# ---------------------------------------------------------
df = pd.read_csv("climate_migration_russia.csv")
print(df.head(), "\n")

# ---------------------------------------------------------
# 2. Summary Statistics
# ---------------------------------------------------------
print(df.describe(), "\n")

# ---------------------------------------------------------
# 3. Correlation Matrix Heatmap (Plot 1) - FIXED
# ---------------------------------------------------------
numeric_cols = df.select_dtypes(include=[np.number]).columns
df_numeric = df[numeric_cols]

plt.figure(figsize=(10, 6))
sns.heatmap(df_numeric.corr(), annot=True, cmap="coolwarm", fmt='.2f')
plt.title("Correlation Matrix: Climate Risks & Migration")
plt.tight_layout()
plt.show()

# ---------------------------------------------------------
# 4. Scatter: Temperature Increase vs Migration (Plot 2)
# ---------------------------------------------------------
plt.figure(figsize=(6,4))
sns.regplot(x="avg_temp_increase", y="net_migration_rate", data=df)
plt.title("Temperature Increase and Net Migration Rate")
plt.tight_layout()
plt.show()

# ---------------------------------------------------------
# 5. Scatter: Forest Fires vs Migration (Plot 3)
# ---------------------------------------------------------
plt.figure(figsize=(6,4))
sns.regplot(x="forest_fire_incidence", y="net_migration_rate", data=df)
plt.title("Forest Fire Incidence and Net Migration Rate")
plt.tight_layout()
plt.show()

# ---------------------------------------------------------
# 6. Scatter: Permafrost Degradation vs Migration (Plot 4)
# ---------------------------------------------------------
plt.figure(figsize=(6,4))
sns.regplot(x="permafrost_degradation_index", y="net_migration_rate", data=df)
plt.title("Permafrost Degradation and Net Migration Rate")
plt.tight_layout()
plt.show()

# ---------------------------------------------------------
# 7. Composite Environmental Risk Index
# ---------------------------------------------------------
df["risk_index"] = (
    df["avg_temp_increase"].rank(pct=True) +
    df["forest_fire_incidence"].rank(pct=True) +
    df["flood_events"].rank(pct=True) +
    df["permafrost_degradation_index"].rank(pct=True)
) / 4

print("Environmental Risk Index by Region:\n")
print(df[["region", "risk_index"]].sort_values("risk_index", ascending=False), "\n")

# ---------------------------------------------------------
# 8. Barplot: Environmental Risk Index by Region (Plot 5)
# ---------------------------------------------------------
df_sorted = df.sort_values("risk_index", ascending=True)

plt.figure(figsize=(10,6))
sns.barplot(x="risk_index", y="region", data=df_sorted, palette="viridis")
plt.title("Environmental Risk Levels Across Russian Regions")
plt.xlabel("Environmental Risk Index (0–1)")
plt.ylabel("Region")
plt.tight_layout()
plt.show()

# ---------------------------------------------------------
# 9. Boxplot: Distribution of Climate Variables (Plot 6)
# ---------------------------------------------------------
plt.figure(figsize=(10,6))
sns.boxplot(data=df[["avg_temp_increase", "forest_fire_incidence",
                     "permafrost_degradation_index", "flood_events"]])
plt.title("Distribution of Climate Risk Variables")
plt.xticks(rotation=15)
plt.tight_layout()
plt.show()

# ---------------------------------------------------------
# 10. Pairplot of Climate Variables (Plot 7)
# ---------------------------------------------------------
sns.pairplot(df[[
    "avg_temp_increase",
    "forest_fire_incidence",
    "permafrost_degradation_index",
    "net_migration_rate"
]], kind="reg")
plt.suptitle("Pairplot: Climate Variables and Migration", y=1.02)
plt.show()

# ---------------------------------------------------------
# 11. Line Plot: Risk Index vs Migration (Plot 8)
# ---------------------------------------------------------
plt.figure(figsize=(8,5))
plt.plot(df["risk_index"].sort_values().values, 
         df["net_migration_rate"].iloc[df["risk_index"].argsort()].values,
         marker="o", linewidth=2)
plt.title("Environmental Risk vs Migration (Ranked)")
plt.xlabel("Environmental Risk Index (Ranked)")
plt.ylabel("Net Migration Rate")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# ---------------------------------------------------------
# 12. Histogram: Migration Rate Distribution (Plot 9)
# ---------------------------------------------------------
plt.figure(figsize=(6,4))
plt.hist(df["net_migration_rate"], bins=8, edgecolor="black", alpha=0.7)
plt.title("Distribution of Net Migration Rates")
plt.xlabel("Net Migration Rate")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()

# ---------------------------------------------------------
# 13. Bubble Chart: Risk vs Migration (Plot 10)
# ---------------------------------------------------------
plt.figure(figsize=(8,5))
scatter = plt.scatter(df["risk_index"], df["net_migration_rate"], 
                      s=df["income_per_capita"]/4, alpha=0.6, c=df["risk_index"],
                      cmap="viridis", edgecolors="black", linewidth=0.5)
plt.colorbar(scatter, label="Risk Index")
plt.title("Risk vs Migration (Bubble size = Income per Capita)")
plt.xlabel("Environmental Risk Index")
plt.ylabel("Net Migration Rate")
plt.tight_layout()
plt.show()

# ---------------------------------------------------------
# 14. Regression Models
# ---------------------------------------------------------
print("\n" + "="*60)
print("REGRESSION ANALYSIS")
print("="*60 + "\n")

# Simple regression
X1 = sm.add_constant(df["risk_index"])
y = df["net_migration_rate"]
model1 = sm.OLS(y, X1).fit()
print("Simple Regression: Migration ~ Environmental Risk Index\n")
print(model1.summary(), "\n")

# Full model
X2 = df[[
    "avg_temp_increase",
    "forest_fire_incidence",
    "permafrost_degradation_index",
    "unemployment_rate",
    "income_per_capita"
]]
X2 = sm.add_constant(X2)
model2 = sm.OLS(y, X2).fit()
print("Multiple Regression: Migration ~ Climate + Economic Controls\n")
print(model2.summary(), "\n")

# ---------------------------------------------------------
# 15. Final Correlation Summary
# ---------------------------------------------------------
print("="*60)
print("CORRELATION WITH NET MIGRATION RATE")
print("="*60)
print(df_numeric.corr()["net_migration_rate"].sort_values(), "\n")

print("\n" + "="*60)
print("ANALYSIS COMPLETE - 10 VISUALIZATIONS GENERATED")
print("="*60)
