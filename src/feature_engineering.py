
# STEP 1: IMPORT LIBRARIES
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Better plot appearance
plt.rcParams["figure.figsize"] = (8, 5)

# STEP 2: LOAD DATASET
df = pd.read_csv("../data/raw/synthetic_em_violation_dataset.csv")

"""
# STEP 3: BASIC DATA EXPLORATION
print("FIRST 5 ROWS")
print(df.head())

print("\nDATASET SHAPE")
print(df.shape)

print("\nCOLUMN TYPES")
print(df.dtypes)

print("\nSTATISTICAL SUMMARY")
print(df.describe())

print("\nMISSING VALUES")
print(df.isnull().sum())

# STEP 4: CHECK CLASS BALANCE
print("\nPASS / FAIL COUNTS")
print(df["em_result"].value_counts())

# Visualize class distribution
sns.countplot(x="em_result", data=df)
plt.title("EM Violation Distribution")
plt.show()

# STEP 5: VISUALIZE FEATURE RELATIONSHIPS
# Histograms
df.hist(bins=20, figsize=(12, 8))
plt.suptitle("Feature Distributions")
plt.show()

# Correlation heatmap
plt.figure(figsize=(10, 6))
sns.heatmap(df.corr(numeric_only=True),
            annot=True,
            cmap="coolwarm")
plt.title("Feature Correlation Matrix")
plt.show()
"""

# STEP 6: FEATURE ENGINEERING
# 6.1 Cross-sectional area: A = Width × Thickness
df["area"] = df["width_um"] * df["thickness_um"]

# 6.2 Current per Via
df["current_per_via"] = df["current_ma"] / (df["via_count"] + 1)
# (+1 avoids divide-by-zero)

# 6.3 Temperature-Current Interaction
df["temp_current_interaction"] = (
    df["temperature_c"] * df["current_ma"]
)

# STEP 7: ENCODE METAL LAYER
# Example: M1 -> 0, M2 -> 1, etc.
df["metal_layer_encoded"] = (
    df["metal_layer"]
    .astype("category")
    .cat.codes
)

# STEP 8: VIEW NEW FEATURES
print("\nNEW FEATURE SUMMARY")
print(df.head())

# STEP 9: CHECK FEATURE IMPORTANCE VISUALLY
# Compare temperature vs label(em_result)
sns.boxplot(x="em_result",
            y="temperature_c",
            data=df)
plt.title("Temperature vs EM Violation")
plt.show()

# STEP 10: SAVE ENGINEERED DATASET
df.to_csv("../data/processed/engineered_em_dataset.csv",
          index=False)

print("\nFeature engineering complete.")
print("New dataset saved.")

