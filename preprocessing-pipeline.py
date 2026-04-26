import pandas as pd
import numpy as np

import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder, OrdinalEncoder
from sklearn.preprocessing import StandardScaler, MinMaxScaler

# ----------------------------
# 0) Loading dataset
# ----------------------------
file_path = "../homeworks/data-driven/tasks/student_datasets/bank_dataset_student_810904023.csv"
df = pd.read_csv(file_path)

print("\n--- Raw head ---")
print(df.head())

print("\n--- Raw shape ---")
print(df.shape)

print("\n--- Raw info ---")
print(df.info())

print("\n--- Raw numeric describe ---")
print(df.describe())

print("\n--- Raw missing values per column ---")
missing_before = df.isnull().sum()
print(missing_before)
print("Total missing:", missing_before.sum())

# ----------------------------
# 1) Missing values handling
#    - If none exist, create some then impute (task requirement)
# ----------------------------
total_missing = df.isnull().sum().sum()

if total_missing == 0:
    print("\nNo missing values found. Creating artificial missing values (5%) in a few columns...")
    rng = np.random.default_rng(42)

    # choose safe columns that exist
    cols_to_nan = [c for c in ["age", "balance", "job"] if c in df.columns]
    for col in cols_to_nan:
        idx = rng.choice(df.index, size=int(0.05 * len(df)), replace=False)
        df.loc[idx, col] = np.nan

print("\n--- Missing values after possible creation ---")
missing_mid = df.isnull().sum()
print(missing_mid)
print("Total missing:", missing_mid.sum())

# Impute (conditionally per column)
numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns
categorical_cols = df.select_dtypes(include=["object", "string", "category"]).columns

# Numeric: mean if roughly symmetric, median if skewed
for col in numeric_cols:
    if df[col].isnull().sum() > 0:
        skewness = df[col].skew()
        if abs(skewness) < 0.5:
            fill_value = df[col].mean()
            method = "MEAN"
        else:
            fill_value = df[col].median()
            method = "MEDIAN"
        df[col] = df[col].fillna(fill_value)
        print(f"Imputed numeric '{col}' using {method} (skewness={skewness:.3f})")

# Categorical: mode
for col in categorical_cols:
    if df[col].isnull().sum() > 0:
        mode_value = df[col].mode(dropna=True)[0]
        df[col] = df[col].fillna(mode_value)
        print(f"Imputed categorical '{col}' using MODE ('{mode_value}')")

print("\n--- Missing values after imputation (must be all zeros) ---")
missing_after = df.isnull().sum()
print(missing_after)
print("Total missing:", missing_after.sum())

# ----------------------------
# 1.5) Drop identifier column (student_code)
# ----------------------------
if "student_code" in df.columns:
    df = df.drop(columns=["student_code"])
    print("\nDropped 'student_code' because it's an identifier (not a predictive feature).")

# ----------------------------
# 2) Encoding non-numeric variables
# ----------------------------
# 2.1 Target label y: LabelEncoder (yes/no -> 1/0)
le_y = LabelEncoder()
df["y"] = le_y.fit_transform(df["y"])
print("\nEncoded target 'y' with LabelEncoder. Classes:", list(le_y.classes_))

# 2.2 Binary columns: map yes/no safely
# (keeps 'unknown' if present rather than silently turning it into a pseudo-number order)
binary_cols = [c for c in ["default", "housing", "loan"] if c in df.columns]
binary_map = {"no": 0, "yes": 1}

for col in binary_cols:
    # if unknown exists, keep it as a separate category later by mapping to -1
    df[col] = df[col].map(binary_map).fillna(-1).astype(int)
    print(f"Encoded binary '{col}' with mapping no->0, yes->1, unknown/other->-1.")

# 2.3 Ordinal encode education: primary < secondary < tertiary
ord_encoder = OrdinalEncoder(
    categories=[["primary", "secondary", "tertiary"]],
    handle_unknown="use_encoded_value",
    unknown_value=-1
)
df["education"] = ord_encoder.fit_transform(df[["education"]]).astype(int)
print("\nEncoded 'education' with OrdinalEncoder: primary<secondary<tertiary, unknown->-1.")

# 2.4 One-hot encode nominal categorical variables (no order)
nominal_cols = [c for c in ["job", "marital", "contact", "poutcome"] if c in df.columns]
df = pd.get_dummies(df, columns=nominal_cols, drop_first=True)
print("\nOne-hot encoded nominal columns:", nominal_cols)

# Quick check: no text columns should remain
remaining_text = df.select_dtypes(include=["object", "string", "category"]).columns.tolist()
print("\nRemaining text columns (should be empty):", remaining_text)

# ----------------------------
# 3) Outlier checking and conditional removal
#    Apply only to continuous columns, not to:
#      - y (target)
#      - education (encoded category)
#      - binary columns / one-hot columns
# ----------------------------
def iqr_bounds(s: pd.Series):
    q1 = s.quantile(0.25)
    q3 = s.quantile(0.75)
    iqr = q3 - q1
    return q1 - 1.5 * iqr, q3 + 1.5 * iqr

def outlier_report(dataframe, column):
    low, high = iqr_bounds(dataframe[column])
    mask = (dataframe[column] < low) | (dataframe[column] > high)
    return mask.sum(), low, high

# Choose continuous columns explicitly (most defensible for this dataset)
continuous_cols = [c for c in ["age", "balance", "duration", "campaign", "pdays", "previous"] if c in df.columns]

print("\n--- Outlier check (IQR) on continuous columns ---")
rows_before = len(df)
for col in continuous_cols:
    count_out, low, high = outlier_report(df, col)
    print(f"{col}: outliers={count_out}, bounds=[{low:.3f}, {high:.3f}]")

# Remove only if outliers exist (check first, then remove if conditions justify)
for col in continuous_cols:
    count_out, low, high = outlier_report(df, col)
    if count_out > 0:
        df = df[(df[col] >= low) & (df[col] <= high)]
        print(f"Removed outliers in '{col}'. New rows: {len(df)}")

print("\nRows before outlier removal:", rows_before)
print("Rows after outlier removal:", len(df))

# Optional: Boxplots for continuous columns only
for col in continuous_cols:
    plt.figure(figsize=(6, 4))
    plt.boxplot(df[col].dropna().values)
    plt.title(f"Boxplot of {col} after cleaning")
    plt.show()

# ----------------------------
# 4) Scaling
# ----------------------------
X = df.drop("y", axis=1)
y = df["y"]

# StandardScaler
scaler_standard = StandardScaler()
X_standard = pd.DataFrame(scaler_standard.fit_transform(X), columns=X.columns)

# MinMaxScaler
scaler_minmax = MinMaxScaler()
X_minmax = pd.DataFrame(scaler_minmax.fit_transform(X), columns=X.columns)

# ----------------------------
# 5) Save outputs (CSV + Excel)
# ----------------------------
X_standard.to_csv("processed_standard.csv", index=False)
X_minmax.to_csv("processed_minmax.csv", index=False)

df.to_excel("cleaned_encoded_dataset.xlsx", index=False)
X_minmax.to_excel("processed_minmax.xlsx", index=False)
X_standard.to_excel("processed_standard.xlsx", index=False)

print("\nSaved:")
print("- processed_standard.csv")
print("- processed_minmax.csv")
print("- cleaned_encoded_dataset.xlsx")
print("- processed_standard.xlsx")
print("- processed_minmax.xlsx")
