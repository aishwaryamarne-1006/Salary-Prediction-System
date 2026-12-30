"""
Data Preprocessing and Utility Module for Salary Prediction System
-------------------------------------------------------------------
Provides data loading, cleaning, pipeline creation, and Indian currency
formatting helpers for the machine learning workflow and Streamlit application.
"""

import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

# Explicitly define prediction features (strictly excluding Gender)
NUMERICAL_FEATURES = ["Age", "Years_of_Experience"]
CATEGORICAL_FEATURES = ["Education_Level", "Job_Title", "Location"]
ALL_FEATURE_COLS = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
TARGET_COL = "Annual_Salary"

# Ordered education categories for logical references
EDUCATION_LEVELS = ["High School", "Bachelor's", "Master's", "PhD"]


def load_raw_data(file_path: str = "salary_dataset.csv") -> pd.DataFrame:
    """
    Load raw dataset from CSV file.
    """
    df = pd.read_csv(file_path)
    return df


def clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Clean the dataset:
    1. Remove duplicate rows.
    2. Drop records missing the target variable (Annual_Salary).
    3. Ensure logical consistency: Age >= Years_of_Experience + 16.
    4. Remove non-positive salary values or outliers if any.
    
    Returns:
        tuple[pd.DataFrame, dict]: (cleaned_df, cleaning_stats_dict)
    """
    raw_count = len(df)
    stats = {"initial_rows": raw_count}
    
    # 1. Deduplicate
    df_clean = df.drop_duplicates().copy()
    stats["duplicates_removed"] = raw_count - len(df_clean)
    
    # 2. Target check
    if TARGET_COL in df_clean.columns:
        valid_target = df_clean[TARGET_COL].notna() & (df_clean[TARGET_COL] > 0)
        dropped_targets = len(df_clean) - valid_target.sum()
        df_clean = df_clean[valid_target]
        stats["invalid_targets_removed"] = dropped_targets
    
    # 3. Clean numeric anomalies
    if "Age" in df_clean.columns and "Years_of_Experience" in df_clean.columns:
        # If age is not missing and experience is not missing, ensure age >= exp + 16
        valid_logic = ~(
            (df_clean["Age"].notna()) & 
            (df_clean["Years_of_Experience"].notna()) & 
            (df_clean["Age"] < (df_clean["Years_of_Experience"] + 16))
        )
        dropped_anomalies = len(df_clean) - valid_logic.sum()
        df_clean = df_clean[valid_logic]
        stats["logical_anomalies_removed"] = dropped_anomalies
        
        # Clip experience to be non-negative
        df_clean["Years_of_Experience"] = df_clean["Years_of_Experience"].apply(
            lambda x: max(0.0, x) if pd.notna(x) else x
        )

    # 4. Standardize string casings and whitespace for categorical columns
    for col in CATEGORICAL_FEATURES:
        if col in df_clean.columns:
            df_clean[col] = df_clean[col].astype(str).str.strip()
            df_clean.loc[df_clean[col] == "nan", col] = np.nan

    stats["final_rows"] = len(df_clean)
    stats["missing_values"] = df_clean.isnull().sum().to_dict()
    
    return df_clean, stats


def build_preprocessor() -> ColumnTransformer:
    """
    Constructs a ColumnTransformer for preprocessing:
    - Numerical: Median Imputer + StandardScaler
    - Categorical: Most Frequent Imputer + OneHotEncoder (handle_unknown='ignore')
    
    Prevents data leakage because it will only be fitted on X_train.
    """
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    
    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipeline, NUMERICAL_FEATURES),
            ("cat", cat_pipeline, CATEGORICAL_FEATURES)
        ],
        remainder="drop"
    )
    
    return preprocessor


def format_inr(number: float, include_lakh: bool = True) -> str:
    """
    Format a numeric value according to the Indian Rupee (INR) numbering system.
    e.g. 1450000 -> ₹ 14,50,000 (14.50 LPA)
    """
    if pd.isna(number) or number is None:
        return "N/A"
    
    is_negative = number < 0
    num = abs(float(number))
    
    # Format whole and decimal parts
    int_part = int(round(num))
    s = str(int_part)
    
    if len(s) <= 3:
        formatted_num = s
    else:
        last_three = s[-3:]
        remaining = s[:-3]
        # Group remaining by 2 digits from right
        chunks = []
        while len(remaining) > 2:
            chunks.append(remaining[-2:])
            remaining = remaining[:-2]
        if remaining:
            chunks.append(remaining)
        chunks.reverse()
        formatted_num = ",".join(chunks) + "," + last_three
    
    sign = "-" if is_negative else ""
    base_str = f"₹ {sign}{formatted_num}"
    
    if include_lakh and num >= 100000:
        lakh_val = num / 100000.0
        return f"{base_str} ({lakh_val:.2f} LPA)"
    
    return base_str


def format_monthly_inr(annual_salary: float) -> str:
    """
    Calculate and format the estimated monthly gross salary in INR.
    """
    if pd.isna(annual_salary) or annual_salary is None:
        return "N/A"
    monthly = annual_salary / 12.0
    return f"{format_inr(monthly, include_lakh=False)} / month"

