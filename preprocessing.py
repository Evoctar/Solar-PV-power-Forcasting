import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

def load_data(filepath):
    """Loads the dataset from the specified filepath."""
    try:
        df = pd.read_csv(filepath)
        print(f"Data loaded successfully. Shape: {df.shape}")
        return df
    except Exception as e:
        print(f"Error loading data: {e}")
        return None

def clean_data(df):
    """Handles missing values and data types."""
    # Drop the first empty column if it exists (based on file inspection)
    if df.columns[0].strip() == '':
        df = df.drop(df.columns[0], axis=1)
    
    # Convert Date to datetime
    if 'Date' in df.columns:
        df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
    
    # Handle missing values - Impute with mean for numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(df[col].mean())
            print(f"Imputed missing values in {col} with mean.")
            
    return df

def binning_process(df, target_col='Solar(PV)', bins=3, labels=['Low', 'Medium', 'High']):
    """Bins a continuous variable into categories."""
    if target_col in df.columns:
        df[f'{target_col}_Binned'] = pd.cut(df[target_col], bins=bins, labels=labels)
        print(f"Binned {target_col} into {labels}")
    return df

def descriptive_statistics(df):
    """Calculates and prints descriptive statistics."""
    print("\n--- Descriptive Statistics ---")
    desc_stats = df.describe().T
    desc_stats['variance'] = df.var(numeric_only=True)
    desc_stats['skewness'] = df.skew(numeric_only=True)
    desc_stats['kurtosis'] = df.kurt(numeric_only=True)
    
    print(desc_stats[['min', 'max', 'mean', 'variance', 'std', 'skewness', 'kurtosis']])
    return desc_stats

def inferential_statistics(df):
    """Calculates covariance, correlation, and performs tests."""
    print("\n--- Inferential Statistics ---")
    numeric_df = df.select_dtypes(include=[np.number])
    
    # Covariance Matrix
    cov_matrix = numeric_df.cov()
    print("\nCovariance Matrix:")
    print(cov_matrix)
    
    # Correlation Matrix
    corr_matrix = numeric_df.corr()
    print("\nCorrelation Matrix:")
    print(corr_matrix)
    
    # Heatmap
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f")
    plt.title("Correlation Heatmap")
    plt.savefig('correlation_heatmap.png')
    plt.close()
    print("Saved correlation_heatmap.png")
    
    return corr_matrix

def perform_tests(df, target_col_binned):
    """Performs Chi-square, T-test/ANOVA."""
    print("\n--- Statistical Tests ---")
    
    # ANOVA: Compare AvgTemperture across Solar(PV) bins
    if target_col_binned in df.columns and 'AvgTemperture' in df.columns:
        groups = [group['AvgTemperture'].values for name, group in df.groupby(target_col_binned)]
        f_val, p_val = stats.f_oneway(*groups)
        print(f"\nANOVA (AvgTemperture by {target_col_binned}): F={f_val:.4f}, p={p_val:.4f}")
    
    #  bin Humidity for Chi-square test
    df['Humidity_Binned'] = pd.cut(df['Humidity'], bins=3, labels=['Low', 'Medium', 'High'])
    contingency_table = pd.crosstab(df[target_col_binned], df['Humidity_Binned'])
    chi2, p, dof, expected = stats.chi2_contingency(contingency_table)
    print(f"\nChi-square Test ({target_col_binned} vs Humidity_Binned): Chi2={chi2:.4f}, p={p:.4f}")

def visualize_data(df):
    """Generates various plots."""
    print("\n--- Generating Plots ---")
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    
    # Histograms
    df[numeric_cols].hist(figsize=(12, 10), bins=20)
    plt.suptitle("Histograms of Numeric Variables")
    plt.savefig('histograms.png')
    plt.close()
    
    # Boxplots
    plt.figure(figsize=(12, 6))
    sns.boxplot(data=df[numeric_cols])
    plt.xticks(rotation=45)
    plt.title("Boxplots of Numeric Variables")
    plt.savefig('boxplots.png')
    plt.close()
    
    print("Saved histograms.png and boxplots.png")
