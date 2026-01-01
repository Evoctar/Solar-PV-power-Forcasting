import pandas as pd
import numpy as np
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

def prepare_data(df, target_col='Solar(PV)_Binned', regression_target_col='Solar(PV)'):
    """
    Separates features and targets (both categorical and regression).
    """
    # Drop non-numeric columns and target
    X = df.select_dtypes(include=[np.number]).drop(columns=[col for col in df.columns if 'Binned' in col], errors='ignore')
    
    # Drop regression target from features if it exists
    if regression_target_col in X.columns:
        X = X.drop(columns=[regression_target_col])
        
    y = df[target_col]
    y_reg = df[regression_target_col] if regression_target_col in df.columns else None
    
    # Encode y if it's categorical (strings)
    if y.dtype == 'object' or y.dtype.name == 'category':
        y = y.astype('category').cat.codes
        
    return X, y, y_reg

def apply_pca(X, n_components=2):
    """Applies PCA to the data."""
    print(f"\n--- Applying PCA (n_components={n_components}) ---")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    pca = PCA(n_components=n_components)
    X_pca = pca.fit_transform(X_scaled)
    # Plotting is handled in plot_dim_reduction_comparison
    return X_pca, pca

def apply_svd(X, n_components=2):
    """Applies Singular Value Decomposition (SVD)."""
    print(f"\n--- Applying SVD (n_components={n_components}) ---")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    svd = TruncatedSVD(n_components=n_components)
    X_svd = svd.fit_transform(X_scaled)
    return X_svd, svd

def apply_lda(X, y, n_components=None):
    """Applies LDA to the data."""
    print(f"\n--- Applying LDA ---")
    n_classes = len(np.unique(y))
    if n_components is None:
        n_components = min(n_classes - 1, X.shape[1])
        
    if n_components < 1:
        print("LDA cannot be applied (n_classes < 2).")
        return X, None

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    lda = LinearDiscriminantAnalysis(n_components=n_components)
    X_lda = lda.fit_transform(X_scaled, y)
    return X_lda, lda

def plot_dim_reduction_comparison(X, y):
    """Draws PCA, SVD, and LDA side-by-side for comparison."""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    
    svd = TruncatedSVD(n_components=2)
    X_svd = svd.fit_transform(X_scaled)
    
    n_classes = len(np.unique(y))
    lda = LinearDiscriminantAnalysis(n_components=min(2, n_classes-1))
    X_lda = lda.fit_transform(X_scaled, y)
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # PCA Plot
    axes[0].scatter(X_pca[:, 0], X_pca[:, 1], c=y, cmap='viridis', alpha=0.6)
    axes[0].set_title('PCA Comparison')
    axes[0].set_xlabel('PC 1')
    axes[0].set_ylabel('PC 2')
    
    # SVD Plot
    axes[1].scatter(X_svd[:, 0], X_svd[:, 1], c=y, cmap='plasma', alpha=0.6)
    axes[1].set_title('SVD Comparison')
    axes[1].set_xlabel('SVD 1')
    axes[1].set_ylabel('SVD 2')
    
    # LDA Plot
    axes[2].scatter(X_lda[:, 0], X_lda[:, 1], c=y, cmap='coolwarm', alpha=0.6)
    axes[2].set_title('LDA Comparison')
    axes[2].set_xlabel('LD 1')
    axes[2].set_ylabel('LD 2')
    
    plt.tight_layout()
    plt.savefig('comparison_dim_reduction.png')
    plt.close()
    print("Saved comparison_dim_reduction.png")

def split_dataset(X, y, y_reg=None, test_size=0.2, random_state=42):
    """Splits the dataset into training and testing sets."""
    print(f"\n--- Splitting Dataset (Test Size: {test_size}) ---")
    if y_reg is not None:
        X_train, X_test, y_train, y_test, y_reg_train, y_reg_test = train_test_split(
            X, y, y_reg, test_size=test_size, random_state=random_state)
        return X_train, X_test, y_train, y_test, y_reg_train, y_reg_test
    else:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
        return X_train, X_test, y_train, y_test
