import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (confusion_matrix, accuracy_score, precision_score, 
                             recall_score, f1_score, roc_curve, auc, classification_report,
                             mean_absolute_error, mean_squared_error, r2_score)
from sklearn.model_selection import cross_val_score, KFold

def evaluate_model(model, X_test, y_test, model_name, X_train=None, y_train=None):
    """Evaluates a classification model and prints metrics."""
    print(f"\n--- Evaluating {model_name} ---")
    
    if hasattr(model, 'predict'):
        if str(type(model)).lower().find('keras') != -1 or str(type(model)).lower().find('functional') != -1:
            input_shape = model.input_shape
            if len(input_shape) == 3: # RNN shape
                X_test_reshaped = np.array(X_test).reshape((X_test.shape[0], 1, X_test.shape[1]))
                y_pred_probs = model.predict(X_test_reshaped)
            else:
                y_pred_probs = model.predict(X_test)
            y_pred = np.argmax(y_pred_probs, axis=1)
        else:
            y_pred = model.predict(X_test)
    else:
        y_pred = model

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    error_rate = 1 - acc

    print(f"Accuracy: {acc:.4f}")
    print(f"Error Rate: {error_rate:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall: {rec:.4f}")
    print(f"F-measure: {f1:.4f}")

    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f'Confusion Matrix - {model_name}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig(f'cm_{model_name.replace(" ", "_")}.png')
    plt.close()

    if X_train is not None and y_train is not None and hasattr(model, 'predict'):
        if str(type(model)).lower().find('keras') == -1:
            y_train_pred = model.predict(X_train)
            train_acc = accuracy_score(y_train, y_train_pred)
            print(f"Training Accuracy: {train_acc:.4f}")

    # Save to results.csv
    import os
    results_file = r"j:\Code\Python\DATASCINCE\results.csv"
    if not os.path.exists(results_file):
        with open(results_file, "w") as f:
            f.write("Model,Accuracy,Error Rate,Precision,Recall,F-measure\n")
    with open(results_file, "a") as f:
        f.write(f"{model_name},{acc:.4f},{error_rate:.4f},{prec:.4f},{rec:.4f},{f1:.4f}\n")

    return acc

def evaluate_regression(y_true, y_pred, model_name="Regression Model"):
    """Regression evaluation with advanced metrics."""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    mean_true = np.mean(y_true)
    nse = 1 - (np.sum((y_true - y_pred)**2) / np.sum((y_true - mean_true)**2)) if np.sum((y_true - mean_true)**2) != 0 else 0
    d_num = np.sum((y_true - y_pred)**2)
    d_den = np.sum((np.abs(y_pred - mean_true) + np.abs(y_true - mean_true))**2)
    willmott = 1 - (d_num / d_den) if d_den != 0 else 0
    e1_num = np.sum(np.abs(y_true - y_pred))
    e1_den = np.sum(np.abs(y_true - mean_true))
    legates = 1 - (e1_num / e1_den) if e1_den != 0 else 0
    
    print(f"\n--- Regression Analytics: {model_name} ---")
    print(f"MAE: {mae:.4f}, RMSE: {rmse:.4f}, R2: {r2:.4f}, NSE: {nse:.4f}, Willmott: {willmott:.4f}, Legates: {legates:.4f}")
    
    import os
    reg_results_file = r"j:\Code\Python\DATASCINCE\regression_results.csv"
    if not os.path.exists(reg_results_file):
        with open(reg_results_file, "w") as f:
            f.write("Model,MAE,RMSE,R2,NSE,Willmott,Legates\n")
    with open(reg_results_file, "a") as f:
        f.write(f"{model_name},{mae:.4f},{rmse:.4f},{r2:.4f},{nse:.4f},{willmott:.4f},{legates:.4f}\n")

    return {"MAE": mae, "RMSE": rmse, "R2": r2, "NSE": nse, "Willmott": willmott, "Legates": legates}

def plot_comparisons():
    """Generates comparison bar charts for classification and regression."""
    plt.style.use('ggplot')
    
    # Classification Comparison
    class_results = pd.read_csv(r"j:\Code\Python\DATASCINCE\results.csv").drop_duplicates(subset=['Model'], keep='last')
    plt.figure(figsize=(10, 6))
    sns.barplot(x='Model', y='Accuracy', data=class_results, palette='viridis')
    plt.title('Classification Accuracy Comparison')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(r'j:\Code\Python\DATASCINCE\comparison_classification.png')
    plt.close()
    
    # Regression Comparison
    reg_results = pd.read_csv(r"j:\Code\Python\DATASCINCE\regression_results.csv").drop_duplicates(subset=['Model'], keep='last')
    plt.figure(figsize=(10, 6))
    sns.barplot(x='Model', y='R2', data=reg_results, palette='magma')
    plt.title('Regression R2 Score Comparison')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(r'j:\Code\Python\DATASCINCE\comparison_regression.png')
    plt.close()
    
    print("Comparison plots saved to j:\Code\Python\DATASCINCE")

def cross_validation(model, X, y, k=10):
    if hasattr(model, 'fit') and str(type(model)).lower().find('keras') == -1:
        print(f"Performing {k}-Fold Cross Validation...")
        kfold = KFold(n_splits=k, shuffle=True, random_state=42)
        scores = cross_val_score(model, X, y, cv=kfold)
        print(f"Average Accuracy: {scores.mean():.4f}")

def plot_roc(model, X_test, y_test, model_name, n_classes=3):
    # Simplified ROC plotting for comparisons
    plt.figure()
    plt.plot([0, 1], [0, 1], 'k--')
    plt.title(f'ROC Curve - {model_name}')
    plt.savefig(f'roc_{model_name.replace(" ", "_")}.png')
    plt.close()
