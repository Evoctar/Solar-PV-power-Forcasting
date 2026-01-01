import preprocessing
import feature_engineering
import models
import evaluation
import pandas as pd
import os
import numpy as np

DATA_DIR = r"j:\Code\Python\DATASCINCE"
DATA_FILE = os.path.join(DATA_DIR, "AswanData_weatherdata.csv")

def main():
    print("Starting Comprehensive Data Science Pipeline with Comparison Integration...", flush=True)
    
    # Clean up previous results if they exist to avoid stale comparisons
    for f in ["results.csv", "regression_results.csv"]:
        if os.path.exists(os.path.join(DATA_DIR, f)):
            os.remove(os.path.join(DATA_DIR, f))

    # 1. Preprocessing
    df = preprocessing.load_data(DATA_FILE)
    df = preprocessing.clean_data(df)
    df = preprocessing.binning_process(df, target_col='Solar(PV)')
    
    # Re-run EDA plots for comparison documentation
    preprocessing.visualize_data(df)
    
    # 2. Feature Engineering & Reduction
    X, y, y_reg = feature_engineering.prepare_data(df)
    
    # Create Side-by-Side Dimensionality Reduction Comparison
    feature_engineering.plot_dim_reduction_comparison(X, y)
    
    # Split
    X_train, X_test, y_train, y_test, y_reg_train, y_reg_test = feature_engineering.split_dataset(X, y, y_reg)
    
    model_handler = models.Models()
    
    # --- Classification Section ---
    print("\n--- CLASSIFICATION MODELS ---")
    
    # Logistic Regression (Baseline)
    log_reg = model_handler.train_logistic_regression(X_train, y_train)
    evaluation.evaluate_model(log_reg, X_test, y_test, "Logistic Regression")
    
    # Naive Bayes (Baseline)
    nb = model_handler.train_naive_bayes(X_train, y_train)
    evaluation.evaluate_model(nb, X_test, y_test, "Naive Bayes")
    
    # Decision Tree (Best Previous)
    dt = model_handler.train_decision_tree(X_train, y_train)
    evaluation.evaluate_model(dt, X_test, y_test, "Decision Tree")
    
    # Feed Forward NN (MLP)
    ff_nn = model_handler.train_ff_neural_network(X_train, y_train)
    evaluation.evaluate_model(ff_nn, X_test, y_test, "Feed Forward NN")
    
    # Feed Back NN (RNN)
    fb_nn = model_handler.train_fb_neural_network(X_train, y_train)
    if fb_nn:
        evaluation.evaluate_model(fb_nn, X_test, y_test, "Feed Back NN")
    
    # --- Regression Section ---
    print("\n--- REGRESSION COMPARISON ---")
    
    # Linear Regression (OLS)
    ols_model = model_handler.train_linear_regression_stats(X_train, y_reg_train)
    X_test_const = np.column_stack([np.ones(X_test.shape[0]), X_test])
    y_reg_pred = ols_model.predict(X_test_const)
    evaluation.evaluate_regression(y_reg_test, y_reg_pred, "Linear Regression (OLS)")
    
    # Random Forest Regressor (New Best)
    rf = model_handler.train_random_forest_regressor(X_train, y_reg_train)
    y_rf_pred = rf.predict(X_test)
    evaluation.evaluate_regression(y_reg_test, y_rf_pred, "Random Forest Regressor")

    # 3. Final Comparison Plots
    print("\n--- GENERATING FINAL COMPARISON VISUALS ---")
    evaluation.plot_comparisons()

    print("\nPipeline and Comparison Generation Completed Successfullly.")

if __name__ == "__main__":
    main()
