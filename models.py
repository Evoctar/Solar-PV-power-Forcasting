import pandas as pd
import numpy as np
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor

try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Dense, SimpleRNN, Input
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False

try:
    from pgmpy.models import BayesianNetwork
    from pgmpy.estimators import MaximumLikelihoodEstimator
    from pgmpy.inference import VariableElimination
    PGMPY_AVAILABLE = True
except ImportError:
    PGMPY_AVAILABLE = False

class Models:
    def __init__(self):
        self.models = {}

    def train_logistic_regression(self, X_train, y_train):
        print("Training Logistic Regression...")
        log_reg = LogisticRegression(max_iter=1000)
        log_reg.fit(X_train, y_train)
        return log_reg

    def train_linear_regression_stats(self, X_train, y_train):
        print("Training Linear Regression with Statistical Interpretation...")
        X_with_const = sm.add_constant(X_train)
        model = sm.OLS(y_train, X_with_const).fit()
        print("\n--- OLS Regression Results Summary ---")
        print(model.summary())
        return model

    def train_ff_neural_network(self, X_train, y_train):
        """Feed Forward Neural Network using Scikit-learn's MLP."""
        print("Training Feed Forward Neural Network (MLP)...")
        mlp = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=1000, random_state=42)
        mlp.fit(X_train, y_train)
        return mlp

    def train_fb_neural_network(self, X_train, y_train, n_classes=3):
        """Feed Back/Recurrent Neural Network simulation using TensorFlow."""
        if not TF_AVAILABLE:
            print("TF not available, skipping Feed Back NN.")
            return None
        
        print("Training Feed Back (Recurrent) Neural Network...")
        X_train_reshaped = np.array(X_train).reshape((X_train.shape[0], 1, X_train.shape[1]))
        
        model = Sequential([
            Input(shape=(1, X_train.shape[1])),
            SimpleRNN(32, activation='relu'),
            Dense(16, activation='relu'),
            Dense(n_classes, activation='softmax')
        ])
        
        model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
        model.fit(X_train_reshaped, y_train, epochs=20, verbose=0)
        return model

    def train_naive_bayes(self, X_train, y_train):
        print("Training Naive Bayes...")
        nb = GaussianNB()
        nb.fit(X_train, y_train)
        return nb

    def train_decision_tree(self, X_train, y_train):
        print("Training Decision Tree...")
        dt = DecisionTreeClassifier(random_state=42)
        dt.fit(X_train, y_train)
        return dt

    def train_lda(self, X_train, y_train):
        print("Training LDA...")
        lda = LinearDiscriminantAnalysis()
        lda.fit(X_train, y_train)
        return lda

    def train_random_forest_regressor(self, X_train, y_train):
        print("Training Random Forest Regressor...")
        rf = RandomForestRegressor(n_estimators=100, random_state=42)
        rf.fit(X_train, y_train)
        return rf
