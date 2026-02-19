"""Configuration settings for the threat detection system"""

# Model parameters
RANDOM_STATE = 42
TEST_SIZE = 0.2
VALIDATION_SPLIT = 0.2

# Isolation Forest
ISO_FOREST_PARAMS = {
    'n_estimators': 200,
    'contamination': 0.1,
    'max_samples': 'auto',
    'random_state': RANDOM_STATE
}

# One-Class SVM
OCSVM_PARAMS = {
    'kernel': 'rbf',
    'gamma': 'auto',
    'nu': 0.1
}

# Local Outlier Factor
LOF_PARAMS = {
    'n_neighbors': 20,
    'contamination': 0.1,
    'novelty': True
}

# Autoencoder
AUTOENCODER_PARAMS = {
    'encoding_dim': 32,
    'epochs': 100,
    'batch_size': 256,
    'validation_split': 0.2,
    'learning_rate': 0.001
}

# LSTM Autoencoder
LSTM_PARAMS = {
    'sequence_length': 10,
    'lstm_units': 64,
    'epochs': 50,
    'batch_size': 128,
    'learning_rate': 0.001
}

# Deep Neural Network Classifier
DNN_PARAMS = {
    'hidden_layers': [256, 128, 64, 32],
    'dropout_rate': 0.3,
    'epochs': 100,
    'batch_size': 256,
    'learning_rate': 0.001
}

# Feature engineering
FEATURE_ENGINEERING = {
    'polynomial_degree': 2,
    'pca_components': 0.95,  # Keep 95% variance
    'use_statistical_features': True,
    'use_time_features': True
}

# Ensemble
ENSEMBLE_WEIGHTS = {
    'isolation_forest': 0.2,
    'ocsvm': 0.15,
    'lof': 0.15,
    'autoencoder': 0.25,
    'lstm': 0.25
}

# Paths
DATA_PATH = 'CloudWatch_Traffic_Web_Attack.csv'
MODELS_DIR = 'models'
RESULTS_DIR = 'results'
PLOTS_DIR = 'plots'
