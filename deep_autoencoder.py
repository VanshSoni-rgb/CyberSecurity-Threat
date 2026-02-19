import numpy as np
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Suppress TensorFlow warnings

try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    from tensorflow.keras.models import Model
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    TF_AVAILABLE = True
except ImportError as e:
    print(f"Warning: TensorFlow not available: {e}")
    print("Deep learning models will not be available. Install with: pip install tensorflow")
    TF_AVAILABLE = False

import joblib

class DeepAutoencoder:
    def __init__(self, input_dim, encoding_dim=32, learning_rate=0.001):
        if not TF_AVAILABLE:
            raise ImportError("TensorFlow is required for DeepAutoencoder. Install with: pip install tensorflow")
        
        self.input_dim = input_dim
        self.encoding_dim = encoding_dim
        self.learning_rate = learning_rate
        self.model = None
        self.encoder = None
        self.threshold = None
        
    def build_model(self):
        """Build deep autoencoder architecture"""
        # Encoder
        input_layer = layers.Input(shape=(self.input_dim,))
        
        encoded = layers.Dense(256, activation='relu')(input_layer)
        encoded = layers.BatchNormalization()(encoded)
        encoded = layers.Dropout(0.2)(encoded)
        
        encoded = layers.Dense(128, activation='relu')(encoded)
        encoded = layers.BatchNormalization()(encoded)
        encoded = layers.Dropout(0.2)(encoded)
        
        encoded = layers.Dense(64, activation='relu')(encoded)
        encoded = layers.BatchNormalization()(encoded)
        
        encoded = layers.Dense(self.encoding_dim, activation='relu', name='encoding')(encoded)
        
        # Decoder
        decoded = layers.Dense(64, activation='relu')(encoded)
        decoded = layers.BatchNormalization()(decoded)
        
        decoded = layers.Dense(128, activation='relu')(decoded)
        decoded = layers.BatchNormalization()(decoded)
        decoded = layers.Dropout(0.2)(decoded)
        
        decoded = layers.Dense(256, activation='relu')(decoded)
        decoded = layers.BatchNormalization()(decoded)
        decoded = layers.Dropout(0.2)(decoded)
        
        decoded = layers.Dense(self.input_dim, activation='linear')(decoded)
        
        # Full autoencoder
        self.model = Model(input_layer, decoded)
        self.encoder = Model(input_layer, encoded)
        
        # Use legacy optimizer for better compatibility
        try:
            optimizer = keras.optimizers.legacy.Adam(learning_rate=self.learning_rate)
        except AttributeError:
            optimizer = keras.optimizers.Adam(learning_rate=self.learning_rate)
        
        self.model.compile(optimizer=optimizer, loss='mse', metrics=['mae'])
        
        return self.model
    
    def fit(self, X_train, epochs=100, batch_size=256, validation_split=0.2):
        """Train the autoencoder"""
        if self.model is None:
            self.build_model()
        
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-7)
        ]
        
        history = self.model.fit(
            X_train, X_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            callbacks=callbacks,
            verbose=1
        )
        
        # Calculate reconstruction error threshold
        print("Calculating anomaly threshold...")
        reconstructions = self.model.predict(X_train, verbose=0)
        mse = np.mean(np.power(X_train - reconstructions, 2), axis=1)
        self.threshold = np.percentile(mse, 95)
        print(f"Threshold set to: {self.threshold:.6f}")
        
        return history
    
    def predict(self, X):
        """Predict anomalies based on reconstruction error"""
        reconstructions = self.model.predict(X, verbose=0)
        mse = np.mean(np.power(X - reconstructions, 2), axis=1)
        predictions = np.where(mse > self.threshold, -1, 1)
        return predictions
    
    def get_anomaly_scores(self, X):
        """Get reconstruction error as anomaly scores"""
        reconstructions = self.model.predict(X, verbose=0)
        mse = np.mean(np.power(X - reconstructions, 2), axis=1)
        return -mse  # Negative so lower values are more anomalous
    
    def get_encoded_features(self, X):
        """Get encoded representation"""
        return self.encoder.predict(X, verbose=0)
    
    def save(self, filepath):
        """Save model"""
        try:
            # Try new format first
            self.model.save(f"{filepath}_autoencoder.keras")
        except:
            # Fallback to h5 format
            self.model.save(f"{filepath}_autoencoder.h5")
        joblib.dump(self.threshold, f"{filepath}_threshold.pkl")
    
    def load(self, filepath):
        """Load model"""
        # Try both formats
        if os.path.exists(f"{filepath}_autoencoder.keras"):
            self.model = keras.models.load_model(f"{filepath}_autoencoder.keras")
        elif os.path.exists(f"{filepath}_autoencoder.h5"):
            self.model = keras.models.load_model(f"{filepath}_autoencoder.h5")
        else:
            raise FileNotFoundError(f"Model file not found at {filepath}")
        
        self.threshold = joblib.load(f"{filepath}_threshold.pkl")
        
        # Rebuild encoder
        input_layer = self.model.input
        encoded_layer = self.model.get_layer('encoding').output
        self.encoder = Model(input_layer, encoded_layer)
