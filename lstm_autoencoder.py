import numpy as np
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    from tensorflow.keras.models import Model
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    TF_AVAILABLE = True
except ImportError as e:
    print(f"Warning: TensorFlow not available: {e}")
    TF_AVAILABLE = False

class LSTMAutoencoder:
    def __init__(self, sequence_length, n_features, lstm_units=64, learning_rate=0.001):
        if not TF_AVAILABLE:
            raise ImportError("TensorFlow is required for LSTMAutoencoder. Install with: pip install tensorflow")
        
        self.sequence_length = sequence_length
        self.n_features = n_features
        self.lstm_units = lstm_units
        self.learning_rate = learning_rate
        self.model = None
        self.threshold = None
        
    def build_model(self):
        """Build LSTM autoencoder for sequence anomaly detection"""
        # Encoder
        input_layer = layers.Input(shape=(self.sequence_length, self.n_features))
        
        encoded = layers.LSTM(self.lstm_units, activation='tanh', return_sequences=True)(input_layer)
        encoded = layers.Dropout(0.2)(encoded)
        encoded = layers.LSTM(self.lstm_units // 2, activation='tanh', return_sequences=False)(encoded)
        
        # Repeat vector for decoder
        decoded = layers.RepeatVector(self.sequence_length)(encoded)
        
        # Decoder
        decoded = layers.LSTM(self.lstm_units // 2, activation='tanh', return_sequences=True)(decoded)
        decoded = layers.Dropout(0.2)(decoded)
        decoded = layers.LSTM(self.lstm_units, activation='tanh', return_sequences=True)(decoded)
        
        output_layer = layers.TimeDistributed(layers.Dense(self.n_features))(decoded)
        
        self.model = Model(input_layer, output_layer)
        
        try:
            optimizer = keras.optimizers.legacy.Adam(learning_rate=self.learning_rate)
        except AttributeError:
            optimizer = keras.optimizers.Adam(learning_rate=self.learning_rate)
        
        self.model.compile(optimizer=optimizer, loss='mse', metrics=['mae'])
        
        return self.model
    
    def create_sequences(self, X):
        """Create sequences from data"""
        sequences = []
        for i in range(len(X) - self.sequence_length + 1):
            sequences.append(X[i:i + self.sequence_length])
        return np.array(sequences)
    
    def fit(self, X, epochs=50, batch_size=128, validation_split=0.2):
        """Train the LSTM autoencoder"""
        if self.model is None:
            self.build_model()
        
        # Create sequences
        X_seq = self.create_sequences(X)
        
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-7)
        ]
        
        history = self.model.fit(
            X_seq, X_seq,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            callbacks=callbacks,
            verbose=1
        )
        
        # Calculate reconstruction error threshold
        print("Calculating LSTM threshold...")
        reconstructions = self.model.predict(X_seq, verbose=0)
        mse = np.mean(np.power(X_seq - reconstructions, 2), axis=(1, 2))
        self.threshold = np.percentile(mse, 95)
        print(f"LSTM threshold set to: {self.threshold:.6f}")
        
        return history
    
    def predict(self, X):
        """Predict anomalies"""
        X_seq = self.create_sequences(X)
        reconstructions = self.model.predict(X_seq, verbose=0)
        mse = np.mean(np.power(X_seq - reconstructions, 2), axis=(1, 2))
        
        # Pad predictions to match original length
        predictions = np.where(mse > self.threshold, -1, 1)
        padded_predictions = np.ones(len(X))
        padded_predictions[self.sequence_length-1:] = predictions
        
        return padded_predictions
    
    def get_anomaly_scores(self, X):
        """Get reconstruction error as anomaly scores"""
        X_seq = self.create_sequences(X)
        reconstructions = self.model.predict(X_seq, verbose=0)
        mse = np.mean(np.power(X_seq - reconstructions, 2), axis=(1, 2))
        
        # Pad scores
        scores = -mse
        padded_scores = np.zeros(len(X))
        padded_scores[self.sequence_length-1:] = scores
        
        return padded_scores
    
    def save(self, filepath):
        """Save model"""
        try:
            self.model.save(f"{filepath}_lstm.keras")
        except:
            self.model.save(f"{filepath}_lstm.h5")
        np.save(f"{filepath}_lstm_threshold.npy", self.threshold)
    
    def load(self, filepath):
        """Load model"""
        if os.path.exists(f"{filepath}_lstm.keras"):
            self.model = keras.models.load_model(f"{filepath}_lstm.keras")
        elif os.path.exists(f"{filepath}_lstm.h5"):
            self.model = keras.models.load_model(f"{filepath}_lstm.h5")
        else:
            raise FileNotFoundError(f"LSTM model file not found at {filepath}")
        
        self.threshold = np.load(f"{filepath}_lstm_threshold.npy")
