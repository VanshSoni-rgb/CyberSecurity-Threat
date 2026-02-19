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

class DNNClassifier:
    def __init__(self, input_dim, hidden_layers=[256, 128, 64, 32], dropout_rate=0.3, learning_rate=0.001):
        if not TF_AVAILABLE:
            raise ImportError("TensorFlow is required for DNNClassifier. Install with: pip install tensorflow")
        
        self.input_dim = input_dim
        self.hidden_layers = hidden_layers
        self.dropout_rate = dropout_rate
        self.learning_rate = learning_rate
        self.model = None
        
    def build_model(self):
        """Build deep neural network classifier"""
        input_layer = layers.Input(shape=(self.input_dim,))
        
        x = input_layer
        for units in self.hidden_layers:
            x = layers.Dense(units, activation='relu')(x)
            x = layers.BatchNormalization()(x)
            x = layers.Dropout(self.dropout_rate)(x)
        
        # Binary classification output
        output_layer = layers.Dense(1, activation='sigmoid')(x)
        
        self.model = Model(input_layer, output_layer)
        
        try:
            optimizer = keras.optimizers.legacy.Adam(learning_rate=self.learning_rate)
        except AttributeError:
            optimizer = keras.optimizers.Adam(learning_rate=self.learning_rate)
        
        self.model.compile(
            optimizer=optimizer,
            loss='binary_crossentropy',
            metrics=['accuracy', 'precision', 'recall', keras.metrics.AUC(name='auc')]
        )
        
        return self.model
    
    def fit(self, X_train, y_train, epochs=100, batch_size=256, validation_split=0.2, class_weight=None):
        """Train the DNN classifier"""
        if self.model is None:
            self.build_model()
        
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=7, min_lr=1e-7)
        ]
        
        history = self.model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            callbacks=callbacks,
            class_weight=class_weight,
            verbose=1
        )
        
        return history
    
    def predict(self, X, threshold=0.5):
        """Predict classes"""
        probabilities = self.model.predict(X, verbose=0)
        predictions = np.where(probabilities > threshold, 1, -1)
        return predictions.flatten()
    
    def predict_proba(self, X):
        """Predict probabilities"""
        return self.model.predict(X, verbose=0).flatten()
    
    def save(self, filepath):
        """Save model"""
        try:
            self.model.save(f"{filepath}_dnn.keras")
        except:
            self.model.save(f"{filepath}_dnn.h5")
    
    def load(self, filepath):
        """Load model"""
        if os.path.exists(f"{filepath}_dnn.keras"):
            self.model = keras.models.load_model(f"{filepath}_dnn.keras")
        elif os.path.exists(f"{filepath}_dnn.h5"):
            self.model = keras.models.load_model(f"{filepath}_dnn.h5")
        else:
            raise FileNotFoundError(f"DNN model file not found at {filepath}")
