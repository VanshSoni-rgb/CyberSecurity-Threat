"""
Test script to verify TensorFlow installation and compatibility
"""
import sys
import os

def test_tensorflow():
    """Test TensorFlow installation"""
    print("=" * 80)
    print("TENSORFLOW INSTALLATION TEST")
    print("=" * 80)
    
    # Test 1: Import TensorFlow
    print("\n[1/5] Testing TensorFlow import...")
    try:
        import tensorflow as tf
        print(f"✓ TensorFlow imported successfully")
        print(f"  Version: {tf.__version__}")
    except ImportError as e:
        print(f"✗ Failed to import TensorFlow: {e}")
        print("\nInstall TensorFlow with:")
        print("  pip install tensorflow")
        return False
    
    # Test 2: Check GPU availability
    print("\n[2/5] Checking GPU availability...")
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        print(f"✓ {len(gpus)} GPU(s) available:")
        for gpu in gpus:
            print(f"  - {gpu}")
    else:
        print("⚠ No GPU detected, using CPU")
    
    # Test 3: Test Keras
    print("\n[3/5] Testing Keras...")
    try:
        from tensorflow import keras
        from tensorflow.keras import layers
        print("✓ Keras imported successfully")
    except ImportError as e:
        print(f"✗ Failed to import Keras: {e}")
        return False
    
    # Test 4: Build a simple model
    print("\n[4/5] Building test model...")
    try:
        model = keras.Sequential([
            layers.Dense(10, activation='relu', input_shape=(5,)),
            layers.Dense(1, activation='sigmoid')
        ])
        model.compile(optimizer='adam', loss='binary_crossentropy')
        print("✓ Model built successfully")
    except Exception as e:
        print(f"✗ Failed to build model: {e}")
        return False
    
    # Test 5: Test training
    print("\n[5/5] Testing model training...")
    try:
        import numpy as np
        X_test = np.random.rand(100, 5)
        y_test = np.random.randint(0, 2, 100)
        
        history = model.fit(X_test, y_test, epochs=2, verbose=0, batch_size=32)
        print("✓ Model training successful")
        print(f"  Final loss: {history.history['loss'][-1]:.4f}")
    except Exception as e:
        print(f"✗ Failed to train model: {e}")
        return False
    
    # Test 6: Test our custom models
    print("\n[6/6] Testing custom models...")
    try:
        from models.deep_autoencoder import DeepAutoencoder
        from models.lstm_autoencoder import LSTMAutoencoder
        from models.dnn_classifier import DNNClassifier
        
        print("✓ All custom models imported successfully")
        
        # Test autoencoder initialization
        autoencoder = DeepAutoencoder(input_dim=10, encoding_dim=5)
        print("✓ DeepAutoencoder initialized")
        
        lstm = LSTMAutoencoder(sequence_length=5, n_features=10)
        print("✓ LSTMAutoencoder initialized")
        
        dnn = DNNClassifier(input_dim=10)
        print("✓ DNNClassifier initialized")
        
    except Exception as e:
        print(f"✗ Failed to test custom models: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    print("\n" + "=" * 80)
    print("✓ ALL TESTS PASSED!")
    print("=" * 80)
    print("\nYour TensorFlow installation is working correctly.")
    print("You can now run the full pipeline with: python advanced_main.py")
    
    return True

if __name__ == "__main__":
    success = test_tensorflow()
    sys.exit(0 if success else 1)
