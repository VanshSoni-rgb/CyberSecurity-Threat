import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import warnings
warnings.filterwarnings('ignore')

from data_loader import DataLoader
from feature_engineer import FeatureEngineer
from models.deep_autoencoder import DeepAutoencoder
from models.lstm_autoencoder import LSTMAutoencoder
from models.ensemble_detector import EnsembleDetector
from advanced_visualizer import AdvancedVisualizer
import config

def create_directories():
    """Create necessary directories"""
    os.makedirs(config.MODELS_DIR, exist_ok=True)
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    os.makedirs(config.PLOTS_DIR, exist_ok=True)

def main():
    print("=" * 80)
    print("ADVANCED CYBERSECURITY WEB THREAT DETECTION SYSTEM")
    print("=" * 80)
    
    create_directories()
    
    # Load data
    print("\n[1/7] Loading Data...")
    loader = DataLoader(config.DATA_PATH)
    df = loader.load_data()
    loader.get_info()
    
    # Preprocess
    print("\n[2/7] Preprocessing Data...")
    df_processed = loader.preprocess()
    
    # Feature Engineering
    print("\n[3/7] Engineering Features...")
    engineer = FeatureEngineer()
    df_engineered = engineer.engineer_all_features(df_processed)
    
    # Prepare features
    X = df_engineered.select_dtypes(include=['number']).values
    print(f"Feature matrix shape: {X.shape}")
    
    # Scale features
    X_scaled = engineer.scale_features(X, method='standard')
    
    # Initialize ensemble
    ensemble = EnsembleDetector(weights=config.ENSEMBLE_WEIGHTS)
    
    # Train traditional ML models
    print("\n[4/7] Training Traditional ML Models...")
    ensemble.fit_traditional_models(X_scaled)
    
    # Train Deep Autoencoder
    print("\n[5/7] Training Deep Autoencoder...")
    autoencoder = DeepAutoencoder(input_dim=X_scaled.shape[1], **config.AUTOENCODER_PARAMS)
    autoencoder.fit(X_scaled, epochs=config.AUTOENCODER_PARAMS['epochs'])
    ensemble.add_model('autoencoder', autoencoder)
    
    # Train LSTM Autoencoder
    print("\n[6/7] Training LSTM Autoencoder...")
    lstm = LSTMAutoencoder(
        sequence_length=config.LSTM_PARAMS['sequence_length'],
        n_features=X_scaled.shape[1],
        lstm_units=config.LSTM_PARAMS['lstm_units']
    )
    lstm.fit(X_scaled, epochs=config.LSTM_PARAMS['epochs'])
    ensemble.add_model('lstm', lstm)
    
    # Ensemble Predictions
    print("\n[7/7] Generating Ensemble Predictions...")
    final_predictions, weighted_scores, individual_predictions = ensemble.predict_ensemble(X_scaled)
    
    # Calculate model agreement
    agreement = ensemble.get_model_agreement(individual_predictions)
    
    # Results
    n_anomalies = (final_predictions == -1).sum()
    n_normal = (final_predictions == 1).sum()
    
    print("\n" + "=" * 80)
    print("RESULTS")
    print("=" * 80)
    print(f"Normal traffic: {n_normal} ({n_normal/len(final_predictions)*100:.2f}%)")
    print(f"Anomalous traffic: {n_anomalies} ({n_anomalies/len(final_predictions)*100:.2f}%)")
    print(f"Average model agreement: {agreement.mean():.2%}")
    
    # Save results
    results_df = df.copy()
    results_df['ensemble_prediction'] = final_predictions
    results_df['ensemble_score'] = weighted_scores
    results_df['model_agreement'] = agreement
    
    for model_name, preds in individual_predictions.items():
        results_df[f'{model_name}_prediction'] = preds
    
    results_path = os.path.join(config.RESULTS_DIR, 'advanced_results.csv')
    results_df.to_csv(results_path, index=False)
    print(f"\nResults saved to '{results_path}'")
    
    # Visualizations
    print("\n" + "=" * 80)
    print("GENERATING VISUALIZATIONS")
    print("=" * 80)
    
    viz = AdvancedVisualizer(output_dir=config.PLOTS_DIR)
    
    print("Creating distribution plots...")
    viz.plot_anomaly_distribution(final_predictions)
    
    print("Creating score distribution...")
    viz.plot_score_distribution(weighted_scores, final_predictions)
    
    print("Creating model comparison...")
    viz.plot_model_comparison(individual_predictions)
    
    print("Creating confusion heatmap...")
    viz.plot_model_agreement_heatmap(individual_predictions)
    
    print("Creating feature importance...")
    encoded_features = autoencoder.get_encoded_features(X_scaled)
    viz.plot_feature_space(encoded_features, final_predictions)
    
    print("Creating ROC curves...")
    viz.plot_ensemble_scores(weighted_scores, final_predictions)
    
    # Top anomalies
    print("\n" + "=" * 80)
    print("TOP 10 MOST ANOMALOUS TRAFFIC PATTERNS")
    print("=" * 80)
    anomalies = results_df[results_df['ensemble_prediction'] == -1].sort_values('ensemble_score')
    print(anomalies.head(10))
    
    # Save models
    print("\n" + "=" * 80)
    print("SAVING MODELS")
    print("=" * 80)
    model_path = os.path.join(config.MODELS_DIR, 'threat_detector')
    autoencoder.save(model_path)
    lstm.save(model_path)
    ensemble.save(model_path)
    print(f"Models saved to '{config.MODELS_DIR}/'")
    
    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETE!")
    print("=" * 80)

if __name__ == "__main__":
    main()
