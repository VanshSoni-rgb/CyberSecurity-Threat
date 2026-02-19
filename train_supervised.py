"""
Supervised learning approach for threat detection
Requires labeled data with attack types
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline as ImbPipeline
import matplotlib.pyplot as plt
import seaborn as sns

from data_loader import DataLoader
from feature_engineer import FeatureEngineer
from models.dnn_classifier import DNNClassifier
import config

def train_supervised_models(X_train, X_test, y_train, y_test):
    """Train multiple supervised models"""
    models = {
        'Random Forest': RandomForestClassifier(n_estimators=200, max_depth=20, random_state=42, n_jobs=-1),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=200, max_depth=10, random_state=42),
        'XGBoost': XGBClassifier(n_estimators=200, max_depth=10, random_state=42, n_jobs=-1),
        'LightGBM': LGBMClassifier(n_estimators=200, max_depth=10, random_state=42, n_jobs=-1)
    }
    
    results = {}
    
    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train, y_train)
        
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else y_pred
        
        print(f"\n{name} Results:")
        print(classification_report(y_test, y_pred))
        
        if len(np.unique(y_test)) == 2:
            auc = roc_auc_score(y_test, y_proba)
            print(f"ROC-AUC Score: {auc:.4f}")
            results[name] = {'model': model, 'auc': auc, 'predictions': y_pred, 'probabilities': y_proba}
        else:
            results[name] = {'model': model, 'predictions': y_pred}
    
    return results

def plot_roc_curves(results, y_test, output_path='plots/roc_curves.png'):
    """Plot ROC curves for all models"""
    plt.figure(figsize=(10, 8))
    
    for name, result in results.items():
        if 'probabilities' in result:
            fpr, tpr, _ = roc_curve(y_test, result['probabilities'])
            auc = result['auc']
            plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})", linewidth=2)
    
    plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves Comparison', fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()

def main():
    print("=" * 80)
    print("SUPERVISED THREAT DETECTION TRAINING")
    print("=" * 80)
    
    # Load and preprocess
    print("\nLoading data...")
    loader = DataLoader(config.DATA_PATH)
    df = loader.load_data()
    df_processed = loader.preprocess()
    
    # Check if we have labels
    if 'label' not in df.columns and 'attack_type' not in df.columns:
        print("\nWARNING: No labels found in dataset!")
        print("Creating synthetic labels based on statistical outliers for demonstration...")
        
        # Create synthetic labels (for demonstration only)
        numeric_cols = df_processed.select_dtypes(include=['number']).columns
        z_scores = np.abs((df_processed[numeric_cols] - df_processed[numeric_cols].mean()) / df_processed[numeric_cols].std())
        outlier_scores = z_scores.mean(axis=1)
        y = (outlier_scores > 2).astype(int)  # 1 for anomaly, 0 for normal
    else:
        label_col = 'label' if 'label' in df.columns else 'attack_type'
        y = df_processed[label_col].values
        df_processed = df_processed.drop(columns=[label_col])
    
    # Feature engineering
    print("\nEngineering features...")
    engineer = FeatureEngineer()
    df_engineered = engineer.engineer_all_features(df_processed)
    X = df_engineered.select_dtypes(include=['number']).values
    X_scaled = engineer.scale_features(X, method='standard')
    
    # Handle class imbalance
    print(f"\nClass distribution: {np.bincount(y)}")
    print("Applying SMOTE for class balancing...")
    
    smote = SMOTE(random_state=42)
    X_balanced, y_balanced = smote.fit_resample(X_scaled, y)
    print(f"Balanced class distribution: {np.bincount(y_balanced)}")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X_balanced, y_balanced, test_size=0.2, random_state=42, stratify=y_balanced
    )
    
    # Train traditional models
    print("\n" + "=" * 80)
    print("TRAINING TRADITIONAL ML MODELS")
    print("=" * 80)
    results = train_supervised_models(X_train, X_test, y_train, y_test)
    
    # Train DNN
    print("\n" + "=" * 80)
    print("TRAINING DEEP NEURAL NETWORK")
    print("=" * 80)
    dnn = DNNClassifier(input_dim=X_train.shape[1], **config.DNN_PARAMS)
    
    # Calculate class weights
    class_weights = {0: len(y_train) / (2 * np.sum(y_train == 0)),
                    1: len(y_train) / (2 * np.sum(y_train == 1))}
    
    dnn.fit(X_train, y_train, class_weight=class_weights)
    
    y_pred_dnn = dnn.predict(X_test)
    y_proba_dnn = dnn.predict_proba(X_test)
    
    print("\nDNN Results:")
    print(classification_report(y_test, y_pred_dnn))
    
    if len(np.unique(y_test)) == 2:
        auc_dnn = roc_auc_score(y_test, y_proba_dnn)
        print(f"ROC-AUC Score: {auc_dnn:.4f}")
        results['DNN'] = {'model': dnn, 'auc': auc_dnn, 'predictions': y_pred_dnn, 'probabilities': y_proba_dnn}
    
    # Plot ROC curves
    print("\nGenerating ROC curves...")
    plot_roc_curves(results, y_test)
    
    # Save best model
    best_model_name = max(results.items(), key=lambda x: x[1].get('auc', 0))[0]
    print(f"\nBest model: {best_model_name}")
    
    print("\n" + "=" * 80)
    print("SUPERVISED TRAINING COMPLETE!")
    print("=" * 80)

if __name__ == "__main__":
    main()
