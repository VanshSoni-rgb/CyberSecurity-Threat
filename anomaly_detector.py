import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

class AnomalyDetector:
    def __init__(self, contamination=0.1):
        self.contamination = contamination
        self.model = IsolationForest(
            contamination=contamination,
            random_state=42,
            n_estimators=100
        )
        self.scaler = StandardScaler()
        self.pca = None
        
    def fit(self, X):
        """Train the anomaly detection model"""
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled)
        print(f"Model trained on {X.shape[0]} samples")
        
    def predict(self, X):
        """Predict anomalies (-1 for anomaly, 1 for normal)"""
        X_scaled = self.scaler.transform(X)
        predictions = self.model.predict(X_scaled)
        return predictions
    
    def get_anomaly_scores(self, X):
        """Get anomaly scores (lower = more anomalous)"""
        X_scaled = self.scaler.transform(X)
        scores = self.model.score_samples(X_scaled)
        return scores
    
    def apply_pca(self, X, n_components=2):
        """Apply PCA for visualization"""
        if self.pca is None:
            self.pca = PCA(n_components=n_components)
            X_pca = self.pca.fit_transform(X)
        else:
            X_pca = self.pca.transform(X)
        return X_pca
