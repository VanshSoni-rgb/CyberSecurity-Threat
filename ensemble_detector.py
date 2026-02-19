import numpy as np
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.svm import OneClassSVM
from sklearn.neighbors import LocalOutlierFactor
from sklearn.ensemble import VotingClassifier
import joblib

class EnsembleDetector:
    def __init__(self, weights=None):
        self.weights = weights or {
            'isolation_forest': 0.2,
            'ocsvm': 0.15,
            'lof': 0.15,
            'autoencoder': 0.25,
            'lstm': 0.25
        }
        self.models = {}
        
    def add_model(self, name, model):
        """Add a model to the ensemble"""
        self.models[name] = model
        
    def fit_traditional_models(self, X):
        """Fit traditional ML models"""
        print("Training Isolation Forest...")
        iso_forest = IsolationForest(
            n_estimators=200,
            contamination=0.1,
            random_state=42,
            n_jobs=-1
        )
        iso_forest.fit(X)
        self.models['isolation_forest'] = iso_forest
        
        print("Training One-Class SVM...")
        ocsvm = OneClassSVM(kernel='rbf', gamma='auto', nu=0.1)
        ocsvm.fit(X)
        self.models['ocsvm'] = ocsvm
        
        print("Training Local Outlier Factor...")
        lof = LocalOutlierFactor(n_neighbors=20, contamination=0.1, novelty=True, n_jobs=-1)
        lof.fit(X)
        self.models['lof'] = lof
        
    def predict_ensemble(self, X):
        """Predict using weighted ensemble"""
        predictions = {}
        scores = {}
        
        for name, model in self.models.items():
            if hasattr(model, 'predict'):
                pred = model.predict(X)
                predictions[name] = pred
                
                if hasattr(model, 'get_anomaly_scores'):
                    scores[name] = model.get_anomaly_scores(X)
                elif hasattr(model, 'score_samples'):
                    scores[name] = model.score_samples(X)
                elif hasattr(model, 'decision_function'):
                    scores[name] = model.decision_function(X)
                else:
                    scores[name] = pred
        
        # Weighted voting
        weighted_scores = np.zeros(len(X))
        for name, score in scores.items():
            weight = self.weights.get(name, 1.0 / len(self.models))
            # Normalize scores to [-1, 1]
            normalized_score = (score - score.mean()) / (score.std() + 1e-8)
            weighted_scores += weight * normalized_score
        
        # Final prediction based on weighted scores
        threshold = np.percentile(weighted_scores, 10)
        final_predictions = np.where(weighted_scores < threshold, -1, 1)
        
        return final_predictions, weighted_scores, predictions
    
    def get_model_agreement(self, predictions):
        """Calculate agreement between models"""
        pred_array = np.array([pred for pred in predictions.values()])
        agreement = np.mean(pred_array == pred_array[0], axis=0)
        return agreement
    
    def save(self, filepath):
        """Save ensemble models"""
        for name, model in self.models.items():
            if hasattr(model, 'save'):
                model.save(f"{filepath}_{name}")
            else:
                joblib.dump(model, f"{filepath}_{name}.pkl")
        
        joblib.dump(self.weights, f"{filepath}_weights.pkl")
    
    def load(self, filepath):
        """Load ensemble models"""
        self.weights = joblib.load(f"{filepath}_weights.pkl")
        # Individual models need to be loaded separately based on their type
