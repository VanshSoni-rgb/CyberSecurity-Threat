import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from scipy import stats

class FeatureEngineer:
    def __init__(self):
        self.scaler = StandardScaler()
        self.robust_scaler = RobustScaler()
        self.minmax_scaler = MinMaxScaler()
        self.pca = None
        self.feature_selector = None
        
    def create_statistical_features(self, df):
        """Create advanced statistical features"""
        df_stats = df.copy()
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            # Rolling statistics
            df_stats[f'{col}_rolling_mean'] = df[col].rolling(window=5, min_periods=1).mean()
            df_stats[f'{col}_rolling_std'] = df[col].rolling(window=5, min_periods=1).std().fillna(0)
            df_stats[f'{col}_rolling_max'] = df[col].rolling(window=5, min_periods=1).max()
            df_stats[f'{col}_rolling_min'] = df[col].rolling(window=5, min_periods=1).min()
            
            # Lag features
            df_stats[f'{col}_lag1'] = df[col].shift(1).fillna(df[col].mean())
            df_stats[f'{col}_lag2'] = df[col].shift(2).fillna(df[col].mean())
            
            # Rate of change
            df_stats[f'{col}_diff'] = df[col].diff().fillna(0)
            df_stats[f'{col}_pct_change'] = df[col].pct_change().fillna(0).replace([np.inf, -np.inf], 0)
            
        return df_stats
    
    def create_interaction_features(self, df, max_interactions=10):
        """Create interaction features between top variables"""
        numeric_cols = df.select_dtypes(include=[np.number]).columns[:max_interactions]
        
        for i, col1 in enumerate(numeric_cols):
            for col2 in numeric_cols[i+1:]:
                df[f'{col1}_x_{col2}'] = df[col1] * df[col2]
                df[f'{col1}_div_{col2}'] = df[col1] / (df[col2] + 1e-8)
                
        return df
    
    def create_aggregation_features(self, df):
        """Create aggregation features across all numeric columns"""
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        df['sum_all'] = df[numeric_cols].sum(axis=1)
        df['mean_all'] = df[numeric_cols].mean(axis=1)
        df['std_all'] = df[numeric_cols].std(axis=1)
        df['max_all'] = df[numeric_cols].max(axis=1)
        df['min_all'] = df[numeric_cols].min(axis=1)
        df['median_all'] = df[numeric_cols].median(axis=1)
        df['skew_all'] = df[numeric_cols].skew(axis=1)
        df['kurt_all'] = df[numeric_cols].kurtosis(axis=1)
        
        return df
    
    def detect_outliers_features(self, df):
        """Create features based on outlier detection"""
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            z_scores = np.abs(stats.zscore(df[col].fillna(df[col].mean())))
            df[f'{col}_is_outlier'] = (z_scores > 3).astype(int)
            df[f'{col}_zscore'] = z_scores
            
        return df
    
    def apply_pca(self, X, n_components=0.95):
        """Apply PCA for dimensionality reduction"""
        if self.pca is None:
            self.pca = PCA(n_components=n_components, random_state=42)
            X_pca = self.pca.fit_transform(X)
            print(f"PCA: Reduced from {X.shape[1]} to {X_pca.shape[1]} features")
            print(f"Explained variance: {self.pca.explained_variance_ratio_.sum():.4f}")
        else:
            X_pca = self.pca.transform(X)
        
        return X_pca
    
    def select_features(self, X, y=None, k=50, method='mutual_info'):
        """Select top k features"""
        if self.feature_selector is None:
            if method == 'mutual_info' and y is not None:
                self.feature_selector = SelectKBest(mutual_info_classif, k=min(k, X.shape[1]))
            else:
                self.feature_selector = SelectKBest(f_classif, k=min(k, X.shape[1]))
            
            if y is not None:
                X_selected = self.feature_selector.fit_transform(X, y)
            else:
                X_selected = X
        else:
            X_selected = self.feature_selector.transform(X)
        
        return X_selected
    
    def scale_features(self, X, method='standard'):
        """Scale features using different methods"""
        if method == 'standard':
            return self.scaler.fit_transform(X)
        elif method == 'robust':
            return self.robust_scaler.fit_transform(X)
        elif method == 'minmax':
            return self.minmax_scaler.fit_transform(X)
        else:
            return X
    
    def engineer_all_features(self, df):
        """Apply all feature engineering techniques"""
        print("Creating statistical features...")
        df = self.create_statistical_features(df)
        
        print("Creating interaction features...")
        df = self.create_interaction_features(df)
        
        print("Creating aggregation features...")
        df = self.create_aggregation_features(df)
        
        print("Creating outlier detection features...")
        df = self.detect_outliers_features(df)
        
        # Remove any infinite or NaN values
        df = df.replace([np.inf, -np.inf], np.nan)
        df = df.fillna(df.mean())
        
        print(f"Total features after engineering: {df.shape[1]}")
        
        return df
