import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder

class DataLoader:
    def __init__(self, filepath):
        self.filepath = filepath
        self.df = None
        self.scaler = StandardScaler()
        self.label_encoders = {}
    
    def load_data(self):
        """Load the dataset from CSV file"""
        self.df = pd.read_csv(self.filepath)
        print(f"Dataset loaded: {self.df.shape[0]} rows, {self.df.shape[1]} columns")
        return self.df
    
    def get_info(self):
        """Display dataset information"""
        if self.df is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        print("\n=== Dataset Info ===")
        print(self.df.info())
        print("\n=== First 5 rows ===")
        print(self.df.head())
        print("\n=== Statistical Summary ===")
        print(self.df.describe())
        print("\n=== Missing Values ===")
        print(self.df.isnull().sum())
        
    def preprocess(self):
        """Preprocess the data for ML models"""
        if self.df is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        df_processed = self.df.copy()
        
        # Handle missing values
        df_processed = df_processed.fillna(df_processed.median(numeric_only=True))
        
        # Encode categorical variables
        for col in df_processed.select_dtypes(include=['object']).columns:
            le = LabelEncoder()
            df_processed[col] = le.fit_transform(df_processed[col].astype(str))
            self.label_encoders[col] = le
        
        return df_processed
