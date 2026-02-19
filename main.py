from data_loader import DataLoader
from anomaly_detector import AnomalyDetector
from visualizer import ThreatVisualizer
import pandas as pd

def main():
    print("=== Cybersecurity Web Threat Detection ===\n")
    
    # Load data
    loader = DataLoader('CloudWatch_Traffic_Web_Attack.csv')
    df = loader.load_data()
    loader.get_info()
    
    # Preprocess data
    print("\n=== Preprocessing Data ===")
    df_processed = loader.preprocess()
    
    # Prepare features (exclude non-numeric columns if any remain)
    X = df_processed.select_dtypes(include=['number']).values
    
    # Train anomaly detector
    print("\n=== Training Anomaly Detection Model ===")
    detector = AnomalyDetector(contamination=0.1)
    detector.fit(X)
    
    # Predict anomalies
    print("\n=== Detecting Anomalies ===")
    predictions = detector.predict(X)
    scores = detector.get_anomaly_scores(X)
    
    # Results
    n_anomalies = (predictions == -1).sum()
    n_normal = (predictions == 1).sum()
    
    print(f"\nResults:")
    print(f"  Normal traffic: {n_normal} ({n_normal/len(predictions)*100:.2f}%)")
    print(f"  Anomalous traffic: {n_anomalies} ({n_anomalies/len(predictions)*100:.2f}%)")
    
    # Save results
    df['anomaly_prediction'] = predictions
    df['anomaly_score'] = scores
    df.to_csv('results_with_predictions.csv', index=False)
    print("\nResults saved to 'results_with_predictions.csv'")
    
    # Visualize
    print("\n=== Generating Visualizations ===")
    viz = ThreatVisualizer()
    viz.plot_anomaly_distribution(predictions, 'anomaly_distribution.png')
    viz.plot_anomaly_scores(scores, predictions, 'anomaly_scores.png')
    
    # Show top anomalies
    print("\n=== Top 10 Most Anomalous Traffic Patterns ===")
    df_sorted = df.sort_values('anomaly_score')
    print(df_sorted.head(10))

if __name__ == "__main__":
    main()
