import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

class ThreatVisualizer:
    def __init__(self):
        sns.set_style("whitegrid")
        
    def plot_anomaly_distribution(self, predictions, save_path=None):
        """Plot distribution of normal vs anomalous traffic"""
        fig, ax = plt.subplots(figsize=(8, 6))
        
        labels = ['Normal' if p == 1 else 'Anomaly' for p in predictions]
        counts = [labels.count('Normal'), labels.count('Anomaly')]
        
        ax.bar(['Normal Traffic', 'Anomalous Traffic'], counts, color=['green', 'red'])
        ax.set_ylabel('Count')
        ax.set_title('Traffic Classification Results')
        
        for i, v in enumerate(counts):
            ax.text(i, v + 5, str(v), ha='center', fontweight='bold')
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path)
        plt.show()
        
    def plot_anomaly_scores(self, scores, predictions, save_path=None):
        """Plot anomaly score distribution"""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        normal_scores = scores[predictions == 1]
        anomaly_scores = scores[predictions == -1]
        
        ax.hist(normal_scores, bins=50, alpha=0.7, label='Normal', color='green')
        ax.hist(anomaly_scores, bins=50, alpha=0.7, label='Anomaly', color='red')
        
        ax.set_xlabel('Anomaly Score')
        ax.set_ylabel('Frequency')
        ax.set_title('Anomaly Score Distribution')
        ax.legend()
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path)
        plt.show()
