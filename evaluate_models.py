"""
Model evaluation and comparison script
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
import matplotlib.pyplot as plt
import seaborn as sns
import os

class ModelEvaluator:
    def __init__(self, output_dir='results'):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
    def evaluate_predictions(self, y_true, y_pred, model_name='Model'):
        """Comprehensive evaluation of predictions"""
        # Convert -1/1 to 0/1 if needed
        y_true_binary = np.where(y_true == -1, 0, 1)
        y_pred_binary = np.where(y_pred == -1, 0, 1)
        
        metrics = {
            'Model': model_name,
            'Accuracy': accuracy_score(y_true_binary, y_pred_binary),
            'Precision': precision_score(y_true_binary, y_pred_binary, zero_division=0),
            'Recall': recall_score(y_true_binary, y_pred_binary, zero_division=0),
            'F1-Score': f1_score(y_true_binary, y_pred_binary, zero_division=0)
        }
        
        return metrics
    
    def compare_models(self, results_dict, y_true):
        """Compare multiple models"""
        comparison_data = []
        
        for model_name, predictions in results_dict.items():
            metrics = self.evaluate_predictions(y_true, predictions, model_name)
            comparison_data.append(metrics)
        
        df_comparison = pd.DataFrame(comparison_data)
        df_comparison = df_comparison.sort_values('F1-Score', ascending=False)
        
        # Save to CSV
        df_comparison.to_csv(os.path.join(self.output_dir, 'model_comparison.csv'), index=False)
        
        # Plot comparison
        self.plot_model_comparison(df_comparison)
        
        return df_comparison
    
    def plot_model_comparison(self, df_comparison):
        """Plot model comparison metrics"""
        fig, ax = plt.subplots(figsize=(12, 6))
        
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        x = np.arange(len(df_comparison))
        width = 0.2
        
        for i, metric in enumerate(metrics):
            ax.bar(x + i * width, df_comparison[metric], width, label=metric)
        
        ax.set_xlabel('Models')
        ax.set_ylabel('Score')
        ax.set_title('Model Performance Comparison')
        ax.set_xticks(x + width * 1.5)
        ax.set_xticklabels(df_comparison['Model'], rotation=45, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'model_metrics_comparison.png'), dpi=300)
        plt.close()
    
    def plot_confusion_matrices(self, results_dict, y_true):
        """Plot confusion matrices for all models"""
        n_models = len(results_dict)
        n_cols = 3
        n_rows = (n_models + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5 * n_rows))
        axes = axes.flatten() if n_models > 1 else [axes]
        
        for idx, (model_name, predictions) in enumerate(results_dict.items()):
            y_true_binary = np.where(y_true == -1, 0, 1)
            y_pred_binary = np.where(predictions == -1, 0, 1)
            
            cm = confusion_matrix(y_true_binary, y_pred_binary)
            
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx],
                       xticklabels=['Normal', 'Anomaly'],
                       yticklabels=['Normal', 'Anomaly'])
            axes[idx].set_title(f'{model_name}')
            axes[idx].set_ylabel('True Label')
            axes[idx].set_xlabel('Predicted Label')
        
        # Hide unused subplots
        for idx in range(n_models, len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'confusion_matrices.png'), dpi=300)
        plt.close()

def main():
    """Example usage"""
    print("Model Evaluator - Use this module to evaluate your trained models")
    print("Import and use ModelEvaluator class in your main scripts")

if __name__ == "__main__":
    main()
