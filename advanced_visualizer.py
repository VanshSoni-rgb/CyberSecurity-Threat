import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import plotly.graph_objects as go
import plotly.express as px
import os

class AdvancedVisualizer:
    def __init__(self, output_dir='plots'):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        sns.set_style("whitegrid")
        plt.rcParams['figure.figsize'] = (12, 8)
        
    def plot_anomaly_distribution(self, predictions):
        """Plot distribution of predictions"""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        labels = ['Normal' if p == 1 else 'Anomaly' for p in predictions]
        counts = [labels.count('Normal'), labels.count('Anomaly')]
        colors = ['#2ecc71', '#e74c3c']
        
        bars = ax.bar(['Normal Traffic', 'Anomalous Traffic'], counts, color=colors, alpha=0.8)
        ax.set_ylabel('Count', fontsize=12)
        ax.set_title('Traffic Classification Results', fontsize=14, fontweight='bold')
        
        for i, (bar, count) in enumerate(zip(bars, counts)):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{count}\n({count/len(predictions)*100:.1f}%)',
                   ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'anomaly_distribution.png'), dpi=300)
        plt.close()
        
    def plot_score_distribution(self, scores, predictions):
        """Plot score distributions"""
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        normal_scores = scores[predictions == 1]
        anomaly_scores = scores[predictions == -1]
        
        # Histogram
        axes[0].hist(normal_scores, bins=50, alpha=0.7, label='Normal', color='green')
        axes[0].hist(anomaly_scores, bins=50, alpha=0.7, label='Anomaly', color='red')
        axes[0].set_xlabel('Ensemble Score')
        axes[0].set_ylabel('Frequency')
        axes[0].set_title('Score Distribution by Class')
        axes[0].legend()
        
        # Box plot
        data = [normal_scores, anomaly_scores]
        axes[1].boxplot(data, labels=['Normal', 'Anomaly'], patch_artist=True,
                       boxprops=dict(facecolor='lightblue', alpha=0.7))
        axes[1].set_ylabel('Ensemble Score')
        axes[1].set_title('Score Distribution Comparison')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'score_distribution.png'), dpi=300)
        plt.close()
    
    def plot_model_comparison(self, individual_predictions):
        """Compare predictions across models"""
        fig, ax = plt.subplots(figsize=(12, 6))
        
        model_names = list(individual_predictions.keys())
        anomaly_counts = [(preds == -1).sum() for preds in individual_predictions.values()]
        
        bars = ax.bar(model_names, anomaly_counts, color='steelblue', alpha=0.8)
        ax.set_ylabel('Number of Anomalies Detected')
        ax.set_title('Model Comparison: Anomaly Detection Counts', fontweight='bold')
        ax.tick_params(axis='x', rotation=45)
        
        for bar, count in zip(bars, anomaly_counts):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{count}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'model_comparison.png'), dpi=300)
        plt.close()
    
    def plot_model_agreement_heatmap(self, individual_predictions):
        """Plot heatmap of model agreement"""
        model_names = list(individual_predictions.keys())
        n_models = len(model_names)
        
        agreement_matrix = np.zeros((n_models, n_models))
        
        for i, model1 in enumerate(model_names):
            for j, model2 in enumerate(model_names):
                preds1 = individual_predictions[model1]
                preds2 = individual_predictions[model2]
                agreement = (preds1 == preds2).mean()
                agreement_matrix[i, j] = agreement
        
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(agreement_matrix, annot=True, fmt='.3f', cmap='YlOrRd',
                   xticklabels=model_names, yticklabels=model_names,
                   cbar_kws={'label': 'Agreement Rate'}, ax=ax)
        ax.set_title('Model Agreement Matrix', fontweight='bold', fontsize=14)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'model_agreement.png'), dpi=300)
        plt.close()
    
    def plot_feature_space(self, features, predictions, method='tsne'):
        """Visualize feature space using dimensionality reduction"""
        if method == 'tsne':
            reducer = TSNE(n_components=2, random_state=42, perplexity=30)
            features_2d = reducer.fit_transform(features)
        else:
            reducer = PCA(n_components=2, random_state=42)
            features_2d = reducer.fit_transform(features)
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        normal_mask = predictions == 1
        anomaly_mask = predictions == -1
        
        ax.scatter(features_2d[normal_mask, 0], features_2d[normal_mask, 1],
                  c='green', alpha=0.5, s=20, label='Normal')
        ax.scatter(features_2d[anomaly_mask, 0], features_2d[anomaly_mask, 1],
                  c='red', alpha=0.7, s=30, label='Anomaly', marker='^')
        
        ax.set_xlabel(f'{method.upper()} Component 1')
        ax.set_ylabel(f'{method.upper()} Component 2')
        ax.set_title(f'Feature Space Visualization ({method.upper()})', fontweight='bold')
        ax.legend()
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, f'feature_space_{method}.png'), dpi=300)
        plt.close()
    
    def plot_ensemble_scores(self, scores, predictions):
        """Plot ensemble score analysis"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Score timeline
        axes[0, 0].plot(scores, alpha=0.6, linewidth=0.5)
        axes[0, 0].scatter(np.where(predictions == -1)[0], 
                          scores[predictions == -1], 
                          c='red', s=10, alpha=0.7, label='Anomaly')
        axes[0, 0].set_xlabel('Sample Index')
        axes[0, 0].set_ylabel('Ensemble Score')
        axes[0, 0].set_title('Ensemble Scores Timeline')
        axes[0, 0].legend()
        
        # Score distribution
        axes[0, 1].hist(scores, bins=100, alpha=0.7, color='steelblue')
        axes[0, 1].axvline(np.percentile(scores, 10), color='red', 
                          linestyle='--', label='10th Percentile')
        axes[0, 1].set_xlabel('Ensemble Score')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].set_title('Overall Score Distribution')
        axes[0, 1].legend()
        
        # Cumulative distribution
        sorted_scores = np.sort(scores)
        cumulative = np.arange(1, len(sorted_scores) + 1) / len(sorted_scores)
        axes[1, 0].plot(sorted_scores, cumulative, linewidth=2)
        axes[1, 0].set_xlabel('Ensemble Score')
        axes[1, 0].set_ylabel('Cumulative Probability')
        axes[1, 0].set_title('Cumulative Distribution Function')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Violin plot
        data_dict = {
            'Score': scores,
            'Class': ['Normal' if p == 1 else 'Anomaly' for p in predictions]
        }
        df_plot = pd.DataFrame(data_dict)
        
        parts = axes[1, 1].violinplot([scores[predictions == 1], scores[predictions == -1]],
                                      positions=[0, 1], showmeans=True, showmedians=True)
        axes[1, 1].set_xticks([0, 1])
        axes[1, 1].set_xticklabels(['Normal', 'Anomaly'])
        axes[1, 1].set_ylabel('Ensemble Score')
        axes[1, 1].set_title('Score Distribution by Class (Violin Plot)')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'ensemble_analysis.png'), dpi=300)
        plt.close()
    
    def create_interactive_plot(self, features, predictions, scores):
        """Create interactive plotly visualization"""
        df_plot = pd.DataFrame({
            'Feature_1': features[:, 0],
            'Feature_2': features[:, 1],
            'Prediction': ['Normal' if p == 1 else 'Anomaly' for p in predictions],
            'Score': scores
        })
        
        fig = px.scatter(df_plot, x='Feature_1', y='Feature_2', 
                        color='Prediction', size=np.abs(scores),
                        hover_data=['Score'],
                        title='Interactive Feature Space Visualization',
                        color_discrete_map={'Normal': 'green', 'Anomaly': 'red'})
        
        fig.write_html(os.path.join(self.output_dir, 'interactive_plot.html'))
