# Advanced Cybersecurity Web Threat Detection

Deep learning and machine learning system for detecting web-based security threats using CloudWatch traffic logs.

## Features

- **Multiple ML/DL Models**: Isolation Forest, One-Class SVM, LOF, Deep Autoencoder, LSTM Autoencoder
- **Advanced Feature Engineering**: Statistical features, interaction terms, time-series features, outlier detection
- **Ensemble Learning**: Weighted voting across multiple models for robust predictions
- **Deep Neural Networks**: Multi-layer autoencoders and LSTM for sequence anomaly detection
- **Supervised Learning**: Random Forest, XGBoost, LightGBM, DNN classifier (when labels available)
- **Rich Visualizations**: Interactive plots, t-SNE projections, model comparison charts

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Advanced Unsupervised Detection (Recommended):
```bash
python advanced_main.py
```

### Supervised Learning (if labels available):
```bash
python train_supervised.py
```

### Basic Analysis:
```bash
python main.py
```

### Interactive Jupyter Notebook:
```bash
jupyter notebook analysis.ipynb
```

## Project Structure

```
├── CloudWatch_Traffic_Web_Attack.csv   # Dataset
├── config.py                           # Configuration parameters
├── data_loader.py                      # Data loading & preprocessing
├── feature_engineer.py                 # Advanced feature engineering
├── advanced_main.py                    # Main deep learning pipeline
├── train_supervised.py                 # Supervised learning pipeline
├── models/
│   ├── deep_autoencoder.py            # Deep autoencoder model
│   ├── lstm_autoencoder.py            # LSTM sequence model
│   ├── dnn_classifier.py              # Deep neural network classifier
│   └── ensemble_detector.py           # Ensemble voting system
├── advanced_visualizer.py             # Advanced visualization tools
└── results/                           # Output directory
```

## Models

1. **Isolation Forest**: Tree-based anomaly detection
2. **One-Class SVM**: Support vector machine for outlier detection
3. **Local Outlier Factor**: Density-based anomaly detection
4. **Deep Autoencoder**: 4-layer encoder-decoder with batch normalization
5. **LSTM Autoencoder**: Sequence-based temporal anomaly detection
6. **Ensemble**: Weighted voting across all models

## Output

- `results/advanced_results.csv` - Predictions from all models with confidence scores
- `plots/anomaly_distribution.png` - Classification results
- `plots/model_comparison.png` - Model performance comparison
- `plots/model_agreement.png` - Inter-model agreement heatmap
- `plots/feature_space_tsne.png` - t-SNE visualization
- `plots/ensemble_analysis.png` - Comprehensive score analysis
- `models/` - Saved trained models