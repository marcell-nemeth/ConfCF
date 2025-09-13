# ConfCF - Counterfactual Explanations for Time Series Forecasting

A comprehensive framework for generating counterfactual explanations for time series forecasting models, implementing the ForecastCF method from Wang et al. (ICDM 2023).

## Overview

This repository provides a complete end-to-end pipeline for:
- **Synthetic Data Generation**: Create diverse time series patterns for experimentation
- **Model Training**: Train multiple forecasting models (GRU, Seq2Seq, WaveNet, N-Beats)
- **Counterfactual Generation**: Generate counterfactuals using the ForecastCF method
- **Visualization**: Interactive plots and comprehensive evaluation metrics

## Features

- ✅ **Complete Pipeline**: End-to-end workflow from data generation to visualization
- ✅ **Multiple Models**: Support for GRU, N-Beats, WaveNet, and Seq2Seq architectures
- ✅ **Synthetic Data**: Generate realistic time series with various patterns (trend, seasonal, AR)
- ✅ **ForecastCF Implementation**: Full implementation of the counterfactual generation method
- ✅ **Baseline Methods**: Comparison with baseline counterfactual approaches
- ✅ **Interactive Visualization**: Plotly-based interactive plots for exploration
- ✅ **Evaluation Metrics**: Validity, proximity, compactness, and step validity metrics
- ✅ **Jupyter Notebook**: Complete demonstration in an easy-to-use notebook

## Quick Start

### 1. Installation

```bash
# Clone the repository
git clone https://github.com/marcell-nemeth/ConfCF.git
cd ConfCF

# Install dependencies
pip install -r requirements.txt
```

### 2. Run the Complete Pipeline

```python
from src.pipeline import CounterfactualPipeline

# Initialize pipeline
pipeline = CounterfactualPipeline(random_state=42)

# Run complete pipeline
results = pipeline.run_complete_pipeline(
    n_series=200,           # Number of time series
    length=80,              # Length of each series
    back_horizon=20,        # Input time steps
    horizon=5,              # Forecast steps
    model_names=['gru', 'nbeats'],  # Models to train
    desired_change=0.3,     # 30% change in predictions
    n_cf_samples=30         # Samples for CF generation
)
```

### 3. Jupyter Notebook

Open and run the comprehensive notebook:

```bash
jupyter notebook counterfactual_forecasting_pipeline.ipynb
```

## Project Structure

```
ConfCF/
├── src/
│   ├── data_generation.py      # Synthetic time series generation
│   ├── helper_utils.py         # Data preprocessing and evaluation metrics
│   ├── forecastcf.py          # ForecastCF implementation
│   ├── forecasting_models.py   # Model architectures (GRU, N-Beats, etc.)
│   ├── visualization.py       # Plotting and visualization utilities
│   └── pipeline.py            # Main pipeline orchestration
├── counterfactual_forecasting_pipeline.ipynb  # Main demonstration notebook
├── requirements.txt           # Python dependencies
└── README.md                 # This file
```

## Usage Examples

### Generate Synthetic Data

```python
from src.data_generation import SyntheticDataGenerator

generator = SyntheticDataGenerator(random_state=42)

# Generate different patterns
trend_data = generator.generate_trend_series(n_series=100, length=80)
seasonal_data = generator.generate_seasonal_series(n_series=100, length=80)
ar_data = generator.generate_ar_series(n_series=100, length=80)
```

### Train Forecasting Models

```python
from src.forecasting_models import ForecastingModels

# Get a GRU model
model = ForecastingModels.get_model('gru', back_horizon=20, horizon=5)

# Train the model
trained_model = train_forecasting_model(
    model, X_train, Y_train, X_val, Y_val, epochs=50
)
```

### Generate Counterfactuals

```python
from src.forecastcf import ForecastCF

# Initialize ForecastCF
cf_model = ForecastCF(
    max_iter=100,
    pred_margin_weight=0.25,
    random_state=42
)

# Fit to trained model and generate counterfactuals
cf_model.fit(trained_model)
cf_samples, losses, _ = cf_model.transform(X_test, max_bounds, min_bounds)
```

### Visualize Results

```python
from src.visualization import CFVisualization

visualizer = CFVisualization()

# Plot counterfactual examples
visualizer.plot_counterfactual_example(
    original, counterfactual, original_pred, cf_pred,
    upper_bound, lower_bound, back_horizon
)

# Interactive visualization
visualizer.plot_interactive_counterfactual(...)
```

## Key Components

### 1. Synthetic Data Generation

Generate diverse time series patterns:
- **Trend**: Linear trending patterns
- **Seasonal**: Periodic seasonal patterns  
- **Trend + Seasonal**: Combined patterns
- **Autoregressive**: AR(p) processes

### 2. Forecasting Models

Supported architectures:
- **GRU**: Gated Recurrent Unit networks
- **N-Beats**: Neural Basis Expansion Analysis
- **WaveNet**: Dilated convolutional networks
- **Seq2Seq**: Sequence-to-sequence models

### 3. ForecastCF Method

Implementation of the counterfactual generation algorithm:
- Gradient-based perturbations
- Polynomial trajectory bounds
- Multi-objective optimization (validity + proximity)
- Configurable parameters (center, shift, change percentage)

### 4. Evaluation Metrics

Comprehensive evaluation:
- **Validity**: Ratio of predictions within desired bounds
- **Proximity**: Euclidean distance to original time series
- **Compactness**: Similarity between original and counterfactual
- **Step Validity AUC**: Cumulative validity across forecast steps

## Method Details

The ForecastCF method generates counterfactuals by:

1. **Define Desired Bounds**: Specify upper/lower bounds for target predictions
2. **Optimization**: Minimize combined loss of margin violation and proximity
3. **Gradient Updates**: Use gradient descent to modify input time series
4. **Convergence**: Stop when predictions fall within desired bounds

### Loss Function

```
L = α × margin_loss(pred, bounds) + β × proximity_loss(original, counterfactual)
```

Where:
- `margin_loss`: Penalizes predictions outside desired bounds
- `proximity_loss`: Encourages similarity to original time series
- `α`, `β`: Weighting parameters

## Experimental Results

The framework enables comprehensive evaluation:

- **Validity Ratio**: Measures how well counterfactuals achieve desired predictions
- **Proximity**: Quantifies similarity to original time series
- **Compactness**: Evaluates minimal change principle
- **Model Comparison**: Compare across different architectures
- **Parameter Sensitivity**: Analyze impact of hyperparameters

## Citation

This implementation is based on:

```bibtex
@inproceedings{wang_counterfactual_2023,
    title = {Counterfactual {Explanations} for {Time} {Series} {Forecasting}},
    doi = {10.1109/ICDM58522.2023.00180},
    booktitle = {2023 {IEEE} {International} {Conference} on {Data} {Mining} ({ICDM})},
    author = {Wang, Zhendong and Miliou, Ioanna and Samsten, Isak and Papapetrou, Panagiotis},
    month = dec,
    year = {2023},
    pages = {1391--1396},
}
```

## Requirements

- Python 3.8+
- TensorFlow 2.11+
- NumPy, Pandas, Scikit-learn
- Matplotlib, Seaborn, Plotly
- Jupyter Notebook

See `requirements.txt` for full dependency list.

## Contributing

Contributions are welcome! Please feel free to submit issues, feature requests, or pull requests.

## License

This project is open source and available under the MIT License.