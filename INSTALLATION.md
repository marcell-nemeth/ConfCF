# Installation and Usage Guide

## Quick Setup

### 1. Basic Installation (Data Generation Only)
```bash
pip install numpy pandas matplotlib scikit-learn
```
This allows you to test the synthetic data generation functionality.

### 2. Complete Installation (Full Pipeline)
```bash
# Install all dependencies for complete functionality
pip install -r requirements.txt

# Or install manually:
pip install numpy==1.23.5 pandas==1.5.3 scikit-learn==1.2.2
pip install tensorflow==2.11.1 keras==2.11.0
pip install nbeats-keras==1.8.0 tfts==0.0.5
pip install matplotlib==3.6.3 seaborn==0.12.2 plotly==5.14.1
pip install jupyter==1.0.0
```

## Quick Test

Test basic functionality:
```bash
python test_basic.py
```

## Usage Examples

### 1. Basic Data Generation
```python
from src.data_generation import SyntheticDataGenerator

generator = SyntheticDataGenerator(random_state=42)
data = generator.generate_trend_series(n_series=100, length=80)
```

### 2. Complete Pipeline (Requires TensorFlow)
```python
from src.pipeline import CounterfactualPipeline

pipeline = CounterfactualPipeline(random_state=42)
results = pipeline.run_complete_pipeline(
    n_series=200, length=80, model_names=['gru']
)
```

### 3. Jupyter Notebook
```bash
jupyter notebook counterfactual_forecasting_pipeline.ipynb
```

## Troubleshooting

### TensorFlow Installation Issues
If TensorFlow installation fails, you can still use the data generation components:
- Use `test_basic.py` to verify data generation works
- Generate synthetic datasets for other ML frameworks
- Use the visualization components independently

### GPU Support
For GPU acceleration:
```bash
pip install tensorflow-gpu==2.11.1
```

### Memory Issues
For large datasets, reduce parameters:
```python
# Use smaller datasets
pipeline.run_complete_pipeline(n_series=50, n_cf_samples=10)
```

## Architecture Overview

The framework is modular and each component can be used independently:

- **Data Generation**: Works without ML dependencies
- **Visualization**: Can plot any time series data
- **Models**: Requires TensorFlow for full functionality
- **Counterfactuals**: Core ForecastCF algorithm implementation
- **Pipeline**: Orchestrates the complete workflow

This design allows for flexibility in usage based on your specific needs and available dependencies.