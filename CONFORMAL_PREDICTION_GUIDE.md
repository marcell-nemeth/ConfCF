# Conformal Prediction Integration Guide

## Overview

Conformal prediction has been integrated into the ConfCF codebase to provide statistically valid prediction intervals around the original forecasts. This gives you uncertainty quantification with finite-sample coverage guarantees.

**Important:** The conformal prediction intervals are now **automatically used as the desired range** for counterfactual generation. This provides a principled, statistically grounded approach: counterfactuals are generated to produce predictions within the model's uncertainty bounds.

## Key Features

✅ **Split Conformal Prediction**: Uses validation set for calibration
✅ **Configurable Confidence Levels**: Set any confidence level (e.g., 0.80, 0.90, 0.95, 0.99)
✅ **Automatic Visualization**: Green shaded intervals in all plots
✅ **Coverage Guarantees**: Theoretically valid prediction intervals
✅ **Easy Integration**: Works seamlessly with existing pipeline
✅ **Dual Purpose**: Conformal intervals serve as both uncertainty bounds AND counterfactual targets

## Quick Start

### Using the Pipeline (Recommended)

```python
from src.pipeline import CounterfactualPipeline

# Initialize pipeline
pipeline = CounterfactualPipeline(random_state=42)

# Generate data, train models...
df, labels = pipeline.generate_synthetic_data(n_series=200, length=100)
dataset = pipeline.prepare_data(df, back_horizon=20, horizon=5)
models = pipeline.train_models(dataset, model_names=['gru'], epochs=10)

# Generate counterfactuals WITH conformal intervals
cf_results = pipeline.generate_counterfactuals(
    models,
    dataset,
    n_samples=10,
    confidence_level=0.90  # 90% confidence intervals (default)
)

# Visualize - conformal intervals will appear automatically!
pipeline.visualize_results(cf_results, models, n_examples=3)
```

### Standalone Usage

```python
from src.conformal_prediction import ConformalPredictor, compute_conformal_intervals

# Method 1: Quick computation
predictions, lower, upper = compute_conformal_intervals(
    model=trained_model,
    X_cal=dataset.X_val,      # Calibration set
    Y_cal=dataset.Y_val,
    X_test=X_test,
    confidence_level=0.95      # 95% confidence
)

# Method 2: More control
cp = ConformalPredictor(confidence_level=0.90)
cp.calibrate(trained_model, dataset.X_val, dataset.Y_val)

predictions = trained_model.predict(X_test)
lower, upper = cp.predict_interval(predictions)

print(f"Interval width: ±{cp.get_interval_width():.4f}")
```

## Files Modified/Created

### New Files:
- **`src/conformal_prediction.py`**: Core conformal prediction implementation
  - `ConformalPredictor` class: Main predictor with calibration
  - `compute_conformal_intervals()`: Convenience function
  - `evaluate_coverage()`: Coverage evaluation utility

### Modified Files:
- **`src/pipeline.py`**: 
  - Added `confidence_level` parameter to `generate_counterfactuals()`
  - Automatic calibration on validation set
  - Conformal intervals stored in metadata

- **`src/visualization.py`**: 
  - Updated all plotting functions to display conformal intervals
  - Green shaded regions with confidence level labels
  - Works for both static (matplotlib) and interactive (plotly) plots

## API Reference

### ConformalPredictor Class

```python
class ConformalPredictor:
    def __init__(self, confidence_level: float = 0.9)
    def calibrate(self, model, X_cal, Y_cal) -> ConformalPredictor
    def predict_interval(self, predictions) -> Tuple[lower_bounds, upper_bounds]
    def get_interval_width(self) -> float
```

### Pipeline Integration

```python
def generate_counterfactuals(
    self,
    models: Dict,
    dataset: PreparedDataset,
    ...,
    confidence_level: float = 0.9,  # NEW PARAMETER
) -> Dict
```

### Visualization Functions

All visualization functions now accept optional conformal parameters:
- `conformal_lower`: Lower bounds of prediction intervals
- `conformal_upper`: Upper bounds of prediction intervals  
- `conformal_confidence`: Confidence level (for labels)

## Dual Purpose: Uncertainty + Counterfactuals

The `confidence_level` parameter now serves **two purposes**:

1. **Uncertainty Quantification**: Width of conformal prediction intervals
2. **Counterfactual Target**: Desired range for counterfactual generation

**What this means:**
- Counterfactuals are generated to produce predictions **within the conformal prediction intervals**
- The red "Desired Range" and green "Conformal Interval" in plots **represent the same bounds**
- You control both with a single parameter: `confidence_level`

**Interpretation:**
> "Generate inputs that would produce predictions within the model's X% confidence bounds"

## Confidence Level Guide

| Confidence Level | Coverage | Interval Width | CF Target | Use Case |
|-----------------|----------|----------------|-----------|----------|
| 0.80 (80%) | 80% | Narrow | Tight | Exploratory, challenging CFs |
| 0.90 (90%) | 90% | Medium | Balanced | **Default - recommended** |
| 0.95 (95%) | 95% | Wide | Relaxed | Conservative, easier CFs |
| 0.99 (99%) | 99% | Very wide | Very relaxed | High-risk, very easy CFs |

## Visualization

Conformal intervals appear as:
- **Green shaded region** around original predictions
- **Red shaded region** as desired range for counterfactuals
- **These regions now overlap** - they represent the same bounds!
- **Dashed green lines** for conformal boundaries
- **Dashed red lines** for desired boundaries
- **Legend label** showing confidence level (e.g., "Conformal Interval (90%)")

**Note:** Since conformal intervals are used as counterfactual targets, the red "Desired Range" and green "Conformal Interval" represent the same bounds. You'll see both colors overlapping in the plots.

Example visualization layers (from back to front):
1. Conformal Interval (green, transparent) ← Around original predictions
2. Desired Range (red, transparent) ← Same bounds, used as CF target
3. Predictions (points)
4. Input series (lines)

## Evaluation

```python
from src.conformal_prediction import evaluate_coverage

# Check empirical coverage
coverage = evaluate_coverage(Y_true, lower_bounds, upper_bounds)
print(f"Coverage: {coverage:.2%}")  # Should be ≥ confidence_level
```

## Technical Details

- **Method**: Split conformal prediction
- **Calibration**: Uses validation set to compute quantiles
- **Conservatism**: Uses ceiling adjustment for finite-sample validity
- **Coverage**: (1 - α) × 100% coverage guarantee (finite-sample valid)

## Examples in Notebooks

See `conformal_example.md` for detailed notebook integration examples.

## Troubleshooting

**Q: Intervals don't show up?**
- Ensure `confidence_level` parameter is passed to `generate_counterfactuals()`
- Check that calibration set (validation data) is available

**Q: Coverage is lower than expected?**
- This can happen with small validation sets
- Increase validation set size for better calibration
- Remember: coverage guarantee is finite-sample valid

**Q: Intervals are too wide/narrow?**
- Adjust `confidence_level` parameter
- Lower confidence → narrower intervals
- Higher confidence → wider intervals

## References

- Split Conformal Prediction: Vovk et al. (2005)
- Time Series Conformal Prediction: Xu & Xie (2021)

