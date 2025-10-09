# Conformal Prediction Integration Examples

## For `experimentals.ipynb`

### Using the Pipeline with Conformal Intervals

Simply add the `confidence_level` parameter when calling `generate_counterfactuals`:

```python
# Generate counterfactuals with 90% conformal intervals
cf_results = experimental_pipeline.generate_counterfactuals(
    trained_models,
    dataset,
    n_samples=N_CF_SAMPLES,
    pred_margin_weight=0.5,
    step_weights=np.ones((1, dataset.X_train.shape[1], 1)),
    confidence_level=0.9,  # 90% confidence level (default)
)
```

You can adjust the confidence level:
```python
# For 95% confidence intervals
cf_results = experimental_pipeline.generate_counterfactuals(
    trained_models,
    dataset,
    n_samples=N_CF_SAMPLES,
    pred_margin_weight=0.5,
    step_weights=np.ones((1, dataset.X_train.shape[1], 1)),
    confidence_level=0.95,  # 95% confidence level
)
```

## For `counterfactual_forecasting_pipeline.ipynb`

### Standalone Conformal Prediction Usage

```python
from conformal_prediction import ConformalPredictor, compute_conformal_intervals

# Method 1: Using the convenience function
predictions, lower_bounds, upper_bounds = compute_conformal_intervals(
    model=model,
    X_cal=dataset.X_val,  # Calibration set
    Y_cal=dataset.Y_val,
    X_test=X_test_subset,
    confidence_level=0.9  # 90% confidence
)

# Method 2: Using the ConformalPredictor class directly
cp = ConformalPredictor(confidence_level=0.9)
cp.calibrate(model, dataset.X_val, dataset.Y_val)

# Get predictions and intervals
predictions = model.predict(X_test_subset)
lower_bounds, upper_bounds = cp.predict_interval(predictions)

print(f"Interval half-width: ±{cp.get_interval_width():.4f}")
```

### Visualizing with Conformal Intervals

The visualizations will automatically show conformal intervals if they're computed:

```python
# Example with conformal intervals
examples = []
for i in range(n_examples):
    example = {
        'original': X_test_subset[i],
        'counterfactual': cf_samples[i],
        'original_pred': original_predictions[i],
        'cf_pred': cf_predictions[i],
        'upper_bound': desired_max_lst[i],
        'lower_bound': desired_min_lst[i],
        # Add conformal intervals
        'conformal_lower': lower_bounds[i],
        'conformal_upper': upper_bounds[i],
        'conformal_confidence': 0.9,
    }
    examples.append(example)

visualizer.plot_multiple_counterfactuals(examples, back_horizon, n_examples)
```

### Evaluating Coverage

```python
from conformal_prediction import evaluate_coverage

# Check if the intervals have the desired coverage
coverage = evaluate_coverage(Y_test_subset, lower_bounds, upper_bounds)
print(f"Empirical coverage: {coverage:.2%}")
print(f"Target coverage: {cp.confidence_level:.2%}")
```

## Key Features

1. **Configurable Confidence Levels**: Set any confidence level between 0 and 1
2. **Automatic Visualization**: Conformal intervals appear as green shaded regions in plots
3. **Coverage Guarantees**: Finite-sample valid prediction intervals
4. **Easy Integration**: Works seamlessly with existing pipeline

## Confidence Level Examples

- `confidence_level=0.80` → 80% confidence (narrower intervals)
- `confidence_level=0.90` → 90% confidence (default)
- `confidence_level=0.95` → 95% confidence (wider intervals)
- `confidence_level=0.99` → 99% confidence (very wide intervals)

