# Iterative Conformal Interval Narrowing

## Overview

This document describes the **iterative conformal interval narrowing** mechanism implemented in the ForecastCF counterfactual generation framework.

## What is Iterative Narrowing?

Iterative narrowing is a progressive optimization approach that generates counterfactuals with increasingly tight conformal prediction intervals. Instead of optimizing directly to a fixed target, the algorithm:

1. **Initializes** by computing the initial conformal interval W₀ from the original input
2. **Iteratively narrows** the interval by a fixed percentage (e.g., 1%) at each step
3. **Optimizes** the counterfactual at each step to satisfy the narrowed interval constraint
4. **Repeats** for a specified number of iterations (e.g., 5 iterations)

## Motivation

The iterative narrowing mechanism addresses several challenges:

- **Progressive refinement**: Gradually constraining the solution space leads to more stable optimization
- **Uncertainty control**: Explicitly controls the prediction uncertainty of generated counterfactuals
- **Interpretability**: Provides insight into how counterfactuals evolve as constraints tighten
- **Robustness**: Avoids getting stuck in poor local minima by starting with relaxed constraints

## Algorithm

### Initialization (Step 0)

```python
# Get initial prediction and conformal interval
initial_pred = model(x_original)
_, W0_lower, W0_upper = conformal_prediction_loss(
    model=model,
    input_data=x_original,
    alpha=0.1,  # 90% confidence
    return_intervals=True
)
```

The initial interval W₀ = [W0_lower, W0_upper] represents the prediction uncertainty for the original input.

### Narrowing Iterations

For each iteration i = 1, 2, ..., N:

1. **Narrow the target interval**:
   ```python
   narrowing_factor = 1.0 - narrowing_percent  # e.g., 0.99 for 1%
   W_i_lower = W_{i-1}_lower × narrowing_factor
   W_i_upper = W_{i-1}_upper × narrowing_factor
   ```

2. **Optimize with narrowed constraint**:
   ```python
   # Loss function includes conformal interval constraint
   loss = validity_loss + proximity_loss + conformal_interval_loss
   
   # Conformal interval loss penalizes exceeding target width
   conformal_interval_loss = max(0, current_lower - W_i_lower) + 
                             max(0, current_upper - W_i_upper)
   ```

3. **Update counterfactual**:
   ```python
   # Gradient descent update
   grads = compute_gradients(loss, counterfactual)
   counterfactual = optimizer.apply(grads, counterfactual)
   ```

4. **Visualize** (optional): Plot the counterfactual at this iteration

### Total Loss Function

The complete loss function combines three objectives:

```
L_total = α × L_validity + β × L_proximity + γ × L_conformal_interval

where:
- L_validity: Margin loss for predictions outside desired bounds
- L_proximity: Weighted MAE between original and counterfactual
- L_conformal_interval: Penalty for exceeding narrowed interval width
```

## Usage

### Basic Usage

```python
from pipeline import CounterfactualPipeline

pipeline = CounterfactualPipeline(random_state=42)

results = pipeline.run_complete_pipeline(
    n_series=200,
    length=80,
    back_horizon=20,
    horizon=5,
    model_names=['gru'],
    desired_change=0.3,
    n_cf_samples=10
)
# Iterative narrowing is enabled by default
```

### Custom Parameters

```python
# Generate counterfactuals with custom narrowing
cf_results = pipeline.generate_counterfactuals(
    models, 
    dataset,
    use_iterative_narrowing=True,    # Enable narrowing
    narrowing_iterations=5,           # Number of iterations
    narrowing_percent=0.01,           # 1% narrowing per iteration
    conformal_alpha=0.1,              # 90% confidence intervals
)
```

### Disable Narrowing

```python
# Use standard optimization without narrowing
cf_results = pipeline.generate_counterfactuals(
    models, 
    dataset,
    use_iterative_narrowing=False,   # Disable narrowing
)
```

### Direct ForecastCF Usage

```python
from forecastcf import ForecastCF

cf_model = ForecastCF(
    max_iter=100,
    use_iterative_narrowing=True,
    narrowing_iterations=5,
    narrowing_percent=0.01,
    conformal_alpha=0.1,
)

cf_model.fit(trained_model)
cf_samples, losses, metadata = cf_model.transform(
    X_test, 
    max_bounds, 
    min_bounds,
    visualizer=visualizer  # Optional: for plotting
)
```

## Parameters

### `use_iterative_narrowing` (bool, default=False)
Whether to enable iterative conformal interval narrowing.

### `narrowing_iterations` (int, default=5)
Number of narrowing iterations to perform.
- More iterations → Tighter final constraint, but slower
- Typical range: 3-10 iterations

### `narrowing_percent` (float, default=0.01)
Percentage to narrow each side of the interval per iteration.
- 0.01 = 1% narrowing per iteration
- Smaller values → More gradual narrowing
- Larger values → More aggressive narrowing

### `conformal_alpha` (float, default=0.1)
Significance level for conformal prediction intervals.
- 0.1 = 90% confidence intervals
- 0.05 = 95% confidence intervals
- Smaller α → Wider initial intervals

## Output

### Narrowing History

The `metadata` dictionary contains `narrowing_history` for each sample:

```python
narrowing_history = {
    'iterations': [1, 2, 3, 4, 5],
    'counterfactuals': [...],  # Counterfactual at each iteration
    'predictions': [...],       # Predictions at each iteration
    'conformal_intervals': [    # Interval info at each iteration
        {
            'target_lower': 0.495,
            'target_upper': 0.495,
            'achieved_lower': 0.502,
            'achieved_upper': 0.498,
        },
        ...
    ],
    'losses': [2.34, 1.87, 1.45, 1.23, 1.15]
}
```

### Visualization

When a visualizer is provided, plots are automatically generated for each narrowing iteration showing:
- Original vs. counterfactual input
- Original vs. counterfactual predictions
- Desired prediction bounds
- Target and achieved conformal intervals

## Example Output

```
============================================================
Sample 0: Starting iterative conformal narrowing
============================================================

Step 0 - Initial State:
  Initial prediction: [0.45 0.48 0.51 0.54 0.57]
  Initial conformal interval W0: [0.5000, 0.5000]
  Interval width: 1.0000

------------------------------------------------------------
Narrowing Iteration 1/5
------------------------------------------------------------
  Target conformal interval: [0.4950, 0.4950]
  Narrowing: 1.0% per side
  New interval width: 0.9900
  Starting optimization (max 20 iterations)...
  Completed 18 optimization iterations
  Final loss: 2.3456
  Achieved conformal interval: [0.5020, 0.4980]
  Prediction: [0.46 0.49 0.52 0.55 0.58]

------------------------------------------------------------
Narrowing Iteration 2/5
------------------------------------------------------------
  Target conformal interval: [0.4901, 0.4901]
  Narrowing: 1.0% per side
  New interval width: 0.9801
  Starting optimization (max 20 iterations)...
  Completed 20 optimization iterations
  Final loss: 1.8734
  Achieved conformal interval: [0.4950, 0.4920]
  Prediction: [0.47 0.50 0.53 0.56 0.59]

...

============================================================
Sample 0: Iterative narrowing completed
============================================================
```

## Benefits

1. **Better convergence**: Progressive narrowing avoids large jumps in the optimization landscape
2. **Controlled uncertainty**: Explicitly manages prediction uncertainty of counterfactuals
3. **Interpretability**: Shows how counterfactuals evolve under tightening constraints
4. **Flexibility**: Can be disabled for standard optimization or customized per use case
5. **Visualization**: Automatic plotting shows the narrowing process

## Comparison with Standard Optimization

| Aspect | Standard | Iterative Narrowing |
|--------|----------|-------------------|
| Optimization | Single pass | Multiple passes |
| Constraint | Fixed validity bounds | Progressive conformal narrowing |
| Convergence | May get stuck | More stable |
| Uncertainty | Implicit | Explicit control |
| Interpretability | Final result only | Shows evolution |
| Computation | Faster | Slower (multiple iterations) |

## Tips and Best Practices

1. **Start with defaults**: 5 iterations with 1% narrowing works well for most cases
2. **Adjust for difficulty**: Hard problems may need more iterations or smaller narrowing
3. **Monitor convergence**: Check the narrowing history to see if constraints are met
4. **Balance speed vs. quality**: Fewer iterations for quick prototyping, more for final results
5. **Use visualization**: Plot first few samples to understand the narrowing process
6. **Compare with standard**: Run both modes to see if narrowing helps your use case

## Implementation Details

### Files Modified

- `src/forecastcf.py`: Core implementation of iterative narrowing
  - Added `use_iterative_narrowing`, `narrowing_iterations`, `narrowing_percent` parameters
  - Modified `compute_loss()` to accept conformal interval constraints
  - Rewrote `_transform_sample()` with narrowing logic
  - Added `_plot_narrowing_step()` for visualization

- `src/pipeline.py`: Integration with pipeline
  - Added narrowing parameters to `generate_counterfactuals()`
  - Passes visualizer to `transform()` for plotting

### Key Functions

- `conformal_prediction_loss()`: Computes conformal intervals
- `compute_loss()`: Includes conformal interval constraint in loss
- `_transform_sample()`: Main optimization loop with narrowing
- `_plot_narrowing_step()`: Visualization of each iteration

## References

This implementation extends the ForecastCF method with iterative conformal interval narrowing:

- **Base method**: Wang et al., "Counterfactual Explanations for Time Series Forecasting", ICDM 2023
- **Conformal prediction**: Vovk et al., "Algorithmic Learning in a Random World", 2005
- **Iterative optimization**: Progressive constraint tightening for robust counterfactual generation

## Future Extensions

Potential improvements and extensions:

1. **Adaptive narrowing**: Adjust narrowing rate based on convergence
2. **Multi-objective**: Balance multiple conformal metrics simultaneously
3. **Ensemble methods**: Use multiple models for robust intervals
4. **Warm start**: Initialize each iteration from previous result
5. **Early stopping**: Terminate if interval target is achieved early

