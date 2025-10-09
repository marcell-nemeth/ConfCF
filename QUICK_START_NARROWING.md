# Quick Start: Iterative Conformal Interval Narrowing

## TL;DR

The code now supports **iterative conformal interval narrowing** for counterfactual generation. This progressively tightens prediction uncertainty constraints over 5 iterations (by default 1% per iteration).

## Quick Usage

### Default (Narrowing Enabled)
```python
from pipeline import CounterfactualPipeline

pipeline = CounterfactualPipeline(random_state=42)
results = pipeline.run_complete_pipeline(
    n_series=200,
    length=80,
    back_horizon=20,
    horizon=5,
    model_names=['gru'],
    n_cf_samples=10
)
# Automatically uses iterative narrowing with default settings
```

### Custom Narrowing
```python
cf_results = pipeline.generate_counterfactuals(
    models, 
    dataset,
    use_iterative_narrowing=True,
    narrowing_iterations=5,      # Number of iterations
    narrowing_percent=0.01,      # 1% narrowing per iteration
)
```

### Disable Narrowing
```python
cf_results = pipeline.generate_counterfactuals(
    models, 
    dataset,
    use_iterative_narrowing=False,  # Use standard optimization
)
```

## What It Does

1. **Step 0**: Computes initial conformal interval W₀ from original input
2. **Step 1-5**: For each iteration:
   - Narrow interval by 1% on each side
   - Optimize counterfactual to satisfy narrowed interval
   - Plot results (for first 3 samples)
3. **Output**: Final counterfactual with tighter prediction uncertainty

## Key Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `use_iterative_narrowing` | `True` | Enable/disable feature |
| `narrowing_iterations` | `5` | Number of narrowing steps |
| `narrowing_percent` | `0.01` | Narrowing per iteration (1%) |
| `conformal_alpha` | `0.1` | Confidence level (90%) |

## Example Output

```
============================================================
Sample 0: Starting iterative conformal narrowing
============================================================

Step 0 - Initial State:
  Initial conformal interval W0: [0.5000, 0.5000]
  Interval width: 1.0000

------------------------------------------------------------
Narrowing Iteration 1/5
------------------------------------------------------------
  Target conformal interval: [0.4950, 0.4950]
  Narrowing: 1.0% per side
  Completed 18 optimization iterations
  Achieved conformal interval: [0.5020, 0.4980]

[... iterations 2-5 ...]

============================================================
Sample 0: Iterative narrowing completed
============================================================
```

## Visualization

Plots are automatically generated for each narrowing iteration (first 3 samples only), showing:
- Original vs. counterfactual input
- Original vs. counterfactual predictions  
- Desired prediction bounds
- Target and achieved conformal intervals

## Run Examples

```bash
# Simple test
python test_iterative_narrowing.py

# Comprehensive examples
python example_iterative_narrowing.py
```

## Benefits

✅ **Better convergence** through progressive constraint tightening  
✅ **Explicit uncertainty control** via conformal intervals  
✅ **Interpretable evolution** shown through plots  
✅ **Flexible configuration** for different use cases  
✅ **Backward compatible** - can be disabled

## Documentation

- **Full documentation**: See `ITERATIVE_NARROWING.md`
- **Implementation details**: See `IMPLEMENTATION_SUMMARY.md`
- **Code**: See `src/forecastcf.py` and `src/pipeline.py`

## Questions?

The implementation follows these main objectives:
1. **Validity**: Predictions within desired bounds
2. **Proximity**: Counterfactual close to original
3. **Conformal constraint**: Narrow prediction intervals

All three are balanced in the optimization loss function.

