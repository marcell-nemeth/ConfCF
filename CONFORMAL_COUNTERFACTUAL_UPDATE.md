# Important Update: Conformal-Based Counterfactual Generation

## What Changed?

The desired range for counterfactual generation is now **automatically set to match the conformal prediction intervals** around the original predictions.

### Before:
- Desired bounds were generated using custom parameters (center, shift, change_percent, etc.)
- Red "Desired Range" in visualizations was computed separately from uncertainty estimates

### After:
- Desired bounds = Conformal prediction intervals around original predictions
- Red "Desired Range" and Green "Conformal Interval" **now represent the same bounds**
- Counterfactuals are generated to produce predictions within the model's uncertainty bounds

## Why This Makes Sense

This change provides a **principled, statistically grounded approach** to counterfactual generation:

1. **Uncertainty-Aware**: Counterfactuals target predictions within the model's natural uncertainty
2. **Statistically Valid**: Uses conformal prediction's coverage guarantees
3. **Automatic**: No need to manually tune bound parameters
4. **Interpretable**: "What inputs would keep predictions within confidence bounds?"

## Usage

### Pipeline Usage (Simplified)

```python
# The confidence_level now controls BOTH:
# 1. The width of conformal prediction intervals
# 2. The desired range for counterfactual generation

cf_results = pipeline.generate_counterfactuals(
    models,
    dataset,
    n_samples=10,
    confidence_level=0.90  # 90% confidence bounds are the target
)
```

### Adjusting Counterfactual Targets

To generate counterfactuals with different target ranges, simply adjust `confidence_level`:

```python
# Narrow target (tighter counterfactuals)
cf_results = pipeline.generate_counterfactuals(
    models, dataset, confidence_level=0.80  # 80% bounds
)

# Wide target (more relaxed counterfactuals)
cf_results = pipeline.generate_counterfactuals(
    models, dataset, confidence_level=0.95  # 95% bounds
)
```

## Interpretation

### Original Approach
> "Generate inputs that produce predictions with X% change"

### New Approach
> "Generate inputs that produce predictions within the model's Y% confidence bounds"

This is more meaningful because it:
- Respects model uncertainty
- Provides statistical guarantees
- Is easier to interpret ("stay within confidence bounds")

## Deprecated Parameters

The following parameters in `generate_counterfactuals()` are now deprecated and ignored:
- `center` - No longer used
- `desired_shift` - No longer used
- `desired_change` - No longer used
- `poly_order` - No longer used
- `fraction_std` - No longer used

**New controlling parameter:**
- `confidence_level` - Controls both conformal intervals and counterfactual targets

## Visualization

In the plots:
- **Red "Desired Range"** = Target for counterfactual predictions
- **Green "Conformal Interval"** = Uncertainty around original predictions
- **These are now the same!** Both show the conformal prediction bounds

## Example Scenarios

### Scenario 1: Conservative Counterfactuals
```python
# 99% confidence = very wide bounds = more relaxed counterfactuals
cf_results = pipeline.generate_counterfactuals(
    models, dataset, confidence_level=0.99
)
# Interpretation: "What inputs keep predictions within very high confidence bounds?"
```

### Scenario 2: Tight Counterfactuals
```python
# 80% confidence = narrow bounds = tighter counterfactuals
cf_results = pipeline.generate_counterfactuals(
    models, dataset, confidence_level=0.80
)
# Interpretation: "What inputs keep predictions within narrow confidence bounds?"
```

### Scenario 3: Balanced (Default)
```python
# 90% confidence = balanced approach
cf_results = pipeline.generate_counterfactuals(
    models, dataset, confidence_level=0.90
)
# Interpretation: "What inputs keep predictions within standard confidence bounds?"
```

## Technical Details

### Algorithm Flow

1. **Calibrate** conformal predictor on validation set
2. **Predict** original forecasts for test samples
3. **Compute** conformal intervals around original predictions
4. **Use** these intervals as desired bounds for counterfactual generation
5. **Generate** counterfactuals that produce predictions within these bounds

### Code Changes

**In `src/pipeline.py`:**
```python
# Old approach (removed)
desired_max_lst, desired_min_lst = [], []
for i in range(len(X_test_subset)):
    upper, lower = generate_bounds(
        center=center, shift=desired_shift, 
        change_percent=desired_change, ...
    )
    desired_max_lst.append(upper)
    desired_min_lst.append(lower)

# New approach (current)
conformal_predictor = ConformalPredictor(confidence_level=confidence_level)
conformal_predictor.calibrate(model, X_val, Y_val)

original_predictions = model.predict(X_test_subset)
conf_lower, conf_upper = conformal_predictor.predict_interval(original_predictions)

desired_min_lst = [conf_lower[i] for i in range(len(X_test_subset))]
desired_max_lst = [conf_upper[i] for i in range(len(X_test_subset))]
```

## Migration Guide

### If you were using custom bounds:

**Before:**
```python
cf_results = pipeline.generate_counterfactuals(
    models, dataset,
    desired_change=0.2,  # 20% change
    center="median",
    poly_order=1,
    fraction_std=0.5
)
```

**After:**
```python
# These parameters are ignored
# Use confidence_level instead to control target width
cf_results = pipeline.generate_counterfactuals(
    models, dataset,
    confidence_level=0.90  # Controls target bounds
)
```

## Benefits

✅ **Principled approach**: Based on statistical theory
✅ **Automatic bounds**: No manual parameter tuning needed
✅ **Interpretable**: Clear statistical meaning
✅ **Uncertainty-aware**: Respects model's natural uncertainty
✅ **Simpler API**: One parameter (`confidence_level`) controls everything

## Questions?

**Q: Can I still use custom bounds?**
A: Not with the current implementation. The conformal approach is now standard. If you need custom bounds, you can modify the code or use the ForecastCF class directly.

**Q: Why are the red and green regions the same now?**
A: Because the desired range for counterfactuals is now set to match the conformal prediction intervals. This is intentional and provides a principled target.

**Q: How do I make counterfactuals harder/easier to generate?**
A: Adjust `confidence_level`:
- Lower confidence (e.g., 0.80) = narrower bounds = harder
- Higher confidence (e.g., 0.95) = wider bounds = easier

**Q: What if I don't want conformal-based bounds?**
A: You can use the `ForecastCF` class directly with custom bounds, or modify `pipeline.py` to add a flag for choosing between conformal and custom bounds.

