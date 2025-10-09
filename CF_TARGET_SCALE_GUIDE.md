# Counterfactual Target Scaling Guide

## Overview

The `cf_target_scale` parameter allows you to control how much wider or narrower the desired counterfactual range should be compared to the conformal prediction intervals.

## How It Works

### Step-by-Step Process:

1. **Compute Conformal Intervals** at the specified `confidence_level`
   ```
   [conf_lower, conf_upper] around original predictions
   ```

2. **Scale the Interval Width** by `cf_target_scale`
   ```
   scaled_width = conformal_width × cf_target_scale
   ```

3. **Center on Original Predictions**
   ```
   desired_lower = prediction - (scaled_width / 2)
   desired_upper = prediction + (scaled_width / 2)
   ```

4. **Use as Counterfactual Target**
   ```
   Generate inputs that produce predictions within [desired_lower, desired_upper]
   ```

## Parameter Values

| `cf_target_scale` | Effect | Use Case |
|-------------------|--------|----------|
| **0.5** | 50% narrower | Very challenging CFs, tight constraints |
| **0.7** | 30% narrower | Challenging CFs |
| **0.8** | 20% narrower | Moderately challenging CFs |
| **0.9** | 10% narrower | Slightly tighter than conformal |
| **1.0** | Same width | **Default - balanced** |
| **1.1** | 10% wider | Slightly easier than conformal |
| **1.2** | 20% wider | Easier CFs |
| **1.5** | 50% wider | Very relaxed constraints |
| **2.0** | 100% wider (2x) | Extremely relaxed |

## Visual Representation

```
Original Prediction: ━━━━━━●━━━━━━

Conformal Interval (90%):
├─────────────●─────────────┤

cf_target_scale = 0.5 (50% width):
      ├─────●─────┤

cf_target_scale = 1.0 (100% width, default):
├─────────────●─────────────┤

cf_target_scale = 1.5 (150% width):
├──────────────────●──────────────────┤
```

## Usage Examples

### Example 1: Default Behavior
```python
cf_results = pipeline.generate_counterfactuals(
    models,
    dataset,
    confidence_level=0.90,    # 90% conformal intervals
    cf_target_scale=1.0       # Same width as conformal (default)
)
# Target = Conformal prediction intervals
# Interpretation: "Stay within 90% confidence bounds"
```

### Example 2: Challenging Counterfactuals
```python
cf_results = pipeline.generate_counterfactuals(
    models,
    dataset,
    confidence_level=0.90,    # 90% conformal intervals
    cf_target_scale=0.5       # 50% of conformal width
)
# Target = Half the width of conformal intervals
# Interpretation: "Stay within tighter bounds (harder)"
```

### Example 3: Relaxed Counterfactuals
```python
cf_results = pipeline.generate_counterfactuals(
    models,
    dataset,
    confidence_level=0.90,    # 90% conformal intervals
    cf_target_scale=1.5       # 150% of conformal width
)
# Target = 50% wider than conformal intervals
# Interpretation: "Allow more flexibility (easier)"
```

### Example 4: Combined Control
```python
# Tight base intervals + narrow scaling = Very challenging
cf_results = pipeline.generate_counterfactuals(
    models,
    dataset,
    confidence_level=0.80,    # Narrow 80% intervals
    cf_target_scale=0.7       # 70% of that width
)

# Wide base intervals + wide scaling = Very relaxed
cf_results = pipeline.generate_counterfactuals(
    models,
    dataset,
    confidence_level=0.95,    # Wide 95% intervals
    cf_target_scale=1.5       # 150% of that width
)
```

## Interaction with `confidence_level`

Both parameters work together:

| `confidence_level` | `cf_target_scale` | Combined Effect |
|-------------------|-------------------|-----------------|
| 0.80 | 0.5 | Very tight (most challenging) |
| 0.80 | 1.0 | Tight (80% confidence width) |
| 0.90 | 0.8 | Moderately tight |
| 0.90 | 1.0 | Balanced (default) |
| 0.90 | 1.2 | Moderately relaxed |
| 0.95 | 1.5 | Very relaxed |
| 0.99 | 2.0 | Extremely relaxed (easiest) |

## Mathematical Formula

```python
# Original predictions
P = original_predictions

# Conformal intervals
[C_lower, C_upper] = conformal_predictor.predict_interval(P)

# Conformal half-width
H = (C_upper - P)  # or equivalently: (P - C_lower)

# Scaled bounds
desired_lower = P - (H × cf_target_scale)
desired_upper = P + (H × cf_target_scale)
```

## Practical Guidelines

### When to use `cf_target_scale < 1.0`:
- ✓ Testing model sensitivity to tight constraints
- ✓ Finding minimal changes needed
- ✓ Exploring "best case" counterfactuals
- ✓ High-confidence decision making

### When to use `cf_target_scale = 1.0`:
- ✓ **Default recommended setting**
- ✓ Respecting model uncertainty naturally
- ✓ Balanced difficulty
- ✓ Interpretable ("within confidence bounds")

### When to use `cf_target_scale > 1.0`:
- ✓ Allowing more flexibility in counterfactuals
- ✓ When conformal intervals are too conservative
- ✓ Exploring diverse counterfactual solutions
- ✓ Easier optimization (faster convergence)

## Output Information

When running with `cf_target_scale`, you'll see:

```
Conformal predictor calibrated with 90% confidence level
Prediction interval half-width: ±0.1234

Using scaled conformal prediction intervals as desired counterfactual ranges
  Base: 90% confidence intervals
  Scaling: 80% of conformal interval width
  → Narrower target (more challenging counterfactuals)
```

## Metadata Storage

The scale factor is stored in results metadata:

```python
metadata = cf_results['gru']['ForecastCF']['metadata']
cf_target_scale = metadata['cf_target_scale']  # Your scale factor
conformal_lower = metadata['conformal_lower']   # Original conformal bounds
conformal_upper = metadata['conformal_upper']   # Original conformal bounds
```

## Visualization

In plots:
- **Green shaded region**: Conformal prediction intervals (unchanged)
- **Red shaded region**: Desired range for counterfactuals (scaled)
- When `cf_target_scale = 1.0`: These overlap completely
- When `cf_target_scale ≠ 1.0`: Red region is narrower/wider than green

## Tips & Tricks

### Finding the Right Scale:

1. **Start with default (1.0)**: See baseline performance
2. **Reduce gradually (0.9, 0.8, 0.7)**: Make it harder until validity drops
3. **Increase if needed (1.1, 1.2, 1.5)**: If counterfactuals are too rare

### Monitoring Success:

```python
# Check validity ratio
validity = cf_results['gru']['ForecastCF']['validity']

if validity < 0.5:
    print("Low validity! Try increasing cf_target_scale")
elif validity > 0.95:
    print("Very high validity! Could try decreasing cf_target_scale")
```

### Combining Parameters:

```python
# Strategy 1: Tight intervals, same scale
confidence_level=0.80, cf_target_scale=1.0  # Moderate difficulty

# Strategy 2: Wide intervals, narrow scale
confidence_level=0.95, cf_target_scale=0.7  # Similar difficulty

# Strategy 3: Match difficulty levels
# Easy: (0.99, 1.5)
# Medium: (0.90, 1.0)
# Hard: (0.80, 0.7)
```

## Common Patterns

### Pattern 1: Progressive Tightening
```python
for scale in [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]:
    cf_results = pipeline.generate_counterfactuals(
        models, dataset,
        confidence_level=0.90,
        cf_target_scale=scale
    )
    # Analyze how validity changes
```

### Pattern 2: Confidence-Scale Grid Search
```python
for conf in [0.80, 0.90, 0.95]:
    for scale in [0.8, 1.0, 1.2]:
        cf_results = pipeline.generate_counterfactuals(
            models, dataset,
            confidence_level=conf,
            cf_target_scale=scale
        )
        # Find optimal combination
```

## FAQ

**Q: What's the difference between `confidence_level` and `cf_target_scale`?**

A: 
- `confidence_level`: Controls the **base** conformal interval width
- `cf_target_scale`: Scales that width for the counterfactual target
- They work together: `target_width = conformal_width × cf_target_scale`

**Q: Can I make `cf_target_scale` very large (e.g., 5.0)?**

A: Yes, but counterfactuals will be very easy to generate and less meaningful.

**Q: Can I make `cf_target_scale` very small (e.g., 0.1)?**

A: Yes, but counterfactuals may be impossible to find (validity ≈ 0).

**Q: What's the recommended range?**

A: **0.5 to 1.5** covers most practical use cases.

**Q: Does this affect the conformal intervals shown in green?**

A: No! The green conformal intervals are unchanged. Only the red desired range (CF target) is scaled.

---

**See also:**
- `CONFORMAL_PREDICTION_GUIDE.md` - Base conformal prediction documentation
- `CONFORMAL_COUNTERFACTUAL_UPDATE.md` - How conformal and CF work together

