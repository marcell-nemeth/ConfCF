# Upper Third Target Range for Counterfactuals

## Overview

The desired range for counterfactual generation is now set to the **UPPER THIRD** of the conformal prediction intervals. This means counterfactuals are generated to produce predictions in the top 33% of the uncertainty range, targeting higher predictions within statistically valid bounds.

## Why Upper Third?

### Use Case: Optimization Scenarios

When you want to:
- **Maximize outcomes** (e.g., increase sales, improve performance)
- **Find inputs that lead to higher predictions**
- **Stay within statistical bounds** but aim for the upper range

The upper third target is ideal for these scenarios.

## Visual Representation

```
┌────────────────────────────────────────────────────────────┐
│        Conformal Prediction Interval (90% confidence)      │
├────────────────────────────────────────────────────────────┤
│                                                            │
│  Full Interval:                                           │
│  [━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━]  │
│   │              │              │                       │   │
│  Lower       Lower Third   Middle Third           Upper   │
│  Bound                                             Bound  │
│                                                            │
│  ├──────────────┼──────────────┼───────────────────────┤  │
│     Lower 33%      Middle 33%      UPPER 33% (Target)    │
│                                                            │
│  OLD Behavior (Full interval):                           │
│  [━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━]  │
│   Target: Anywhere in this range                         │
│                                                            │
│  NEW Behavior (Upper third):                             │
│                                  [████████████████████]   │
│                                   Target: Only top 33%   │
│                                                            │
└────────────────────────────────────────────────────────────┘
```

## Mathematical Definition

Given conformal prediction interval `[conf_lower, conf_upper]`:

```python
# Full interval
interval_width = conf_upper - conf_lower

# Upper third boundaries
upper_third_start = conf_lower + (2/3) × interval_width
upper_third_end = conf_upper

# Desired range
desired_min = upper_third_start
desired_max = upper_third_end
```

### Example

If conformal interval is `[0.8, 1.2]`:

```
conf_lower = 0.8
conf_upper = 1.2
interval_width = 1.2 - 0.8 = 0.4

upper_third_start = 0.8 + (2/3) × 0.4 = 0.8 + 0.267 = 1.067
upper_third_end = 1.2

Desired Range: [1.067, 1.2]
```

Counterfactuals will aim for predictions between 1.067 and 1.2 (the top 33% of the interval).

## Code Implementation

### In `src/pipeline.py`:

```python
# Get conformal intervals
conf_lower, conf_upper = conformal_predictor.predict_interval(original_predictions)

# Calculate upper third
interval_width = conf_upper - conf_lower
upper_third_start = conf_lower + (2.0 / 3.0) * interval_width

# Set as desired range
desired_min_lst = [upper_third_start[i] for i in range(len(X_test_subset))]
desired_max_lst = [conf_upper[i] for i in range(len(X_test_subset))]
```

## Console Output

When running, you'll see:

```
Generating counterfactuals for GRU...
Conformal predictor calibrated with 90% confidence level
Prediction interval half-width: ±0.1234

Using UPPER THIRD of conformal prediction intervals as desired counterfactual ranges
  Base: 90% confidence intervals
  Target: Upper third of interval (top 33%)
  → Generating inputs for predictions in the upper range
```

## Interaction with `cf_target_scale`

You can still scale the upper third range:

```python
# Default: Full upper third
cf_target_scale=1.0  → Use entire upper third

# Narrower: 80% of upper third
cf_target_scale=0.8  → Scale upper third to 80% of its width

# Wider: 120% of upper third (may extend beyond)
cf_target_scale=1.2  → Scale upper third to 120% of its width
```

### Visual with Scaling

```
Upper Third: [━━━━━━━━━━━━━━]  (100%)

cf_target_scale = 0.8:
              [████████████]   (80% of upper third, centered)

cf_target_scale = 1.0:
         [━━━━━━━━━━━━━━]      (Full upper third)

cf_target_scale = 1.2:
    [━━━━━━━━━━━━━━━━━━━]      (120% of upper third, centered)
```

## Usage Examples

### Basic Usage

```python
from src.pipeline import CounterfactualPipeline

pipeline = CounterfactualPipeline(random_state=42)

# ... setup data, train models ...

# Generate counterfactuals targeting upper third
cf_results = pipeline.generate_counterfactuals(
    models,
    dataset,
    confidence_level=0.9,   # 90% confidence intervals
    # Upper third is automatically used
)
```

### With Scaling

```python
# Narrower target within upper third
cf_results = pipeline.generate_counterfactuals(
    models,
    dataset,
    confidence_level=0.9,
    cf_target_scale=0.8,    # 80% of upper third width
)

# Wider target (may exceed upper third slightly)
cf_results = pipeline.generate_counterfactuals(
    models,
    dataset,
    confidence_level=0.9,
    cf_target_scale=1.2,    # 120% of upper third width
)
```

### Different Confidence Levels

```python
# Narrow base interval + upper third
cf_results = pipeline.generate_counterfactuals(
    models,
    dataset,
    confidence_level=0.8,   # Narrower 80% interval
    # Upper third of this narrower interval
)

# Wide base interval + upper third
cf_results = pipeline.generate_counterfactual(
    models,
    dataset,
    confidence_level=0.95,  # Wider 95% interval
    # Upper third of this wider interval
)
```

## Comparison: Full Interval vs Upper Third

### Full Interval (Old Behavior)
```
Interval: [0.8, 1.2]
Target: [0.8, 1.2]
Range: 0.4
Goal: Predictions anywhere in interval
```

### Upper Third (New Behavior)
```
Interval: [0.8, 1.2]
Target: [1.067, 1.2]
Range: 0.133
Goal: Predictions in upper range
```

**Difference:**
- **Narrower target** → More focused optimization
- **Higher predictions** → Optimization-friendly
- **Still within bounds** → Statistically valid

## Benefits

### 1. **Optimization Focus**
- Targets higher predictions naturally
- Useful for maximization problems

### 2. **Tighter Range**
- Upper third is 33% of full interval
- More specific counterfactuals

### 3. **Statistical Validity**
- Still within conformal prediction bounds
- Coverage guarantees maintained

### 4. **Interpretability**
- "What inputs lead to predictions in the upper range?"
- Clear optimization intent

## When to Use This

### ✅ Good for:
- Maximization objectives
- Performance improvement scenarios
- When higher predictions are desirable
- Optimization problems

### ⚠️ Consider alternatives for:
- Minimization objectives (would want lower third)
- Neutral exploration (would want full interval)
- When any valid prediction is acceptable

## Customization

If you need **DIFFERENT REGIONS**:

### Lower Third (Bottom 33%)
```python
# In pipeline.py, change to:
lower_third_end = conf_lower + (1.0 / 3.0) * interval_width
desired_min_lst = conf_lower
desired_max_lst = lower_third_end
```

### Middle Third (Middle 33%)
```python
# In pipeline.py, change to:
middle_start = conf_lower + (1.0 / 3.0) * interval_width
middle_end = conf_lower + (2.0 / 3.0) * interval_width
desired_min_lst = middle_start
desired_max_lst = middle_end
```

### Any Percentile Range
```python
# General formula:
start_percentile = 0.7  # 70th percentile
end_percentile = 0.9    # 90th percentile

range_start = conf_lower + start_percentile * interval_width
range_end = conf_lower + end_percentile * interval_width
```

## Metadata

The upper third calculation is performed during counterfactual generation, and the resulting bounds are stored:

```python
metadata = cf_results['gru']['ForecastCF']['metadata']

# Original conformal bounds (full interval)
conf_lower = metadata['conformal_lower']
conf_upper = metadata['conformal_upper']

# You can calculate upper third retroactively:
interval_width = conf_upper - conf_lower
upper_third_start = conf_lower + (2/3) * interval_width
```

## Visualization

In plots:
- **Green region**: Full conformal prediction interval
- **Red region**: Desired range (upper third)
- The red region is now **smaller** and positioned in the **upper part** of the green region

```
Plot Legend:
━━━━━ Green: Full 90% Confidence Interval
▓▓▓▓▓ Red: Desired Range (Upper Third)

Timeline:
    ├─────────────●─────────────┤  Full conformal interval (green)
                  └──────●──────┤  Upper third target (red)
```

## Key Takeaway

> **Counterfactuals now target predictions in the top 33% of the uncertainty range, making them ideal for optimization scenarios where higher predictions are desirable.**

## Quick Reference

```python
# Full configuration
cf_results = pipeline.generate_counterfactuals(
    models,
    dataset,
    
    # Controls base interval width
    confidence_level=0.9,        # 90% confidence
    
    # Controls scaling of upper third
    cf_target_scale=1.0,         # Full upper third
    
    # Controls CF interval constraint
    conformal_weight=1.0,        # CF intervals in bounds
)

# What happens:
# 1. Compute 90% conformal interval [L, U]
# 2. Take upper third: [L + (2/3)(U-L), U]
# 3. This is the target range for counterfactuals
# 4. CF predictions aim for this upper range
# 5. CF confidence intervals must stay within this range
```

---

**Status**: ✅ Implemented and documented
**Use Case**: Optimization scenarios, maximization objectives
**Benefit**: Focused counterfactuals targeting higher predictions

