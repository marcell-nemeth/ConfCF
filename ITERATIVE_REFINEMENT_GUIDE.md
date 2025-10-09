# Two-Stage Iterative Counterfactual Refinement

## Overview

The counterfactual generation now supports a **two-stage iterative refinement approach** that combines optimization with controlled refinement. This method first pushes predictions higher (Stage 1), then refines them to a more conservative range (Stage 2).

## Concept

### The Problem

When generating counterfactuals for optimization:
- We want predictions in the higher range (optimization objective)
- But we also want some refinement/control (not just maximum)
- Single-stage approaches may overshoot or be too conservative

### The Solution: Two Stages

**Stage 1 - Initial Push (Upper Third)**
- Target: Upper third of original conformal prediction interval
- Goal: Push predictions higher within statistical bounds
- Result: Aggressive optimization

**Stage 2 - Refinement (Lower Third of New Range)**
- Create new interval of width W_upper centered on Stage 1 prediction
- Target: Lower third of this new interval
- Goal: Refine to be more conservative while maintaining improvement
- Result: Controlled optimization with built-in safety margin

## Mathematical Definition

### Stage 1: Upper Third

Given conformal prediction interval `[conf_lower, conf_upper]`:

```python
# Calculate upper third of original interval
interval_width = conf_upper - conf_lower
upper_third_start = conf_lower + (2/3) × interval_width
W_upper = conf_upper - upper_third_start  # Width of upper third

# Stage 1 target
stage1_target = [upper_third_start, conf_upper]
```

### Stage 2: Lower Third of New Interval

Given Stage 1 counterfactual prediction `cf_pred_1`:

```python
# Create new interval of width W_upper centered on cf_pred_1
stage2_interval_lower = cf_pred_1 - W_upper / 2
stage2_interval_upper = cf_pred_1 + W_upper / 2

# Take lower third of this new interval
stage2_lower_third_upper = stage2_interval_lower + (1/3) × W_upper

# Stage 2 target
stage2_target = [stage2_interval_lower, stage2_lower_third_upper]
```

## Visual Representation

```
Original Conformal Interval [0.8, 1.2]
├─────────────┼─────────────┼─────────────┤
│ Lower 1/3   │ Middle 1/3  │ Upper 1/3   │
│             │             │   (Stage 1  │
│             │             │    Target)  │
0.8          1.0          1.067          1.2

Stage 1 Result: cf_pred_1 = 1.15

New Interval centered on 1.15 with width W_upper = 0.133
├─────────────┼─────────────┼─────────────┤
│ Lower 1/3   │ Middle 1/3  │ Upper 1/3   │
│ (Stage 2    │             │             │
│  Target)    │             │             │
1.083       1.128         1.173         1.217

Stage 2 Result: cf_pred_2 ∈ [1.083, 1.128]

Timeline:
  Original prediction: ~1.0
  → Stage 1: Push to ~1.15 (upper third of [0.8, 1.2])
  → Stage 2: Refine to ~1.10 (lower third of new range)
  Final: Improved but conservative
```

## Concrete Example

### Setup
```python
# Original prediction: 1.0
# 90% Conformal interval: [0.8, 1.2]
conf_lower = 0.8
conf_upper = 1.2
interval_width = 0.4
```

### Stage 1 Calculation
```python
# Upper third of [0.8, 1.2]
upper_third_start = 0.8 + (2/3) × 0.4 = 0.8 + 0.267 = 1.067
W_upper = 1.2 - 1.067 = 0.133

# Stage 1 target: [1.067, 1.2]
# Counterfactual generated → cf_pred_1 = 1.15
```

### Stage 2 Calculation
```python
# New interval centered on 1.15 with width 0.133
stage2_interval_lower = 1.15 - 0.133/2 = 1.15 - 0.0665 = 1.083
stage2_interval_upper = 1.15 + 0.133/2 = 1.15 + 0.0665 = 1.217

# Lower third of [1.083, 1.217]
stage2_lower_third_upper = 1.083 + (1/3) × 0.133 = 1.083 + 0.044 = 1.127

# Stage 2 target: [1.083, 1.127]
# Counterfactual generated → cf_pred_2 = 1.10
```

### Result
```
Original:     1.00
Stage 1 (aggressive): 1.15
Stage 2 (refined):    1.10  ← Final counterfactual

Improvement: +10% from original
Safety: In lower third of Stage 1's neighborhood
```

## Usage

### Basic Usage (Iterative Enabled by Default)

```python
from src.pipeline import CounterfactualPipeline

pipeline = CounterfactualPipeline(random_state=42)

# ... setup data, train models ...

# Two-stage iterative refinement (default)
cf_results = pipeline.generate_counterfactuals(
    models,
    dataset,
    confidence_level=0.9,
    iterative=True,  # Default
)
```

### Disable Iterative (Single Stage Only)

```python
# Single stage: Only target upper third, no refinement
cf_results = pipeline.generate_counterfactuals(
    models,
    dataset,
    confidence_level=0.9,
    iterative=False,
)
```

### With Scaling

```python
# Two-stage with scaling
cf_results = pipeline.generate_counterfactuals(
    models,
    dataset,
    confidence_level=0.9,
    cf_target_scale=0.8,  # 80% of upper third width
    iterative=True,
)
```

## Console Output

When running with `iterative=True`, you'll see:

```
Generating counterfactuals for GRU...
Conformal predictor calibrated with 90% confidence level
Prediction interval half-width: ±0.1234

============================================================
STAGE 1: Targeting UPPER THIRD of conformal interval
============================================================
Using UPPER THIRD of conformal prediction intervals
  Base: 90% confidence intervals
  Target: Upper third of interval (top 33%)
  Width: W_upper = 0.1333
  → Pushing predictions higher...
  Conformal constraint weight: 1.0
  → CF predictions will respect 90% confidence intervals

Stage 1 Results:
  Mean CF prediction: 1.1500
  Mean original prediction: 1.0000
  Improvement: 0.1500

============================================================
STAGE 2: Refining to LOWER THIRD of new interval
============================================================
Creating interval of width W_upper around Stage 1 CF predictions
  Stage 1 CF mean prediction: 1.1500
  New interval width: 0.1333
  New interval: [1.0833, 1.2167]
  Target: LOWER THIRD [1.0833, 1.1277]
  → Refining predictions to lower range...

Stage 2 Results:
  Mean CF prediction: 1.1000
  Mean Stage 1 CF prediction: 1.1500
  Adjustment: -0.0500

============================================================
TWO-STAGE REFINEMENT COMPLETE
============================================================
```

## Visualization

The plots now show **both stages** simultaneously:

### Legend Elements

**Inputs:**
- Blue solid: Original input
- Orange solid: Final CF input (Stage 2)
- **Purple dashed: Stage 1 CF input** ← NEW

**Predictions:**
- Blue circles: Original prediction
- Orange squares: Final CF prediction (Stage 2)
- **Purple triangles: Stage 1 CF prediction** ← NEW

**Bounds:**
- Green shaded: Full conformal interval
- Red shaded: Final desired range (Stage 2 target)
- **Purple shaded: Stage 1 target range** ← NEW

### Interpretation

```
Visualization shows the progression:
1. Original prediction (blue circle)
2. Stage 1 CF (purple triangle) in upper third
3. Final CF (orange square) in lower third of Stage 1 neighborhood
4. All stages visible for comparison
```

## Metadata

When `iterative=True`, the results metadata includes:

```python
metadata = cf_results['gru']['ForecastCF']['metadata']

# Original data
metadata['original_predictions']
metadata['conformal_lower']
metadata['conformal_upper']
metadata['conformal_confidence']

# Stage 1 results
metadata['stage1_samples']        # Stage 1 CF inputs
metadata['stage1_predictions']    # Stage 1 CF predictions
metadata['stage1_losses']         # Stage 1 optimization losses
metadata['stage1_target_min']     # Stage 1 lower bounds
metadata['stage1_target_max']     # Stage 1 upper bounds

# Stage 2 results (final)
# These are the main results in cf_samples, cf_predictions, etc.
metadata['stage2_target_min']     # Stage 2 lower bounds
metadata['stage2_target_max']     # Stage 2 upper bounds

# Control
metadata['W_upper']               # Width of upper third
metadata['iterative']             # True
```

## Rationale

### Why Two Stages?

1. **Optimization Objective**: Stage 1 pushes predictions higher
2. **Safety Margin**: Stage 2 adds conservative refinement
3. **Controlled Improvement**: Final result is improved but not extreme
4. **Statistical Validity**: Both stages respect conformal bounds

### When to Use Each Mode?

**Use `iterative=True` (Two-Stage) when:**
- You want controlled optimization
- Safety/conservatism is important
- You want to avoid overshooting
- You need explainable refinement

**Use `iterative=False` (Single-Stage) when:**
- You want maximum optimization
- Speed is critical (half the computation)
- You trust upper third bounds completely
- Refinement is not needed

## Advantages

### 1. **Controlled Optimization**
- Not just maximum, but refined maximum
- Built-in safety margin

### 2. **Interpretability**
- Clear two-step process
- Easy to explain: "push high, then refine"

### 3. **Robustness**
- Less sensitive to outliers
- Stage 2 acts as regularization

### 4. **Flexibility**
- Can disable if not needed (`iterative=False`)
- Works with all other parameters

## Comparison

### Single-Stage (iterative=False)
```
Original:  1.00
Result:    1.18  (upper third of [0.8, 1.2])
```
✓ More aggressive optimization
✓ Faster (single optimization)
✗ May overshoot
✗ Less control

### Two-Stage (iterative=True)
```
Original:  1.00
Stage 1:   1.15  (upper third of [0.8, 1.2])
Stage 2:   1.10  (lower third of Stage 1 neighborhood)
```
✓ Controlled optimization
✓ Built-in refinement
✓ More robust
✗ Slower (two optimizations)

## Parameter Interactions

### With `confidence_level`

```python
# Narrow base interval → smaller W_upper → tighter refinement
cf_results = pipeline.generate_counterfactuals(
    models, dataset,
    confidence_level=0.8,   # Narrower 80% interval
    iterative=True,
)

# Wide base interval → larger W_upper → more refinement room
cf_results = pipeline.generate_counterfactuals(
    models, dataset,
    confidence_level=0.95,  # Wider 95% interval
    iterative=True,
)
```

### With `cf_target_scale`

```python
# Scale affects BOTH stages
cf_results = pipeline.generate_counterfactuals(
    models, dataset,
    cf_target_scale=0.8,    # 80% of upper third
    iterative=True,
)

# Stage 1: Targets 80% of upper third
# Stage 2: Creates interval and targets lower third
```

### With `conformal_weight`

```python
# Strong constraint in both stages
cf_results = pipeline.generate_counterfactuals(
    models, dataset,
    conformal_weight=2.0,   # Strong conformal constraint
    iterative=True,
)

# Both Stage 1 and Stage 2 CF intervals stay within bounds
```

## Implementation Details

### Random Seed

Stage 2 uses a different random seed for diversity:

```python
# Stage 1
cf_model_stage1 = ForecastCF(random_state=self.random_state, ...)

# Stage 2
cf_model_stage2 = ForecastCF(random_state=self.random_state + 1, ...)
```

This ensures Stage 2 explores different solutions rather than just replicating Stage 1.

### Computational Cost

- **Single-Stage**: 1× ForecastCF optimization
- **Two-Stage**: 2× ForecastCF optimizations

Expect roughly **2× computation time** for iterative refinement.

## Best Practices

### 1. Use Iterative for Important Decisions

```python
# High-stakes optimization
cf_results = pipeline.generate_counterfactuals(
    models, dataset,
    confidence_level=0.95,  # High confidence
    iterative=True,         # Refinement
    conformal_weight=2.0,   # Strong constraints
)
```

### 2. Use Single-Stage for Exploration

```python
# Quick exploration
cf_results = pipeline.generate_counterfactuals(
    models, dataset,
    n_samples=100,          # Many samples
    iterative=False,        # Fast
)
```

### 3. Adjust Confidence Based on Needs

```python
# Conservative: narrow intervals
cf_results = pipeline.generate_counterfactuals(
    models, dataset,
    confidence_level=0.8,   # Narrow
    iterative=True,
)

# Aggressive: wide intervals
cf_results = pipeline.generate_counterfactuals(
    models, dataset,
    confidence_level=0.95,  # Wide
    iterative=True,
)
```

## Troubleshooting

### Stage 2 Predictions Lower Than Expected?

**Cause**: That's by design! Stage 2 targets the **lower third** of the new interval.

**Solution**: If you want higher predictions, use `iterative=False` for single-stage.

### Stage 1 and Stage 2 Too Similar?

**Cause**: Small W_upper or narrow confidence interval.

**Solution**: Increase `confidence_level` to widen the base interval:
```python
cf_results = pipeline.generate_counterfactuals(
    models, dataset,
    confidence_level=0.95,  # Wider interval
    iterative=True,
)
```

### Computation Too Slow?

**Cause**: Two optimization stages.

**Solution**: Set `iterative=False` for faster single-stage:
```python
cf_results = pipeline.generate_counterfactuals(
    models, dataset,
    iterative=False,  # Single stage only
)
```

## Quick Reference

```python
# Full configuration for two-stage iterative refinement
cf_results = pipeline.generate_counterfactuals(
    models,
    dataset,
    
    # Stage targeting
    confidence_level=0.9,        # Base interval width
    cf_target_scale=1.0,         # Scaling factor
    
    # Iterative control
    iterative=True,              # Enable two-stage (default)
    
    # Constraints
    conformal_weight=1.0,        # CF intervals in bounds
    
    # Optimization
    pred_margin_weight=1.0,      # Prediction margin importance
    step_weights="local",        # Time step weights
)

# What happens:
# 1. Compute 90% conformal interval [L, U]
# 2. Stage 1: Target upper third [L+(2/3)(U-L), U]
# 3. Get Stage 1 CF prediction: cf_pred_1
# 4. Stage 2: Create interval [cf_pred_1 - W/2, cf_pred_1 + W/2]
# 5. Stage 2: Target lower third of new interval
# 6. Result: Controlled optimized counterfactual
```

---

**Status**: ✅ Implemented and fully integrated
**Default**: `iterative=True` (two-stage enabled)
**Visualization**: All stages shown in plots with purple markers
**Use Case**: Controlled optimization with built-in refinement

