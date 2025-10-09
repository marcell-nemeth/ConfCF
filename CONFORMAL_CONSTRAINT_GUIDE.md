# Conformal Interval Constraint for Robust Counterfactuals

## Overview

The optimization now includes a **conformal interval constraint** that ensures counterfactual predictions themselves have conformal intervals that stay within the desired bounds. This makes counterfactuals more robust by explicitly accounting for uncertainty during generation.

## The Problem

### Before (Point Predictions Only):
```
Original Prediction: ●
Conformal Interval: [━━━●━━━]  (uncertainty bounds)

Desired Range: [────●────]  (target for CF)

CF Prediction: ●  (point prediction in range ✓)
CF Conformal Interval: [━━●━━]  (may exceed desired range ✗)
```

**Issue**: The CF point prediction is in range, but its uncertainty interval might exceed the bounds!

### After (With Conformal Constraint):
```
Original Prediction: ●
Conformal Interval: [━━━●━━━]

Desired Range: [────●────]

CF Prediction: ●  (point prediction in range ✓)
CF Conformal Interval: [──●──]  (also stays in range ✓)
```

**Solution**: The optimization ensures CF conformal intervals stay within bounds.

## How It Works

### Loss Function

The total loss now includes three components:

```python
Total Loss = pred_margin_weight × forecast_margin_loss +
             proximity_weight × weighted_steps_loss +
             conformal_weight × conformal_interval_loss
```

### Components:

1. **Forecast Margin Loss**: Point predictions should be within desired bounds
   ```
   Penalizes: CF_prediction outside [min_bound, max_bound]
   ```

2. **Proximity Loss**: Minimize distance from original sample
   ```
   Penalizes: Large changes to input
   ```

3. **Conformal Interval Loss** (NEW!): CF conformal intervals should stay within bounds
   ```
   Penalizes: CF_conformal_upper > max_bound
   Penalizes: CF_conformal_lower < min_bound
   ```

### Mathematical Formulation

```python
# For CF prediction p:
conformal_lower = p - interval_half_width
conformal_upper = p + interval_half_width

# Violations:
upper_violation = max(conformal_upper - max_bound, 0)
lower_violation = max(min_bound - conformal_lower, 0)

# Conformal loss:
conformal_loss = mean(upper_violation²) + mean(lower_violation²)
```

## Parameters

### `conformal_weight` (NEW)

Controls the strength of the conformal interval constraint.

| Value | Effect | Use Case |
|-------|--------|----------|
| **0.0** | No constraint | CF intervals can exceed bounds |
| **0.5** | Light constraint | Gentle encouragement to stay in bounds |
| **1.0** | Balanced constraint | **Recommended default** |
| **2.0** | Strong constraint | CF intervals must stay in bounds |
| **5.0** | Very strong | Prioritize interval compliance |

## Usage

### Basic Usage (Pipeline)

```python
from src.pipeline import CounterfactualPipeline

pipeline = CounterfactualPipeline(random_state=42)

# ... generate data, train models ...

cf_results = pipeline.generate_counterfactuals(
    models,
    dataset,
    confidence_level=0.9,       # 90% conformal intervals
    conformal_weight=1.0,       # Enable conformal constraint
)
```

### Without Conformal Constraint

```python
# Disable conformal constraint (old behavior)
cf_results = pipeline.generate_counterfactuals(
    models,
    dataset,
    confidence_level=0.9,
    conformal_weight=0.0,  # No constraint on CF intervals
)
```

### Strong Conformal Constraint

```python
# Strong constraint: CF intervals must stay within bounds
cf_results = pipeline.generate_counterfactuals(
    models,
    dataset,
    confidence_level=0.9,
    conformal_weight=2.0,  # 2x weight on conformal constraint
)
```

### Combined Parameters

```python
# Fine-grained control
cf_results = pipeline.generate_counterfactuals(
    models,
    dataset,
    confidence_level=0.9,      # 90% confidence intervals
    cf_target_scale=1.0,       # Target = conformal width
    conformal_weight=1.0,      # CF intervals must respect bounds
    pred_margin_weight=1.0,    # Point predictions must be in bounds
)
```

## Standalone Usage

```python
from src.conformal_prediction import ConformalPredictor
from src.forecastcf import ForecastCF
import tensorflow as tf

# 1. Calibrate conformal predictor
cp = ConformalPredictor(confidence_level=0.9)
cp.calibrate(model, X_val, Y_val)

# 2. Get desired bounds
original_preds = model.predict(X_test)
conf_lower, conf_upper = cp.predict_interval(original_preds)

# 3. Create CF generator with conformal constraint
cf_model = ForecastCF(
    max_iter=100,
    optimizer=tf.keras.optimizers.legacy.Adam(learning_rate=0.001),
    pred_margin_weight=1.0,
    step_weights="local",
    conformal_predictor=cp,     # Pass calibrated predictor
    conformal_weight=1.0,        # Enable constraint
    random_state=42,
)
cf_model.fit(model)

# 4. Generate counterfactuals
desired_min_lst = [conf_lower[i] for i in range(len(X_test))]
desired_max_lst = [conf_upper[i] for i in range(len(X_test))]

cf_samples, losses, metadata = cf_model.transform(
    X_test, desired_max_lst, desired_min_lst
)

print("Counterfactuals generated with conformal constraint!")
```

## Benefits

### 1. **Robustness**
- Counterfactuals respect uncertainty bounds
- Not just point predictions, but entire confidence intervals

### 2. **Statistical Validity**
- CF predictions have valid uncertainty quantification
- Conformal intervals maintain coverage guarantees

### 3. **Interpretability**
- "What inputs produce predictions with confidence intervals within bounds?"
- More meaningful than just point predictions

### 4. **Reliability**
- Reduces overfitting to specific point predictions
- Ensures CF works across the uncertainty range

## Visual Representation

```
╔═══════════════════════════════════════════════════════════════╗
║                  Original Prediction                          ║
║                                                               ║
║  Input ──→ Model ──→ Prediction ──→ Conformal Interval      ║
║                         ●              [━━━●━━━]             ║
║                                                               ║
║  Desired Bounds: [───────────────────────────────]           ║
╚═══════════════════════════════════════════════════════════════╝

╔═══════════════════════════════════════════════════════════════╗
║          Counterfactual (with conformal_weight=0)            ║
║                                                               ║
║  CF Input ──→ Model ──→ CF Prediction ──→ CF Interval       ║
║                            ●                 [━━━●━━━]        ║
║                            ✓                    ✗             ║
║                    (point in range)     (interval exceeds)   ║
╚═══════════════════════════════════════════════════════════════╝

╔═══════════════════════════════════════════════════════════════╗
║          Counterfactual (with conformal_weight=1.0)          ║
║                                                               ║
║  CF Input ──→ Model ──→ CF Prediction ──→ CF Interval       ║
║                            ●                 [──●──]          ║
║                            ✓                    ✓             ║
║                    (point in range)     (interval in range)  ║
╚═══════════════════════════════════════════════════════════════╝
```

## Tuning Guidelines

### Start with Default (1.0)
```python
conformal_weight=1.0  # Balanced approach
```

### If CF Intervals Often Exceed Bounds:
```python
conformal_weight=2.0  # Increase constraint strength
```

### If Too Few Valid Counterfactuals:
```python
conformal_weight=0.5  # Relax constraint
# OR
cf_target_scale=1.2   # Widen target bounds
```

### For Maximum Robustness:
```python
conformal_weight=3.0      # Strong constraint
cf_target_scale=0.9       # Tight target
confidence_level=0.95     # Wide base intervals
```

## Validation

After generating counterfactuals, validate the constraint:

```python
from src.conformal_prediction import ConformalPredictor

# Get CF predictions
cf_predictions = model.predict(cf_samples)

# Compute CF conformal intervals
cp = ConformalPredictor(confidence_level=0.9)
cp.calibrate(model, X_val, Y_val)
cf_lower, cf_upper = cp.predict_interval(cf_predictions)

# Check if CF intervals are within desired bounds
in_bounds = (cf_lower >= desired_min_lst) & (cf_upper <= desired_max_lst)
compliance_rate = np.mean(in_bounds)

print(f"CF Interval Compliance: {compliance_rate*100:.1f}%")

if compliance_rate < 0.8:
    print("⚠ Consider increasing conformal_weight")
elif compliance_rate > 0.95:
    print("✓ Excellent compliance!")
```

## Implementation Details

### In `forecastcf.py`:

```python
class ForecastCF:
    def __init__(self, ..., conformal_predictor=None, conformal_weight=1.0):
        self.conformal_predictor = conformal_predictor
        self.conformal_weight = conformal_weight
        
    def conformal_interval_loss(self, pred, max_bound, min_bound):
        """Penalize CF conformal intervals exceeding bounds"""
        if self.conformal_predictor is None:
            return 0.0
            
        interval_half_width = self.conformal_predictor.get_interval_width()
        
        conf_lower = pred - interval_half_width
        conf_upper = pred + interval_half_width
        
        upper_violations = max(conf_upper - max_bound, 0)
        lower_violations = max(min_bound - conf_lower, 0)
        
        return mean(upper_violations²) + mean(lower_violations²)
```

### In Optimization Loop:

```python
# Each iteration:
1. Get CF prediction
2. Compute conformal intervals around CF prediction
3. Check if intervals exceed desired bounds
4. Add penalty to loss if they do
5. Backpropagate and update CF input
```

## FAQ

**Q: What's the difference between `confidence_level` and `conformal_weight`?**

A:
- `confidence_level`: Controls the WIDTH of conformal intervals (0.9 = 90%)
- `conformal_weight`: Controls how strongly CF intervals must stay in bounds

**Q: Can I disable the conformal constraint?**

A: Yes, set `conformal_weight=0.0` (reverts to old behavior).

**Q: Does this slow down optimization?**

A: Slightly, but the overhead is minimal (just computing interval bounds).

**Q: Will this reduce validity rate?**

A: Possibly slightly, but counterfactuals will be more robust. Adjust `cf_target_scale` if needed.

**Q: What if I don't have a conformal predictor?**

A: The constraint is automatically disabled (conformal_weight has no effect).

---

## Summary

The conformal interval constraint ensures that:

✅ CF **point predictions** are within desired bounds (existing)
✅ CF **confidence intervals** are also within desired bounds (NEW!)

This makes counterfactuals:
- More robust to uncertainty
- Statistically valid across the prediction distribution
- More interpretable and reliable

**Recommended setting**: `conformal_weight=1.0` (balanced constraint)

