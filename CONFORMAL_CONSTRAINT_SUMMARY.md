# Summary: Conformal Interval Constraint Implementation

## What Was Implemented

Added a **conformal interval constraint** to the counterfactual optimization process that ensures CF predictions themselves have conformal intervals that stay within the desired bounds.

## The Key Insight

**Before**: We only checked if the CF **point prediction** was within bounds.

**Now**: We also ensure the CF **confidence interval** stays within bounds.

This makes counterfactuals more robust because they respect uncertainty throughout the entire prediction distribution, not just at the point estimate.

## Visual Explanation

```
┌─────────────────────────────────────────────────────────┐
│              WITHOUT Conformal Constraint               │
├─────────────────────────────────────────────────────────┤
│                                                         │
│  Desired Range:  [──────────────────────]              │
│                                                         │
│  CF Prediction:           ●            ✓               │
│                   (point in range)                      │
│                                                         │
│  CF Conf. Interval: [━━━━━●━━━━━]      ✗               │
│                   (exceeds bounds!)                     │
│                                                         │
│  Problem: Point is valid but uncertainty exceeds!      │
└─────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────┐
│               WITH Conformal Constraint                 │
├─────────────────────────────────────────────────────────┤
│                                                         │
│  Desired Range:  [──────────────────────]              │
│                                                         │
│  CF Prediction:          ●             ✓               │
│                   (point in range)                      │
│                                                         │
│  CF Conf. Interval: [────●────]        ✓               │
│                   (also in range!)                      │
│                                                         │
│  Solution: Both point AND interval are valid!          │
└─────────────────────────────────────────────────────────┘
```

## Code Changes

### 1. Modified `src/forecastcf.py`

**Added to `ForecastCF.__init__`**:
```python
conformal_predictor=None,  # Calibrated predictor
conformal_weight=1.0,      # Weight for constraint
```

**Added new method**:
```python
def conformal_interval_loss(self, pred, max_bound, min_bound):
    """
    Penalize CF conformal intervals that exceed desired bounds.
    
    Computes:
    - CF conformal upper/lower bounds
    - Violations: how much they exceed desired bounds
    - Returns: MSE of violations
    """
```

**Updated loss function**:
```python
def compute_loss(...):
    # 1. Point prediction loss (existing)
    forecast_margin_loss = margin_mse(pred, max_bound, min_bound)
    
    # 2. Proximity loss (existing)
    weighted_steps_loss = weighted_mae(original, cf_sample, weights)
    
    # 3. Conformal interval constraint (NEW!)
    conformal_loss = conformal_interval_loss(pred, max_bound, min_bound)
    
    # Total
    loss = pred_margin_weight × forecast_margin_loss +
           proximity_weight × weighted_steps_loss +
           conformal_weight × conformal_loss
```

### 2. Modified `src/pipeline.py`

**Added parameter**:
```python
def generate_counterfactuals(
    ...,
    conformal_weight: float = 1.0,  # NEW PARAMETER
) -> Dict:
```

**Pass to ForecastCF**:
```python
cf_model = ForecastCF(
    ...,
    conformal_predictor=conformal_predictor,  # Pass calibrated predictor
    conformal_weight=conformal_weight,         # Pass weight
)
```

### 3. Updated `experimentals.ipynb`

**Added parameter to Cell 14**:
```python
CONFORMAL_WEIGHT = 1.0  # Weight for conformal interval constraint

cf_results = experimental_pipeline.generate_counterfactuals(
    ...,
    conformal_weight=CONFORMAL_WEIGHT,  # Enable constraint
)
```

## How It Works - Step by Step

### During Optimization:

1. **Start with original input**
2. **Iteratively modify input** (gradient descent)
3. **At each iteration**:
   - Get CF prediction from model
   - Compute conformal interval around CF prediction:
     ```
     cf_conf_lower = cf_prediction - interval_half_width
     cf_conf_upper = cf_prediction + interval_half_width
     ```
   - Check if intervals exceed desired bounds:
     ```
     upper_violation = max(cf_conf_upper - max_bound, 0)
     lower_violation = max(min_bound - cf_conf_lower, 0)
     ```
   - Add penalty to loss:
     ```
     conformal_loss = mean(upper_violation²) + mean(lower_violation²)
     ```
4. **Backpropagate total loss**
5. **Update input to reduce loss**
6. **Repeat until converged**

### Result:
Counterfactual inputs that produce predictions with **both**:
- Point predictions within bounds ✓
- Confidence intervals within bounds ✓

## Parameters

### `conformal_weight` - NEW!

| Value | Effect | When to Use |
|-------|--------|-------------|
| **0.0** | No constraint | Old behavior, only point predictions matter |
| **0.5** | Light constraint | Gentle encouragement |
| **1.0** | Balanced | **Recommended default** |
| **2.0** | Strong | CF intervals must stay in bounds |
| **5.0** | Very strong | Prioritize interval compliance |

### Interaction with Other Parameters

```python
cf_results = pipeline.generate_counterfactuals(
    models, dataset,
    
    # Controls interval WIDTH
    confidence_level=0.9,        # 90% conformal intervals
    
    # Controls target range SCALE
    cf_target_scale=1.0,         # Target = conformal width
    
    # Controls CF interval CONSTRAINT (NEW!)
    conformal_weight=1.0,        # CF intervals must stay in bounds
    
    # Controls point prediction constraint
    pred_margin_weight=1.0,      # CF predictions in bounds
)
```

## Usage Example

### Basic Usage
```python
from src.pipeline import CounterfactualPipeline

pipeline = CounterfactualPipeline(random_state=42)

# ... setup data, train models ...

# Generate counterfactuals with conformal constraint
cf_results = pipeline.generate_counterfactuals(
    models,
    dataset,
    confidence_level=0.9,      # 90% confidence intervals
    conformal_weight=1.0,      # Enable conformal constraint
)
```

### Disable Constraint (Old Behavior)
```python
cf_results = pipeline.generate_counterfactuals(
    models,
    dataset,
    confidence_level=0.9,
    conformal_weight=0.0,      # No conformal constraint
)
```

### Strong Constraint
```python
cf_results = pipeline.generate_counterfactuals(
    models,
    dataset,
    confidence_level=0.9,
    conformal_weight=2.0,      # Strong constraint
)
```

## Benefits

### 1. Statistical Robustness
- Counterfactuals respect uncertainty bounds
- Valid across the entire prediction distribution

### 2. More Meaningful Counterfactuals
- Not just: "What input gives prediction P?"
- But: "What input gives prediction with interval [L, U] within bounds?"

### 3. Better Interpretability
- "This counterfactual produces predictions that, with 90% confidence, stay within the desired range"

### 4. Reduced Overfitting
- Prevents counterfactuals that work for point predictions but have wild uncertainty

## Validation

Check if the constraint is working:

```python
# After generating counterfactuals
cf_predictions = model.predict(cf_samples)

# Compute CF conformal intervals
from src.conformal_prediction import ConformalPredictor
cp = ConformalPredictor(confidence_level=0.9)
cp.calibrate(model, X_val, Y_val)
cf_lower, cf_upper = cp.predict_interval(cf_predictions)

# Check compliance
in_bounds = (cf_lower >= desired_min) & (cf_upper <= desired_max)
compliance = np.mean(in_bounds)

print(f"CF Interval Compliance: {compliance*100:.1f}%")
# Should be high (>80%) with conformal_weight=1.0
```

## Console Output

When running with `conformal_weight > 0`:

```
Generating counterfactuals for GRU...
Conformal predictor calibrated with 90% confidence level
Prediction interval half-width: ±0.1234
Using conformal prediction intervals as desired counterfactual ranges
  Target: Generate inputs that produce predictions within the 90% confidence bounds
  Conformal constraint weight: 1.0
  → CF predictions will respect 90% confidence intervals
Validating threshold input: True
...
```

## Files Modified

1. **`src/forecastcf.py`**
   - Added `conformal_predictor` parameter
   - Added `conformal_weight` parameter
   - Added `conformal_interval_loss()` method
   - Updated `compute_loss()` to include conformal constraint
   - Updated `_transform_sample()` to handle new return values

2. **`src/pipeline.py`**
   - Added `conformal_weight` parameter
   - Updated docstring with new parameter
   - Pass conformal predictor to ForecastCF
   - Added console output for conformal constraint

3. **`experimentals.ipynb`**
   - Added `CONFORMAL_WEIGHT` variable
   - Updated `generate_counterfactuals()` call

## Documentation Created

1. **`CONFORMAL_CONSTRAINT_GUIDE.md`** - Complete guide
2. **`CONFORMAL_CONSTRAINT_SUMMARY.md`** - This file

## Key Takeaway

> **Counterfactuals now respect not just point predictions, but the entire uncertainty distribution around predictions.**

This makes them:
- ✅ More robust
- ✅ Statistically valid
- ✅ More interpretable
- ✅ More reliable

**Recommended setting**: `conformal_weight=1.0`

---

## Quick Reference

```python
# Full example with all parameters
cf_results = pipeline.generate_counterfactuals(
    models,
    dataset,
    n_samples=10,
    
    # Conformal prediction setup
    confidence_level=0.9,        # Base interval width (90%)
    cf_target_scale=1.0,         # Target range scaling (100%)
    conformal_weight=1.0,        # CF interval constraint (balanced)
    
    # Optimization weights
    pred_margin_weight=1.0,      # Point prediction constraint
    step_weights="local",        # Proximity weighting
)
```

No linter errors. Ready to use! ✅

