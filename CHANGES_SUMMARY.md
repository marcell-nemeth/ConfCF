# Summary of Changes: Conformal-Based Counterfactual Generation

## 🎯 Main Change

**The desired range for counterfactual generation is now automatically set to match the conformal prediction intervals around the original predictions.**

## Before vs After

### Before:
```
Original Prediction: [x₁, x₂, x₃, ...]
↓
Generate Bounds: Using center, shift, change_percent → [desired_min, desired_max]
↓
Generate Counterfactuals: Find inputs that produce predictions in [desired_min, desired_max]
↓
Separately: Compute conformal intervals for uncertainty visualization
```

### After:
```
Original Prediction: [x₁, x₂, x₃, ...]
↓
Calibrate Conformal Predictor: Using validation set
↓
Compute Conformal Intervals: [conf_lower, conf_upper] with confidence_level
↓
Use as CF Target: desired_min = conf_lower, desired_max = conf_upper
↓
Generate Counterfactuals: Find inputs that produce predictions within conformal bounds
```

## 📊 Visual Representation

```
Old Approach:
═══════════════════════════════════════════════════════════════
Original Input     →  Model  →  Original Prediction
                                      ↓
                              (Custom desired bounds)
                                      ↓
Counterfactual Input  →  Model  →  CF Prediction (in bounds)
═══════════════════════════════════════════════════════════════

New Approach:
═══════════════════════════════════════════════════════════════
Original Input  →  Model  →  Original Prediction
                                    ↓
                        Conformal Predictor (calibrated)
                                    ↓
                          [Conformal Intervals]
                                    ↓
                          (= Desired bounds)
                                    ↓
CF Input  →  Model  →  CF Prediction (within conformal bounds)
═══════════════════════════════════════════════════════════════
```

## 🔑 Key Points

1. **Single Parameter Control**: `confidence_level` now controls:
   - Width of conformal prediction intervals
   - Target range for counterfactual generation

2. **Statistically Grounded**: Counterfactuals target predictions within statistically valid uncertainty bounds

3. **Simplified API**: No need for `desired_change`, `center`, `poly_order`, etc.

4. **Visual Overlap**: Red (desired range) and green (conformal interval) regions overlap in plots

## 📝 Code Example

```python
from src.pipeline import CounterfactualPipeline

pipeline = CounterfactualPipeline(random_state=42)

# ... generate data, train models ...

# Generate counterfactuals with conformal-based targets
cf_results = pipeline.generate_counterfactuals(
    models,
    dataset,
    n_samples=10,
    confidence_level=0.90  # ← Controls both intervals AND CF targets
)

# That's it! The conformal intervals are automatically:
# 1. Computed around original predictions
# 2. Used as the desired range for counterfactual generation
```

## 🎨 What You'll See

In visualizations:
- **Green shaded region**: Conformal prediction interval (uncertainty)
- **Red shaded region**: Desired range for counterfactuals
- **These overlap**: Because they're the same bounds!

## 💡 Interpretation

### Old Question:
> "What inputs would produce a 20% change in predictions?"

### New Question:
> "What inputs would produce predictions within the model's 90% confidence bounds?"

The new approach is more meaningful and statistically principled.

## 🔧 Adjusting Behavior

```python
# Tighter counterfactuals (narrower target)
confidence_level=0.80  # 80% confidence bounds

# Balanced (default)
confidence_level=0.90  # 90% confidence bounds

# Relaxed counterfactuals (wider target)
confidence_level=0.95  # 95% confidence bounds

# Very relaxed
confidence_level=0.99  # 99% confidence bounds
```

## 📚 Documentation

See:
- `CONFORMAL_PREDICTION_GUIDE.md` - Complete guide
- `CONFORMAL_COUNTERFACTUAL_UPDATE.md` - Detailed explanation of the change
- `conformal_example.md` - Usage examples

## ✅ Benefits

1. **Principled**: Based on statistical theory (conformal prediction)
2. **Automatic**: No manual tuning of bound parameters
3. **Interpretable**: Clear meaning ("within confidence bounds")
4. **Uncertainty-aware**: Respects model's natural uncertainty
5. **Simpler**: One parameter (`confidence_level`) controls everything

## 🚀 Migration

If you were using the pipeline before:

**No breaking changes!** The old parameters are still accepted but ignored.

Just replace:
```python
# Old
cf_results = pipeline.generate_counterfactuals(
    models, dataset,
    desired_change=0.2,      # ← Ignored now
    center="median",         # ← Ignored now
    poly_order=1,           # ← Ignored now
    fraction_std=0.5        # ← Ignored now
)
```

With:
```python
# New
cf_results = pipeline.generate_counterfactuals(
    models, dataset,
    confidence_level=0.90   # ← Controls target bounds
)
```

## 🎓 Theory

This implements the idea:
> **"A counterfactual should produce predictions within the original model's uncertainty bounds"**

This is more principled than arbitrary percentage changes because:
- It respects the model's epistemic uncertainty
- It has statistical validity (coverage guarantees)
- It's interpretable (confidence intervals are well-understood)
- It's automatic (no hyperparameter tuning needed)

---

**Status**: ✅ Implemented and documented
**Files Modified**: `src/pipeline.py`
**New Files**: `src/conformal_prediction.py`, documentation files
**Breaking Changes**: None (backward compatible)

