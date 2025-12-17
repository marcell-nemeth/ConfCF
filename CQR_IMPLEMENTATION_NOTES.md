# CQR Implementation Notes

## Problem: Conformal Interval Width is Constant

The fundamental issue we discovered is that **conformal interval width is constant** for a given conformal predictor. The conformal predictor simply adds/subtracts a fixed quantile value to predictions:

```
width = upper - lower = (pred + quantile) - (pred - quantile) = 2 * quantile
```

This means the width doesn't change based on the input `x` or predictions - it's a global constant determined during calibration.

## True CQR Approach (From the Image)

The true CQR approach requires:

1. **Train differentiable quantile regressors**: `Q_L(x)` and `Q_U(x)` that predict lower and upper quantiles
2. **Conformalize with scalar correction**: Add a single scalar `k` on validation
3. **Width depends on x**: `W(x) = Q_U(x) - Q_L(x) + 2k`
4. **Loss function**: `L_width = max{0, W(x_cf) - ρ * W(x_orig)}`

This approach requires training **new quantile regression models**, which is a significant architectural change.

## Our Practical Implementation

Since we don't have quantile regressors, we use a **proxy-based approach**:

### Key Insight
While the conformal width is constant, we can use **prediction characteristics** as a proxy for what the width *would be* if we recalibrated the conformal predictor on the current predictions.

### Implementation

```python
# 1. Calculate actual conformal width (constant)
actual_conformal_width = 2 * conformal_predictor.quantile_

# 2. Calculate prediction variance as proxy for "effective" width
pred_variance = np.var(predictions)
pred_magnitude = np.mean(np.abs(predictions))

# 3. Scale variance to match conformal width scale
variance_scale = actual_conformal_width / (pred_variance + pred_magnitude + 1e-6)
proxy_width = (pred_variance + 0.1 * pred_magnitude) * variance_scale

# 4. Use proxy width in CQR loss
cqr_loss = max(0, proxy_width - target_width)
```

### Rationale

1. **Prediction Variance**: Lower variance predictions indicate more "confident" predictions
2. **Prediction Magnitude**: Smaller magnitude predictions tend to be more stable
3. **Scaling**: We scale the variance to match the conformal width scale
4. **Differentiability**: This entire calculation can be done in TensorFlow, maintaining gradient flow

### Loss Function Components

```python
loss = (
    0.1 * change_enforcement_loss +           # Ensure input changes
    10.0 * conformal_weight * width_reduction_loss +  # CQR loss (HIGHEST WEIGHT)
    5.0 * bound_constraint_loss +             # Steer predictions into target range
    0.5 * directional_loss                    # Guide changes in right direction
)
```

Where `width_reduction_loss` includes:
```python
# CQR component (using proxy width)
cqr_loss = max(0, proxy_width - target_width)

# Differentiable variance component for gradient flow
variance_loss = 0.1 * (variance_proxy - target_width)²

# Combined
width_reduction_loss = cqr_loss + variance_loss
```

## Expected Behavior

1. **Iteration 1**: 
   - Proxy width ≈ original width (high variance)
   - CQR loss > 0
   - Gradients flow → input changes

2. **Iteration N**:
   - Proxy width decreases (lower variance)
   - CQR loss decreases
   - Predictions become more stable

3. **Convergence**:
   - Proxy width ≤ target width
   - CQR loss = 0
   - Optimization stops

## Limitations

1. **Proxy-based**: We're using variance as a proxy, not true conformal width
2. **Heuristic Scaling**: The scaling factor is heuristic
3. **Not True CQR**: True CQR requires quantile regressors

## Future Improvements

To implement true CQR:

1. **Train quantile regressors**: Modify model architecture to predict quantiles
2. **Use pinball loss**: Train with quantile loss functions
3. **Conformalize**: Add scalar correction on validation set
4. **Direct width optimization**: Use `W(x) = Q_U(x) - Q_L(x) + 2k` directly

This would require significant changes to:
- Model architecture (`forecasting_models.py`)
- Training procedure (`pipeline.py`)
- Loss functions (`forecastcf.py`)

## Current Status

✅ **Implemented**: Proxy-based CQR approach with gradient flow
✅ **Working**: Width reduction through variance minimization
✅ **Differentiable**: Full gradient flow maintained
⚠️ **Limitation**: Uses proxy width, not true conformal width

The current implementation provides a practical solution that achieves width reduction through variance minimization, which is a reasonable proxy for conformal width reduction in the absence of quantile regressors.

