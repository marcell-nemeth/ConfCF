# Conformal Interval Width Reduction Approach

## Overview

This document summarizes the reformatting of the codebase to remove the two-stage approach and implement a new conformal interval width reduction approach for counterfactual forecasting.

## Changes Made

### 1. Pipeline Modifications (`src/pipeline.py`)

#### Removed Two-Stage Approach
- **Before**: Two-stage iterative refinement approach
  - Stage 1: Target upper third of conformal intervals
  - Stage 2: Refine to lower third of new interval around Stage 1 predictions
- **After**: Single-stage conformal interval width reduction approach

#### New Logic Implementation
1. **Original Analysis**: Calculate conformal prediction intervals for original time series predictions and measure their width
2. **Target Setting**: Set target width as a fraction of original width (e.g., 80% = 20% reduction)
3. **Counterfactual Generation**: Optimize time series to produce predictions with conformal intervals of reduced width
4. **Validation**: Verify that CF predictions have conformal intervals with reduced width

#### Key Parameters
- `width_reduction_target`: Target width reduction factor (default: 0.8 = 20% reduction)
- `conformal_weight`: Weight for conformal interval width reduction in loss function
- Removed: `iterative`, `cf_target_scale` (no longer needed)

### 2. Loss Function Updates (`src/forecastcf.py`)

#### New Loss Function: `conformal_interval_width_loss`
- **Purpose**: Encourages counterfactual predictions to have conformal intervals with reduced width
- **Logic**: Penalizes conformal intervals that exceed the target reduced-width bounds
- **Implementation**: 
  - Computes conformal bounds around predictions
  - Calculates violations when intervals exceed target bounds
  - Returns MSE of violations

#### Updated `compute_loss` Method
- **Component 1**: Forecast margin loss (predictions within bounds)
- **Component 2**: Proximity loss (minimize distance from original)
- **Component 3**: Conformal interval width reduction loss (NEW)

### 3. Metadata and Visualization Updates

#### New Metadata Fields
- `original_interval_width`: Width of original conformal intervals
- `target_interval_width`: Target width for counterfactual intervals
- `cf_interval_width`: Actual width of counterfactual conformal intervals
- `width_reduction_achieved`: Percentage reduction achieved
- `cf_conformal_lower/upper`: Conformal bounds for counterfactual predictions

#### Visualization Enhancements
- Updated to display width reduction metrics
- Shows original vs. counterfactual interval widths
- Displays achieved width reduction percentage

## Algorithm Flow

```
1. Train forecasting model on training data
2. Calibrate conformal predictor on validation data
3. For each test sample:
   a. Get original prediction and conformal interval
   b. Calculate original interval width: W_original
   c. Set target width: W_target = W_original × width_reduction_target
   d. Create target bounds around original prediction with W_target width
   e. Optimize counterfactual time series using loss function:
      - Prediction accuracy (proximity to original)
      - Interval width reduction constraint
      - Other counterfactual optimization terms
   f. Validate that CF conformal intervals have reduced width
4. Evaluate and visualize results
```

## Key Benefits

1. **Focused Objective**: Directly targets uncertainty reduction rather than prediction range manipulation
2. **Simplified Approach**: Single-stage optimization instead of complex two-stage refinement
3. **Interpretable Results**: Clear metrics on width reduction achieved
4. **Flexible Control**: Adjustable width reduction targets
5. **Robust Optimization**: Maintains other counterfactual quality metrics (proximity, validity)

## Usage Example

```python
# Initialize pipeline
pipeline = CounterfactualPipeline(random_state=42)

# Generate data and train models
df, labels = pipeline.generate_synthetic_data(n_series=200, length=80)
dataset = pipeline.prepare_data(df, back_horizon=20, horizon=5)
models = pipeline.train_models(dataset, model_names=["gru", "nbeats"])

# Generate counterfactuals with 20% width reduction
cf_results = pipeline.generate_counterfactuals(
    models, 
    dataset, 
    width_reduction_target=0.8,  # 20% reduction
    conformal_weight=1.0,        # Weight for width reduction constraint
    confidence_level=0.9,        # 90% confidence intervals
    n_samples=50
)

# Visualize results
pipeline.visualize_results(cf_results, models)
```

## Testing

A test script `test_width_reduction.py` has been created to verify the implementation works correctly with different width reduction targets.

## Files Modified

1. `src/pipeline.py` - Main pipeline logic
2. `src/forecastcf.py` - Loss function implementation
3. `test_width_reduction.py` - Test script (new)
4. `WIDTH_REDUCTION_APPROACH_SUMMARY.md` - This documentation (new)

## Future Enhancements

1. **Adaptive Weighting**: Dynamic adjustment of conformal_weight based on optimization progress
2. **Multi-Objective Optimization**: Pareto optimization of width reduction vs. other metrics
3. **Confidence Level Adaptation**: Different confidence levels for original vs. counterfactual intervals
4. **Batch Processing**: Efficient processing of multiple width reduction targets
