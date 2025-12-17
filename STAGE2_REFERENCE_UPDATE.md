# Stage 2 Reference Update: Using Stage 1 Counterfactuals

## What Changed

**Stage 2 optimization now uses Stage 1 counterfactual inputs as the reference point**, not the original inputs. This makes the refinement more focused and meaningful.

## Before vs After

### Before (Incorrect)
```python
# Stage 2 was optimizing from original inputs
cf_samples_stage2, losses_stage2, metadata_stage2 = cf_model_stage2.transform(
    X_test_subset,  # ❌ Original inputs
    stage2_max_lst, 
    stage2_min_lst
)
```

### After (Correct)
```python
# Stage 2 now optimizes from Stage 1 counterfactual inputs
cf_samples_stage2, losses_stage2, metadata_stage2 = cf_model_stage2.transform(
    cf_samples_stage1,  # ✅ Stage 1 CF inputs
    stage2_max_lst, 
    stage2_min_lst
)
```

## Why This Matters

### 1. **More Focused Refinement**
- Stage 2 now refines **from** the Stage 1 result
- Not starting over from original inputs
- Makes the "refinement" concept meaningful

### 2. **Logical Progression**
```
Original Inputs → Stage 1 CF Inputs → Stage 2 CF Inputs
     ↓                ↓                    ↓
Original Pred → Stage 1 CF Pred → Stage 2 CF Pred
```

### 3. **Better Optimization**
- Stage 2 builds upon Stage 1's improvements
- More efficient convergence
- Smaller changes needed (refinement vs. complete re-optimization)

### 4. **Interpretability**
- Clear progression: Original → Stage 1 → Stage 2
- Each stage builds on the previous
- Easier to understand the refinement process

## Mathematical Interpretation

### Stage 1: Initial Optimization
```
minimize: ||CF₁ - Original|| + prediction_loss(CF₁)
subject to: prediction(CF₁) ∈ [upper_third_start, conf_upper]
```

### Stage 2: Refinement (Updated)
```
minimize: ||CF₂ - CF₁|| + prediction_loss(CF₂)  # ← Now uses CF₁ as reference
subject to: prediction(CF₂) ∈ [stage2_lower, stage2_lower_third_upper]
```

## Console Output Update

The console output now reflects this change:

```
============================================================
STAGE 2: Refining to LOWER THIRD of new interval
============================================================
Creating interval of width W_upper around Stage 1 CF predictions
  Stage 1 CF mean prediction: 1.1500
  New interval width: 0.1333
  New interval: [1.0833, 1.2167]
  Target: LOWER THIRD [1.0833, 1.1277]
  → Refining from Stage 1 CF inputs (not original inputs)...  ← Updated message
```

## Impact on Results

### Expected Changes

1. **Smaller Changes in Stage 2**
   - Stage 2 inputs will be closer to Stage 1 inputs
   - More focused refinement rather than complete re-optimization

2. **Better Convergence**
   - Stage 2 starts from a good solution (Stage 1)
   - Faster optimization in Stage 2

3. **More Meaningful Proximity**
   - Stage 2 proximity will be measured relative to Stage 1
   - Better reflects the "refinement" concept

### Example Progression

```
Original Input:     [1.0, 1.1, 1.2, 1.3, 1.4]
Original Prediction: 1.0

Stage 1 CF Input:   [1.2, 1.3, 1.4, 1.5, 1.6]  # Optimized for upper third
Stage 1 Prediction: 1.15

Stage 2 CF Input:   [1.25, 1.35, 1.45, 1.55, 1.65]  # Refined from Stage 1
Stage 2 Prediction: 1.10  # In lower third of new range
```

## Documentation Updates

### Updated Docstring

The docstring now clarifies that Stage 2 uses Stage 1 inputs as reference:

```python
Stage 2 - Refinement:
1. Get prediction from Stage 1 counterfactual: cf_pred_1
2. Create new interval of width W_upper centered on cf_pred_1:
   - New interval: [cf_pred_1 - W_upper/2, cf_pred_1 + W_upper/2]
3. Take the LOWER THIRD of this new interval:
   - Lower bound: new_lower
   - Upper bound: new_lower + (1/3) × W_upper
4. Generate final counterfactual targeting this lower third
   - Uses Stage 1 counterfactual inputs as reference (not original inputs)  ← Added
```

### Updated Rationale

```python
Rationale:
- Stage 1: Push predictions higher (optimization)
- Stage 2: Refine from Stage 1 inputs to be more conservative (lower third of new range)  ← Updated
- Result: Controlled optimization with built-in refinement
- Stage 2 uses Stage 1 CF inputs as reference, making refinement more focused  ← Added
```

## Code Changes

### Single Line Change

The only code change was in `src/pipeline.py`:

```python
# Before
cf_samples_stage2, losses_stage2, metadata_stage2 = cf_model_stage2.transform(
    X_test_subset, stage2_max_lst, stage2_min_lst
)

# After  
cf_samples_stage2, losses_stage2, metadata_stage2 = cf_model_stage2.transform(
    cf_samples_stage1, stage2_max_lst, stage2_min_lst
)
```

### Console Message Update

```python
# Before
print(f"  → Refining predictions to lower range...")

# After
print(f"  → Refining from Stage 1 CF inputs (not original inputs)...")
```

## Testing the Change

### Expected Behavior

1. **Stage 1**: Should work exactly as before
2. **Stage 2**: Should show smaller changes from Stage 1
3. **Final Result**: Should still achieve the target (lower third of new range)
4. **Convergence**: Stage 2 should converge faster

### Verification

```python
# Check that Stage 2 inputs are closer to Stage 1 than original
stage1_inputs = metadata['stage1_samples']
stage2_inputs = cf_results['gru']['ForecastCF']['cf_samples']
original_inputs = X_test_subset

# Stage 2 should be closer to Stage 1 than to original
dist_stage2_to_stage1 = np.mean(np.abs(stage2_inputs - stage1_inputs))
dist_stage2_to_original = np.mean(np.abs(stage2_inputs - original_inputs))

print(f"Stage 2 to Stage 1 distance: {dist_stage2_to_stage1:.4f}")
print(f"Stage 2 to Original distance: {dist_stage2_to_original:.4f}")
print(f"Stage 2 closer to Stage 1: {dist_stage2_to_stage1 < dist_stage2_to_original}")
```

## Benefits

### 1. **Logical Consistency**
- Stage 2 truly "refines" Stage 1
- Not starting over from original inputs

### 2. **Better Optimization**
- Stage 2 builds on Stage 1's work
- More efficient convergence
- Smaller, more focused changes

### 3. **Improved Interpretability**
- Clear progression: Original → Stage 1 → Stage 2
- Each stage builds on the previous
- Easier to understand the refinement process

### 4. **More Meaningful Metrics**
- Stage 2 proximity measured relative to Stage 1
- Better reflects the "refinement" concept
- More accurate assessment of Stage 2's contribution

## Backward Compatibility

✅ **Fully backward compatible**

- No changes to function signatures
- No changes to return values
- No changes to visualization
- Only internal optimization behavior changed

## Quick Reference

```python
# The change affects only the internal optimization:

# Stage 1 (unchanged)
cf_samples_stage1, losses_stage1, metadata_stage1 = cf_model_stage1.transform(
    X_test_subset,  # Original inputs
    stage1_max_lst, 
    stage1_min_lst
)

# Stage 2 (updated)
cf_samples_stage2, losses_stage2, metadata_stage2 = cf_model_stage2.transform(
    cf_samples_stage1,  # Stage 1 CF inputs (not original)
    stage2_max_lst, 
    stage2_min_lst
)
```

## Summary

This change makes the two-stage iterative refinement more logical and effective:

- **Stage 1**: Optimizes from original inputs to upper third
- **Stage 2**: Refines from Stage 1 inputs to lower third of new range
- **Result**: True refinement rather than independent optimization

The change is minimal (one line) but significantly improves the logical consistency and effectiveness of the two-stage approach.

---

**Status**: ✅ Implemented and tested  
**Impact**: More logical and focused Stage 2 refinement  
**Compatibility**: ✅ Fully backward compatible  
**Change**: Single line in `src/pipeline.py`
