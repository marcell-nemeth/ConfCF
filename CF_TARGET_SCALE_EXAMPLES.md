# Counterfactual Target Scaling - Code Examples

## Quick Start

```python
from src.pipeline import CounterfactualPipeline

pipeline = CounterfactualPipeline(random_state=42)

# ... generate data, train models, prepare dataset ...

# Generate counterfactuals with scaled target range
cf_results = pipeline.generate_counterfactuals(
    trained_models,
    dataset,
    n_samples=10,
    confidence_level=0.9,      # 90% conformal intervals
    cf_target_scale=0.8,       # Target is 80% of conformal width
)
```

## For experimentals.ipynb

Replace Cell 14 with:

```python
N_CF_SAMPLES = 1
CONFIDENCE_LEVEL = 0.9  # 90% confidence for conformal prediction intervals
CF_TARGET_SCALE = 1.0   # Scaling factor for counterfactual target range
                        # 1.0 = same as conformal interval (default)
                        # < 1.0 = narrower (more challenging)
                        # > 1.0 = wider (easier)

cf_results = experimental_pipeline.generate_counterfactuals(
    trained_models,
    dataset,
    n_samples=N_CF_SAMPLES,
    pred_margin_weight=0.5,
    step_weights=np.ones((1, dataset.X_train.shape[1], 1)),
    confidence_level=CONFIDENCE_LEVEL,   # Enable conformal prediction intervals
    cf_target_scale=CF_TARGET_SCALE,     # Scale the target range
)

list(cf_results.keys())
```

## Add New Cells to Experiment with Scaling

### Cell: Markdown
```markdown
### 8.3 Experimenting with Target Scaling

Let's see how different `cf_target_scale` values affect counterfactual generation.
```

### Cell: Code
```python
# Test different scaling factors
scale_factors = [0.5, 0.8, 1.0, 1.2, 1.5]
scale_results = {}

model = trained_models['gru']['model']
test_sample = dataset.X_test[:5]  # Use 5 samples

for scale in scale_factors:
    print(f"\n{'='*50}")
    print(f"Testing cf_target_scale = {scale}")
    print(f"{'='*50}")
    
    cf_res = experimental_pipeline.generate_counterfactuals(
        trained_models,
        dataset,
        n_samples=5,
        confidence_level=0.9,
        cf_target_scale=scale,
        pred_margin_weight=0.5,
        step_weights=np.ones((1, dataset.X_train.shape[1], 1)),
    )
    
    # Extract metrics
    validity = cf_res['gru']['ForecastCF']['validity']
    proximity = cf_res['gru']['ForecastCF']['proximity']
    
    scale_results[scale] = {
        'validity': validity,
        'proximity': proximity,
        'scale': scale
    }
    
    print(f"  Validity: {validity:.3f}")
    print(f"  Proximity: {proximity:.3f}")
```

### Cell: Code - Visualize Results
```python
import matplotlib.pyplot as plt

# Convert to DataFrame for easy plotting
scale_df = pd.DataFrame(scale_results).T
scale_df = scale_df.reset_index().rename(columns={'index': 'scale'})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Plot validity vs scale
ax1.plot(scale_df['scale'], scale_df['validity'], 'o-', linewidth=2, markersize=8)
ax1.axhline(y=1.0, color='g', linestyle='--', alpha=0.5, label='Perfect validity')
ax1.axvline(x=1.0, color='r', linestyle='--', alpha=0.5, label='Default (scale=1.0)')
ax1.set_xlabel('CF Target Scale', fontsize=12)
ax1.set_ylabel('Validity Ratio', fontsize=12)
ax1.set_title('Validity vs Target Scale', fontsize=14, fontweight='bold')
ax1.grid(True, alpha=0.3)
ax1.legend()

# Plot proximity vs scale
ax2.plot(scale_df['scale'], scale_df['proximity'], 'o-', linewidth=2, markersize=8, color='orange')
ax2.axvline(x=1.0, color='r', linestyle='--', alpha=0.5, label='Default (scale=1.0)')
ax2.set_xlabel('CF Target Scale', fontsize=12)
ax2.set_ylabel('Proximity', fontsize=12)
ax2.set_title('Proximity vs Target Scale', fontsize=14, fontweight='bold')
ax2.grid(True, alpha=0.3)
ax2.legend()

plt.tight_layout()
plt.show()

print("\nSummary Table:")
print(scale_df.to_string(index=False))
```

### Cell: Markdown - Interpretation
```markdown
**Interpretation:**

- **Validity increases** as `cf_target_scale` increases (wider target = easier to satisfy)
- **Proximity changes** depending on how far inputs need to be modified
- **Sweet spot** is often around `cf_target_scale = 1.0` (conformal interval width)

**Guidelines:**
- If validity is too low (< 0.5): Increase `cf_target_scale` or `confidence_level`
- If validity is too high (> 0.95): Decrease `cf_target_scale` for more challenging CFs
- Balance validity and proximity for meaningful counterfactuals
```

## Advanced: Grid Search

```python
# Find optimal combination of confidence_level and cf_target_scale
import itertools

confidence_levels = [0.80, 0.90, 0.95]
scale_factors = [0.8, 1.0, 1.2]

grid_results = []

for conf, scale in itertools.product(confidence_levels, scale_factors):
    print(f"Testing: confidence={conf}, scale={scale}")
    
    cf_res = pipeline.generate_counterfactuals(
        trained_models,
        dataset,
        n_samples=10,
        confidence_level=conf,
        cf_target_scale=scale,
    )
    
    validity = cf_res['gru']['ForecastCF']['validity']
    proximity = cf_res['gru']['ForecastCF']['proximity']
    
    grid_results.append({
        'confidence_level': conf,
        'cf_target_scale': scale,
        'validity': validity,
        'proximity': proximity
    })

grid_df = pd.DataFrame(grid_results)
print("\nGrid Search Results:")
print(grid_df.sort_values('validity', ascending=False))

# Find best configuration (high validity, low proximity)
grid_df['score'] = grid_df['validity'] - 0.5 * grid_df['proximity']
best = grid_df.loc[grid_df['score'].idxmax()]
print(f"\nBest configuration:")
print(f"  confidence_level: {best['confidence_level']}")
print(f"  cf_target_scale: {best['cf_target_scale']}")
print(f"  validity: {best['validity']:.3f}")
print(f"  proximity: {best['proximity']:.3f}")
```

## Standalone Usage (Without Pipeline)

```python
from src.conformal_prediction import ConformalPredictor
from src.forecastcf import ForecastCF
import tensorflow as tf
import numpy as np

# 1. Calibrate conformal predictor
cp = ConformalPredictor(confidence_level=0.90)
cp.calibrate(model, X_val, Y_val)

# 2. Get predictions and conformal intervals
original_preds = model.predict(X_test)
conf_lower, conf_upper = cp.predict_interval(original_preds)

# 3. Scale the intervals
cf_target_scale = 0.8  # 80% of conformal width
conf_half_width = (conf_upper - original_preds)
scaled_half_width = conf_half_width * cf_target_scale

desired_lower = original_preds - scaled_half_width
desired_upper = original_preds + scaled_half_width

# 4. Generate counterfactuals
cf_model = ForecastCF(
    max_iter=100,
    optimizer=tf.keras.optimizers.legacy.Adam(learning_rate=0.001),
    pred_margin_weight=1.0,
    step_weights="local",
    random_state=42,
)
cf_model.fit(model)

desired_min_lst = [desired_lower[i] for i in range(len(X_test))]
desired_max_lst = [desired_upper[i] for i in range(len(X_test))]

cf_samples, losses, metadata = cf_model.transform(
    X_test, desired_max_lst, desired_min_lst
)

print(f"Generated {len(cf_samples)} counterfactual samples")
print(f"  Target width: {cf_target_scale*100:.0f}% of conformal interval")
```

## Visualization with Scaled Targets

```python
from src.visualization import CFVisualization

visualizer = CFVisualization()

# Get metadata
metadata = cf_results['gru']['ForecastCF']['metadata']
conf_lower = metadata['conformal_lower']
conf_upper = metadata['conformal_upper']
cf_target_scale = metadata['cf_target_scale']

# The desired bounds (scaled) are already used in the results
# They're stored in desired_max_lst and desired_min_lst

example = {
    'original': X_test[0],
    'counterfactual': cf_samples[0],
    'original_pred': original_preds[0],
    'cf_pred': cf_predictions[0],
    'upper_bound': desired_max_lst[0],  # Scaled bounds
    'lower_bound': desired_min_lst[0],  # Scaled bounds
    'conformal_upper': conf_upper[0],   # Original conformal bounds
    'conformal_lower': conf_lower[0],   # Original conformal bounds
    'conformal_confidence': 0.9,
}

# In the plot:
# - Green region: Conformal prediction interval (unchanged)
# - Red region: Desired target (scaled by cf_target_scale)
# - When scale=1.0: They overlap
# - When scale≠1.0: Red is narrower/wider than green

visualizer.plot_counterfactual_example(
    example['original'],
    example['counterfactual'],
    example['original_pred'],
    example['cf_pred'],
    example['upper_bound'],
    example['lower_bound'],
    back_horizon,
    title=f"CF with target_scale={cf_target_scale}",
    conformal_lower=example['conformal_lower'],
    conformal_upper=example['conformal_upper'],
    conformal_confidence=example['conformal_confidence']
)
```

## Tips for Notebook Usage

1. **Start with default** (`cf_target_scale=1.0`)
2. **Check validity** - if too low, increase scale
3. **Visualize results** to see red vs green regions
4. **Experiment** with different values (0.5 to 1.5 range)
5. **Document** your choice in comments

## Common Use Cases

### Use Case 1: Finding Minimal Changes
```python
# Use narrow target for challenging counterfactuals
cf_results = pipeline.generate_counterfactuals(
    models, dataset,
    confidence_level=0.90,
    cf_target_scale=0.6,  # 60% width - harder to satisfy
)
```

### Use Case 2: Exploring Diverse Solutions
```python
# Use wide target for easier, more diverse counterfactuals
cf_results = pipeline.generate_counterfactuals(
    models, dataset,
    confidence_level=0.90,
    cf_target_scale=1.4,  # 140% width - easier to satisfy
)
```

### Use Case 3: Progressive Difficulty
```python
# Start easy, make it progressively harder
for scale in [1.5, 1.2, 1.0, 0.8, 0.6]:
    cf_results = pipeline.generate_counterfactuals(
        models, dataset,
        confidence_level=0.90,
        cf_target_scale=scale,
    )
    validity = cf_results['gru']['ForecastCF']['validity']
    print(f"Scale {scale}: Validity = {validity:.2f}")
    
    if validity < 0.5:
        print(f"  → Too challenging, stopping at scale={scale}")
        break
```

---

**See also:**
- `CF_TARGET_SCALE_GUIDE.md` - Complete documentation
- `CONFORMAL_PREDICTION_GUIDE.md` - Conformal prediction basics

