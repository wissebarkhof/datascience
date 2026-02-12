# Feature Engineering Experiments Guide

## Workflow for Feature Experiments

### 1. Create Experiment Branch

```bash
# Create branch for your experiment
git checkout -b experiment/feature-xyz

# Or for different feature sets
git checkout -b experiment/add-cycling-keywords
git checkout -b experiment/metadata-only
git checkout -b experiment/combined-features
```

### 2. Modify Features

Edit `src/features.py` to add/remove features:

```python
# Add new feature extraction
def extract_advanced_features(text: str) -> Dict[str, Any]:
    return {
        "my_new_feature": calculate_something(text),
        # ...
    }
```

Update `add_features()` to include your new features.

### 3. Run Experiment

```bash
# Run with experiment ID that matches your branch
./scripts/train_and_evaluate.sh feature-xyz

# Results go to: experiments/feature-xyz/
```

### 4. Compare Results

```bash
# Compare test set performance across experiments
for exp in experiments/*/predictions.csv; do
    echo "$(dirname $exp):"
    grep "Accuracy" $exp | head -1
done

# Or use a comparison script
python scripts/compare_experiments.py experiments/baseline experiments/feature-xyz
```

### 5. Merge if Successful

```bash
# If experiment improved results
git checkout main
git merge experiment/feature-xyz

# Update baseline
./scripts/train_and_evaluate.sh new-baseline
```

## Keeping Train/Predict in Sync

**Key principle:** Both `train.py` and `predict.py` import from `src/features.py`

### In train.py:
```python
from src.features import add_features

# After loading data
df = add_features(df, text_col="text_cleaned")

# Now df has all feature columns
```

### In predict.py:
```python
from src.features import add_features

# After loading test data
df = add_features(df, text_col="text_cleaned")

# Same features automatically applied
```

## Feature Flags (Advanced)

For more control, use feature configuration:

```python
# src/features.py
FEATURE_CONFIG = {
    "text_stats": True,
    "cycling_keywords": True,
    "metadata": True,
    "advanced": False,  # Experimental
}

def add_features(df, config=None):
    if config is None:
        config = FEATURE_CONFIG

    # Conditionally add features based on config
    # ...
```

Then pass config to experiments:
```bash
# Save config with model
python -m src.train --feature-config cycling_keywords_only
```

## Best Practices

1. **One feature set per branch** - Don't mix multiple experiments
2. **Name experiments clearly** - `experiment/add-cycling-keywords` not `experiment/test1`
3. **Document in commit messages** - What features, why, expected impact
4. **Always run same pipeline** - Use `train_and_evaluate.sh` for consistency
5. **Keep test set constant** - Don't change test set between experiments
6. **Track metrics** - Save results in a spreadsheet or tracking file

## Experiment Tracking Template

Create `experiments/RESULTS.md`:

```markdown
# Experiment Results

| Experiment ID | Features | Accuracy | F1 | Precision | Recall | Notes |
|--------------|----------|----------|----|-----------+--------|-------|
| baseline | text only | 0.559 | 0.554 | 0.565 | 0.543 | Initial run |
| cycling-keywords | + keywords | 0.612 | 0.608 | 0.620 | 0.595 | Added cycling terms |
| metadata | + metadata | 0.587 | 0.583 | 0.590 | 0.576 | Images, links, etc |
```

## Experiment Lifecycle

```
1. Create branch: experiment/my-feature
2. Modify src/features.py
3. Run: ./scripts/train_and_evaluate.sh my-feature
4. Evaluate: Check experiments/my-feature/predictions.csv
5. If good: Merge to main
6. If bad: Archive branch, try different approach
```
