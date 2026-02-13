# Claude Instructions for Radial Post Classification

This file contains durable instructions for working on this project.

## Project Context

This is a **binary classification system** for identifying professional cycling content in Bluesky social media posts. The project uses DistilBERT transformers with optional engineered features.

**Key fact**: Near-perfect performance (F1 ~1.0) already achieved. Focus is on experimentation, feature engineering, and understanding edge cases.

## Code Style & Standards

### Python Formatting
- **Always use Black** with line length 100, target Python 3.12
- **Use isort** with Black profile for imports
- Format before committing: `black src/ labeler/ scripts/`
- Do NOT format the `experiments/` directory

### Code Organization
- Keep functions under 50 lines when possible
- Use type hints for function signatures
- Docstrings for public functions only (not obvious helpers)
- Prefer clarity over cleverness

## Naming Conventions

### Label Columns
- **In labeler/scripts**: Use `current_label` (database column)
- **In notebooks**: Use `is_cycling` (historical)
- **When in doubt**: Use `current_label` for new code

### Text Columns
- Primary: `text`
- Always merge with: `embed_description`, `embed_title`, `embed_url`
- After cleaning: `text_cleaned`

### Experiment IDs
- Format: `descriptive-name` (lowercase with hyphens)
- Examples: `baseline-balanced`, `feature-cycling-keywords`, `test-run-01`
- **Never**: `experiment1`, `test`, `tmp`

## Workflow Patterns

### Feature Engineering
1. **Modify `src/features.py`** for new features
2. Features automatically sync between train.py and predict.py via `add_features()`
3. Test in notebook first: `notebooks/Feature Engineeering.ipynb`
4. **Do NOT** duplicate feature extraction logic

### Running Experiments
**Always use the pipeline script**:
```bash
./scripts/train_and_evaluate.sh experiment-name [OPTIONS]
```

**Never run manually** unless debugging. The script ensures:
- Consistent data exports
- Proper directory structure
- Complete evaluation pipeline

### Branch-Based Experimentation
1. Create branch: `git checkout -b experiment/feature-name`
2. Modify features or model
3. Run experiment: `./scripts/train_and_evaluate.sh feature-name`
4. Compare results
5. Merge to main if improved, otherwise archive branch

## Architecture Rules

### Model Selection
- **Default**: `distilbert-base-uncased` (faster, good enough)
- **Only change** if you have a specific reason
- Max sequence length: **128 tokens** (short posts, this is sufficient)

### Feature Integration
- Use `--use-features` flag to enable engineered features
- Model auto-detects during prediction (no manual config needed)
- Features defined in `src/features.py` only (single source of truth)

### Device Handling
- Auto-detect: MPS (Apple Silicon) → CUDA → CPU
- **Never hardcode** device selection
- Trust the auto-detection in train.py and predict.py

## Data Pipeline

### Text Preprocessing
- **Always** use `src.preprocessing.clean_text()`
- Extracts URL tokens (don't just remove URLs)
- Handles NaN gracefully
- **Do NOT** create custom cleaning functions

### Train/Val/Test Split
- 80% train / 10% val / 10% test
- **Always stratify** on label column
- Use seed=42 for reproducibility
- Validation set used for early stopping

### Class Balancing
- Use `--balance` flag when training
- Downsamples majority class to 50/50
- **Only use** when exploring, not for production models

## Experiment Tracking

### After Each Experiment
1. Record results in experiment comparison spreadsheet (if exists)
2. Document findings in commit message
3. Note in `.claude/MEMORY.md` if it's a significant finding

### What to Track
- Accuracy, Precision, Recall, F1 (all 4)
- Confusion matrix (FP and FN counts)
- Training time and resource usage
- Any notable error patterns

## File Management

### What Gets Committed
- ✅ Source code (`src/`, `labeler/`, `scripts/`)
- ✅ Notebooks (but clean outputs first)
- ✅ Documentation (`docs/`, `CLAUDE.md`, `.claude/MEMORY.md`)
- ✅ Configuration (`pyproject.toml`)

### What Stays Local (gitignored)
- ❌ `experiments/` directory
- ❌ Large CSVs in `data/` (except small samples)
- ❌ `labeler.db` database file
- ❌ Model checkpoints and weights

## Memory Maintenance

### Update `.claude/MEMORY.md` When:
- Adding new features to `src/features.py`
- Changing model architecture
- Creating new scripts or workflows
- Discovering important patterns or gotchas
- Significant experimental findings

### Update Process:
1. Edit `.claude/MEMORY.md` with changes
2. Add changelog entry with date
3. Commit with descriptive message
4. I'll sync to global memory automatically

## Communication Preferences

### When Proposing Changes
- Show before/after code diffs for clarity
- Explain the "why" not just the "what"
- Reference specific file paths with line numbers (`src/train.py:145`)

### For Experiments
- Summarize config before running
- Report results in table format
- Highlight any surprises or unexpected behaviors

### Error Handling
- Show full traceback when debugging
- Don't silently catch exceptions
- Log warnings for data quality issues

## Testing Philosophy

### Before Committing
- Run formatter: `black src/ labeler/ scripts/`
- Verify imports: `python -m src.train --help` (should not error)
- Check no syntax errors: `python -m py_compile src/*.py`

### Before Merging Features
- Train at least one full experiment
- Compare against baseline performance
- Check predictions.csv for sanity

## Python Environment

The project uses a shared venv at `/Users/wisse/dev/datascience/venv/`.

**Always invoke Python via the venv**:
```bash
/Users/wisse/dev/datascience/venv/bin/python scripts/compare_experiments.py ...
```

**Compare all experiments**:
```bash
/Users/wisse/dev/datascience/venv/bin/python scripts/compare_experiments.py experiments/*/
```

## Dependencies

### Adding New Libraries
1. Check if really needed (prefer stdlib when possible)
2. Add to project requirements (if they exist)
3. Document why it's needed in commit message
4. Verify compatible with Python 3.12

### Current Stack (Do Not Change Without Reason)
- transformers + torch (model training)
- pandas + scikit-learn (data processing)
- FastAPI + HTMX (labeling tool)
- Black + isort (formatting)

## Important Gotchas

### The Label Column Issue
⚠️ **Label columns differ across the codebase**
- Labeler exports: `current_label`
- Old notebooks: `is_cycling`
- Always check which one your data uses!

### Feature Sync
✅ **Good**: Modify `src/features.py`, both train and predict use it
❌ **Bad**: Duplicate feature extraction in notebooks or scripts

### Model Loading
- Models with features need `TransformerWithFeatures.from_pretrained()`
- predict.py tries this first, falls back to standard model
- **Trust the auto-detection**, don't force it

### Device Selection
- MPS (Apple Silicon) works but can be temperamental
- If training freezes, try `--no-mps` flag (if added)
- CUDA always preferred over MPS if available

## Questions?

If you're unsure about:
- Architecture decisions → Check `.claude/MEMORY.md`
- Experiment setup → Use `./scripts/train_and_evaluate.sh --help`
- Feature implementation → Read `src/features.py` (only 110 lines)
- Data pipeline → See `docs/feature-experiments.md`

---

**Last updated**: 2026-02-12
**Project status**: Active experimentation phase
