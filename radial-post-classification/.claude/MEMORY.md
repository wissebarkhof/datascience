# Radial Post Classification Project Memory

> **Note**: This file contains project context that persists across Claude conversations.
> It should be updated whenever significant features are added or architecture changes.

## Project Overview
Binary classification system for identifying "professional cycling" content in Bluesky social media posts.

**Goal**: Train models to classify posts as cycling-related (1) or not (0)
**Dataset**: ~64K Bluesky posts from `data/train-set.csv` with 27 features
**Primary approach**: DistilBERT transformer fine-tuning with optional engineered features

## Key Project Structure

```
radial-post-classification/
├── data/               # Training/test datasets (~30MB CSVs)
│   ├── train-set.csv   # Main training data (64K posts)
│   ├── test-set.csv    # Test set
│   └── labeler.db      # SQLite database for manual labeling
├── src/                # Production code
│   ├── train.py        # Main training script (440 lines)
│   ├── predict.py      # Inference script (313 lines)
│   ├── features.py     # Feature engineering (110 lines)
│   ├── model.py        # Custom TransformerWithFeatures model
│   └── preprocessing.py # Text cleaning
├── labeler/            # Web-based labeling tool (FastAPI)
│   ├── app.py          # FastAPI server with HTMX interface
│   ├── db.py           # SQLite database operations
│   └── export.py       # Export train/test splits
├── notebooks/          # Exploratory analysis
│   ├── Radical Post Classification.ipynb  # Main experiments
│   └── Feature Engineeering.ipynb         # Feature testing
├── experiments/        # Experiment outputs (gitignored)
│   └── {experiment-id}/
│       ├── data/       # Exported train/test CSVs
│       ├── model/      # Final trained model
│       ├── checkpoints/ # Training checkpoints
│       └── predictions.csv
└── scripts/
    ├── train_and_evaluate.sh  # End-to-end pipeline
    └── compare_experiments.py  # Compare results
```

## Data Pipeline

**Label column**: `is_cycling` (in notebooks) or `current_label` (in labeler/scripts)
**Text columns merged**: `text`, `embed_description`, `embed_title`, `embed_url`
**Preprocessing**: URL token extraction, text cleaning via `clean_text()`
**Split**: 80% train / 10% val / 10% test (stratified)

## Model Architecture

### Base Model: DistilBERT
- Model: `distilbert-base-uncased`
- Max sequence length: 128 tokens
- Architecture: Text-only or text + engineered features

### Custom Model: TransformerWithFeatures (src/model.py)
- Combines transformer CLS token with engineered features
- Feature projection: Linear(num_features → 128) with dropout
- Concatenates embeddings before classification head
- Enable with `--use-features` flag in training

### Engineered Features (21 total, src/features.py)

**Text features (13):**
- Basic: text_length, word_count, has_url, url_count
- Social: has_hashtag, hashtag_count, has_mention, mention_count
- Cycling-specific: has_cycling_keyword, cycling_keyword_count, has_cycling_url
- Domain: mentions_race, mentions_team, mentions_rider

**Metadata features (8):**
- Media: has_images, image_count, has_external_link, has_quote
- Engagement: like_count, repost_count, reply_count, is_reply

**Cycling vocabulary** (src/features.py:10-17):
- Races: tour, giro, vuelta, classics, monument, stage, peloton
- Teams: jumbo, visma, uae, ineos, quickstep, movistar, bahrain
- Riders: pogacar, vingegaard, evenepoel, roglic, van aert
- Terms: cycling, cyclist, bike, bicycle, ride, watts, sprint, gc
- URLs: strava.com, procyclingstats.com, cyclingnews.com

## Training Scripts

### Training (src/train.py)
```bash
python -m src.train \
  --train-file data/train-set.csv \
  --label-col is_cycling \
  --text-col text \
  --extra-text-cols embed_description embed_title embed_url \
  --model-name distilbert-base-uncased \
  --epochs 5 \
  --batch-size 20 \
  --learning-rate 2e-5 \
  --max-length 128 \
  --output-dir results \
  [--balance]              # Downsample to 50/50 split
  [--use-features]         # Enable engineered features
```

**Key training args:**
- Early stopping: patience=3, threshold=0.001
- Warmup steps: 500
- Weight decay: 0.01
- Metric for best model: eval_f1
- Device: Auto-detect (MPS/CUDA/CPU)

### Prediction (src/predict.py)
```bash
python -m src.predict \
  experiments/baseline/model \
  data/test-set.csv \
  --label-col current_label \
  --output predictions.csv
```

Auto-detects whether model uses features and extracts them accordingly.

## Experiment Workflow

### Using train_and_evaluate.sh
```bash
./scripts/train_and_evaluate.sh experiment-name \
  --epochs 10 \
  --batch-size 32 \
  --balance
```

**Pipeline steps:**
1. Export train/test from labeler DB → `experiments/{id}/data/`
2. Train model → `experiments/{id}/model/`
3. Evaluate on test set → `experiments/{id}/predictions.csv`

**Branch-based experimentation** (docs/feature-experiments.md):
1. Create branch: `git checkout -b experiment/feature-xyz`
2. Modify `src/features.py`
3. Run: `./scripts/train_and_evaluate.sh feature-xyz`
4. Compare results, merge if improved

## Labeling Tool (labeler/)

Web interface for manual data labeling built with FastAPI + HTMX.

**Features:**
- Filter by: confidence, label, language, reviewed status
- Sort: confidence_asc/desc, random, date
- Mark posts as "unsure" or "hard test set"
- Add notes to labels
- Export hard test set or corrections

**Run**: `uvicorn labeler.app:app` (port 8000)

## Key Performance Notes

**Near-perfect test F1 (~1.0)** achieved with DistilBERT baseline
**Error patterns**: Short/emoji posts, non-English text, sports-adjacent content
**11 FP, 37 FN** in best model

## Development Tools

- Code formatter: Black (line length 100, target py312)
- Import sorting: isort (black profile)
- Experiments directory excluded from formatting

## Important Patterns

1. **Feature sync**: Both train.py and predict.py use `src.features.add_features()` - modifications automatically apply to both
2. **Label column varies**: Use `current_label` for labeler exports, `is_cycling` for original notebooks
3. **Experiment isolation**: Each experiment gets own directory with data, model, checkpoints
4. **Device handling**: Auto-detect MPS (Apple Silicon) > CUDA > CPU
5. **Text merging**: Always merge text + embed fields before cleaning

## Changelog

### 2026-02-12
- Initial memory file created
- Documented current project structure and workflows
- Added feature engineering details and cycling vocabulary

---

**Maintenance**: Update this file when:
- New features are added to `src/features.py`
- Architecture changes in `src/model.py`
- New workflows or scripts are created
- Significant findings from experiments
- Changes to data pipeline or preprocessing

For more details see: `PLAN.md`, `docs/feature-experiments.md`
