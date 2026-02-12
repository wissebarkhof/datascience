# Radial Post Classification

## Goal
Binary classification of Bluesky social media posts as "professional cycling" related or not.

## Dataset
- **Source**: Bluesky posts (`train-set.csv`, 63,958 posts, 27 features)
- **Label**: `is_cycling` (binary)
- **Split**: 80% train / 10% val / 10% test

## Approaches

### 1. Transformer Fine-tuning (done)
- DistilBERT (`distilbert-base-uncased`) fine-tuned on training data
- Near-perfect test performance (F1 ~1.0), though with 11 FP and 37 FN
- Error patterns: short/emoji-only posts, non-English text, sports-adjacent content

### 2. Prompt-based Few-shot (skeleton only)
- GPT-3.5-turbo / Claude API with in-context examples
- Framework defined in notebook but not yet executed

## Status
- Transformer approach implemented and trained
- LLM approach not yet run
- No deployment or productionisation yet

## Next Steps
- [ ] TBD — discuss plan with Claude
