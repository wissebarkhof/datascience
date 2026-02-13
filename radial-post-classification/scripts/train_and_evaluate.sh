#!/bin/bash
set -e  # Exit on error

# Default values
EPOCHS=5
BATCH_SIZE=20
LEARNING_RATE=2e-5
MODEL_NAME="distilbert-base-uncased"
BALANCE=""
USE_FEATURES=""
NO_AUTHOR=""
FILTER_TEST_AUTHORS=""
MAX_LENGTH=128
EXTRA_TEXT_COLS=("embed_description" "embed_title" "embed_url")

# Check for required experiment ID
if [ $# -eq 0 ] || [ "$1" == "-h" ] || [ "$1" == "--help" ]; then
    echo "Usage: $0 EXPERIMENT_ID [OPTIONS]"
    echo ""
    echo "Train a model and evaluate on the hard test set."
    echo "All data, models, and results are stored in experiments/EXPERIMENT_ID/"
    echo ""
    echo "Arguments:"
    echo "  EXPERIMENT_ID           Unique identifier for this experiment (required)"
    echo ""
    echo "Options:"
    echo "  --epochs N              Number of training epochs (default: 5)"
    echo "  --batch-size N          Training batch size (default: 20)"
    echo "  --learning-rate RATE    Learning rate (default: 2e-5)"
    echo "  --model-name MODEL      Pretrained model name (default: distilbert-base-uncased)"
    echo "  --balance               Balance classes by downsampling"
    echo "  --use-features          Use engineered features"
    echo "  --no-author             Exclude author information from text
  --filter-test-authors   Exclude train examples whose author appears in the hard test set"
    echo "  --max-length N          Maximum token sequence length (default: 128)"
    echo "  --extra-text-cols C..   Extra text columns to merge (default: embed_description embed_title embed_url)"
    echo "  -h, --help              Show this help message"
    echo ""
    echo "Example:"
    echo "  $0 balanced-run-01 --epochs 10 --batch-size 32 --balance"
    echo ""
    echo "Output structure:"
    echo "  experiments/EXPERIMENT_ID/"
    echo "  ├── data/"
    echo "  │   ├── train-set.csv"
    echo "  │   └── test-set.csv"
    echo "  ├── model/"
    echo "  │   └── (trained model files)"
    echo "  ├── checkpoints/"
    echo "  │   └── (training checkpoints)"
    echo "  └── predictions.csv"
    exit 0
fi

EXPERIMENT_ID="$1"
shift

# Parse remaining arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --epochs)
            EPOCHS="$2"
            shift 2
            ;;
        --batch-size)
            BATCH_SIZE="$2"
            shift 2
            ;;
        --learning-rate)
            LEARNING_RATE="$2"
            shift 2
            ;;
        --model-name)
            MODEL_NAME="$2"
            shift 2
            ;;
        --balance)
            BALANCE="--balance"
            shift
            ;;
        --use-features)
            USE_FEATURES="--use-features"
            shift
            ;;
        --no-author)
            NO_AUTHOR="--no-author"
            shift
            ;;
        --filter-test-authors)
            FILTER_TEST_AUTHORS="--filter-test-authors"
            shift
            ;;
        --max-length)
            MAX_LENGTH="$2"
            shift 2
            ;;
        --extra-text-cols)
            shift
            EXTRA_TEXT_COLS=()
            while [[ $# -gt 0 ]] && [[ "$1" != --* ]]; do
                EXTRA_TEXT_COLS+=("$1")
                shift
            done
            ;;
        *)
            echo "Unknown option: $1"
            echo "Run '$0 --help' for usage information."
            exit 1
            ;;
    esac
done

# Setup directories
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EXPERIMENT_DIR="$PROJECT_DIR/experiments/$EXPERIMENT_ID"
DATA_DIR="$EXPERIMENT_DIR/data"
MODEL_DIR="$EXPERIMENT_DIR/model"
CHECKPOINTS_DIR="$EXPERIMENT_DIR/checkpoints"
TRAIN_FILE="$DATA_DIR/train-set.csv"
TEST_FILE="$DATA_DIR/test-set.csv"
PREDICTIONS_FILE="$EXPERIMENT_DIR/predictions.csv"

# Check if experiment already exists
if [ -d "$EXPERIMENT_DIR" ]; then
    echo "Error: Experiment '$EXPERIMENT_ID' already exists at:"
    echo "  $EXPERIMENT_DIR"
    echo ""
    echo "Please choose a different experiment ID or remove the existing directory."
    exit 1
fi

# Create experiment directories
mkdir -p "$DATA_DIR"
mkdir -p "$CHECKPOINTS_DIR"

# Print configuration
echo "========================================================================"
echo "TRAIN AND EVALUATE PIPELINE"
echo "========================================================================"
echo ""
echo "Experiment ID:  $EXPERIMENT_ID"
echo "Directory:      $EXPERIMENT_DIR"
echo ""
echo "Configuration:"
echo "  Model:          $MODEL_NAME"
echo "  Epochs:         $EPOCHS"
echo "  Batch size:     $BATCH_SIZE"
echo "  Learning rate:  $LEARNING_RATE"
echo "  Balance:        $([ -n "$BALANCE" ] && echo "Yes" || echo "No")"
echo "  Use features:   $([ -n "$USE_FEATURES" ] && echo "Yes" || echo "No")"
echo "  Include author: $([ -n "$NO_AUTHOR" ] && echo "No" || echo "Yes")
  Filter test authors: $([ -n "$FILTER_TEST_AUTHORS" ] && echo "Yes" || echo "No")"
echo "  Max length:     $MAX_LENGTH"
echo "  Extra text cols: ${EXTRA_TEXT_COLS[*]}"
echo ""

# Step 1: Export train and test sets
echo "========================================================================"
echo "STEP 1/3: EXPORT TRAIN AND TEST SETS"
echo "========================================================================"
echo ""
python -m labeler.export "$TRAIN_FILE" "$TEST_FILE" $FILTER_TEST_AUTHORS

if [ ! -f "$TRAIN_FILE" ]; then
    echo "Error: Train file not created: $TRAIN_FILE"
    exit 1
fi

if [ ! -f "$TEST_FILE" ]; then
    echo "Error: Test file not created: $TEST_FILE"
    exit 1
fi

echo ""
echo "✓ Export complete"
echo ""

# Step 2: Train model
echo "========================================================================"
echo "STEP 2/3: TRAIN MODEL"
echo "========================================================================"
echo ""
python -m src.train \
    --train-file "$TRAIN_FILE" \
    --label-col current_label \
    --epochs "$EPOCHS" \
    --batch-size "$BATCH_SIZE" \
    --learning-rate "$LEARNING_RATE" \
    --model-name "$MODEL_NAME" \
    --output-dir "$CHECKPOINTS_DIR" \
    --max-length "$MAX_LENGTH" \
    --extra-text-cols "${EXTRA_TEXT_COLS[@]}" \
    $BALANCE \
    $USE_FEATURES \
    $NO_AUTHOR

if [ ! -d "$CHECKPOINTS_DIR/final" ]; then
    echo "Error: Model not saved to: $CHECKPOINTS_DIR/final"
    exit 1
fi

# Move final model to model directory
mv "$CHECKPOINTS_DIR/final" "$MODEL_DIR"

echo ""
echo "✓ Training complete"
echo ""

# Step 3: Evaluate on test set
echo "========================================================================"
echo "STEP 3/3: EVALUATE ON TEST SET"
echo "========================================================================"
echo ""
python -m src.predict \
    "$MODEL_DIR" \
    "$TEST_FILE" \
    --label-col current_label \
    --output "$PREDICTIONS_FILE" \
    --max-length "$MAX_LENGTH" \
    --extra-text-cols "${EXTRA_TEXT_COLS[@]}" \
    $NO_AUTHOR

if [ ! -f "$PREDICTIONS_FILE" ]; then
    echo "Error: Predictions file not created: $PREDICTIONS_FILE"
    exit 1
fi

echo ""
echo "✓ Evaluation complete"
echo ""

# Summary
echo "========================================================================"
echo "PIPELINE COMPLETE ✓"
echo "========================================================================"
echo ""
echo "Experiment:     $EXPERIMENT_ID"
echo "Location:       $EXPERIMENT_DIR"
echo ""
echo "Contents:"
echo "  Training data:    $TRAIN_FILE"
echo "  Test data:        $TEST_FILE"
echo "  Trained model:    $MODEL_DIR"
echo "  Checkpoints:      $CHECKPOINTS_DIR"
echo "  Predictions:      $PREDICTIONS_FILE"
echo ""
echo "To use the trained model:"
echo "  python -m src.predict $MODEL_DIR <test-file.csv> --label-col current_label"
echo ""
