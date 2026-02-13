#!/bin/bash
set -e

# RunPod automation script
# Requires: runpodctl (brew install runpod/runpodctl/runpodctl)
#
# Example workflow:
#   ./scripts/runpod.sh setup
#   ./scripts/runpod.sh upload
#   ./scripts/runpod.sh train my-experiment --balance --epochs 10
#   ./scripts/runpod.sh status my-experiment
#   ./scripts/runpod.sh download my-experiment

SSH_KEY="${RUNPOD_SSH_KEY:-$HOME/.ssh/id_ed25519}"
REMOTE_DIR="/workspace/project"
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && cd .. && pwd)"
DEPS="transformers scikit-learn pandas 'accelerate>=1.1.0'"

# -----------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------

usage() {
    echo "Usage: $0 <command> [options]"
    echo ""
    echo "Commands:"
    echo "  setup                  Install Python dependencies on pod"
    echo "  upload                 Upload code + labeler DB to pod"
    echo "  train <id> [args...]   Run full pipeline (export + train + predict)"
    echo "  status <id>            Tail the pipeline log (Ctrl+C to stop)"
    echo "  download <id>          Download model, predictions and log"
    echo "  ssh                    Print the SSH command for the running pod"
    echo ""
    echo "Env: RUNPOD_SSH_KEY to override SSH key (default: ~/.ssh/id_ed25519)"
    exit 1
}

get_ssh_details() {
    local connect_cmd
    connect_cmd=$(runpodctl ssh connect 2>/dev/null | grep "^ssh " | head -1)
    if [ -z "$connect_cmd" ]; then
        echo "Error: No running pod found. Start a pod on runpod.io first." >&2
        exit 1
    fi
    SSH_HOST=$(echo "$connect_cmd" | awk '{print $2}')
    SSH_PORT=$(echo "$connect_cmd" | sed -n 's/.*-p \([0-9]*\).*/\1/p')
    [ -z "$SSH_PORT" ] && SSH_PORT=22
    # Array avoids word-splitting issues with paths containing spaces
    SSH_ARGS=(-i "$SSH_KEY" -o StrictHostKeyChecking=no -o BatchMode=yes -o ConnectTimeout=15)
}

run_remote() {
    ssh -p "$SSH_PORT" "${SSH_ARGS[@]}" "$SSH_HOST" "$@"
}

upload_to_pod() {
    # upload_to_pod <local> <remote-dir>
    scp -P "$SSH_PORT" "${SSH_ARGS[@]}" -r "$1" "${SSH_HOST}:$2"
}

download_from_pod() {
    # download_from_pod <remote> <local-dir>
    scp -P "$SSH_PORT" "${SSH_ARGS[@]}" -r "${SSH_HOST}:$1" "$2"
}

# -----------------------------------------------------------------------
# Commands
# -----------------------------------------------------------------------

cmd_ssh() {
    get_ssh_details
    echo "ssh -p $SSH_PORT -i $SSH_KEY $SSH_HOST"
}

cmd_setup() {
    get_ssh_details
    echo "Installing dependencies..."
    run_remote "pip install -q $DEPS && echo '✓ Done'"
}

cmd_upload() {
    get_ssh_details

    run_remote "mkdir -p $REMOTE_DIR/data $REMOTE_DIR/logs"
    echo "Created remote directories"

    for item in src labeler scripts pyproject.toml; do
        echo "Uploading $item..."
        upload_to_pod "$PROJECT_DIR/$item" "$REMOTE_DIR/"
    done
    echo "✓ Code uploaded"

    local db="$PROJECT_DIR/data/labeler.db"
    if [ -f "$db" ]; then
        echo "Uploading labeler.db (~$(du -sh "$db" | cut -f1))..."
        upload_to_pod "$db" "$REMOTE_DIR/data/"
        echo "✓ labeler.db uploaded"
    else
        echo "Warning: $db not found — export step will fail" >&2
    fi
}

cmd_train() {
    local experiment_id="$1"; shift
    if [ -z "$experiment_id" ]; then
        echo "Error: experiment-id required" >&2; usage
    fi

    get_ssh_details

    # Log lives outside the experiment dir so train_and_evaluate.sh
    # can create the experiment dir itself (it exits if dir already exists)
    local log="$REMOTE_DIR/logs/$experiment_id.log"
    local args="$*"

    echo "Starting pipeline for '$experiment_id'"
    echo "  Args: ${args:-<none>}"
    echo "  Log:  $log"

    run_remote "
        mkdir -p $REMOTE_DIR/logs
        chmod +x $REMOTE_DIR/scripts/train_and_evaluate.sh
        cd $REMOTE_DIR
        nohup bash scripts/train_and_evaluate.sh $experiment_id $args \
            > $log 2>&1 &
        echo \"✓ Pipeline started (PID \$!)\"
    "
}

cmd_status() {
    local experiment_id="$1"
    if [ -z "$experiment_id" ]; then
        echo "Error: experiment-id required" >&2; usage
    fi

    get_ssh_details

    local log="$REMOTE_DIR/logs/$experiment_id.log"
    echo "=== Tailing $log — Ctrl+C to stop ==="
    run_remote "tail -f $log"
}

cmd_download() {
    local experiment_id="$1"
    if [ -z "$experiment_id" ]; then
        echo "Error: experiment-id required" >&2; usage
    fi

    get_ssh_details

    local local_dir="$PROJECT_DIR/experiments/$experiment_id"
    mkdir -p "$local_dir"

    echo "Downloading '$experiment_id'..."
    for item in model predictions.csv; do
        echo "  $item..."
        download_from_pod \
            "$REMOTE_DIR/experiments/$experiment_id/$item" \
            "$local_dir/" 2>/dev/null \
            || echo "  (skipped: $item not found on pod)"
    done

    echo "  pipeline.log..."
    download_from_pod \
        "$REMOTE_DIR/logs/$experiment_id.log" \
        "$local_dir/pipeline.log" 2>/dev/null \
        || echo "  (skipped: log not found)"

    echo "✓ Done → $local_dir"
}

# -----------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------

[ $# -eq 0 ] && usage

command="$1"; shift

case "$command" in
    ssh)      cmd_ssh ;;
    setup)    cmd_setup ;;
    upload)   cmd_upload ;;
    train)    cmd_train "$@" ;;
    status)   cmd_status "$@" ;;
    download) cmd_download "$@" ;;
    *) echo "Unknown command: $command"; usage ;;
esac
