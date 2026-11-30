#!/bin/bash
# Run all evaluation studies.
#
# With tmux (parallel):  ./run_studies.sh
# Without tmux (sequential):  ./run_studies.sh --seq
#
# Each study checkpoints progress, so interrupted runs resume where they left off.

set -e
cd "$(dirname "$0")"

if [ "$1" = "--seq" ]; then
    echo "Running studies sequentially..."
    uv run study_1/run.py add
    uv run study_1/run.py remove
    uv run study_2/run.py add
    uv run study_2/run.py remove
    uv run study_3/run.py --full
    echo "All studies complete."
else
    SESSION="studies"
    tmux kill-session -t $SESSION 2>/dev/null || true

    tmux new-session -d -s $SESSION -x 220 -y 50

    tmux split-window -h -t $SESSION
    tmux split-window -v -t $SESSION:0.0
    tmux split-window -v -t $SESSION:0.1
    tmux split-window -v -t $SESSION:0.2

    tmux select-layout -t $SESSION tiled

    tmux send-keys -t $SESSION:0.0 "uv run study_1/run.py add"    Enter
    tmux send-keys -t $SESSION:0.1 "uv run study_1/run.py remove" Enter
    tmux send-keys -t $SESSION:0.2 "uv run study_2/run.py add"    Enter
    tmux send-keys -t $SESSION:0.3 "uv run study_2/run.py remove" Enter
    tmux send-keys -t $SESSION:0.4 "uv run study_3/run.py --full" Enter

    tmux attach-session -t $SESSION
fi
