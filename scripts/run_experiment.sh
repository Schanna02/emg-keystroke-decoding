#!/usr/bin/env bash
# Launch one training run, reproducibly.
#
#   scripts/run_experiment.sh <run_name> [hydra overrides...]
#
# - Runs from a separate worktree per commit (../emg2qwerty-run-<short hash>),
#   so editing code, committing, or starting another run while a run trains
#   can't change the code under it, and every result maps to an exact commit.
#   (Until Dec 1 there was one shared worktree, which a second concurrent run
#   would have switched to a new commit under the first.)
# - Writes to <repo>/logs/<run_name>/ (results.json at the end).
# - Refuses a run name that already finished; an unfinished run with the same
#   name resumes from its checkpoints/last.ckpt.
#
# Env: EMG_REPO (repo root), EMG_DRY_RUN=1 (print command only),
#      EMG_ALLOW_DIRTY=1 (allow uncommitted changes in the main tree).
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "usage: $0 <run_name> [hydra overrides...]" >&2
  exit 2
fi
run_name=$1
shift

repo=$(cd "${EMG_REPO:-$(dirname "$0")/..}" && pwd)
run_dir="$repo/logs/$run_name"

if [[ -f "$run_dir/results.json" ]]; then
  echo "run '$run_name' already finished ($run_dir/results.json); pick a new name" >&2
  exit 1
fi

worktree="$repo/../$(basename "$repo")-run-$(git -C "$repo" rev-parse --short HEAD)"
cmd=(env PYTORCH_ENABLE_MPS_FALLBACK=1)
if command -v caffeinate >/dev/null; then
  cmd+=(caffeinate -i)
fi
cmd+=("$repo/.venv/bin/python" -m emg2qwerty.train
  "hydra.run.dir=$run_dir" "dataset.root=$repo/data" "$@")

if [[ "${EMG_DRY_RUN:-0}" == 1 ]]; then
  echo "cd $worktree && ${cmd[*]}"
  exit 0
fi

if [[ -n "$(git -C "$repo" status --porcelain)" && "${EMG_ALLOW_DIRTY:-0}" != 1 ]]; then
  echo "uncommitted changes in $repo; commit first so the run maps to a commit" >&2
  exit 1
fi

head=$(git -C "$repo" rev-parse HEAD)
if [[ -d "$worktree" ]]; then
  git -C "$worktree" checkout -q --detach "$head"
else
  git -C "$repo" worktree add -q --detach "$worktree" "$head"
fi

echo "run: $run_name  commit: $(git -C "$repo" rev-parse --short HEAD)  dir: $run_dir"
cd "$worktree"
exec "${cmd[@]}"
