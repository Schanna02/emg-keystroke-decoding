#!/usr/bin/env bash
# Run ON the VM after `gcloud compute ssh`: clone the repo, create the venv,
# download the data.
#
#   bash setup_vm.sh [branch]
#
# Needs `gh auth login` first (the repo is private).
set -euo pipefail
branch=${1:-main}

if ! command -v gh >/dev/null; then
  sudo mkdir -p -m 755 /etc/apt/keyrings
  curl -fsSL https://cli.github.com/packages/githubcli-archive-keyring.gpg \
    | sudo tee /etc/apt/keyrings/githubcli-archive-keyring.gpg >/dev/null
  echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/githubcli-archive-keyring.gpg] https://cli.github.com/packages stable main" \
    | sudo tee /etc/apt/sources.list.d/github-cli.list >/dev/null
  sudo apt-get update -q && sudo apt-get install -y -q gh python3.10-venv git-lfs
fi
gh auth status >/dev/null 2>&1 || { echo "run: gh auth login" >&2; exit 1; }

cd ~
# Checkpoints (git-lfs) are not needed for training; skip the 1 GB download.
[[ -d emg2qwerty ]] || GIT_LFS_SKIP_SMUDGE=1 gh repo clone Schanna02/emg2qwerty
cd emg2qwerty
git fetch -q && git checkout -q "$branch" && git pull -q

python3.10 -m venv .venv
.venv/bin/pip install -q --upgrade pip
grep -v kenlm requirements.txt > /tmp/requirements-nokenlm.txt
.venv/bin/pip install -q -r /tmp/requirements-nokenlm.txt
.venv/bin/pip install -q -e .
.venv/bin/python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"

scripts/download_single_user.sh
