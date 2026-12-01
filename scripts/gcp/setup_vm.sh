#!/usr/bin/env bash
# Run ON the VM: unpack the code from a git bundle copied over by
# scripts/gcp/push_code.sh, create the venv, download the data.
# No GitHub login needed on the VM.
#
#   bash setup_vm.sh
set -euo pipefail

sudo apt-get update -q && sudo apt-get install -y -q python3.10-venv git

cd ~
if [[ -d emg2qwerty ]]; then
  git -C emg2qwerty fetch -q ~/emg2qwerty.bundle 'refs/heads/*:refs/remotes/bundle/*'
else
  git clone -q ~/emg2qwerty.bundle emg2qwerty
fi
cd emg2qwerty
git checkout -q --detach "$(cat ~/emg2qwerty.commit)"

if [[ ! -x .venv/bin/python ]]; then
  python3.10 -m venv .venv
  .venv/bin/pip install -q --upgrade pip
  grep -v kenlm requirements.txt > /tmp/requirements-nokenlm.txt
  .venv/bin/pip install -q -r /tmp/requirements-nokenlm.txt
  .venv/bin/pip install -q -e .
fi
.venv/bin/python -c "import torch; assert torch.cuda.is_available(); print('GPU:', torch.cuda.get_device_name(0))"

scripts/download_single_user.sh
