#!/usr/bin/env bash
# Copy the current commit to a VM as a git bundle (plus setup_vm.sh).
#
#   scripts/gcp/push_code.sh <vm_name> <zone>
set -euo pipefail
vm=${1:?vm}
zone=${2:?zone}
repo=$(cd "$(dirname "$0")/../.." && pwd)
tmp=$(mktemp -d)
git -C "$repo" bundle create -q "$tmp/emg2qwerty.bundle" --all
git -C "$repo" rev-parse HEAD > "$tmp/emg2qwerty.commit"
gcloud compute scp --zone="$zone" "$tmp/emg2qwerty.bundle" "$tmp/emg2qwerty.commit" \
  "$repo/scripts/gcp/setup_vm.sh" "$vm":~
rm -rf "$tmp"
