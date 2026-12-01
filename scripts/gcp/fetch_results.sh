#!/usr/bin/env bash
# From the Mac: copy finished runs' results (no checkpoints) from the VM into
# <repo>/logs/. Starts the VM briefly if it is stopped, then stops it again.
#
#   scripts/gcp/fetch_results.sh <vm> <zone>
set -euo pipefail
vm=${1:?vm}; zone=${2:?zone}
export CLOUDSDK_CORE_DISABLE_PROMPTS=1
repo=$(cd "$(dirname "$0")/../.." && pwd)
status=$(gcloud compute instances describe "$vm" --zone="$zone" --format='value(status)')
if [[ "$status" != RUNNING ]]; then
  gcloud compute instances set-scheduling "$vm" --zone="$zone" \
    --max-run-duration=1h --instance-termination-action=STOP
  gcloud compute instances start "$vm" --zone="$zone" >/dev/null
  for _ in $(seq 20); do
    gcloud compute ssh "$vm" --zone="$zone" --command=true >/dev/null 2>&1 && break
    sleep 15
  done
fi
gcloud compute ssh "$vm" --zone="$zone" --command='cd ~/emg2qwerty && tar czf ~/results.tgz --exclude="*.ckpt" logs ~/queue.log 2>/dev/null; true'
gcloud compute scp --zone="$zone" "$vm":~/results.tgz /tmp/emg_results.tgz
tar xzf /tmp/emg_results.tgz -C "$repo" --exclude='home/*' logs
tar xzf /tmp/emg_results.tgz -O --wildcards '*queue.log' 2>/dev/null | tail -20 || true
if [[ "$status" != RUNNING ]]; then
  gcloud compute instances stop "$vm" --zone="$zone" >/dev/null
fi
echo "fetched into $repo/logs"
