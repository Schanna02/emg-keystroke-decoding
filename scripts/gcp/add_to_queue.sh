#!/usr/bin/env bash
# From the Mac: append runs to the live queue on a running VM.
#   scripts/gcp/add_to_queue.sh <vm> <zone> "<run_name> <overrides...>" [...]
set -euo pipefail
vm=${1:?vm}; zone=${2:?zone}; shift 2
export CLOUDSDK_CORE_DISABLE_PROMPTS=1
for line in "$@"; do
  gcloud compute ssh "$vm" --zone="$zone" --command="echo $(printf '%q' "$line") >> ~/queue.txt"
  echo "queued: $line"
done
