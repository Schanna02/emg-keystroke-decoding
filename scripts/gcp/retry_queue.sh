#!/usr/bin/env bash
# Keep trying to get a GPU VM until one is available, then run a queue on it.
# Waiting costs nothing: billing only starts once a VM is actually running.
#
#   nohup scripts/gcp/retry_queue.sh <vm> <zone> <max_hours> <queue_file> \
#         [interval_min] [give_up_hours] > logs/gcp_retry.log 2>&1 &
#
# 1. Try to start the existing <vm> in <zone> (keeps its data + venv).
# 2. If that zone is out of GPUs, try creating a fresh VM in other zones
#    (setup_vm.sh then installs the venv and downloads the data).
# 3. On success: fetch any earlier results, then start the queue. The queue
#    powers the VM off when done, and --max-run-duration is a hard backstop.
# Log the queue's estimated cost in results/gcp_budget.md BEFORE running this.
set -uo pipefail
vm=${1:?vm}; zone=${2:?zone}; hours=${3:?max_hours}; queue=${4:?queue}
interval=${5:-15}; give_up=${6:-48}
alt_vm=${GCP_ALT_VM:-emg-alt}
export CLOUDSDK_CORE_DISABLE_PROMPTS=1
here=$(cd "$(dirname "$0")" && pwd)
alt_zones=${GCP_ALT_ZONES:-us-central1-a us-central1-b us-central1-c us-east4-a us-east4-c us-west1-a us-west1-b us-east1-c europe-west4-a europe-west4-b}
deadline=$(( $(date +%s) + give_up * 3600 ))

log() { echo "$(date '+%F %T') $*"; }

while (( $(date +%s) < deadline )); do
  gcloud compute instances set-scheduling "$vm" --zone="$zone" \
    --max-run-duration="${hours}h" --instance-termination-action=STOP >/dev/null 2>&1
  if gcloud compute instances start "$vm" --zone="$zone" >/dev/null 2>&1; then
    log "started $vm in $zone"
    "$here/fetch_results.sh" "$vm" "$zone" && log "fetched earlier results"
    "$here/start_queue.sh" "$vm" "$zone" "$hours" "$queue" && log "queue launched" && exit 0
    log "queue launch failed; stopping $vm"
    gcloud compute instances stop "$vm" --zone="$zone" >/dev/null 2>&1
    exit 1
  fi
  for z in $alt_zones; do
    [[ "$z" == "$zone" ]] && continue
    if GCP_ZONES="$z" "$here/create_vm.sh" "$alt_vm" "$hours" >/dev/null 2>&1; then
      log "created $alt_vm in $z (fresh VM; setup downloads data)"
      "$here/start_queue.sh" "$alt_vm" "$z" "$hours" "$queue" && log "queue launched" && exit 0
      log "queue launch failed; stopping $alt_vm"
      gcloud compute instances stop "$alt_vm" --zone="$z" >/dev/null 2>&1
      exit 1
    fi
  done
  log "no GPU available anywhere tried; retrying in ${interval} min"
  sleep $(( interval * 60 ))
done
log "gave up after ${give_up} h"
exit 1
