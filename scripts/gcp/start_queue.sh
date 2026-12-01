#!/usr/bin/env bash
# From the Mac: start the VM (with a hard run-time limit), sync the current
# commit, and launch a queue of runs that powers the VM off when done.
#
#   scripts/gcp/start_queue.sh <vm> <zone> <max_hours> <queue_file>
#
# Log the estimated cost in results/gcp_budget.md BEFORE running this.
set -euo pipefail
vm=${1:?vm}; zone=${2:?zone}; hours=${3:?max_hours}; queue=${4:?queue_file}
export CLOUDSDK_CORE_DISABLE_PROMPTS=1
here=$(cd "$(dirname "$0")" && pwd)

status=$(gcloud compute instances describe "$vm" --zone="$zone" --format='value(status)')
if [[ "$status" != RUNNING ]]; then
  gcloud compute instances set-scheduling "$vm" --zone="$zone" \
    --max-run-duration="${hours}h" --instance-termination-action=STOP
  gcloud compute instances start "$vm" --zone="$zone"
fi
for _ in $(seq 20); do
  gcloud compute ssh "$vm" --zone="$zone" --command=true >/dev/null 2>&1 && break
  sleep 15
done
"$here/push_code.sh" "$vm" "$zone"
gcloud compute scp --zone="$zone" "$queue" "$vm":~/queue.txt
gcloud compute ssh "$vm" --zone="$zone" --command='bash ~/setup_vm.sh >/dev/null 2>&1 && cd ~/emg2qwerty && setsid -f bash scripts/gcp/run_queue.sh ~/queue.txt > ~/queue.log 2>&1 < /dev/null; sleep 5; pgrep -f "[r]un_queue.sh" >/dev/null && echo "queue process running"' | grep -q "queue process running"
echo "queue started on $vm; it stops itself when done (hard limit ${hours}h)"
