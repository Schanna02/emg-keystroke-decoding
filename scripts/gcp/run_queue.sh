#!/usr/bin/env bash
# Run ON the VM: run each line of a queue file as
# `scripts/run_experiment.sh <line>`, one after another, then power off the
# VM so it stops billing for compute.
#
#   nohup bash scripts/gcp/run_queue.sh queue.txt > ~/queue.log 2>&1 &
set -uo pipefail
queue=${1:?queue file}
cd ~/emg2qwerty
while read -r line; do
  [[ -z "$line" || "$line" == \#* ]] && continue
  echo "=== $(date -u +%FT%TZ) start: $line"
  # shellcheck disable=SC2086
  scripts/run_experiment.sh $line num_workers=8 > "logs/queue_$(echo "$line" | cut -d' ' -f1 | tr / _).log" 2>&1
  echo "=== $(date -u +%FT%TZ) exit $?: $line"
done < "$queue"
echo "=== $(date -u +%FT%TZ) queue done, powering off"
sudo shutdown -h now
