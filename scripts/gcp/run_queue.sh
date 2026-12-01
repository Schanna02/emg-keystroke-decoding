#!/usr/bin/env bash
# Run ON the VM: run the queue file's lines one at a time as
# `scripts/run_experiment.sh <line>`. The file is re-read before every run, so
# lines appended while it runs (scripts/gcp/add_to_queue.sh) are picked up.
# When no lines are left it waits up to 15 min for more, then powers off.
#
#   nohup bash scripts/gcp/run_queue.sh queue.txt > ~/queue.log 2>&1 &
set -uo pipefail
queue=${1:?queue file}
cd ~/emg2qwerty
mkdir -p logs
done_count=0
idle_since=""
while true; do
  line=$(grep -vE '^\s*(#|$)' "$queue" | sed -n "$((done_count + 1))p")
  if [[ -z "$line" ]]; then
    now=$(date +%s); idle_since=${idle_since:-$now}
    if (( now - idle_since >= 900 )); then break; fi
    sleep 30; continue
  fi
  idle_since=""
  echo "=== $(date -u +%FT%TZ) start: $line"
  # shellcheck disable=SC2086
  scripts/run_experiment.sh $line num_workers=8 > "logs/queue_$(echo "$line" | cut -d' ' -f1 | tr / _).log" 2>&1
  status=$?
  echo "=== $(date -u +%FT%TZ) exit $status: $line"
  done_count=$((done_count + 1))
done
echo "=== $(date -u +%FT%TZ) queue empty for 15 min, powering off"
sudo shutdown -h now
