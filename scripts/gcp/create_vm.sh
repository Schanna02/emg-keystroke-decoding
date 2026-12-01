#!/usr/bin/env bash
# Create a 1x NVIDIA L4 VM (g2-standard-4) that can't run past a time limit.
#
#   scripts/gcp/create_vm.sh <name> <max_hours> [spot]
#
# Budget guardrails (results/project_plan.md section 7a):
#   - --max-run-duration + --instance-termination-action=STOP: the VM stops
#     itself after <max_hours> no matter what is running.
#   - Log the estimated cost in results/gcp_budget.md BEFORE running this.
# Env: GCP_IMAGE_FAMILY (Deep Learning VM image family with NVIDIA driver),
#      GCP_ZONES (zones to try in order).
set -euo pipefail
name=${1:?name}
hours=${2:?max_hours}
model=${3:-standard}
family=${GCP_IMAGE_FAMILY:-common-cu129-ubuntu-2204-nvidia-580}
zones=${GCP_ZONES:-us-central1-a us-central1-b us-central1-c}

provisioning=()
if [[ "$model" == spot ]]; then
  provisioning=(--provisioning-model=SPOT)
fi

for zone in $zones; do
  echo "trying $zone ..."
  if gcloud compute instances create "$name" \
      --zone="$zone" \
      --machine-type=g2-standard-4 \
      --image-project=deeplearning-platform-release \
      --image-family="$family" \
      --boot-disk-size=100GB --boot-disk-type=pd-balanced \
      --maintenance-policy=TERMINATE \
      --metadata=install-nvidia-driver=True \
      --max-run-duration="${hours}h" \
      --instance-termination-action=STOP \
      ${provisioning[@]+"${provisioning[@]}"}; then
    echo "created $name in $zone (stops itself after ${hours}h)"
    exit 0
  fi
done
echo "no zone had capacity" >&2
exit 1
