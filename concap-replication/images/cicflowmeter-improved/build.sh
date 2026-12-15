#!/usr/bin/env bash
# Build the improved-CICFlowMeter processing pod image from the fork's source tree
# and import it into k3s (it is local-only, and imagePullPolicy is IfNotPresent, so
# it must land in containerd's k8s.io namespace or pods can't find it).
#
# Usage: bash images/cicflowmeter-improved/build.sh [path-to-cicflow_improved]
set -euo pipefail

SRC="${1:-$HOME/cicflow_improved}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGE="concap-cicflowmeter-improved:1.0"

if [ ! -f "$SRC/build.gradle" ]; then
  echo "No CICFlowMeter source at $SRC (expected build.gradle)" >&2
  exit 1
fi

echo "==> docker build $IMAGE (context: $SRC)"
docker build -f "$HERE/Dockerfile" -t "$IMAGE" "$SRC"

if command -v k3s >/dev/null 2>&1; then
  echo "==> import $IMAGE into k3s (containerd k8s.io namespace)"
  if [ "$(id -u)" -eq 0 ]; then SUDO=""; else SUDO="sudo"; fi
  docker save "$IMAGE" | $SUDO k3s ctr --namespace k8s.io images import -
else
  echo "k3s not on PATH; skipping cluster import (image is in host docker only)" >&2
fi

echo "DONE: $IMAGE"
