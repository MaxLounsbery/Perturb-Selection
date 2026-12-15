#!/usr/bin/env bash
# Preload every image concap needs into the k3s node's containerd so runs don't
# stall on registry pulls. Paired with imagePullPolicy=IfNotPresent (podbuilder.go),
# a loaded image is reused with no registry round-trip.
#
# k3s serves the kubelet/CRI from containerd's "k8s.io" namespace, so images MUST
# be imported there (not ctr's "default" namespace) or pods never see them. This
# `docker save | k3s ctr images import` is the direct equivalent of the old
# `minikube image load`.
#
# Usage:  bash images/preload.sh          # docker runs as you; ctr import via sudo
#     or: sudo bash images/preload.sh     # everything runs as root
set -uo pipefail

# k3s's containerd socket is root-owned; use sudo for ctr unless already root.
if [ "$(id -u)" -eq 0 ]; then SUDO=""; else SUDO="sudo"; sudo -v; fi

# Preflight: fail fast (before pulling gigabytes) if k3s containerd is unreachable.
if ! $SUDO k3s ctr version >/dev/null 2>&1; then
  echo "ERROR: cannot reach k3s containerd. Is k3s running ('systemctl status k3s')" >&2
  echo "       and can you sudo? Aborting before any pulls." >&2
  exit 1
fi

# Stream a host-docker image into k3s containerd's k8s.io namespace.
load_into_k3s() {
  docker save "$1" | $SUDO k3s ctr --namespace k8s.io images import -
}

# External images: pull to host docker, then import into k3s.
IMAGES=(
  rastasheep/ubuntu-sshd:18.04
  vanhauser/hydra:latest
  metasploitframework/metasploit-framework:latest
  instrumentisto/nmap:latest
  ghcr.io/idlab-discover/concap/iproute2:1.0.0
  ghcr.io/idlab-discover/concap/tcpdump:1.0.0
  ghcr.io/idlab-discover/concap/argus:5.0.0
  ghcr.io/idlab-discover/rustiflow:slim
  ghcr.io/idlab-discover/concap/nfstream:1.0.1
  ghcr.io/idlab-discover/concap/cicflowmeter:tools-1.0.0
)

# Locally-built images: already in host docker, just import.
LOCAL_IMAGES=(
  concap-ssh-tools:1.0
  concap-patator:1.0
  concap-paramiko:1.0
  concap-cicflowmeter-improved:1.0
  concap-scan-tools:1.0     # masscan/hping3/ncat/python3 for scanningCIC (non-nmap engines)
  concap-scan-target:1.0    # controllable open/closed/filtered target for scanningCIC
)

for img in "${IMAGES[@]}"; do
  echo "==> docker pull $img"
  if ! docker pull "$img"; then echo "PULL FAILED: $img"; continue; fi
  echo "==> k3s import $img"
  if load_into_k3s "$img"; then echo "LOADED: $img"; else echo "LOAD FAILED: $img"; fi
done

for img in "${LOCAL_IMAGES[@]}"; do
  echo "==> k3s import (local) $img"
  if load_into_k3s "$img"; then echo "LOADED: $img"; else echo "LOAD FAILED: $img"; fi
done

echo "ALL DONE"
