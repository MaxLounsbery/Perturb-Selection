#!/usr/bin/env bash
# One-shot setup for replicating the ConCap simulations.
# Run from inside this directory:  bash setup.sh
#
# It: (1) copies the k3s kubeconfig to ~/.kube/config, (2) builds the concap
# binary, (3) builds the 6 custom container images, (4) preloads every image
# (custom + external) into k3s's containerd. Steps 1 and 4 use sudo.
#
# Prereqs you must have already: k3s running, Docker, Go 1.22+, kubectl.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

# 1. kubeconfig — concap reads ~/.kube/config (hard-coded); k3s writes it root-only.
if [ ! -r "$HOME/.kube/config" ]; then
  echo "==> copying k3s kubeconfig to ~/.kube/config (sudo)"
  mkdir -p "$HOME/.kube"
  sudo install -o "$USER" -m 600 /etc/rancher/k3s/k3s.yaml "$HOME/.kube/config"
fi
kubectl get nodes || { echo "cluster not reachable — fix kubeconfig/k3s first"; exit 1; }

# 2. build the concap binary
echo "==> building concap"
./build.sh

# 3. build the custom images the included SSH sets use (context = images/<name>).
#    (images/scan-tools and images/scan-target are NOT built — they only served the
#     scanning scenarios, which aren't in this package.)
for pair in ssh-tools:concap-ssh-tools patator:concap-patator \
            paramiko:concap-paramiko; do
  dir="${pair%%:*}"; img="${pair##*:}:1.0"
  echo "==> docker build $img  (context images/$dir)"
  docker build -t "$img" "images/$dir"
done

# 3b. cicflowmeter-improved builds from an EXTERNAL fork source tree, not images/.
#     Only needed if you keep the cicflowmeter-improved processing pod.
if [ -f "$HOME/cicflow_improved/build.gradle" ]; then
  echo "==> building concap-cicflowmeter-improved from ~/cicflow_improved"
  bash images/cicflowmeter-improved/build.sh "$HOME/cicflow_improved"
else
  echo "==> SKIP concap-cicflowmeter-improved: no ~/cicflow_improved source."
  echo "    To skip that exporter entirely, delete processingpods/cicflowmeter-improved.yaml"
  echo "    from each scenario set; otherwise obtain the fork source and re-run."
fi

# 4. preload externals + custom images into k3s containerd (sudo for ctr import)
echo "==> preloading all images into k3s"
bash images/preload.sh

echo
echo "SETUP DONE. Run a scenario set, e.g.:"
echo "    ./concap --dir ./moreMaliciousSSH -w 4"
