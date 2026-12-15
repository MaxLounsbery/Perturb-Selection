# Combined SSH brute-force tools image for concap scenarios.
# Bakes medusa, ncrack, and sshpass in at build time so scenarios no longer
# run `apt-get`/`apk add` at attack time (which was slow, ran over the
# tc-shaped network, and drifted across runs).
#
# Build + load into k3s (no registry needed):
#   docker build -t concap-ssh-tools:1.0 images/ssh-tools
#   docker save concap-ssh-tools:1.0 | sudo k3s ctr --namespace k8s.io images import -
# (images/preload.sh does this for all concap images in one shot.)
FROM ubuntu:22.04
RUN apt-get update \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      medusa \
      ncrack \
      sshpass \
      openssh-client \
      ca-certificates \
 && rm -rf /var/lib/apt/lists/*
