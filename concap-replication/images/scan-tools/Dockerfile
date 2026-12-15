# Combined port-scanning tools image for concap scenarios.
#
# Bakes the non-nmap scan engines in at build time so scenarios never `apt-get`/
# `apk add` at attack time (slow, runs over the tc-shaped network, drifts across
# runs) -- the same rationale as concap-ssh-tools. nmap itself stays on the
# already-preloaded instrumentisto/nmap image (Alpine, full NSE), so it is NOT
# duplicated here; this image carries the engines that have no good canonical
# image:
#   masscan  - async stateless fixed-rate SYN scanner (bursty, no backoff)
#   hping3   - hand-crafted per-probe scanner (custom flags / size / rate)
#   ncat     - OS-native connect scan `ncat -z` (the naive baseline)
#   python3  - scripted socket connect scanner (fully paced; can create idle)
#
# Raw-socket engines (masscan, hping3) need CAP_NET_RAW, which IS in the default
# container capability set for uid 0, so the attacker pod does NOT need
# `privileged: true` (same as why instrumentisto/nmap's -sS works unprivileged).
#
# Build + load into k3s (no registry needed):
#   docker build -t concap-scan-tools:1.0 images/scan-tools
#   docker save concap-scan-tools:1.0 | sudo k3s ctr --namespace k8s.io images import -
# (images/preload.sh does this for all concap images in one shot.)
FROM ubuntu:22.04
RUN apt-get update \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      masscan \
      hping3 \
      ncat \
      python3 \
      iproute2 \
      ca-certificates \
 && rm -rf /var/lib/apt/lists/*
