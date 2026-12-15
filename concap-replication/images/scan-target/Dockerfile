# concap-scan-target: a controllable port landscape for port-scanning scenarios.
#
# One image realises the whole open/closed/filtered outcome axis via env (see
# target.sh): socat listeners answer "open", absent listeners give kernel RST
# "closed", and an iptables DROP scoped to FILTER_TCP gives "filtered". The
# startup-probe port is always kept open and unfiltered so k8s can contact the
# pod (readiness) even in the filtered variant.
#
# Build + load into k3s (no registry needed):
#   docker build -t concap-scan-target:1.0 images/scan-target
#   docker save concap-scan-target:1.0 | sudo k3s ctr --namespace k8s.io images import -
# (images/preload.sh does this for all concap images in one shot.)
#
# NOTE: the filtered variant needs `privileged: true` on the target (iptables
# needs NET_ADMIN, which is not in the default container capability set).
FROM alpine:3.20
RUN apk add --no-cache socat iptables
COPY target.sh /target.sh
RUN chmod +x /target.sh
ENTRYPOINT ["/target.sh"]
