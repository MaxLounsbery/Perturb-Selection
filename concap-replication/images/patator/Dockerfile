# patator with paramiko baked in, so scenarios don't `apk add` at attack time.
# Kept on the upstream patator base (script lives at /patator/patator.py) rather
# than folded into the ubuntu tools image, whose patator package uses a different
# path and pulls in a JRE + heavy deps.
#
# Build + load into k3s (no registry needed):
#   docker build -t concap-patator:1.0 images/patator
#   docker save concap-patator:1.0 | sudo k3s ctr --namespace k8s.io images import -
# (images/preload.sh does this for all concap images in one shot.)
FROM gh0s7/patator:latest
RUN apk add --no-cache py3-paramiko
