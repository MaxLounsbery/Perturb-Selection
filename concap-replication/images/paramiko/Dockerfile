# Paced paramiko SSH brute-force image for ConCap.
# Bakes paramiko + the bruteforce script in at build time so scenarios never
# `pip install` / `apk add` at attack time (slow, runs over the tc-shaped
# network, and drifts across runs). python:3.12-slim is glibc, so paramiko's
# cryptography dependency installs from prebuilt manylinux wheels (no compiler).
#
# Build + load into k3s (no registry needed):
#   docker build -t concap-paramiko:1.0 images/paramiko
#   docker save concap-paramiko:1.0 | sudo k3s ctr --namespace k8s.io images import -
# (images/preload.sh does this for all concap images in one shot.)
FROM python:3.12-slim
RUN pip install --no-cache-dir "paramiko>=3,<4"
COPY bruteforce.py /paramiko/bruteforce.py
WORKDIR /paramiko
