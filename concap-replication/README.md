# ConCap replication package

A self-contained copy of everything needed to **build and run the ConCap SSH
simulations** on a fresh machine — the framework source, the container-image
Dockerfiles, and the scenario sets — minus the generated outputs. Follow the steps
below top to bottom.

## What's in here
```
build.sh Makefile go.mod go.sum   # build the concap binary (Go 1.22)
cmd/  internal/                   # concap framework source
images/                           # custom-image Dockerfiles + preload.sh
setup.sh                          # one-shot: kubeconfig + build binary + build images + preload
sshCIC/ benignSSH/ moreBenignSSH/ moreMaliciousSSH/ example/
                                  # scenario sets: each has scenarios/ + processingpods/
CONCAP-UPSTREAM.md                # the upstream repo README (scenario/filter/pod format reference)
```
Each set's `scenarios/*.yaml` is one simulation; `processingpods/*.yaml` are the
flow exporters run against each capture. `completed/` output dirs are **not**
included — they are produced by running (step 4).

The four SSH sets use four custom images (`concap-ssh-tools`, `concap-paramiko`,
`concap-patator`, `concap-cicflowmeter-improved`) plus external images
(`rastasheep/ubuntu-sshd`, `vanhauser/hydra`, `instrumentisto/nmap`,
`metasploit-framework`, and the exporter images). `images/scan-tools` and
`images/scan-target` are left in `images/` but are **not used** by any included set
(they served the scanning scenarios, which aren't in this package).

## Prerequisites (install these first)
- **k3s** — `curl -sfL https://get.k3s.io | sh -` (the image pipeline is k3s-specific).
- **Docker** — to build/pull images before importing them into k3s.
- **Go 1.22+** — to build the `concap` binary.
- **kubectl** — to check the cluster.

## 1–3. Automated setup
From inside this directory:
```sh
bash setup.sh
```
`setup.sh` does, in order (steps 1 and 4 use `sudo`):
1. **kubeconfig** — copies k3s's root-only `/etc/rancher/k3s/k3s.yaml` to
   `~/.kube/config` (concap reads that path, hard-coded). Without it concap fails at
   startup.
2. **Build** the `concap` binary (`./build.sh`).
3. **Build the custom images** — `concap-ssh-tools`, `concap-patator`,
   `concap-paramiko` from `images/<name>`; plus `concap-cicflowmeter-improved`, which
   builds from an **external fork source** at `~/cicflow_improved` and is skipped if
   that source isn't present.
4. **Preload** — `images/preload.sh` pulls the external images (ubuntu-sshd, hydra,
   metasploit, nmap, rustiflow, tcpdump, argus, nfstream, cicflowmeter, iproute2) and
   imports them plus the custom images into k3s containerd. (It also tries to import
   `concap-scan-tools`/`concap-scan-target`; those print a harmless `LOAD FAILED`
   since they aren't built and aren't needed here.)

Prefer to do it by hand? Run those four steps' commands yourself — they're exactly
the body of `setup.sh`.

## 4. Run the simulations
One invocation per set; results land in `<set>/completed/<scenario>/*.csv`
(one CSV per processing pod):
```sh
./concap --dir ./sshCIC            -w 4    # malicious SSH brute-force
./concap --dir ./benignSSH         -w 4    # benign SSH
./concap --dir ./moreBenignSSH     -w 4
./concap --dir ./moreMaliciousSSH  -w 4
./concap --dir ./example           -w 1    # small mixed demo (pulls a few extra public images)
# one scenario only:  ./concap --dir ./moreMaliciousSSH -s <file>.yaml
```

## Notes
- **`-w N`** = N scenarios in parallel (default 1). `-w 4` is a safe single-node
  default; processing pods write per-scenario paths, so concurrency is safe.
- **Primary output** is `rustiflow-cic.csv` per scenario (the exporter the analysis
  uses); the others run alongside. A healthy scenario leaves one CSV per processing
  pod; an **empty** `completed/<scenario>/` means it errored — check the run log.
- **Never edit the `network:` block** in any scenario — identical tc/netem across
  benign and malicious is what keeps the classes separated only by behaviour.
- **nmap** scenarios run `-sT -Pn --unprivileged`, so they never need `CAP_NET_RAW`.
- Scenario **filenames encode their knobs**; the per-set READMEs
  (`moreBenignSSH/README.md`, `moreMaliciousSSH/README.md`, `benignSSH/README.md`)
  and `CONCAP-UPSTREAM.md` explain the format.
- If you don't need the `cicflowmeter-improved` exporter (the one custom image that
  needs an external source), delete `processingpods/cicflowmeter-improved.yaml` from
  each set before running.
