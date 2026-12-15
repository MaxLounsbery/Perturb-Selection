# Improved CICFlowMeter (DistriNet WTMC2021 fork) packaged as a concap processing pod.
#
# Build context is the cicflow_improved source tree:
#   docker build -f images/cicflowmeter-improved/Dockerfile \
#     -t concap-cicflowmeter-improved:1.0 ~/cicflow_improved
# or just run images/cicflowmeter-improved/build.sh
#
# The runtime layer reuses the base of the stock cicflowmeter processing pod, so
# pcapfix/reordercap/openjdk8 are already present and the two pods differ only in
# the flow meter build they run. The improved build lives beside the stock one at
# /CICFlowMeter-improved so both remain runnable from this image.
FROM eclipse-temurin:8-jdk AS builder

COPY . /CICFlowMeter/
WORKDIR /CICFlowMeter

# The gradle 4.2 wrapper needs Java 8. installDist lays out bin/ + lib/ directly,
# including the prebuilt jnetpcap .so files that cfm loads via
# -Djava.library.path=../lib/native
RUN ./gradlew --no-daemon installDist

FROM ghcr.io/idlab-discover/concap/cicflowmeter:tools-1.0.0

COPY --from=builder /CICFlowMeter/build/install/CICFlowMeter /CICFlowMeter-improved

WORKDIR /CICFlowMeter-improved/bin
ENTRYPOINT []
