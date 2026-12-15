package scenarios

import (
	"strings"
	"testing"
)

func TestGetTCCommandWithoutShapingShowsInitialQdisc(t *testing.T) {
	command := (&Network{}).GetTCCommand()

	if strings.Contains(command, "qdisc after") {
		t.Fatalf("GetTCCommand() unexpectedly logged post-shaping qdisc: %q", command)
	}

	for _, check := range []string{
		"printf 'qdisc before:\\n'",
		"tc qdisc show dev eth0",
		"ip link set dev eth0 gso_max_size $MTU gro_max_size $MTU",
	} {
		if !strings.Contains(command, check) {
			t.Fatalf("GetTCCommand() missing %q in %q", check, command)
		}
	}
}

func TestGetTCCommandClampsOffloadsRegardlessOfShaping(t *testing.T) {
	// The offload clamp must be emitted whether or not tc shaping is configured, and
	// must bound both the send side (gso_max_size) and receive side (gro_max_size).
	for name, n := range map[string]*Network{
		"no shaping":   {},
		"with shaping": {Bandwidth: "1gbit", QueueSize: "100ms", Delay: "1ms", Jitter: "1ms", Loss: ".01%"},
	} {
		command := n.GetTCCommand()
		if !strings.Contains(command, "ip link set dev eth0 gso_max_size $MTU gro_max_size $MTU") {
			t.Fatalf("[%s] GetTCCommand() missing offload clamp in %q", name, command)
		}
	}
}

func TestGetTCCommandWithShapingShowsUpdatedQdisc(t *testing.T) {
	command := (&Network{
		Bandwidth:    "100mbit",
		QueueSize:    "100ms",
		Limit:        "10000",
		Delay:        "100ms",
		Jitter:       "20ms",
		Distribution: "normal",
		Seed:         "7",
	}).GetTCCommand()

	checks := []string{
		"printf 'qdisc before:\\n'",
		"tc qdisc show dev eth0",
		"tc qdisc replace dev eth0 root handle 1: tbf rate 100mbit burst 62500 latency 100ms",
		"tc qdisc replace dev eth0 parent 1:1 netem limit 10000 delay 100ms 20ms distribution normal seed 7",
		"printf 'qdisc after:\\n'",
	}

	for _, check := range checks {
		if !strings.Contains(command, check) {
			t.Fatalf("GetTCCommand() missing %q in %q", check, command)
		}
	}

	if strings.Count(command, "tc qdisc show dev eth0") != 2 {
		t.Fatalf("GetTCCommand() should show qdisc twice, got %q", command)
	}
}
