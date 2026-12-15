#!/bin/sh
# concap-scan-target entrypoint.
#
# Presents a *controllable, realistic* port landscape for port-scanning scenarios,
# so the open/closed/filtered outcome is one env-driven knob:
#
#   open      a socat listener answers WITH A REALISTIC SERVICE BANNER, so version
#             detection (-sV / -A) can ascertain the service; SYN/connect scans see open
#   closed    no listener; the kernel replies RST
#   filtered  iptables DROP swallows the SYN -> scanner sees silence (needs privileged)
#
# Env:
#   OPEN_TCP    comma/space list of TCP ports to open (each served with a banner if known)
#   OPEN_UDP    comma/space list of UDP ports to open (reply with a byte so nmap marks them open)
#   FILTER_TCP  comma/space list of TCP ports/ranges (a-b or a:b) to DROP (filtered)
#
# READINESS: this container is not probed over the network. After listeners + firewall
# are in place it touches /ready; the pod's startupProbe is `exec: cat /ready`, run by the
# kubelet THROUGH the container runtime (immune to the DROP), so readiness needs no open
# port and the entire scanned range is free to be genuinely open/closed/filtered.
set -u

OPEN_TCP="${OPEN_TCP:-}"
OPEN_UDP="${OPEN_UDP:-}"
FILTER_TCP="${FILTER_TCP:-}"

spaces() { echo "$1" | tr ',' ' '; }
iptrange() { echo "$1" | tr '-' ':'; }

# Write a realistic service banner file for a well-known port. Server-speaks-first
# protocols (ssh/ftp/smtp/pop3/imap) get their greeting line; http(s) get a canned
# response carrying a Server: header. Returns 1 (no banner) for other ports, which then
# just accept the connection (open, but no service string) -- realistic for a bare port.
banner_file() {
	p="$1"
	case "$p" in
	21)       printf '220 (vsFTPd 3.0.5)\r\n' > "/tmp/banner.$p" ;;
	22)       printf 'SSH-2.0-OpenSSH_8.9p1 Debian-3\r\n' > "/tmp/banner.$p" ;;
	25|587)   printf '220 mail.example.com ESMTP Postfix (Ubuntu)\r\n' > "/tmp/banner.$p" ;;
	110)      printf '+OK POP3 ready\r\n' > "/tmp/banner.$p" ;;
	143)      printf '* OK [CAPABILITY IMAP4rev1] Dovecot ready\r\n' > "/tmp/banner.$p" ;;
	80|8080)  printf 'HTTP/1.1 200 OK\r\nServer: Apache/2.4.52 (Ubuntu)\r\nContent-Type: text/html\r\nContent-Length: 0\r\nConnection: close\r\n\r\n' > "/tmp/banner.$p" ;;
	443|8443) printf 'HTTP/1.1 400 Bad Request\r\nServer: nginx/1.24.0\r\nContent-Type: text/html\r\nContent-Length: 0\r\nConnection: close\r\n\r\n' > "/tmp/banner.$p" ;;
	*)        return 1 ;;
	esac
	return 0
}

echo "[scan-target] open_tcp=[$(spaces "$OPEN_TCP")] open_udp=[$(spaces "$OPEN_UDP")] filter_tcp=[$(spaces "$FILTER_TCP")]"

for p in $(spaces "$OPEN_TCP"); do
	[ -n "$p" ] || continue
	banner_file "$p" || true   # writes /tmp/banner.$p if a banner is known, else nothing
	# Send the banner (if any), then HOLD the connection open (read + discard) until the
	# client closes. Holding is realistic AND lets low-and-slow scanners keep a single flow
	# alive across their delayed packets, so cicflowmeter records idle time between them
	# (a bannerless port just holds with no greeting).
	socat -d TCP-LISTEN:"$p",fork,reuseaddr,backlog=64 \
		EXEC:"/bin/sh -c 'cat /tmp/banner.$p 2>/dev/null; exec cat >/dev/null'" 2>/dev/null &
done

for p in $(spaces "$OPEN_UDP"); do
	[ -n "$p" ] || continue
	# reply with a byte so the port reads as "open" rather than "open|filtered"
	socat -d UDP-LISTEN:"$p",fork,reuseaddr SYSTEM:"printf 'concap\n'" 2>/dev/null &
done

if [ -n "$FILTER_TCP" ]; then
	if ! iptables -L -n >/dev/null 2>&1; then
		echo "[scan-target] WARNING: iptables unavailable (set 'privileged: true' on the target); FILTER_TCP ignored" >&2
	else
		for p in $(spaces "$FILTER_TCP"); do
			[ -n "$p" ] || continue
			iptables -A INPUT -p tcp --dport "$(iptrange "$p")" -j DROP
		done
		echo "[scan-target] iptables INPUT chain:"
		iptables -S INPUT
	fi
fi

# Signal readiness only after listeners + firewall are in place (see header).
: > /ready

# Never exit: the pod must stay up (RestartPolicy=Never) for the whole scenario.
exec tail -f /dev/null
