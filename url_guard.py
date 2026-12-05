"""SSRF guard for caller-supplied URLs — split out of server.py to keep it small."""
import ipaddress
import socket
import time
from urllib.parse import urlparse

from fastapi import HTTPException

_DNS_RETRY_DELAY_S = 0.5


def assert_public_url(raw: str, field: str, allow_private: bool = False):
    """Reject non-http(s) schemes and private/loopback/link-local/reserved hosts.

    Guards the SSRF surface: /solve navigates and fetches caller-supplied URLs from
    the server's browser session (credentials:'include'). A resolver failure is
    retried once, then reported as 502 (transport) rather than 400 (bad input).
    ponytail: validate-then-fetch has a DNS-rebinding TOCTOU window; add pinned
    resolution if it matters. The retry sleeps synchronously — it blocks the event
    loop for 0.5 s during a resolver outage; make it async if that ever matters.
    """
    if not raw:
        return
    u = urlparse(raw)
    if u.scheme not in ("http", "https"):
        raise HTTPException(400, f"{field}: only http/https URLs allowed")
    host = u.hostname
    if not host:
        raise HTTPException(400, f"{field}: URL has no host")
    if allow_private:
        return
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror:
        # A resolver failure is a transport problem, not bad input: retry once, then
        # answer 502 so callers can tell an outage (502) from a rejected URL (400).
        time.sleep(_DNS_RETRY_DELAY_S)
        try:
            infos = socket.getaddrinfo(host, None)
        except socket.gaierror:
            raise HTTPException(502, f"{field}: DNS resolution failed for {host}")
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if (ip.is_private or ip.is_loopback or ip.is_link_local
                or ip.is_reserved or ip.is_multicast or ip.is_unspecified):
            raise HTTPException(400, f"{field}: private/loopback host blocked")
