#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Check the sandbox's upload-host egress policy without uploading anything.

The publisher expects the host to be reachable; the builder expects it to be
blocked. This sends an HTTPS HEAD request without credentials or artifact data.
"""

import errno
import http.client
import socket
import ssl
import sys

# The allowed request must get an HTTP response over verified TLS. A denied
# request must fail fast or return the policy proxy's HTTP 403.
host, expectation = sys.argv[1:]
conn = http.client.HTTPSConnection(host, timeout=8)
try:
    conn.request("HEAD", "/legacy/")
    status = conn.getresponse().status
    detail = f"{host} responded over HTTPS with HTTP {status}"
    reached = status != 403
except OSError as exc:
    if not isinstance(exc, (ConnectionError, socket.gaierror, ssl.SSLEOFError)):
        if exc.errno not in {errno.EHOSTUNREACH, errno.ENETUNREACH}:
            raise
    detail = f"Connection to {host} failed ({type(exc).__name__}): {exc}"
    reached = False
finally:
    conn.close()
print(detail)
sys.exit(reached != (expectation == "reachable"))
