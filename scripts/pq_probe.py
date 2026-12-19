"""Does a host accept post-quantum TLS key exchange?

    python scripts/pq_probe.py                 # the browser-facing hosts
    python scripts/pq_probe.py example.com ... # any others

Sends a TLS 1.3 ClientHello that lists the group under test with an EMPTY
key_share. A server that supports the group must answer with a
HelloRetryRequest naming it; one that does not sends an alert (or, for AWS's
TLS stack, sometimes just goes quiet for a while). No keys are generated and
no handshake is completed, so this needs nothing beyond the standard library -
which matters because OpenSSL only learned ML-KEM in 3.5.

Exits 1 if any host refuses X25519MLKEM768, the hybrid every current browser
offers. Background: terraform/api_edge.tf.
"""
import os
import socket
import struct
import sys

DEFAULT_HOSTS = [
    "rl.safezoneaitech.com",                # pages
    "rl-api.safezoneaitech.com",            # API front door
    "cognito-idp.eu-west-2.amazonaws.com",  # sign-in
]

X25519, SECP256R1, X25519MLKEM768 = 0x001D, 0x0017, 0x11EC
NAMES = {X25519: "x25519", SECP256R1: "secp256r1", X25519MLKEM768: "X25519MLKEM768"}
HRR_RANDOM = bytes.fromhex(
    "CF21AD74E59A6111BE1D8C021E65B891C2A211167ABB8C5E079E09E2C8A8339C"
)


def _ext(kind, body):
    return struct.pack("!HH", kind, len(body)) + body


def _client_hello(host, groups):
    name = host.encode()
    sni = struct.pack("!H", len(name) + 3) + b"\x00" + struct.pack("!H", len(name)) + name
    grp = b"".join(struct.pack("!H", g) for g in groups)
    sigs = b"".join(struct.pack("!H", s) for s in
                    (0x0403, 0x0503, 0x0603, 0x0804, 0x0805, 0x0806, 0x0401, 0x0501, 0x0601))
    alpn = b"\x02h2\x08http/1.1"
    exts = (
        _ext(0, sni)
        + _ext(10, struct.pack("!H", len(grp)) + grp)
        + _ext(13, struct.pack("!H", len(sigs)) + sigs)
        + _ext(16, struct.pack("!H", len(alpn)) + alpn)
        + _ext(43, b"\x02\x03\x04")   # TLS 1.3 only
        + _ext(51, b"\x00\x00")       # empty key_share: the server must name a group
    )
    body = (
        b"\x03\x03" + os.urandom(32)
        + b"\x20" + os.urandom(32)
        + b"\x00\x06\x13\x01\x13\x02\x13\x03"
        + b"\x01\x00"
        + struct.pack("!H", len(exts)) + exts
    )
    handshake = b"\x01" + struct.pack("!I", len(body))[1:] + body
    return b"\x16\x03\x01" + struct.pack("!H", len(handshake)) + handshake


def _recv(sock, n):
    buf = b""
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("closed")
        buf += chunk
    return buf


def picked_group(host, groups, timeout=8):
    """The group the server chose out of `groups`, or None if it took none."""
    try:
        with socket.create_connection((host, 443), timeout=timeout) as sock:
            sock.sendall(_client_hello(host, groups))
            kind, _, length = struct.unpack("!BHH", _recv(sock, 5))
            data = _recv(sock, length)
    except socket.gaierror:
        raise
    except (OSError, ConnectionError):
        return None                      # reset or silence = refused
    if kind != 0x16 or data[0] != 2:     # an alert, not a ServerHello
        return None
    p = 4 + 2
    if data[p:p + 32] != HRR_RANDOM:
        return None
    p += 32
    p += 1 + data[p]                     # session id
    p += 2 + 1                           # cipher suite, compression
    end = p + 2 + struct.unpack("!H", data[p:p + 2])[0]
    p += 2
    while p < end:
        kind, length = struct.unpack("!HH", data[p:p + 4])
        p += 4
        if kind == 51:
            return struct.unpack("!H", data[p:p + 2])[0]
        p += length
    return None


def main(hosts):
    failed = False
    for host in hosts:
        try:
            pq = picked_group(host, [X25519MLKEM768]) == X25519MLKEM768
            # Classical groups listed first: which does the server prefer?
            pref = picked_group(host, [X25519, SECP256R1, X25519MLKEM768])
        except socket.gaierror:
            print(f"{host:48s} does not resolve")
            failed = True
            continue
        verdict = "post-quantum OK" if pq else "CLASSICAL ONLY"
        print(f"{host:48s} {verdict:16s} prefers {NAMES.get(pref, pref)}")
        failed = failed or not pq
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or DEFAULT_HOSTS))
