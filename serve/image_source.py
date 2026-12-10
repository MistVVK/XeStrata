# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Image, document, and video source security policy and bounded readers.

Local requests (loopback peer with no proxy forwarding headers, loopback Host,
and no Origin / non-``none`` Sec-Fetch-Site) may read local files and URLs
subject to safety checks (regular files only, FIFO non-blocking open, UNC /
Windows device name refusal, size and wall-clock caps).

Remote requests (non-loopback peer, proxied, web page Origin/Sec-Fetch-Site, or
``--image-remote-only``) may use ``data:`` URLs plus only the hosts allowed via
``--image-url-host`` (DNS-pinned to public addresses, no redirects, no proxy)
and files resolving strictly under ``--image-dir`` (fd-relative ``O_NOFOLLOW``).
"""
from __future__ import annotations

import base64
import contextlib
import errno
import http.client
import ipaddress
import ntpath
import os
import queue
import re
import socket
import ssl
import stat
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, replace
from typing import Any, Callable, Iterator

IMAGE_MAX_BYTES = 32 << 20
DOCUMENT_MAX_BYTES = 64 << 20
VIDEO_MAX_BYTES = 1 << 30
READ_TIMEOUT_S = 60.0
USER_AGENT = "xestrata"
USAGE = "an image must be a data: URL, an http(s) URL or a local file path"
POLICY = "image source refused by server policy"
DATA_WORKS = "A data: URL always works."

FORWARDING_HEADERS = frozenset((
    "forwarded", "via", "x-real-ip", "x-client-ip", "client-ip", "true-client-ip", "x-cluster-client-ip",
    "cf-connecting-ip", "fastly-client-ip", "x-originating-ip", "x-remote-ip", "x-remote-addr", "x-host",
    "x-proxyuser-ip", "wl-proxy-client-ip", "proxy-connection",
))
FORWARDING_PREFIXES = (
    "x-forwarded-", "x-original-", "x-envoy-", "x-amzn-", "x-azure-", "x-appengine-", "cf-", "tailscale-",
)

WHY_REMOTE = {
    "peer": "this client is not on the server's machine",
    "no-peer": "the client's address is unknown",
    "forwarded": "the request came through a proxy",
    "headers": "the request's headers are malformed",
    "host": "the request's Host is not a loopback name",
    "origin": "the request came from a web page",
    "remote-only": "the server treats every client as remote (--image-remote-only)",
}

_SCHEME = re.compile(r"[a-z][a-z0-9+.-]+://")
_ENTRY = re.compile(r"(\[[0-9a-f:.]+\]|[a-z0-9._-]+)(?::([0-9]{1,5}))?")
_UNSAFE_URL = re.compile(r"[^\x21-\x7e]|\\")
_WS = {ord(c): None for c in " \t\r\n\f\v"}

_V4_NOT_PUBLIC = tuple(ipaddress.ip_network(n) for n in (
    "0.0.0.0/8", "10.0.0.0/8", "100.64.0.0/10", "127.0.0.0/8", "169.254.0.0/16", "172.16.0.0/12",
    "192.0.0.0/24", "192.0.2.0/24", "192.31.196.0/24", "192.52.193.0/24", "192.88.99.0/24",
    "192.168." + "0.0/16",
    "192.175.48.0/24", "198.18.0.0/15", "198.51.100.0/24", "203.0.113.0/24", "224.0.0.0/4", "240.0.0.0/4",
))
_V6_UNICAST = ipaddress.ip_network("2000::/3")
_V6_NOT_PUBLIC = tuple(ipaddress.ip_network(n) for n in (
    "2001::/23", "2001:db8::/32", "2002::/16", "2620:4f:8000::/48", "3fff::/20",
))
_NT_RESERVED = {
    "CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$",
    *(f"{d}{n}" for d in ("COM", "LPT") for n in (*"0123456789", "\u00b9", "\u00b2", "\u00b3")),
}

_request_state = threading.local()


@dataclass(frozen=True)
class Kind:
    """Resource kind: noun for messages, module-constant name for byte cap, and usage text."""
    noun: str
    cap: str
    usage: str

    @property
    def max_bytes(self) -> int:
        return int(globals()[self.cap])


IMAGE = Kind("image", "IMAGE_MAX_BYTES", USAGE)
DOCUMENT = Kind("document", "DOCUMENT_MAX_BYTES",
                "a document must be a data: URL, an http(s) URL or a local file path")
VIDEO = Kind("video", "VIDEO_MAX_BYTES", "a video must be a data: URL, an http(s) URL or a local file path")


@dataclass(frozen=True)
class ImageSources:
    """Effective media/document source policy for a server or single request."""
    url_hosts: tuple[tuple[str, int | None], ...] = ()
    dirs: tuple[str, ...] = ()
    remote_only: bool = False
    local: bool = False
    why: str = "no-peer"
    peer: str = ""


class ImageRefused(ValueError):
    """A refused or failed source: message for the client, ``log_line`` for server logs."""

    def __init__(self, message: str, log_line: str) -> None:
        super().__init__(message)
        self.log_line = log_line


@contextlib.contextmanager
def sources_context(allowed: ImageSources | None) -> Iterator[None]:
    """Bind ``allowed`` as the active request's source policy on this thread."""
    prev = getattr(_request_state, "allowed", None)
    _request_state.allowed = allowed
    try:
        yield
    finally:
        _request_state.allowed = prev


def current_sources() -> ImageSources | None:
    """Active request's source policy on this thread, or None outside a policy-managed request."""
    return getattr(_request_state, "allowed", None)


def shown(text: Any) -> str:
    """Format client-supplied text as a short single-line ASCII representation for logs."""
    return ascii(str(text)[:200])


def _host_name(value: Any) -> str:
    v = (str(value) if value is not None else "").strip().lower()
    if v.startswith("["):
        name, sep, rest = v[1:].partition("]")
        return name if sep and (not rest or (rest[:1] == ":" and rest[1:].isdigit())) else ""
    if v.count(":") == 1:
        v, port = v.split(":")
        if not port.isdigit():
            return ""
    elif ":" in v:
        return v
    v = v.rstrip(".")
    return v if v and all(c.isalnum() or c in "-._" for c in v) else ""


def is_ip(name: str) -> bool:
    try:
        ipaddress.ip_address(name)
        return True
    except ValueError:
        return False


def _canonical_host(host: str) -> str:
    try:
        return str(ipaddress.ip_address(host))
    except ValueError:
        return host


def peer_of(client_address: Any) -> str:
    try:
        return str(client_address[0])
    except (TypeError, IndexError, KeyError):
        return ""


def loopback_peer(address: Any) -> bool:
    try:
        ip = ipaddress.ip_address(str(address))
    except ValueError:
        return False
    mapped = getattr(ip, "ipv4_mapped", None)
    return bool((mapped or ip).is_loopback)


def _loopback_host(host: Any) -> bool:
    name = _host_name(host)
    return name == "localhost" or loopback_peer(name) or name in ("0.0.0.0", "::")


def _header_get_all(headers: Any, name: str) -> list[str]:
    if hasattr(headers, "get_all"):
        vals = headers.get_all(name)
        return list(vals) if vals else []
    val = headers.get(name) if hasattr(headers, "get") else None
    return [val] if val is not None else []


def remote_reason(client_address: Any, headers: Any) -> str:
    """Return ``""`` if the request is provably local to this machine, else the reason it is remote."""
    peer = peer_of(client_address)
    if not peer:
        return "no-peer"
    if not loopback_peer(peer):
        return "peer"
    if headers is None:
        return "headers"
    if getattr(headers, "defects", None):
        return "headers"
    get_payload = getattr(headers, "get_payload", None)
    if callable(get_payload) and get_payload():
        return "headers"
    names = [str(k).lower().replace("_", "-") for k in headers.keys()]
    if any(n in FORWARDING_HEADERS or n.startswith(FORWARDING_PREFIXES) for n in names):
        return "forwarded"
    hosts = _header_get_all(headers, "Host")
    if len(hosts) != 1 or not _loopback_host(hosts[0]):
        return "host"
    if _header_get_all(headers, "Origin") or any(
        str(v).strip().lower() != "none" for v in _header_get_all(headers, "Sec-Fetch-Site")
    ):
        return "origin"
    return ""


def policy_for_request(base: ImageSources, client_address: Any, headers: Any) -> ImageSources:
    """Evaluate ``base`` server settings for one incoming HTTP request."""
    why = "remote-only" if base.remote_only else remote_reason(client_address, headers)
    return replace(base, local=not why, why=why, peer=peer_of(client_address))


def parse_url_host(text: str) -> tuple[str, int | None]:
    """Parse ``HOST`` or ``HOST:PORT`` (``[ADDR]`` for IPv6) with no wildcards."""
    m = _ENTRY.fullmatch(text.strip().lower())
    port = int(m.group(2)) if m and m.group(2) else None
    host = m.group(1) if m else ""
    if not host or host[0] == "." or host[-1] == "." or ".." in host or (port is not None and not 0 < port < 65536):
        raise ValueError(f"expected HOST or HOST:PORT, not {text!r}")
    if host.startswith("["):
        try:
            host = str(ipaddress.IPv6Address(host[1:-1]))
        except ValueError:
            raise ValueError(f"expected HOST or HOST:PORT, not {text!r}") from None
    return _canonical_host(host), port


def image_sources_of(hosts: Any = (), dirs: Any = (), remote_only: bool = False) -> ImageSources:
    """Build server-level ``ImageSources`` from CLI/config entries. Raises ``ValueError`` on invalid entries."""
    out_dirs: list[str] = []
    for d in dirs:
        if not isinstance(d, str) or not d.strip():
            raise ValueError(f"--image-dir {d!r}: expected a directory path")
        real = os.path.realpath(os.path.expanduser(d))
        if not os.path.isdir(real):
            raise ValueError(f"--image-dir {d}: not a directory")
        out_dirs.append(real)
    out_hosts: list[tuple[str, int | None]] = []
    for h in hosts:
        if not isinstance(h, str) or not h.strip():
            raise ValueError(f"--image-url-host {h!r}: expected HOST or HOST:PORT")
        out_hosts.append(parse_url_host(h))
    return ImageSources(
        url_hosts=tuple(dict.fromkeys(out_hosts)),
        dirs=tuple(dict.fromkeys(out_dirs)),
        remote_only=bool(remote_only),
    )


def is_public_address(text: str) -> bool:
    """True when ``text`` is a globally routable public IPv4 or IPv6 address (Python-version independent)."""
    try:
        ip = ipaddress.ip_address(text)
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv4Address):
        return not any(ip in net for net in _V4_NOT_PUBLIC)
    if ip.ipv4_mapped is not None:
        return False
    return not ip.scope_id and ip in _V6_UNICAST and not any(ip in net for net in _V6_NOT_PUBLIC)


def network_path(path: str) -> bool:
    r"""True for UNC or NT device paths (``\\host\share``, ``//host/share``, ``\\?\``, ``\??\``)."""
    p = path.replace("/", "\\")
    return p.startswith("\\\\") or p.startswith("\\??\\")


def _refused(allowed: ImageSources, what: str, detail: str = "") -> ImageRefused:
    why = WHY_REMOTE.get(allowed.why, WHY_REMOTE["no-peer"])
    return ImageRefused(
        f"{POLICY}: {why}, {what}. {DATA_WORKS}",
        f"{POLICY}: peer={shown(allowed.peer)} why={allowed.why} {detail}".rstrip(),
    )


def _failed(allowed: ImageSources, message: str, detail: str = "") -> ImageRefused:
    return ImageRefused(message, f"{message}: peer={shown(allowed.peer)} {detail}".rstrip())


def _local_failed(allowed: ImageSources, message: str, source: str, reason: str = "") -> ImageRefused:
    said = f"{message} ({reason})" if reason else message
    return ImageRefused(f"{said}: {shown(source)}", f"{message}: peer={shown(allowed.peer)}")


def _url_host(source: str) -> str:
    try:
        return shown(urllib.parse.urlsplit(source).hostname or "")
    except ValueError:
        return "''"


# ------------------------------------------------------------------------------------------------ data: URLs
def _read_data(source: str, kind: Kind = IMAGE) -> bytes:
    head, comma, payload = source.partition(",")
    if not comma:
        raise ValueError("a data: URL needs a comma before its payload")
    if ";base64" not in head.lower():
        raise ValueError("a data: URL must be base64")
    payload = payload.translate(_WS)
    if not payload:
        raise ValueError("a data: URL's payload is empty")
    if len(payload) > (kind.max_bytes + 2) // 3 * 4:
        raise ValueError(f"the {kind.noun} is larger than {kind.max_bytes >> 20} MiB")
    try:
        return base64.b64decode(payload, validate=True)
    except ValueError:
        raise ValueError("a data: URL's payload is not valid base64") from None


# ------------------------------------------------------------------------------------------------ files
def file_url_path(source: str, windows: bool = os.name == "nt", relative: bool = False, decode: bool = True) -> str:
    """Decode a ``file:`` URL into a local path; refuse non-local hosts unless ``relative``."""
    rest = source[len("file:"):]
    if rest.startswith("//"):
        rest = rest[2:]
        drive = re.match(r"[A-Za-z]:[\\/]", rest)
        if rest[:10].lower() == "localhost/":
            rest = rest[9:]
        elif not rest.startswith("/") and not (windows and drive) and not relative:
            raise ValueError("a file: URL may not name another host")
    path = urllib.parse.unquote(rest) if decode else rest
    if windows and re.match(r"/[A-Za-z]:[\\/]", path):
        path = path[1:]
    return path


def windows_path_refused(path: str) -> bool:
    """True for unsafe Windows paths: UNC/device, drive-relative, ADS, reserved device names, trailing dots/spaces."""
    if not re.match(r"[A-Za-z]:[\\/]", path) or ntpath.splitdrive(path)[0][1:] != ":":
        return True
    for part in re.split(r"[\\/]", path[3:]):
        if part in ("", ".", ".."):
            continue
        if re.search(r'[:*?"<>|\x00-\x1f]', part) or part != part.rstrip(". "):
            return True
        if part.split(".")[0].rstrip(" ").upper() in _NT_RESERVED:
            return True
    return False


def _open_flags() -> int:
    # O_NONBLOCK prevents blocking forever on a FIFO; regular files ignore it.
    return (
        os.O_RDONLY
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_BINARY", 0)
        | getattr(os, "O_NOINHERIT", 0)
    )


def _read_handle(fd: int, limit: int) -> bytes:
    """Read an open regular-file descriptor up to ``limit`` bytes, always closing ``fd``."""
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise OSError(errno.EINVAL, "not a regular file")
        if info.st_size > limit:
            raise OverflowError
    except BaseException:
        os.close(fd)
        raise
    with os.fdopen(fd, "rb") as f:
        data = f.read(limit + 1)
    if len(data) > limit:
        raise OverflowError
    return data


def _read_local_file(source: str, allowed: ImageSources, kind: Kind = IMAGE, windows: bool = os.name == "nt") -> bytes:
    path = source
    if source[:6].lower() == "file:/":
        # Reject file://host/... before touching the filesystem (prevents NTLM/UNC lookups on Windows).
        if source[:7].lower() == "file://":
            rest = source[7:]
            host = re.split(r"[/\\]", rest, maxsplit=1)[0]
            if host and not re.fullmatch(r"[A-Za-z]:|localhost", host, re.IGNORECASE):
                raise ValueError(
                    f"a {kind.noun} file must be on this computer: network paths (\\\\host\\share, "
                    "//host/share, file://host/...) are not read"
                )
        path = file_url_path(source, windows=windows, relative=True)
        if "%" in source:
            literal = file_url_path(source, windows=windows, relative=True, decode=False)
            path = path if os.path.exists(path) or not os.path.exists(literal) else literal
    if not path:
        raise ValueError(kind.usage)
    if network_path(path):
        raise ValueError(
            f"a {kind.noun} file must be on this computer: network paths (\\\\host\\share, "
            "//host/share, file://host/...) are not read"
        )
    if windows and windows_path_refused(path):
        raise _local_failed(allowed, f"the {kind.noun} path is not allowed on Windows", path)
    try:
        if not stat.S_ISREG(os.stat(path).st_mode):
            raise _local_failed(allowed, f"the {kind.noun} path is not a regular file", path)
        return _read_handle(os.open(path, _open_flags()), kind.max_bytes)
    except ImageRefused:
        raise
    except FileNotFoundError:
        raise _local_failed(allowed, f"the {kind.noun} file does not exist", path) from None
    except OverflowError:
        raise _local_failed(allowed, f"the {kind.noun} is larger than {kind.max_bytes >> 20} MiB", path) from None
    except OSError as e:
        raise _local_failed(allowed, f"the {kind.noun} file could not be read", path, e.strerror or "error") from None


def _within(path: str, root: str) -> bool:
    path, root = os.path.normcase(path), os.path.normcase(root)
    return path == root or path.startswith(root.rstrip(os.sep) + os.sep)


def _open_under(root: str, real: str) -> int:
    """Open ``real`` beneath ``root`` using ``dir_fd`` + ``O_NOFOLLOW`` where available."""
    if os.open in os.supports_dir_fd and hasattr(os, "O_NOFOLLOW") and hasattr(os, "O_DIRECTORY"):
        parts = [p for p in os.path.relpath(real, root).split(os.sep) if p != "."]
        through = getattr(os, "O_PATH", os.O_RDONLY) | os.O_DIRECTORY | os.O_CLOEXEC
        walk = through | os.O_NOFOLLOW
        at = os.open(root, through)
        try:
            for part in parts[:-1]:
                below = os.open(part, walk, dir_fd=at)
                os.close(at)
                at = below
            return os.open(parts[-1], _open_flags() | os.O_NOFOLLOW, dir_fd=at)
        finally:
            os.close(at)
    fd = os.open(real, _open_flags())
    try:
        if os.path.samestat(os.fstat(fd), os.stat(real)) and _within(os.path.realpath(real), root):
            return fd
    except OSError:
        pass
    os.close(fd)
    raise PermissionError(errno.EACCES, "the path changed while it was opened")


def _read_allowed_file(
    source: str, allowed: ImageSources, windows: bool = os.name == "nt", kind: Kind = IMAGE,
) -> bytes:
    """Read a file for a remote client only if it resolves strictly under an ``--image-dir``."""
    refused = _refused(
        allowed,
        "and the path is not a file under the directories allowed with --image-dir"
        if allowed.dirs else "so a file path needs --image-dir on the server",
        "kind=path",
    )
    if not allowed.dirs:
        raise refused
    try:
        path = file_url_path(source, windows) if source[:6].lower() == "file:/" else source
        if "\x00" in path or network_path(path) or not os.path.isabs(path) or (windows and windows_path_refused(path)):
            raise refused
        real = os.path.realpath(path)
        root = next((r for r in allowed.dirs if _within(real, r)), None)
        if root is None or real == root:
            raise refused
        return _read_handle(_open_under(root, real), kind.max_bytes)
    except OverflowError:
        raise _failed(allowed, f"the {kind.noun} is larger than {kind.max_bytes >> 20} MiB", "kind=path") from None
    except (OSError, ValueError) as e:
        if e is refused:
            raise
        raise refused from None


# ------------------------------------------------------------------------------------------------ URLs
class _Watch:
    """Track sockets of one read so a deadline timeout can force-close them from another thread."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.socks: list[socket.socket] = []
        self.closed = False

    def add(self, sock: socket.socket) -> None:
        dup = sock.dup()
        with self.lock:
            if not self.closed:
                self.socks.append(dup)
                return
        self._end(dup)

    def close(self) -> None:
        with self.lock:
            self.closed = True
            socks, self.socks = self.socks, []
        for sock in socks:
            self._end(sock)

    @staticmethod
    def _end(sock: socket.socket) -> None:
        with contextlib.suppress(OSError):
            sock.shutdown(socket.SHUT_RDWR)
        sock.close()


class _Watched:
    watch: _Watch

    def do_open(self, http_class: Any, req: Any, **kw: Any) -> Any:
        def make(host: str, **args: Any) -> Any:
            conn = http_class(host, **args)
            create = conn._create_connection

            def watched(*a: Any, **k: Any) -> socket.socket:
                sock = create(*a, **k)
                self.watch.add(sock)
                return sock

            conn._create_connection = watched
            return conn

        return super().do_open(make, req, **kw)  # type: ignore[misc]


class _WatchedHTTP(_Watched, urllib.request.HTTPHandler):
    pass


class _WatchedHTTPS(_Watched, urllib.request.HTTPSHandler):
    pass


def _read_response(r: Any, limit: int) -> bytes:
    parts: list[bytes] = []
    total = 0
    while True:
        piece = r.read1(1 << 16) if hasattr(r, "read1") else r.read(1 << 16)
        if not piece:
            if getattr(r, "length", None):
                raise http.client.IncompleteRead(b"", r.length)
            return b"".join(parts)
        total += len(piece)
        if total > limit:
            raise OverflowError
        parts.append(piece)


def _read_local_url(source: str, allowed: ImageSources, watch: _Watch, kind: Kind = IMAGE) -> bytes:
    req = urllib.request.Request(source, headers={"User-Agent": USER_AGENT})
    handlers: tuple[Any, Any] = (_WatchedHTTP(), _WatchedHTTPS())
    for handler in handlers:
        handler.watch = watch
    try:
        with urllib.request.build_opener(*handlers).open(req, timeout=READ_TIMEOUT_S) as r:
            return _read_response(r, kind.max_bytes)
    except OverflowError:
        raise _local_failed(allowed, f"the {kind.noun} is larger than {kind.max_bytes >> 20} MiB", source) from None
    except urllib.error.HTTPError as e:
        e.close()
        raise _local_failed(allowed, f"the {kind.noun} URL answered HTTP {e.code}", source) from None
    except (OSError, http.client.HTTPException, ValueError) as e:
        reason = getattr(e, "reason", None) or e
        raise _local_failed(allowed, f"the {kind.noun} URL could not be read", source, shown(reason)) from None


def _resolve(host: str, port: int) -> list[str]:
    infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    return list(dict.fromkeys(str(info[4][0]) for info in infos))


def _connect(ip: str, port: int, timeout: float) -> socket.socket:
    family = socket.AF_INET6 if ":" in ip else socket.AF_INET
    sock = socket.socket(family, socket.SOCK_STREAM)
    try:
        sock.settimeout(timeout)
        sock.connect((ip, port))
        return sock
    except BaseException:
        sock.close()
        raise


def _tls_context() -> ssl.SSLContext:
    return ssl.create_default_context()


class _PinnedConnection(http.client.HTTPConnection):
    """Connect directly to pre-validated IP addresses while keeping original Host and TLS SNI."""

    def __init__(
        self, host: str, port: int, addresses: list[str],
        tls: ssl.SSLContext | None, timeout: float, watch: _Watch,
    ) -> None:
        super().__init__(host, port=port, timeout=timeout)
        self.addresses = addresses
        self.tls = tls
        self.watch = watch

    def connect(self) -> None:
        last: OSError = OSError("no address")
        timeout = float(self.timeout) if self.timeout is not None else READ_TIMEOUT_S
        deadline = time.monotonic() + timeout
        sock: socket.socket | None = None
        for ip in self.addresses:
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError("the connect timed out")
            try:
                sock = _connect(ip, self.port, left)
                break
            except OSError as e:
                last = e
        if sock is None:
            raise last
        try:
            self.watch.add(sock)
            self.sock = self.tls.wrap_socket(sock, server_hostname=self.host) if self.tls else sock
        except BaseException:
            sock.close()
            raise


class _PinnedHandler(urllib.request.AbstractHTTPHandler):
    def __init__(self, host: str, port: int, addresses: list[str], watch: _Watch) -> None:
        super().__init__()
        self.target = (host, port, addresses, watch)

    def _pinned(self, req: urllib.request.Request, tls: ssl.SSLContext | None) -> Any:
        host, port, addresses, watch = self.target

        def factory(_host: str, **args: Any) -> _PinnedConnection:
            timeout = float(args.get("timeout", READ_TIMEOUT_S))
            return _PinnedConnection(host, port, addresses, tls, timeout, watch)

        return self.do_open(factory, req)  # type: ignore[arg-type]

    def http_open(self, req: urllib.request.Request) -> Any:
        return self._pinned(req, None)

    def https_open(self, req: urllib.request.Request) -> Any:
        return self._pinned(req, _tls_context())

    http_request = urllib.request.AbstractHTTPHandler.do_request_
    https_request = urllib.request.AbstractHTTPHandler.do_request_


def _read_allowed_url(source: str, allowed: ImageSources, watch: _Watch, kind: Kind = IMAGE) -> bytes:
    """Fetch a URL for a remote client only from an allowed host/port (public DNS-pinned, no redirects)."""
    refused = _refused(
        allowed,
        "and the URL's host and port are not among those allowed with --image-url-host"
        if allowed.url_hosts else "so an http(s) URL needs --image-url-host HOST on the server",
        f"kind=url host={_url_host(source)}",
    )
    if _UNSAFE_URL.search(source):
        raise refused
    try:
        parts = urllib.parse.urlsplit(source)
        host = _canonical_host((parts.hostname or "").lower())
        port = parts.port
    except ValueError:
        raise refused from None
    if parts.username is not None or parts.password is not None or not host:
        raise refused
    default = 443 if parts.scheme == "https" else 80
    if not any(h == host and (p or default) == (port or default) for h, p in allowed.url_hosts):
        raise refused
    eff_port = port or default
    fetch_failed = _failed(allowed, f"the {kind.noun} URL could not be fetched", f"host={shown(host)}")
    if is_ip(host):
        addresses = [host]
    else:
        try:
            addresses = _resolve(host, eff_port)
        except (OSError, UnicodeError) as e:
            fetch_failed.log_line += f" reason={shown(e)}"
            raise fetch_failed from None
        if not addresses or not all(is_public_address(a) for a in addresses):
            raise ImageRefused(
                f"{POLICY}: the allowed host {shown(host)} resolves to a non-public address; name the "
                f"address itself in --image-url-host to allow it. {DATA_WORKS}",
                f"{POLICY}: peer={shown(allowed.peer)} host={shown(host)} non-public",
            )
    opener = urllib.request.OpenerDirector()
    for handler in (
        _PinnedHandler(host, eff_port, addresses, watch),
        urllib.request.HTTPDefaultErrorHandler(),
        urllib.request.HTTPErrorProcessor(),
    ):
        opener.add_handler(handler)
    req = urllib.request.Request(source, headers={"User-Agent": USER_AGENT})
    try:
        with opener.open(req, timeout=READ_TIMEOUT_S) as r:
            return _read_response(r, kind.max_bytes)
    except OverflowError:
        raise _failed(
            allowed, f"the {kind.noun} is larger than {kind.max_bytes >> 20} MiB", f"host={shown(host)}",
        ) from None
    except urllib.error.HTTPError as e:
        e.close()
        if 300 <= e.code < 400:
            raise ImageRefused(
                f"{POLICY}: the {kind.noun} URL redirected, and redirects are not followed for this client; "
                f"name the final URL's host with --image-url-host on the server. {DATA_WORKS}",
                f"{POLICY}: peer={shown(allowed.peer)} redirect={e.code} host={shown(host)}",
            ) from None
        raise _failed(allowed, f"the {kind.noun} URL answered HTTP {e.code}", f"host={shown(host)}") from None
    except (OSError, http.client.HTTPException, ValueError) as e:
        fetch_failed.log_line += f" reason={shown(e)}"
        raise fetch_failed from None


# ------------------------------------------------------------------------------------------------ entry point
def _bounded(read: Callable[[_Watch], bytes], allowed: ImageSources, source: str, kind: Kind = IMAGE) -> bytes:
    """Run ``read(watch)`` with a hard wall-clock deadline, closing sockets on timeout."""
    done: queue.Queue[tuple[bytes | None, BaseException | None]] = queue.Queue(1)
    watch = _Watch()

    def run() -> None:
        try:
            done.put((read(watch), None))
        except BaseException as e:  # noqa: BLE001 - re-raised on caller thread
            done.put((None, e))
        finally:
            watch.close()

    threading.Thread(target=run, daemon=True, name="xestrata-source-read").start()
    try:
        data, error = done.get(timeout=READ_TIMEOUT_S)
    except queue.Empty:
        watch.close()
        message = f"the {kind.noun} source did not answer within {READ_TIMEOUT_S:.0f} s"
        raise ImageRefused(
            message if not allowed.local else f"{message}: {shown(source)}",
            f"{message}: peer={shown(allowed.peer)}",
        ) from None
    if error is not None:
        raise error
    assert data is not None
    return data


def load_image(source: Any, allowed: ImageSources | None = None, kind: Kind = IMAGE) -> bytes:
    """Read an image, document, or video source under ``allowed`` (default: remote with nothing allowed)."""
    policy = allowed or ImageSources()
    if not isinstance(source, str) or not source:
        raise ValueError(kind.usage)
    low = source[:32].lower()
    if low.startswith("data:"):
        return _read_data(source, kind)
    if low.startswith(("http://", "https://")):
        fetch = _read_local_url if policy.local else _read_allowed_url
        return _bounded(lambda watch: fetch(source, policy, watch, kind=kind), policy, source, kind)
    if _SCHEME.match(low) and not low.startswith("file://"):
        raise ValueError(kind.usage)
    if policy.local:
        return _bounded(lambda _watch: _read_local_file(source, policy, kind), policy, source, kind)
    return _bounded(lambda _watch: _read_allowed_file(source, policy, kind=kind), policy, source, kind)
