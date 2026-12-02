"""Read Blink's interleaved MPEG-TS over a verified RTSPS connection."""
import asyncio
import contextlib
import ipaddress
import logging
import re
import socket
from collections.abc import AsyncIterator
from urllib.parse import urlsplit

from .errors import BlinkError
from .immis import IPV4_TLS_IDENTITY, tls_context

_LOGGER = logging.getLogger(__name__)
TIMEOUT = 10
MAX_HANDSHAKE_MEDIA = 1024 * 1024


def endpoint(url: str) -> tuple[str, int, str]:
    try:
        parts = urlsplit(url)
        host = parts.hostname or ""
        port = parts.port or 443
        if (parts.scheme != "rtsps" or not host or port not in (443, 322)
                or parts.username is not None or parts.fragment
                or any(ord(c) < 33 or ord(c) > 126 for c in url)):
            raise ValueError
        try:
            address = ipaddress.ip_address(host)
        except ValueError:
            if not host.endswith(".immedia-semi.com"):
                raise ValueError from None
            return host, port, host
        if address.version != 4 or not address.is_global:
            raise ValueError
        return host, port, IPV4_TLS_IDENTITY
    except ValueError:
        raise BlinkError("Refused invalid Blink RTSPS endpoint") from None


def media_payload(packet: bytes) -> bytes:
    if len(packet) < 12 or packet[0] >> 6 != 2 or packet[1] & 127 != 33:
        return b""
    offset = 12 + 4 * (packet[0] & 15)
    if packet[0] & 16:
        if len(packet) < offset + 4:
            return b""
        offset += 4 + 4 * int.from_bytes(packet[offset + 2:offset + 4], "big")
    end = len(packet)
    if packet[0] & 32:
        if not packet[-1] or packet[-1] > end - offset:
            return b""
        end -= packet[-1]
    payload = packet[offset:end]
    return payload if payload and len(payload) % 188 == 0 and payload[::188] == b"G" * (
        len(payload) // 188
    ) else b""


class RtspsStream:
    def __init__(self, url: str):
        self.url = url
        self.host, self.port, self.identity = endpoint(url)
        self.writer = None
        self.sequence = 0
        self.session = ""
        self.setup_complete = False
        self.pending = bytearray()

    async def _connect(self):
        loop = asyncio.get_running_loop()
        records = await loop.getaddrinfo(self.host, self.port, type=socket.SOCK_STREAM)
        addresses = list(dict.fromkeys(row[4][0] for row in records))
        if not addresses or any(not ipaddress.ip_address(a).is_global for a in addresses):
            raise BlinkError("Refused non-public Blink RTSPS destination")
        context = await asyncio.to_thread(tls_context)
        last_error = None
        for address in addresses:
            try:
                return await asyncio.open_connection(
                    address, self.port, ssl=context, server_hostname=self.identity,
                    ssl_handshake_timeout=5, limit=16 * 1024,
                )
            except OSError as error:
                last_error = error
        raise BlinkError("Blink RTSPS TLS connection failed") from last_error

    async def _unit(self):
        first = await self.reader.readexactly(1)
        if first == b"$":
            header = await self.reader.readexactly(3)
            size = int.from_bytes(header[1:], "big")
            return header[0], await self.reader.readexactly(size), None
        head = first + await self.reader.readuntil(b"\r\n\r\n")
        lines = head.decode("ascii", errors="replace").splitlines()
        match = re.fullmatch(r"RTSP/1\.[01] ([0-9]{3})(?: .*)?", lines[0])
        if not match:
            raise BlinkError("Invalid Blink RTSPS response")
        headers = {}
        for line in lines[1:]:
            name, sep, value = line.partition(":")
            if sep:
                headers[name.lower()] = value.strip()
        try:
            size = int(headers.get("content-length", "0"))
        except ValueError:
            raise BlinkError("Invalid Blink RTSPS content length") from None
        if not 0 <= size <= 64 * 1024:
            raise BlinkError("Invalid Blink RTSPS content length")
        return int(match[1]), await self.reader.readexactly(size), headers

    def _write_request(self, method, url, extra=""):
        self.sequence += 1
        session = f"Session: {self.session}\r\n" if self.session else ""
        self.writer.write(
            f"{method} {url} RTSP/1.0\r\nCSeq: {self.sequence}\r\n"
            f"User-Agent: Immedia WalnutPlayer\r\n{session}{extra}\r\n".encode("ascii")
        )
    async def _request(self, method, url, extra=""):
        self._write_request(method, url, extra)
        async with asyncio.timeout(TIMEOUT):
            await self.writer.drain()
            while True:
                code, body, headers = await self._unit()
                if headers is None:
                    if code == 0:
                        self.pending.extend(media_payload(body))
                        if len(self.pending) > MAX_HANDSHAKE_MEDIA:
                            raise BlinkError("Too much video during Blink RTSPS handshake")
                    continue
                # Blink can reply with CSeq 1 for every request, even after OPTIONS.
                if code != 200:
                    raise BlinkError(f"Blink RTSPS {method} returned {code}")
                _LOGGER.debug("Blink RTSPS %s accepted", method)
                return body, headers

    def _track(self, sdp):
        video = False
        parts = urlsplit(self.url)
        for line in sdp.decode("ascii", errors="replace").splitlines():
            if line.startswith("m="):
                video = line.startswith("m=video ")
            elif video and line.startswith("a=control:"):
                control = line.removeprefix("a=control:").strip()
                if not control or control == "*":
                    break
                if "://" in control:
                    if endpoint(control) != (self.host, self.port, self.identity):
                        raise BlinkError("Refused cross-origin Blink RTSPS track")
                    return control
                if not re.fullmatch(r"[A-Za-z0-9_./=-]+", control) or ".." in control.split("/"):
                    raise BlinkError("Invalid Blink RTSPS track")
                path = control if control.startswith("/") else (
                    parts.path.rstrip("/") + "/" + control
                )
                return parts._replace(path=path).geturl()
        return self.url

    async def __aenter__(self):
        try:
            async with asyncio.timeout(TIMEOUT):
                self.reader, self.writer = await self._connect()
            await self._request("OPTIONS", self.url)
            sdp, _ = await self._request("DESCRIBE", self.url, "Accept: application/sdp\r\n")
            _, headers = await self._request(
                "SETUP", self._track(sdp), "Transport: RTP/AVP/TCP;unicast;interleaved=0-1\r\n"
            )
            self.setup_complete = True
            # Legacy Blink relays can omit both Session and Transport.
            session = headers.get("session", "").split(";", 1)[0].strip()
            if re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", session):
                self.session = session
            await self._request("PLAY", self.url)
            return self
        except BaseException:
            await self.__aexit__()
            raise

    async def packets(self) -> AsyncIterator[bytes]:
        if self.pending:
            yield bytes(self.pending)
            self.pending.clear()
        while True:
            try:
                async with asyncio.timeout(25):
                    code, body, headers = await self._unit()
            except (OSError, asyncio.IncompleteReadError, TimeoutError) as error:
                raise BlinkError("Blink RTSPS stream ended or stalled") from error
            if code == 0 and headers is None and (payload := media_payload(body)):
                yield payload

    async def __aexit__(self, *_):
        if self.writer is None:
            return
        try:
            if self.setup_complete:
                self.setup_complete = False
                with contextlib.suppress(OSError, TimeoutError):
                    self._write_request("TEARDOWN", self.url)
                    async with asyncio.timeout(2):
                        await self.writer.drain()
        finally:
            self.writer.close()
            with contextlib.suppress(OSError, TimeoutError):
                async with asyncio.timeout(2):
                    await self.writer.wait_closed()
            self.writer = None
