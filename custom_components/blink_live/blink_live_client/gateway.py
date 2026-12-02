"""Lazy, bounded local media fanout for HA Stream, HomeKit FFmpeg, and ffplay."""

import asyncio
import contextlib
import logging
import secrets
import time
from collections.abc import AsyncIterator, Callable

from aiohttp import web

from .client import BlinkClient, command_succeeded, remote_id
from .errors import BlinkError
from .immis import ImmisStream
from .models import Device
from .rtsps import RtspsStream

_LOGGER = logging.getLogger(__name__)
CHUNK = 32 * 1024
MAX_STARTUP_WAIT = 65
SESSION_CLEANUP_GRACE = 3
QUEUE_CHUNKS = 64  # At most 2 MiB per consumer; never block every viewer for a slow one.


async def stop_process(process: asyncio.subprocess.Process) -> None:
    if process.returncode is None:
        with contextlib.suppress(ProcessLookupError):
            process.terminate()
        try:
            async with asyncio.timeout(3):
                await process.wait()
        except TimeoutError:
            with contextlib.suppress(ProcessLookupError):
                process.kill()
            await process.wait()


class LiveSession:
    def __init__(
        self,
        client: BlinkClient,
        device: Device,
        ffmpeg: str,
        duration: int,
        *,
        on_activity_changed: Callable[[], None] | None = None,
    ) -> None:
        self.client, self.device = client, device
        self.ffmpeg, self.duration = ffmpeg, duration
        self.consumers: set[asyncio.Queue] = set()
        self.started = time.monotonic()
        self.first_input_seconds: float | None = None
        self.first_media_seconds: float | None = None
        self.failure: str | None = None
        self.task: asyncio.Task | None = None
        self.process: asyncio.subprocess.Process | None = None
        self.active = False
        self._on_activity_changed = on_activity_changed

    def _activity_changed(self) -> None:
        if self._on_activity_changed:
            self._on_activity_changed()

    async def _watch_process(self, process) -> None:
        await process.wait()
        self.active = False
        self._activity_changed()
        # Other workers may still be waiting on the camera transport after
        # FFmpeg exits. End them rather than retaining a dead media session.
        raise BlinkError("Media normalizer stopped")

    def finish(self, queue: asyncio.Queue) -> None:
        while not queue.empty():
            queue.get_nowait()
        queue.put_nowait(None)

    async def _feed(self, transport: ImmisStream | RtspsStream, process) -> None:
        try:
            async for payload in transport.packets():
                if self.first_input_seconds is None:
                    self.first_input_seconds = time.monotonic() - self.started
                process.stdin.write(payload)
                async with asyncio.timeout(10):
                    await process.stdin.drain()
        finally:
            process.stdin.close()

    async def _read(self, process) -> None:
        while True:
            try:
                async with asyncio.timeout(25):
                    chunk = await process.stdout.read(CHUNK)
            except TimeoutError:
                if self.first_input_seconds is None:
                    raise BlinkError("Blink transport delivered no video packets") from None
                raise BlinkError("Media normalizer stalled after receiving Blink video") from None
            if not chunk:
                raise BlinkError("Media normalizer stopped")
            if self.first_media_seconds is None:
                self.first_media_seconds = time.monotonic() - self.started
            for queue in tuple(self.consumers):
                if queue.full():
                    self.consumers.discard(queue)
                    self.finish(queue)
                else:
                    queue.put_nowait(chunk)

    async def _stderr(self, process) -> None:
        # Vendor data can reach codec diagnostics; drain but do not log or retain it.
        while await process.stderr.read(4096):
            pass

    async def _monitor(self, command_id: int, interval: float) -> None:
        while True:
            status = await self.client.command(self.device.network_id, command_id)
            if command_succeeded(status) is not None:
                raise BlinkError("Blink ended the live-view command")
            await asyncio.sleep(interval)

    async def _wait_for_parent_end(self, response: dict) -> bool:
        # A parent can be shared with other viewers. Never terminate it here.
        if response.get("is_mclv") is not True or not response.get("parent_command_id"):
            return False
        parent = int(remote_id(response["parent_command_id"]))
        for attempt in range(3):
            async with asyncio.timeout(3):
                status = await self.client.command(self.device.network_id, parent)
            if command_succeeded(status) is not None:
                return True
            if attempt < 2:
                await asyncio.sleep(1)
        return False

    async def _release_liveview(self, response: dict) -> None:
        # Only end a command explicitly identified as non-shared.
        if response.get("is_mclv") is not False or response.get("parent_command_id"):
            return
        command_id = response.get("command_id", response.get("id"))
        if not command_id:
            return
        try:
            async with asyncio.timeout(3):
                await self.client.finish_liveview(
                    self.device.network_id, int(remote_id(command_id))
                )
        except (BlinkError, OSError, TimeoutError):
            _LOGGER.debug("Blink live-view command cleanup could not be confirmed")

    async def _play(self, response: dict) -> None:
        server = response.get("server")
        process = None
        try:
            if not isinstance(server, str) or not server:
                raise BlinkError("Blink returned no live-view media endpoint")
            if server.startswith("rtsps://"):
                transport = RtspsStream(server)
            else:
                token = response.get("liveview_token")
                if token is not None and not isinstance(token, str):
                    raise BlinkError("Blink returned an invalid live-view token")
                transport = ImmisStream(server, self.device.serial, token or "")
            async with transport:
                process = await asyncio.create_subprocess_exec(
                    self.ffmpeg,
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-nostdin",
                    "-fflags",
                    "+genpts",
                    "-probesize",
                    "32768",
                    "-analyzeduration",
                    "1000000",
                    "-f",
                    "mpegts",
                    "-i",
                    "pipe:0",
                    "-map",
                    "0:v:0",
                    "-map",
                    "0:a:0?",
                    "-c:v",
                    "copy",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "64k",
                    "-ac",
                    "1",
                    "-mpegts_flags",
                    "+resend_headers",
                    "-pat_period",
                    "0.1",
                    "-flush_packets",
                    "1",
                    "-f",
                    "mpegts",
                    "pipe:1",
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                self.process = process
                async with asyncio.TaskGroup() as group:
                    group.create_task(self._watch_process(process))
                    group.create_task(self._feed(transport, process))
                    group.create_task(self._read(process))
                    group.create_task(self._stderr(process))
                    command_id = response.get("command_id", response.get("id"))
                    if command_id:
                        group.create_task(
                            self._monitor(
                                int(command_id),
                                min(15, max(1, float(response.get("polling_interval", 5)))),
                            )
                        )
        finally:
            try:
                if process:
                    await stop_process(process)
            finally:
                await self._release_liveview(response)

    async def _play_for_vendor_duration(self, response: dict) -> None:
        # The configured duration still caps the whole request, including any reopen.
        duration = response.get("duration")
        if type(duration) is int and 0 < duration < self.duration:
            async with asyncio.timeout(duration):
                await self._play(response)
        else:
            await self._play(response)

    async def run(self) -> None:
        try:
            self.active = True
            self._activity_changed()
            async with asyncio.timeout(self.duration):
                response = await self.client.liveview(self.device)
                try:
                    await self._play_for_vendor_duration(response)
                except ExceptionGroup as error:
                    stalled = self.first_input_seconds is None and any(
                        isinstance(cause, BlinkError)
                        and str(cause) in (
                            "Blink transport delivered no video packets",
                            "IMMIS stream ended or stalled",
                            "Blink RTSPS stream ended or stalled",
                        )
                        for cause in error.exceptions
                    )
                    if not stalled or not await self._wait_for_parent_end(response):
                        raise
                    _LOGGER.debug("Blink live-view parent ended; requesting a fresh session")
                    await self._play_for_vendor_duration(await self.client.liveview(self.device))
        except asyncio.CancelledError:
            raise
        except TimeoutError:
            self.failure = "Live view reached its duration limit"
        except BlinkError as error:
            self.failure = str(error)
        except ExceptionGroup as error:
            # These messages are fixed locally and safe to expose without raw media URLs.
            stall_reasons = {
                "Blink transport delivered no video packets",
                "Media normalizer stalled after receiving Blink video",
            }
            self.failure = next(
                (str(cause) for cause in error.exceptions
                 if isinstance(cause, BlinkError) and str(cause) in stall_reasons),
                "Live view ended, failed, or reached its duration limit",
            )
            _LOGGER.debug("Blink live-view worker stopped: %s", self.failure)
        except Exception as error:
            self.failure = "Live view ended, failed, or reached its duration limit"
            _LOGGER.debug("Blink live-view session ended: %s", type(error).__name__)
        finally:
            self.active = False
            self._activity_changed()
            for queue in tuple(self.consumers):
                self.finish(queue)


class StreamGateway:
    def __init__(
        self,
        client: BlinkClient,
        ffmpeg: str = "ffmpeg",
        duration: int = 60,
        *,
        on_session_changed: Callable[[str], None] | None = None,
    ) -> None:
        if not 1 <= duration <= 300:
            raise ValueError("Stream duration must be between 1 and 300 seconds")
        self.client, self.ffmpeg, self.duration = client, ffmpeg, duration
        self._token = secrets.token_urlsafe(32)
        self._sessions: dict[str, LiveSession] = {}
        self._lock = asyncio.Lock()
        self._runner: web.AppRunner | None = None
        self._port: int | None = None
        self._closing = False
        self._on_session_changed = on_session_changed
        self.results: dict[str, dict] = {}

    def is_streaming(self, camera_key: str) -> bool:
        """Report a consumer's pending or running live stream, excluding URL lookups."""
        session = self._sessions.get(camera_key)
        return bool(
            session
            and session.active
            and session.task
            and not session.task.done()
            and (session.process is None or session.process.returncode is None)
        )

    def _session_changed(self, camera_key: str) -> None:
        if self._on_session_changed:
            self._on_session_changed(camera_key)

    async def start(self) -> None:
        app = web.Application(handler_args={"handler_cancellation": True})
        app.router.add_get("/stream/{key}/{token}", self._handle)
        self._runner = web.AppRunner(app, access_log=None, shutdown_timeout=3)
        await self._runner.setup()
        try:
            site = web.TCPSite(self._runner, "127.0.0.1", 0)
            await site.start()
            self._port = self._runner.addresses[0][1]
        except BaseException:
            await self._runner.cleanup()
            raise

    def url(self, device: Device) -> str:
        if not self._port:
            raise BlinkError("Media gateway has not started")
        return f"http://127.0.0.1:{self._port}/stream/{device.key}/{self._token}"

    async def subscribe(self, device: Device) -> AsyncIterator[bytes]:
        queue: asyncio.Queue[bytes | None] = asyncio.Queue(QUEUE_CHUNKS)
        async with self._lock:
            if self._closing:
                raise BlinkError("Media gateway is stopping")
            session = self._sessions.get(device.key)
            if session is None or session.task.done():
                session = LiveSession(
                    self.client,
                    device,
                    self.ffmpeg,
                    self.duration,
                    on_activity_changed=lambda: self._session_changed(device.key),
                )
                self._sessions[device.key] = session
                session.task = asyncio.create_task(session.run(), name="blink-live-session")
            if len(session.consumers) >= 4:
                raise BlinkError("Camera viewer limit reached")
            session.consumers.add(queue)
        try:
            while (chunk := await queue.get()) is not None:
                yield chunk
        finally:
            async with self._lock:
                session.consumers.discard(queue)
                if not session.consumers:
                    session.task.cancel()
                    await asyncio.gather(session.task, return_exceptions=True)
                    self.results[device.key] = {
                        "first_media_seconds": session.first_media_seconds,
                        "failure": session.failure,
                    }
                    if self._sessions.get(device.key) is session:
                        self._sessions.pop(device.key, None)

    async def _handle(self, request: web.Request) -> web.StreamResponse:
        if not secrets.compare_digest(request.match_info["token"], self._token):
            raise web.HTTPNotFound()
        device = self.client.devices.get(request.match_info["key"])
        if device is None:
            raise web.HTTPNotFound()
        if request.method != "GET":
            raise web.HTTPMethodNotAllowed(request.method, ["GET"])
        stream = self.subscribe(device)
        try:
            # Leave time for a stalled shared session to reopen, within the session budget.
            startup_wait = min(MAX_STARTUP_WAIT, self.duration + SESSION_CLEANUP_GRACE)
            async with asyncio.timeout(startup_wait):
                first = await anext(stream)
            response = web.StreamResponse(
                headers={
                    "Content-Type": "video/mp2t",
                    "Cache-Control": "no-store",
                }
            )
            await response.prepare(request)
            async with asyncio.timeout(10):
                await response.write(first)
            async for chunk in stream:
                async with asyncio.timeout(10):
                    await response.write(chunk)
            return response
        except (StopAsyncIteration, BlinkError, TimeoutError):
            raise web.HTTPServiceUnavailable(reason="Live view unavailable") from None
        finally:
            await stream.aclose()

    async def close(self) -> None:
        self._closing = True
        tasks = [session.task for session in self._sessions.values() if session.task]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if self._runner:
            await self._runner.cleanup()
            self._runner = None
        self._sessions.clear()
