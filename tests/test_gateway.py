import asyncio
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import aiohttp
import pytest
from blink_live_client.errors import BlinkError
from blink_live_client.gateway import LiveSession, StreamGateway


async def test_lazy_gateway_token_and_first_viewer_disconnect(device, monkeypatch):
    class Client:
        devices = {device.key: device}

    started, stopped = asyncio.Event(), asyncio.Event()

    async def run(self):
        self.process = SimpleNamespace(returncode=None)
        self.first_media_seconds = 0
        self.active = True
        self._activity_changed()
        started.set()
        try:
            while True:
                for queue in self.consumers:
                    queue.put_nowait(b"\x47" + bytes(187))
                await asyncio.sleep(0.02)
        finally:
            self.process.returncode = 0
            self.active = False
            self._activity_changed()
            stopped.set()

    monkeypatch.setattr(LiveSession, "run", run)
    changes = []
    gateway = StreamGateway(
        Client(), on_session_changed=lambda key: changes.append((key, gateway.is_streaming(key)))
    )
    await gateway.start()
    try:
        assert not started.is_set()
        assert gateway.url(device).startswith("http://127.0.0.1:")
        async with aiohttp.ClientSession() as http:
            async with http.get(gateway.url(device) + "invalid") as response:
                assert response.status == 404
            assert not started.is_set()
            assert not changes
            async with http.get(gateway.url(device)) as response:
                assert response.status == 200
                assert len(await response.content.readexactly(188)) == 188
                assert changes == [(device.key, True)]
            async with asyncio.timeout(2):
                await stopped.wait()
                while gateway._sessions:  # noqa: ASYNC110 -- wait for asynchronous handler cleanup
                    await asyncio.sleep(0)
            assert changes == [(device.key, True), (device.key, False)]
    finally:
        await gateway.close()


async def test_shared_session_and_cleanup(device, monkeypatch):
    client = type("Client", (), {"devices": {device.key: device}})()
    sessions = []

    async def run(self):
        sessions.append(self)
        try:
            while True:
                for queue in self.consumers:
                    queue.put_nowait(b"packet")
                await asyncio.sleep(0.01)
        finally:
            for queue in self.consumers:
                self.finish(queue)

    monkeypatch.setattr(LiveSession, "run", run)
    gateway = StreamGateway(client)
    first, second = gateway.subscribe(device), gateway.subscribe(device)
    try:
        assert await anext(first) == b"packet"
        assert await anext(second) == b"packet"
        assert len(sessions) == 1
        await first.aclose()
        assert not sessions[0].task.done()
        await second.aclose()
        assert sessions[0].task.done()
        assert gateway._sessions == {}
    finally:
        await gateway.close()


async def test_real_ffmpeg_audio_and_video_pipeline(device, ffmpeg, transport_stream, monkeypatch):
    client = type("Client", (), {"devices": {device.key: device}})()
    client.liveview = AsyncMock(
        return_value={
            "server": "fixture", "command_id": 42, "is_mclv": False,
            "liveview_token": "gateway-test-token",
        }
    )
    client.command = AsyncMock(return_value={"complete": False})
    client.finish_liveview = AsyncMock()
    diagnostics = bytearray()
    processes = []

    async def capture_stderr(self, process):
        # This transport contains only synthetic media, so codec errors are safe to show.
        processes.append(process)
        while chunk := await process.stderr.read(4096):
            diagnostics.extend(chunk)

    monkeypatch.setattr(LiveSession, "_stderr", capture_stderr)

    class Transport:
        def __init__(self, endpoint, serial, token):
            assert (endpoint, serial, token) == ("fixture", device.serial, "gateway-test-token")

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            pass

        async def packets(self):
            for index in range(0, len(transport_stream), 1316):
                yield transport_stream[index : index + 1316]
                await asyncio.sleep(0.001)
            await asyncio.Event().wait()

    monkeypatch.setattr("blink_live_client.gateway.ImmisStream", Transport)
    gateway = StreamGateway(client, ffmpeg, duration=10)
    stream = gateway.subscribe(device)
    captured = bytearray()
    try:
        async with asyncio.timeout(8):
            while len(captured) < 100_000:
                chunk = await anext(stream, None)
                exit_status = processes[0].returncode if processes else "not started"
                assert chunk is not None, (
                    f"FFmpeg exit status: {exit_status}; {diagnostics.decode(errors='replace')}"
                )
                captured.extend(chunk)
        session = gateway._sessions[device.key]
        assert session.first_input_seconds is not None
        assert session.first_media_seconds is not None
        assert client.liveview.await_count == 1
    finally:
        await stream.aclose()
        await gateway.close()
    client.finish_liveview.assert_awaited_once_with(device.network_id, 42)
    # Decode both outputs independently; invalid MPEG-TS or absent audio must fail the test.
    for mapping in ("0:v:0", "0:a:0"):
        result = await asyncio.create_subprocess_exec(
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            "pipe:0",
            "-map",
            mapping,
            "-f",
            "null",
            "-",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr = await result.communicate(bytes(captured))
        assert result.returncode == 0, stderr.decode(errors="replace")


async def test_duration_limit_and_missing_ffmpeg_cleanup(device):
    client = type("Client", (), {})()
    client.liveview = AsyncMock(side_effect=RuntimeError("credential-like-data"))
    session = LiveSession(client, device, "missing", 1)
    queue = asyncio.Queue(1)
    session.consumers.add(queue)
    await session.run()
    assert await queue.get() is None
    assert "credential-like-data" not in session.failure


@pytest.mark.parametrize("ending", ["failure", "cancel"])
async def test_pending_live_request_is_active_until_failure_or_cancel(device, ending):
    requested, finish = asyncio.Event(), asyncio.Event()

    async def liveview(_device):
        requested.set()
        await finish.wait()
        raise BlinkError("Fixture connection failure")

    changes = []
    gateway = StreamGateway(
        SimpleNamespace(liveview=liveview),
        on_session_changed=lambda key: changes.append(gateway.is_streaming(key)),
    )
    stream = gateway.subscribe(device)
    pending = asyncio.create_task(anext(stream, None))
    try:
        await requested.wait()
        assert gateway._sessions[device.key].process is None
        assert gateway.is_streaming(device.key)
        if ending == "failure":
            finish.set()
            assert await pending is None
        else:
            pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)
        assert not gateway.is_streaming(device.key)
        assert changes == [True, False]
    finally:
        pending.cancel()
        await asyncio.gather(pending, return_exceptions=True)
        await stream.aclose()
        await gateway.close()


@pytest.mark.parametrize("has_media", [False, True])
async def test_duration_limit_terminates_actual_normalizer(
    device, ffmpeg, monkeypatch, transport_stream, has_media
):
    client = type("Client", (), {})()
    client.liveview = AsyncMock(return_value={"server": "fixture"})

    class Transport:
        def __init__(self, *_):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            pass

        async def packets(self):
            if has_media:
                for index in range(0, len(transport_stream), 1316):
                    yield transport_stream[index : index + 1316]
                    await asyncio.sleep(0.001)
            await asyncio.Event().wait()
            yield b"unreachable"

    monkeypatch.setattr("blink_live_client.gateway.ImmisStream", Transport)
    changes = []
    gateway = StreamGateway(
        client,
        ffmpeg,
        1,
        on_session_changed=lambda key: changes.append(gateway.is_streaming(key)),
    )
    stream = gateway.subscribe(device)
    try:
        assert not gateway.is_streaming(device.key)
        async with asyncio.timeout(5):
            async for _chunk in stream:
                pass
        assert gateway.results[device.key]["failure"] == "Live view reached its duration limit"
        assert changes[0] is True
        assert changes[-1] is False
        assert not gateway.is_streaming(device.key)
    finally:
        await stream.aclose()
        await gateway.close()


async def test_slow_viewer_cannot_block_other_viewers(device):
    session = LiveSession(None, device, "ffmpeg", 60)
    slow = asyncio.Queue(1)
    fast = asyncio.Queue(128)
    session.consumers.update([slow, fast])
    process = type("Process", (), {})()
    process.stdout = MagicMock()
    process.stdout.read = AsyncMock(side_effect=[b"1", b"2", b"3", b""])
    with pytest.raises(BlinkError):
        await session._read(process)
    assert slow not in session.consumers
    assert await slow.get() is None
    assert [await fast.get() for _ in range(3)] == [b"1", b"2", b"3"]

@pytest.mark.parametrize(
    ("first_input", "diagnostic"),
    [(None, "transport delivered no video"), (0.5, "normalizer stalled after receiving")],
)
async def test_read_timeout_reports_whether_video_arrived(device, first_input, diagnostic):
    session = LiveSession(None, device, "ffmpeg", 60)
    session.first_input_seconds = first_input
    process = MagicMock()
    process.stdout.read = AsyncMock(side_effect=TimeoutError)
    with pytest.raises(BlinkError, match=diagnostic):
        await session._read(process)


@pytest.mark.parametrize("parent_done", [True, False])
async def test_stalled_shared_session_reopens_only_after_parent_ends(
    device, monkeypatch, parent_done
):
    first = {"server": "fixture", "is_mclv": True, "parent_command_id": 42}
    fresh = {"server": "replacement"}
    client = MagicMock()
    client.liveview = AsyncMock(side_effect=[first, fresh])
    client.command = AsyncMock(return_value={"complete": parent_done})
    session = LiveSession(client, device, "unused", 60)
    error = ExceptionGroup("workers", [BlinkError("Blink transport delivered no video packets")])
    play = AsyncMock(side_effect=[error, None])
    monkeypatch.setattr(session, "_play", play)
    monkeypatch.setattr("blink_live_client.gateway.asyncio.sleep", AsyncMock())

    await session.run()

    assert client.command.await_args.args == (device.network_id, 42)
    assert client.liveview.await_count == (2 if parent_done else 1)
    assert play.await_args.args == ((fresh,) if parent_done else (first,))


async def test_rtsps_gateway_decodes_video(device, ffmpeg, transport_stream, monkeypatch):
    from blink_live_client.rtsps import RtspsStream

    device = replace(device, serial="")
    endpoint = "rtsps://video.immedia-semi.com/session?ticket=test"
    reader = asyncio.StreamReader()
    requests = []
    video = transport_stream[: len(transport_stream) // 188 * 188]

    def interleaved(channel, payload):
        return b"$" + bytes([channel]) + len(payload).to_bytes(2, "big") + payload

    def rtp(payload):
        return interleaved(0, b"\x80\x21" + bytes(10) + payload)

    class RelayWriter:
        def write(self, req):
            method, target, _ = req.decode().splitlines()[0].split()
            requests.append((method, target))
            if method == "DESCRIBE":
                body = b"m=video 0 RTP/AVP 33\r\na=control:track1\r\n"
            else:
                body = b""
            # Blink repeats CSeq and omits both Session and Transport on SETUP.
            reader.feed_data(
                f"RTSP/1.0 200 OK\r\nCSeq: 1\r\nContent-Length: {len(body)}\r\n\r\n".encode()
                + body
            )
            if method == "SETUP":
                reader.feed_data(rtp(video[:1316]))
            if method == "PLAY":
                reader.feed_data(interleaved(1, b"RTCP"))
                for start in range(1316, len(video), 1316):
                    reader.feed_data(rtp(video[start : start + 1316]))

        async def drain(self):
            pass

        def close(self):
            reader.feed_eof()

        async def wait_closed(self):
            pass

    async def connect(self):
        return reader, RelayWriter()

    monkeypatch.setattr(RtspsStream, "_connect", connect)
    client = MagicMock()
    client.liveview = AsyncMock(return_value={"server": endpoint})
    gateway = StreamGateway(client, ffmpeg, duration=10)
    stream = gateway.subscribe(device)
    captured = bytearray()
    try:
        async with asyncio.timeout(8):
            while len(captured) < 100_000:
                chunk = await anext(stream, None)
                assert chunk
                captured.extend(chunk)
    finally:
        await stream.aclose()
        await gateway.close()
    methods = [method for method, _ in requests]
    assert methods == ["OPTIONS", "DESCRIBE", "SETUP", "PLAY", "TEARDOWN"]
    assert requests[2][1] == "rtsps://video.immedia-semi.com/session/track1?ticket=test"
    decoder = await asyncio.create_subprocess_exec(
        ffmpeg, "-hide_banner", "-loglevel", "error", "-i", "pipe:0",
        "-map", "0:v:0", "-frames:v", "1", "-f", "framemd5", "-",
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    frames, stderr = await decoder.communicate(bytes(captured))
    assert decoder.returncode == 0, stderr.decode(errors="replace")
    assert any(line.startswith(b"0,") for line in frames.splitlines())


def test_rtsps_rejects_local_targets_and_foreign_tracks():
    from blink_live_client.rtsps import RtspsStream

    with pytest.raises(BlinkError, match="invalid Blink RTSPS endpoint"):
        RtspsStream("rtsps://127.0.0.1/private")
    stream = RtspsStream("rtsps://video.immedia-semi.com/session")
    with pytest.raises(BlinkError, match="cross-origin"):
        stream._track(b"m=video 0 RTP/AVP 33\r\na=control:rtsps://other.immedia-semi.com/track")


async def test_gateway_startup_wait_tracks_shared_session_budget(device, monkeypatch):
    client = SimpleNamespace(devices={device.key: device})
    gateway = StreamGateway(client, duration=60)
    await gateway.start()

    async def stalled(_device):
        if False:
            yield b""
        await asyncio.Event().wait()

    wait_budgets = []
    real_timeout = asyncio.timeout

    def timeout(seconds):
        wait_budgets.append(seconds)
        return real_timeout(0)

    monkeypatch.setattr(gateway, "subscribe", stalled)
    try:
        request = SimpleNamespace(
            match_info={"token": gateway._token, "key": device.key}, method="GET"
        )
        with monkeypatch.context() as patch:
            patch.setattr("blink_live_client.gateway.asyncio.timeout", timeout)
            with pytest.raises(aiohttp.web.HTTPServiceUnavailable):
                await gateway._handle(request)
        assert wait_budgets == [63]
    finally:
        await gateway.close()


@pytest.mark.parametrize(
    ("fields", "should_end"),
    [
        ({"is_mclv": False}, True),
        ({"is_mclv": True, "parent_command_id": 77}, False),
        ({"is_mclv": False, "parent_command_id": 77}, False),
        ({}, False),
    ],
)
async def test_failed_media_setup_releases_only_owned_command(
    device, monkeypatch, fields, should_end
):
    class BrokenTransport:
        async def __aenter__(self):
            raise BlinkError("Fixture connection failure")

        async def __aexit__(self, *_):
            pass

    monkeypatch.setattr("blink_live_client.gateway.ImmisStream", lambda *_: BrokenTransport())
    client = SimpleNamespace(finish_liveview=AsyncMock())
    session = LiveSession(client, device, "unused", 60)
    with pytest.raises(BlinkError, match="Fixture connection failure"):
        await session._play({"server": "fixture", "command_id": "42", **fields})
    if should_end:
        client.finish_liveview.assert_awaited_once_with(device.network_id, 42)
    else:
        client.finish_liveview.assert_not_awaited()


async def test_blink_cloud_duration_expires_before_the_configured_limit(device, monkeypatch):
    client = SimpleNamespace(liveview=AsyncMock(return_value={"duration": 1}))
    session = LiveSession(client, device, "unused", 60)
    stopped = asyncio.Event()

    async def play(_response):
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()

    monkeypatch.setattr(session, "_play", play)
    async with asyncio.timeout(3):
        await session.run()
    assert stopped.is_set()
    assert session.failure == "Live view reached its duration limit"
