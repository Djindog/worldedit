import asyncio
import json
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from ui import server


def test_saving_releases_engine_and_keeps_new_recording(monkeypatch):
    previous = [np.zeros((16, 16, 3), np.uint8)]
    started, finish = Event(), Event()
    monkeypatch.setattr(server, "recorded_frames", previous)
    monkeypatch.setattr(server, "recording_active", True)
    monkeypatch.setattr(server, "engine_lock", asyncio.Lock())
    monkeypatch.setattr(server, "engine", SimpleNamespace(current_display_rgb=previous[0]))

    def save(frames):
        assert frames is previous
        started.set()
        assert finish.wait(5)
        return "saved.mp4"

    monkeypatch.setattr(server, "_save_recording", save)

    async def run():
        task = asyncio.create_task(server.api_record_stop())
        try:
            assert await asyncio.to_thread(started.wait, 5)
            await asyncio.wait_for(server.api_record_start(), 1)
            new = server.recorded_frames
            await server.api_record_start()
            assert new is server.recorded_frames and new is not previous
        finally:
            finish.set()
        assert json.loads((await task).body)["frames"] == 1
        assert server.recording_active and server.recorded_frames is new

    asyncio.run(run())


def test_recording_failure_can_be_retried(monkeypatch):
    frames = [np.zeros((16, 16, 3), np.uint8)]
    monkeypatch.setattr(server, "recorded_frames", frames)
    monkeypatch.setattr(server, "recording_active", True)
    monkeypatch.setattr(server, "engine_lock", asyncio.Lock())

    def fail(_frames):
        raise OSError("disk full")

    monkeypatch.setattr(server, "_save_recording", fail)
    with pytest.raises(OSError, match="disk full"):
        asyncio.run(server.api_record_stop())
    assert server.recording_active and server.recorded_frames is frames
