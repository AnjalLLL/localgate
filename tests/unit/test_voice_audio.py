"""Exercise terminal audio without opening audio devices or starting a player."""

import io
import struct
import sys
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from localgate.voice import VoiceUnavailable, audio


def _stereo_wav():
    output = io.BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(44100)
        wav.writeframes(struct.pack("<hhhh", 1, -2, 3, -4))
    return output.getvalue()


@pytest.fixture
def no_system_player(monkeypatch):
    monkeypatch.setattr(audio.sys, "platform", "linux")
    monkeypatch.setattr(audio.shutil, "which", lambda _name: None)


def test_play_wav_uses_sounddevice(monkeypatch, no_system_player):
    np = pytest.importorskip("numpy")
    device = SimpleNamespace(play=Mock(), wait=Mock())
    monkeypatch.setitem(sys.modules, "sounddevice", device)
    audio.play_wav(_stereo_wav())

    samples, rate = device.play.call_args.args
    np.testing.assert_array_equal(samples, [[1, -2], [3, -4]])
    assert rate == 44100
    device.wait.assert_called_once_with()


@pytest.mark.parametrize("device_fails", [False, True])
def test_play_wav_falls_back_to_system_player(monkeypatch, no_system_player, device_fails):
    if device_fails:
        pytest.importorskip("numpy")
        device = SimpleNamespace(
            play=Mock(side_effect=RuntimeError("no output device")), wait=Mock()
        )
        monkeypatch.setitem(sys.modules, "sounddevice", device)
    else:
        monkeypatch.setitem(sys.modules, "sounddevice", None)

    data = _stereo_wav()
    played_paths = []
    monkeypatch.setattr(
        audio.shutil, "which", lambda name: "/fake/aplay" if name == "aplay" else None
    )

    def fake_run(args, *, check, timeout):
        assert args[:2] == ["/fake/aplay", "-q"]
        assert check is False
        assert timeout == 600
        path = Path(args[-1])
        assert path.read_bytes() == data
        played_paths.append(path)

    monkeypatch.setattr(audio.subprocess, "run", fake_run)
    audio.play_wav(data)
    assert len(played_paths) == 1
    assert not played_paths[0].exists()


def test_play_wav_reports_missing_player(monkeypatch, no_system_player):
    monkeypatch.setitem(sys.modules, "sounddevice", None)
    with pytest.raises(VoiceUnavailable, match="No audio player found"):
        audio.play_wav(_stereo_wav())


def test_record_until_enter_copies_samples_and_respects_limit(monkeypatch):
    np = pytest.importorskip("numpy")
    prompt = Mock()
    received = []

    class FakeStream:
        def __init__(self, *, samplerate, channels, dtype, callback):
            assert (samplerate, channels, dtype) == (16000, 1, "float32")
            received.append(callback)

        def __enter__(self):
            samples = np.array([[0.1], [0.2], [0.3]], dtype=np.float32)
            received[0](samples, 3, None, None)
            samples[:] = 0
            received[0](np.array([[0.4], [0.5]], dtype=np.float32), 2, None, None)
            return self

        def __exit__(self, *_args):
            prompt.assert_called_once_with()

    monkeypatch.setitem(sys.modules, "sounddevice", SimpleNamespace(InputStream=FakeStream))
    result = audio.record_until_enter(max_seconds=4 / 16000, prompt=prompt)
    assert result.dtype == np.float32
    assert result.shape == (4,)
    np.testing.assert_allclose(result, [0.1, 0.2, 0.3, 0.4])


def test_record_until_enter_returns_empty_float32_when_no_samples(monkeypatch):
    np = pytest.importorskip("numpy")
    from contextlib import nullcontext

    monkeypatch.setitem(
        sys.modules, "sounddevice", SimpleNamespace(InputStream=lambda **_kwargs: nullcontext())
    )
    result = audio.record_until_enter(prompt=Mock())
    assert result.shape == (0,)
    assert result.dtype == np.float32


def test_record_until_enter_reports_missing_dependency(monkeypatch):
    monkeypatch.setitem(sys.modules, "sounddevice", None)
    with pytest.raises(VoiceUnavailable, match="Recording needs sounddevice"):
        audio.record_until_enter(prompt=Mock())


def test_record_until_enter_reports_unavailable_microphone(monkeypatch):
    pytest.importorskip("numpy")
    device = SimpleNamespace(InputStream=Mock(side_effect=RuntimeError("no microphone")))
    monkeypatch.setitem(sys.modules, "sounddevice", device)
    prompt = Mock()
    with pytest.raises(VoiceUnavailable, match="Couldn't open the microphone: no microphone"):
        audio.record_until_enter(prompt=prompt)
    prompt.assert_not_called()
