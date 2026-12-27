"""Tests for local Kokoro-82M neural TTS synthesizer, streaming player, and API endpoints."""
from __future__ import annotations

import numpy as np
from starlette.testclient import TestClient

from skydive_agent.api.server import create_app
from skydive_agent.audio.kokoro_tts import KokoroSynthesizer, split_sentences
from skydive_agent.audio.stream_tts import NeuralTTSPlayer
from skydive_agent.config import AppConfig


def test_split_sentences() -> None:
    assert split_sentences("Hello world. How are you? Ready!") == ["Hello world.", "How are you?", "Ready!"]
    assert split_sentences("   ") == []


def test_kokoro_synthesizer_produces_non_silent_24k_pcm() -> None:
    synth = KokoroSynthesizer()
    assert synth.available, "Kokoro model files should be installed"
    chunks = list(synth.stream_pcm_24k("Ready. Let's go.", voice="af_heart", speed=1.05))
    assert len(chunks) == 2
    raw = b"".join(chunks)
    assert len(raw) > 20000 and len(raw) % 2 == 0
    arr = np.frombuffer(raw, dtype="<i2").astype(np.float32)
    assert float(np.sqrt(np.mean(arr * arr))) > 200.0


def test_neural_tts_player_stop_fast_and_calls_on_done() -> None:
    player = NeuralTTSPlayer(stream_url="http://127.0.0.1:1/unreachable")
    ms = player.stop()
    assert ms < 50.0
    done: list[bool] = []
    player._fallback._piper = None
    player.speak("   ", async_play=False, on_done=lambda: done.append(True))
    assert done == [True]


def test_tts_http_endpoints(tmp_path) -> None:
    cfg = AppConfig()
    cfg.context.runs_dir = str(tmp_path / "runs")
    cfg.context.persistent_desktop_memory = False
    cfg.agent.dry_run = True
    app = create_app(cfg)
    client = TestClient(app)

    r = client.get("/v1/tts/voices")
    assert r.status_code == 200
    data = r.json()
    assert data["available"] is True
    ids = {v["id"] for v in data["voices"]}
    assert {"af_heart", "af_bella", "af_sky", "am_fenrir", "am_michael", "bm_george"} <= ids

    r2 = client.post("/v1/tts/voice", json={"voice": "am_fenrir"})
    assert r2.status_code == 200 and r2.json()["voice"] == "am_fenrir"
    assert client.post("/v1/tts/voice", json={"voice": "bad_voice"}).status_code == 400

    r3 = client.post("/v1/tts/stream", json={"text": "Testing.", "voice": "af_heart", "speed": 1.05})
    assert r3.status_code == 200
    assert r3.headers["content-type"].startswith("audio/pcm")
    assert len(r3.content) > 10000
