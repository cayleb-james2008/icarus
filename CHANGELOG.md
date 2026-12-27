# Changelog

All notable changes to Icarus are documented in this file. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and versions match `pyproject.toml`.

## [0.2.1] - 2026-12-27

### Highlights
- **Wayland screencopy capture:** replaced `grim` subprocess polling with direct `zwlr_screencopy_manager_v1` capture (`wayland_screencopy.py`), cutting median frame latency from `56.11 ms` (`16.66 FPS`) to `5.07 ms` (`188.27 FPS`).
- **4-tier local decision and grounding stack:** updated local services to `LiquidAI/d1-2B-GGUF` (Q8_0, `:18495`), `MAI-UI-8B-GGUF` (Q4_K_M, `:18496`), and `Holo4-35B-A3B-GGUF` (Q4_K_M, `:18494`, 65K context with checkpointing), serialized through one shared `gpu_slot()` lock with zero kernel `MES failed` errors.
- **Fast local voice pipeline:** added `FastKokoroEngine` streaming Kokoro-82M TTS (`166.79 ms` TTFA, `0.01 ms` barge-in stop, Piper fallback) plus streaming Parakeet and SenseVoice-Small ASR over PipeWire.
- **Tier 0.5 reflexes & UI wiring:** added visual/audio reflex modules (`ReflexBridge`, `AudioReflexEngine`, `blob_tracker`, `scene_mask`, `deictic_strip`), direct memory eviction without KV-cache stalls, `hold_key` support, and full React 19 orb + 10-shape click-through Cairo overlay callbacks.
- **Documentation & repository polish:** updated `README.md` and `OMARCHY_HYPRLAND.md` to match the live codebase, added `INSTALL.md`, `SECURITY.md`, `CODE_OF_CONDUCT.md`, `.github/dependabot.yml`, `.editorconfig`, `.gitattributes`, and light/dark UI hero screenshots captured from the built React 19 UI.

### Install
See [INSTALL.md](INSTALL.md) for human and AI-agent installation steps and [OMARCHY_HYPRLAND.md](OMARCHY_HYPRLAND.md) for Hyprland layer rules and local model setup.

### Verification
- `desktop_bench.py` (`benchmarks/results/desktop_wave7.json`): `5.07 ms` / `188.27 FPS` capture, `0.24 ms` warm WS round-trip, `d1-2B` grounding `hit` (`545.08 ms`), `MAI-UI-8B` grounding `hit` (`1,411.37 ms`), Kokoro `166.79 ms` TTFA / `0.01 ms` barge-in, `21/21` safety guardrails, `icarus --doctor --json` `ok=true`, `0` `MES failed`.
- Linux pytest suite: 27 test files passing (see `README.md` for the exact command).
- Skydive-Arena 13-task benchmark (`benchmarks/results/arena_wave9_phaseA.json`, `benchmarks/results/arena_wave9_phaseB.json`): `168.2` all-13 avg (`273.3` across 8 completed tasks) recorded as an honest local open-weight ceiling against cloud MiniSkydive (`453.0`) and proprietary ChatGPT Skydive (`814.7`).

## [0.2.0] - 2026-12-26

### Highlights
- Initial upstream `MiG-NJU/MiniSkydive` baseline with Linux/Hyprland packaging, native Wayland virtual pointer/keyboard client, and safety guardrails.
