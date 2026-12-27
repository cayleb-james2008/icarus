# Icarus on Omarchy / Hyprland

Icarus adapts [MiG-NJU/MiniSkydive](https://github.com/MiG-NJU/MiniSkydive) (Apache-2.0) into a 100% local, zero-cost voice and vision desktop assistant tuned for Arch Linux / Omarchy (Hyprland 0.57.2, `3440x1440@200Hz`, AMD Radeon 8060S Strix Halo `Vulkan0`).

## Architecture

| Layer | Module | What it does |
| --- | --- | --- |
| Local Vision Model | `skydive-vlm.service` (`127.0.0.1:18494`) | `Holo4-35B-A3B-GGUF` (Q4_K_M) + `mmproj.f16.gguf` via `llama-server` (`Vulkan0`, 65K single-slot KV cache, `--ctx-checkpoints 16 --checkpoint-min-step 1024`) |
| Full-Duplex Backend | `skydive-agent serve` (`127.0.0.1:8790`) | System 1 streaming and System 2 reflection, Silero VAD, Parakeet / SenseVoice-Small ASR, shared KV-cache memory, MCP server |
| Tier 0.5 Reflexes | `agent/reflex_bridge.py`, `audio/audio_reflex.py`, `perception/{blob_tracker,scene_mask,deictic_strip}.py` | Moving-target tracking, obstacle masks, 2x2 deictic contact sheets, streaming audio watches, and `hold_key` support |
| Native Wayland Input | `src/skydive_agent/actions/wayland_{wire,keymap,input}.py` | Pure-Python `zwlr_virtual_pointer_manager_v1` and `zwp_virtual_keyboard_manager_v1` client (no root, no `ydotoold`, no portal prompt); Unicode-safe clipboard typing |
| Fast Capture | `src/skydive_agent/actions/wayland_screencopy.py` | Direct `zwlr_screencopy_manager_v1` capture (`grim` fallback) with JPEG encode and perceptual frame diff |
| AT-SPI2 Fast-Path | `src/skydive_agent/actions/atspi_grounder.py` | Zero-VLM accessible button/link/entry lookup via `GI Atspi 2.0` with secret-field redaction |
| Takeover & Safety | `src/skydive_agent/actions/takeover_guard.py`, `src/skydive_agent/safety/guardrails.py` | 60 Hz mouse takeover pause + `release_all()`; 4 modes (`guide`, `smart`, `ask`, `auto`), secret-path hard blocks, Approval Card confirmation, and optional `~/.config/skydive-agent/guardrails.local.json` |
| Local PipeWire Audio | `src/skydive_agent/audio/{pipewire_io,kokoro_tts,stream_tts}.py` | `pw-record --raw` 24 kHz mono mic + `FastKokoroEngine` Kokoro-82M neural TTS (CPU ONNX, 6 voices, **166.79 ms TTFA**, **0.01 ms** barge-in stop, Piper fallback) -> `pw-play` |
| Native Wayland Overlay & UI | `linux/hypr_ui/{overlay,overlay_shapes,dock_window,ws_bridge,action_bridge,main}.py` + `linux/hypr_ui/web/` | `GtkLayerShell 0.1` + `WebKit2 4.1` React 19 / Tailwind v4 / Base UI / Motion single floating orb morphing into Listening, Working, Command Capsule, Settings Popover, and Approval Card; 10-shape click-through Cairo annotation overlay |

## Usage

- **Launch:** **Icarus** in the Omarchy app launcher / start menu (or `icarus` / `icarus --toggle`; `skydive` is symlinked to `icarus`).
- **Hotkeys:** None. All global Hyprland hotkeys are omitted so Icarus never collides with window-manager shortcuts.
- **Guide Mode (read-only annotations):** `icarus --guide`
- **Instant Stop:** `icarus --stop` or the UI Stop button (stops TTS, releases keys, clears ink).
- **Quit Everything:** `icarus --quit` (stops UI, backend, and all 3 local model services; pass `--keep-vlm` to leave models loaded).
- **Diagnostics:** `icarus --doctor --json` · `GET http://127.0.0.1:8790/v1/decision/status`

## 4-Tier Local Decision & Grounding Stack

- **Tier 0 (`HybridReflex` + fuzzy AT-SPI2, `0 ms`, `0 GPU`):** Workspace switches, window focus, URL/app opens, clear overlay, and unambiguous accessible controls.
- **Tier 1 (`LiquidAI d1-2B-GGUF` Q8_0 on `127.0.0.1:18495`, `/v1/systemone`):** Single-pass multimodal decision model with 0 output tokens. Routes turns, scores safety risk (`safe`/`confirm`/`block`), and locates bounding boxes (`hit`, **545.08 ms** measured on unseen UI in `desktop_wave7.json`).
- **Tier 2 (`MAI-UI-8B-GGUF` Q4_K_M on `127.0.0.1:18496`):** Specialist fallback grounder (`hit`, **1,411.37 ms** measured on unseen UI in `desktop_wave7.json`) when `d1-2B` box confidence is low.
- **Tier 3 (`Holo4-35B-A3B-GGUF` Q4_K_M on `127.0.0.1:18494`):** System 2 planner for multi-step reasoning, visual QA, `recall_history`, and HybridCUA `run_bash` shell tasks. All 3 GPU services are serialized by one `gpu_slot()` lock (`MES failed == 0`).

## Measured on This Machine (`benchmarks/results/desktop_wave7.json`)

- **Screen capture (`wayland_screencopy`):** `5.07 ms` p50 / `7.05 ms` p95 / `188.27 FPS` (`56.11 ms` / `16.66 FPS` baseline)
- **`/v1/session` WebSocket latency:** `0.24 ms` warm round-trip / `66.07 ms` cold connect
- **Tier 1 `d1-2B` unseen UI grounding:** `hit`, `545.08 ms`
- **Tier 2 `MAI-UI-8B` unseen UI grounding:** `hit`, `1,411.37 ms`
- **Kokoro-82M neural TTS (`FastKokoroEngine`):** `166.79 ms` TTFA / `0.01 ms` barge-in stop (`805.33 ms` cold baseline)
- **Safety guardrails matrix:** `21/21` (`100%`)
- **Health check (`icarus --doctor --json`):** `ok=true` (all 4 services and Wayland protocols ready)
- **Kernel iGPU health (`MES failed`):** `0` errors
- **Linux test suite:** `189 passed` across the 27-file targeted suite in `README.md`

## Config & Files

- Launcher: `~/.local/bin/icarus` (`~/.local/bin/skydive` symlinked)
- Desktop entry: `~/.local/share/applications/icarus.desktop`
- Hyprland config: `~/.config/hypr/skydive.lua` (layer rules only, loaded via `require("hypr.skydive")`)
- Agent config: `~/.config/skydive-agent/config.toml`
- Local guardrail rules: `~/.config/skydive-agent/guardrails.local.json` (optional, mode `0600`)
- Model units: `skydive-decision.service`, `skydive-grounder.service`, `skydive-vlm.service` (static on-demand, registered in `~/.config/local-models/models.json`)
- License: Apache-2.0 (upstream `MiG-NJU/MiniSkydive` attribution preserved in `LICENSE` and `README.md`)
