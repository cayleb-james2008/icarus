# Icarus on Omarchy / Hyprland

Icarus customizes [MiG-NJU/MiniSkydive](https://github.com/MiG-NJU/MiniSkydive) (Apache-2.0) into a 100% local, zero-cost, real-time voice and vision desktop assistant tuned for Arch Linux / Omarchy (Hyprland 0.57.2, `3440x1440@200Hz`, AMD Radeon 8060S Strix Halo `Vulkan0`).

## Architecture

| Layer | Module | What it does |
| --- | --- | --- |
| Local Vision Model | `skydive-vlm.service` (`127.0.0.1:18494`) | `Qwen4-35B-A3B-Cloudroom-4bit.gguf` + `mmproj-BF16.gguf` via `llama-server` (`Vulkan0`, 32K single-slot KV cache, `reasoning_effort="off"` fast / `"low"` reflect) |
| Full-Duplex Backend | `skydive-agent serve` (`127.0.0.1:8790`) | MiniSkydive System 1 streaming + System 2 low-thinking reflection, Silero VAD, SenseVoice-Small int8 ASR, shared KV-cache memory, MCP server |
| Native Wayland Input | `src/skydive_agent/actions/wayland_{wire,keymap,input}.py` | Pure-Python `zwlr_virtual_pointer_manager_v1` + `zwp_virtual_keyboard_manager_v1` client (no root, no `ydotoold`, no portal prompt); XWayland/Unicode-safe clipboard typing |
| Fast Capture | `src/skydive_agent/actions/hypr_capture.py` | `grim -t ppm -` capture, downscale to `960x402`, JPEG encode, perceptual frame diff |
| AT-SPI2 Fast-Path | `src/skydive_agent/actions/atspi_grounder.py` | Zero-VLM exact-match button/link/entry lookup via `GI Atspi 2.0` with secret-field redaction |
| Takeover & Safety | `src/skydive_agent/actions/takeover_guard.py`, `src/skydive_agent/safety/guardrails.py` | 60 Hz mouse takeover pause + `release_all()`; 4 modes (`guide`, `smart`, `ask`, `auto`) with secret-path hard blocks, Approval Card confirmation, and optional `~/.config/skydive-agent/guardrails.local.json` |
| Local PipeWire Audio | `src/skydive_agent/audio/{pipewire_io,kokoro_tts,stream_tts}.py` | `pw-record --raw` 24 kHz mono mic + Kokoro-82M neural TTS (`kokoro-onnx`, CPU, 6 voices, **359 ms TTFA**, Piper fallback) -> `pw-play` with instant barge-in |
| Native Wayland Overlay & Icon UI | `linux/hypr_ui/{overlay,dock_window,ws_bridge,action_bridge,main}.py` + `linux/hypr_ui/web/` | `GtkLayerShell 0.1` + `WebKit2 4.1` React 19 / Tailwind v4 / Base UI / Motion single floating `48×48px` orb that morphs into Listening, Working, Expanded Command Capsule, Settings Popover, and Approval Card; lazy-mapped click-through Cairo annotation overlay |

## Usage

- **Launch:** **Icarus** in the Omarchy app launcher / start menu (or `icarus` / `icarus --toggle` CLI; `skydive` is symlinked to `icarus`).
- **Hotkeys:** None — all global Hyprland hotkeys removed so Icarus can never collide with window-manager shortcuts.
- **Guide Mode (read-only annotations):** `icarus --guide`
- **Instant Stop:** `icarus --stop` or the UI Stop button (stops TTS, releases keys, clears ink).
- **Quit Everything:** `icarus --quit` (stops UI, backend, and all 3 local model services; add `--keep-vlm` to leave models loaded).
- **Diagnostics:** `icarus --doctor --json` · `GET http://127.0.0.1:8790/v1/decision/status`

## 4-Tier Local Decision & Grounding Stack

- **Tier 0 (`HybridReflex` + fuzzy AT-SPI2, 0 ms, 0 GPU):** Workspace switches, window focus, URL/app opens, clear overlay, and unambiguous accessible controls.
- **Tier 1 (`LiquidAI d1-2B-GGUF` Q8_0 on `127.0.0.1:18495`, `/v1/systemone`, 2.05 GB):** Single-pass multimodal decision model with **0 output tokens** — routes turns, scores safety risk (`safe`/`confirm`/`block`), filters proactive screen noise, locates bounding boxes (`10/10` hits, **189 ms median**, **3.0 px median error**), and visually verifies completion.
- **Tier 2 (`GroundGUI-8B-GGUF` Q4_K_M on `127.0.0.1:18496`, 5.78 GB):** Specialist Qwen3-VL-8B D2RL fallback grounder with assistant prefill (`10/10` hits, **350 ms median**, **5.3 px median error**) when `d1-2B` box confidence is `< 0.72`.
- **Tier 3 (`Qwen4-35B-A3B` Vision on `127.0.0.1:18494`, 32.3 GB):** System 2 planner for multi-step reasoning, visual QA, `recall_history`, and HybridCUA `run_bash` shell tasks. All 3 GPU services are serialized by one `gpu_slot()` lock (`MES failed == 0`).

## Measured on This Machine (2026-12-27)

- **Tier 1 `d1-2B` grounding:** `10/10` hits, `189 ms` median (`3.0 px` median error)
- **Tier 2 `GroundGUI-8B` grounding:** `10/10` hits, `350 ms` median (`5.3 px` median error)
- **Warm `/v1/session` click end-to-end:** `243.1 ms` (`4.5 px` error from center)
- **Screen capture (`3440x1440` -> `960x402` JPEG):** `59.3 ms` median (`54.4 ms` min)
- **Silero VAD:** `10.5 ms` per utterance
- **SenseVoice-Small int8 ASR (CPU, `language = "en"`):** `57–62 ms` per utterance with streaming mid-sentence partials
- **Kokoro-82M neural TTS (CPU ONNX):** `359 ms` TTFA (`746 ms` total for 2.92 s audio, `RTF = 0.25`)
- **Kernel iGPU health (`MES failed`):** `0` errors
- **Tests:** `46 passed` (`test_kokoro_tts.py`, `test_hyprland_modules.py`, `test_hypr_ui_safety.py`, `test_decision_engine.py`, `test_security_guard.py`, `test_vad_fallback.py`, `test_platform_prompts_and_aliases.py`, `test_llm_rescue_alternation.py`)

## Config & Files

- Launcher: `~/.local/bin/icarus` (`~/.local/bin/skydive` symlinked for convenience)
- Desktop entry: `~/.local/share/applications/icarus.desktop`
- Hyprland config: `~/.config/hypr/skydive.lua` (layer rules only, loaded via `require("hypr.skydive")`)
- Agent config: `~/.config/skydive-agent/config.toml`
- Local guardrail rules: `~/.config/skydive-agent/guardrails.local.json` (optional, mode `0600`)
- Model units: `skydive-decision.service`, `skydive-grounder.service`, `skydive-vlm.service` (static on-demand, registered in `~/.config/local-models/models.json`)
- License: Apache-2.0 (all upstream `MiG-NJU/MiniSkydive` attribution preserved in `LICENSE` and `README.md`)
