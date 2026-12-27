# Icarus

A 100% local, zero-cost real-time voice and vision desktop assistant for Linux, Wayland, and Hyprland, built on [MiG-NJU/MiniSkydive](https://github.com/MiG-NJU/MiniSkydive) (Apache-2.0).

Icarus watches your screen, listens over PipeWire, routes simple commands instantly, and uses a 4-tier local decision and grounding stack so routine clicks stay fast without sending data to the cloud.

## Architecture

| Layer | Module / Service | Role |
| --- | --- | --- |
| Tier 0: Reflex | `src/skydive_agent/decision/hybrid_reflex.py` + `actions/atspi_grounder.py` | Workspace switches, window focus, URL/app opens, overlay clear, and fuzzy AT-SPI2 lookup (0 ms, 0 GPU) |
| Tier 1: Decision Model | `LiquidAI/d1-2B-GGUF` Q8_0 (`127.0.0.1:18495`, `/v1/systemone`) | Single-pass multimodal routing, risk scoring, and bounding-box grounding with 0 output tokens (2.05 GB) |
| Tier 2: Fallback Grounder | `GroundGUI-8B-GGUF` Q4_K_M (`127.0.0.1:18496`) | Specialist Qwen3-VL-8B D2RL grounder with assistant prefill when `d1-2B` box confidence is low (5.78 GB) |
| Tier 3: Planner | `Qwen4-35B-A3B` Vision (`127.0.0.1:18494`) | Multi-step planning, visual QA, history recall, and shell tasks; all 3 GPU services share one `gpu_slot()` lock |
| Native Wayland Input | `src/skydive_agent/actions/wayland_{wire,keymap,input}.py` | Pure-Python `zwlr_virtual_pointer_manager_v1` and `zwp_virtual_keyboard_manager_v1` client (no root or `ydotoold`) |
| Screen Capture | `src/skydive_agent/actions/hypr_capture.py` | `grim -t ppm -` capture, downscale, JPEG encode, and frame diffing |
| Voice Pipeline | `src/skydive_agent/audio/{pipewire_io,kokoro_tts,stream_tts}.py` | `pw-record --raw` -> Silero VAD -> SenseVoice-Small int8 ASR -> streaming **Kokoro-82M** neural TTS (6 voices, 24 kHz, Piper fallback, instant barge-in) |
| Floating UI & Overlay | `linux/hypr_ui/` + `linux/hypr_ui/web/` | `GtkLayerShell 0.1` + `WebKit2 4.1` React 19 / Tailwind v4 / Base UI / Motion single morphing orb, click-through Cairo annotation overlay |
| Safety & Takeover | `src/skydive_agent/safety/guardrails.py` + `actions/takeover_guard.py` | 60 Hz physical mouse takeover pause + `release_all()`, 4 modes (`guide`, `smart`, `ask`, `auto`), hard blocks on secret paths, optional local rules in `~/.config/skydive-agent/guardrails.local.json` |

## Measured Performance

Measured on Arch Linux / Omarchy (Hyprland 0.57.2, `3440x1440@200Hz`, AMD Ryzen AI MAX+ 395 / Radeon 8060S Strix Halo `Vulkan0`):

| Metric | Measured Result |
| --- | --- |
| Screen capture (`3440x1440` -> `960x402` JPEG) | **59.3 ms** median (54.4 ms min) |
| Tier 1 `d1-2B` box grounding | **10/10** hits, **189 ms** median (3.0 px median error) |
| Tier 1 `d1-2B` triage & safety risk | **7/8** route, **8/8** risk at **199 ms** |
| Tier 2 `GroundGUI-8B` fallback grounding | **10/10** hits, **350 ms** median (5.3 px median error) |
| Warm `/v1/session` click end-to-end | **243.1 ms** (4.5 px error from center) |
| Kokoro-82M neural TTS (CPU ONNX) | **359 ms** TTFA (746 ms total for 2.92 s audio, RTF 0.25) |
| Silero VAD / SenseVoice-Small ASR | **10.5 ms** VAD / **57–62 ms** ASR (CPU) |
| Kernel iGPU errors (`MES failed`) | **0** |

## Quick Start (Linux / Hyprland)

See [OMARCHY_HYPRLAND.md](OMARCHY_HYPRLAND.md) for the full local setup (systemd user units, Wayland layer rules, and model paths).

```bash
# Launch or toggle from the app launcher ("Icarus") or CLI
icarus

# Read-only annotations (no mouse, keyboard, or shell actions)
icarus --guide

# Stop active speech/actions and clear annotations
icarus --stop

# Quit UI, backend, and stop all 3 local model services
icarus --quit

# Health and protocol check
icarus --doctor --json
```

Icarus registers **zero global Hyprland hotkeys** so it never collides with window-manager bindings.

## Safety Guardrails

Four modes are available in the UI Settings menu or CLI:
- `guide`: read-only overlay annotations only.
- `smart` (default): asks approval for destructive/privileged shell commands, sensitive windows, and high-impact button labels.
- `ask`: asks approval before every input or shell action.
- `auto`: skips routine confirmations while keeping hard blocks on secret paths.

To add machine-specific protected paths or window titles without editing the repo, create `~/.config/skydive-agent/guardrails.local.json`:

```json
{
  "extra_secret_paths": ["(?:^|[/\\s'\"])\\.my-vault\\b"],
  "extra_sensitive_windows": ["\\bmy-broker\\b"]
}
```

## Tests

The Linux/Hyprland path is the primary tested target in this repo. The full upstream test suite includes macOS/Windows harness tests, so run the targeted 8-file suite:

```bash
.venv/bin/pytest \
  tests/test_kokoro_tts.py \
  tests/test_hyprland_modules.py \
  tests/test_hypr_ui_safety.py \
  tests/test_decision_engine.py \
  tests/test_security_guard.py \
  tests/test_vad_fallback.py \
  tests/test_platform_prompts_and_aliases.py \
  tests/test_llm_rescue_alternation.py
```

## Credits & License

- Built on [MiG-NJU/MiniSkydive](https://github.com/MiG-NJU/MiniSkydive) and includes the offline [skydive-arena/](skydive-arena) benchmark.
- Licensed under the **Apache License 2.0** — see [LICENSE](LICENSE).
- The Python package name remains `skydive-agent` (`src/skydive_agent`) for compatibility with upstream modules and entry points.
