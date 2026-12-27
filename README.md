# Icarus

**A 100% local voice and vision desktop assistant for Linux, Wayland, and Hyprland.**

[Install](INSTALL.md)&nbsp;·&nbsp;[Hyprland Setup](OMARCHY_HYPRLAND.md)&nbsp;·&nbsp;[Benchmarks](benchmarks/results/desktop_wave7.json)&nbsp;·&nbsp;[Changelog](CHANGELOG.md)&nbsp;·&nbsp;[Apache-2.0](LICENSE)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/icarus/hero-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="assets/icarus/hero-light.png">
  <img src="assets/icarus/hero-dark.png" alt="Icarus React 19 Wayland orb UI showing the Command Capsule, Live Voice Listening transcript, Working and Guide Status pill, and Safety Approval Card">
</picture>

*Four live states captured from the built React 19 + GtkLayerShell orb bundle (`linux/hypr_ui/web/dist`).*

## Install

### Send this repo to your agent

```text
Install Icarus from https://github.com/cayleb-james2008/icarus following INSTALL.md
```

### Terminal quick setup

```bash
git clone https://github.com/cayleb-james2008/icarus.git ~/.local/share/icarus
cd ~/.local/share/icarus
bash linux/install_linux.sh
```

Launch or control Icarus from the app launcher (**Icarus**) or the CLI:

```bash
icarus                  # launch or toggle the floating orb
icarus --guide          # read-only overlay annotations (no mouse, keyboard, or shell actions)
icarus --stop           # stop active speech/actions and clear annotations
icarus --quit           # stop UI, backend, and all 3 local model services
icarus --doctor --json  # verify Wayland protocols, audio binaries, models, and UI bundle
```

Icarus registers zero global Hyprland hotkeys so it never collides with window-manager bindings.

<details>
<summary>Local model services (ports 18494, 18495, 18496)</summary>

Icarus runs three on-demand `llama-server` user units registered in `~/.config/local-models/models.json`. All three are stopped at rest and share one `gpu_slot()` lock so they never contend for GPU memory:

- `skydive-decision.service` (`127.0.0.1:18495`): `LiquidAI/d1-2B-GGUF` (Q8_0) for single-pass routing, risk scoring, and grounding.
- `skydive-grounder.service` (`127.0.0.1:18496`): `MAI-UI-8B-GGUF` (Q4_K_M) for specialist visual grounding when `d1-2B` confidence is low.
- `skydive-vlm.service` (`127.0.0.1:18494`): `Holo4-35B-A3B-GGUF` (Q4_K_M, 65K context, checkpointed KV cache) for multi-step planning and shell tasks.

</details>

<details>
<summary>Hyprland layer rules</summary>

Add layer rules to `~/.config/hypr/skydive.lua` and load them with `require("hypr.skydive")` in your Hyprland config. Icarus uses `zwlr_layer_shell_v1` directly for the blurred orb surface and click-through Cairo annotation overlay, with zero global keybindings.

</details>

<details>
<summary>Uninstall or reset</summary>

```bash
icarus --quit
rm -rf ~/.local/share/icarus
rm -f ~/.local/bin/icarus ~/.local/bin/skydive ~/.local/share/applications/icarus.desktop
```

User configuration in `~/.config/skydive-agent/` is left in place unless you remove it yourself.

</details>

## How it works

1. **Capture and listen:** `wayland_screencopy.py` grabs frames over `zwlr_screencopy_manager_v1` (`grim` fallback) while PipeWire streams 24 kHz audio through Silero VAD and Parakeet or SenseVoice-Small ASR.
2. **Handle fast commands locally:** Tier 0 reflexes and fuzzy AT-SPI2 resolve workspace switches, window focus, app launches, and accessible controls with zero GPU cost. Tier 0.5 reflexes track moving blobs, extract obstacle masks, and watch streaming audio cues.
3. **Route and ground with small models:** Tier 1 (`d1-2B`) classifies turns, checks safety risk, and predicts bounding boxes in a single pass with zero output tokens. Tier 2 (`MAI-UI-8B`) steps in when grounding confidence is low.
4. **Plan, act, and speak back:** Tier 3 (`Holo4-35B-A3B`) handles multi-step planning, visual QA, and shell work. Actions go through native Wayland virtual pointer/keyboard protocols with a 60 Hz mouse takeover pause. Replies stream over Kokoro-82M TTS with instant barge-in.

| Layer | Module / Service | Role |
| --- | --- | --- |
| Tier 0: Reflex | `src/skydive_agent/decision/hybrid_reflex.py`, `actions/atspi_grounder.py` | Workspace switches, window focus, URL/app opens, overlay clear, and fuzzy AT-SPI2 lookup (`0 ms`, `0 GPU`) |
| Tier 0.5: Realtime Reflexes | `agent/reflex_bridge.py`, `audio/audio_reflex.py`, `perception/{blob_tracker,scene_mask,deictic_strip}.py` | Moving-target tracking, obstacle masks, 2x2 deictic contact sheets, and streaming audio-watch triggers |
| Tier 1: Decision Model | `LiquidAI/d1-2B-GGUF` Q8_0 (`127.0.0.1:18495`, `/v1/systemone`) | Single-pass multimodal routing, risk scoring, and bounding-box grounding |
| Tier 2: Fallback Grounder | `MAI-UI-8B-GGUF` Q4_K_M (`127.0.0.1:18496`) | Specialist visual grounding when `d1-2B` box confidence is low |
| Tier 3: Planner | `Holo4-35B-A3B-GGUF` Q4_K_M (`127.0.0.1:18494`) | Multi-step planning, visual QA, history recall, and shell tasks (`65K` context, `ckpt=16/1024`, shared `gpu_slot()` lock) |
| Screen Capture | `src/skydive_agent/actions/wayland_screencopy.py` | Direct `zwlr_screencopy_manager_v1` frame capture (`grim` fallback) with frame diffing |
| Native Wayland Input | `src/skydive_agent/actions/wayland_{wire,keymap,input}.py` | Pure-Python `zwlr_virtual_pointer_manager_v1` and `zwp_virtual_keyboard_manager_v1` client (no root or `ydotoold`) |
| Voice Pipeline | `src/skydive_agent/audio/{pipewire_io,kokoro_tts,stream_tts}.py` | `pw-record` -> Silero VAD -> Parakeet / SenseVoice-Small ASR -> `FastKokoroEngine` Kokoro-82M streaming TTS (Piper fallback, instant barge-in) |
| Floating UI & Overlay | `linux/hypr_ui/` + `linux/hypr_ui/web/` | `GtkLayerShell 0.1` + `WebKit2 4.1` React 19 / Tailwind v4 / Base UI / Motion orb and 10-shape click-through Cairo overlay |
| Safety & Takeover | `src/skydive_agent/safety/guardrails.py`, `actions/takeover_guard.py` | 60 Hz physical mouse takeover pause, 4 safety modes, secret-path hard blocks, and optional local rules |

## Measured performance

### Hyprland desktop

Measured on Arch Linux / Omarchy (Hyprland 0.57.2, `3440x1440@200Hz`, AMD Ryzen AI MAX+ 395 / Radeon 8060S Strix Halo `Vulkan0`). Results are committed in [`benchmarks/results/desktop_wave7.json`](benchmarks/results/desktop_wave7.json) and compared with [`benchmarks/results/desktop_baseline.json`](benchmarks/results/desktop_baseline.json).

| Metric | Baseline | Current |
| --- | --- | --- |
| Screen capture (`wayland_screencopy`) | `56.11 ms` p50 / `16.66 FPS` | **`5.07 ms` p50 / `188.27 FPS`** |
| `/v1/session` WebSocket warm round-trip | `0.34 ms` (`29.30 ms` cold) | **`0.24 ms`** (`66.07 ms` cold) |
| Tier 1 `d1-2B` unseen UI grounding | — | **`hit`, `545.08 ms`** |
| Tier 2 `MAI-UI-8B` unseen UI grounding | — | **`hit`, `1,411.37 ms`** |
| Kokoro-82M TTS TTFA / barge-in stop | `805.33 ms` cold | **`166.79 ms` / `0.01 ms`** |
| Safety guardrails matrix | `21/21` (100%) | **`21/21` (100%)** |
| `icarus --doctor --json` | `ok=true` | **`ok=true`** |
| Kernel GPU errors (`MES failed`) | `0` | **`0`** |

### Honest limits (Skydive-Arena)

Icarus is built for everyday local desktop control, not to beat cloud-hosted real-time video models on arcade benchmarks. On the 13-task offline [Skydive-Arena](skydive-arena/) suite (Wave 9, [`arena_wave9_phaseA.json`](benchmarks/results/arena_wave9_phaseA.json) and [`arena_wave9_phaseB.json`](benchmarks/results/arena_wave9_phaseB.json)):

| Agent | Runtime | Skydive-Arena average (out of 1,000) |
| --- | --- | --- |
| ChatGPT Skydive | Proprietary cloud streaming video + audio model | `814.7` |
| Upstream MiniSkydive | Cloud `DeepSeek-V4.1-Flash` (arXiv:2612.35593) | `453.0` |
| Icarus (Wave 9, local) | Local `Holo4-35B-A3B` on Strix Halo | `168.2` all-13 (`273.3` on 8 completed, `2,186` total pts) |

Strongest measured local task scores include `stop` (`695` in Wave 8, `615` in Wave 9), `desk` (`664` in Wave 7, `483` in Wave 9), `studio` (`538` in Wave 9), and `courier` (`435` in Wave 9). Discrete-frame open-weight vision models are natively deaf and run at seconds per turn, which leaves a real gap on tight audio-visual timing games.

## Safety guardrails

Four modes are available in the UI Settings menu or CLI:

- `guide`: read-only overlay annotations only.
- `smart` (default): asks approval for destructive or privileged shell commands, sensitive windows, and high-impact button labels.
- `ask`: asks approval before every input or shell action.
- `auto`: skips routine confirmations while keeping hard blocks on secret paths.

To add machine-specific protected paths or window titles without editing the repo, create `~/.config/skydive-agent/guardrails.local.json` (mode `0600`):

```json
{
  "extra_secret_paths": ["(?:^|[/\\s'\"])\\.my-vault\\b"],
  "extra_sensitive_windows": ["\\bmy-broker\\b"]
}
```

## Verify & develop

Run the targeted Linux/Hyprland test suite (the full upstream suite includes macOS and Windows harness tests):

```bash
PYTHONPATH=src:. .venv/bin/pytest -q \
  tests/test_kokoro_tts.py \
  tests/test_hyprland_modules.py \
  tests/test_hypr_ui_safety.py \
  tests/test_hypr_ui_wiring.py \
  tests/test_overlay_ui.py \
  tests/test_decision_engine.py \
  tests/test_security_guard.py \
  tests/test_vad_fallback.py \
  tests/test_audio_perception.py \
  tests/test_audio_reflex.py \
  tests/test_visual_reflex.py \
  tests/test_vision_stream.py \
  tests/test_motor_fastpath.py \
  tests/test_engine_core.py \
  tests/test_deictic_and_audio_reflex.py \
  tests/test_inline_splitter.py \
  tests/test_wave4_realtime.py \
  tests/test_wave6_av_reflexes.py \
  tests/test_wave6_loop_memory.py \
  tests/test_wave7_reflexes.py \
  tests/test_wave8_memory_runtime.py \
  tests/test_wave8_reflex_wiring.py \
  tests/test_wave9_auto_repeat.py \
  tests/test_wave9_memory_diff.py \
  tests/test_wave10_memory_deictic.py \
  tests/test_wave10_reflex_keyhold.py \
  tests/test_benchmarks.py
```

Run the quick local desktop probe:

```bash
python3 benchmarks/desktop_bench.py --quick
```

## Credits & license

- Built on [MiG-NJU/MiniSkydive](https://github.com/MiG-NJU/MiniSkydive) and includes the offline [skydive-arena/](skydive-arena) benchmark.
- Licensed under the **Apache License 2.0**. See [LICENSE](LICENSE).
- The Python package name remains `skydive-agent` (`src/skydive_agent`) for compatibility with upstream modules and entry points.
