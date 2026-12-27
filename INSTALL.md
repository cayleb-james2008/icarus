# Install Icarus

Icarus runs on Linux with Wayland, Hyprland, and PipeWire. All inference stays local on your machine.

## For AI agents

Follow these steps in order without inventing flags:

1. Clone the repository to `~/.local/share/icarus` (or update it if already present):

   ```bash
   git clone https://github.com/cayleb-james2008/icarus.git ~/.local/share/icarus
   ```

2. Run the Linux virtual-environment installer:

   ```bash
   cd ~/.local/share/icarus
   bash linux/install_linux.sh
   ```

   Optional voice extras (`kokoro-onnx`):

   ```bash
   .venv/bin/pip install -e ".[voice]"
   ```

3. Build the floating UI bundle if Node.js is installed:

   ```bash
   cd ~/.local/share/icarus/linux/hypr_ui/web
   npm ci && npm run build
   ```

4. Register your local GGUF models under `~/.config/local-models/models.json` and point `~/.config/skydive-agent/config.toml` at your local endpoints:
   - Tier 1 decision & grounding (`127.0.0.1:18495`): `LiquidAI/d1-2B-GGUF` (Q8_0)
   - Tier 2 fallback grounding (`127.0.0.1:18496`): `MAI-UI-8B-GGUF` (Q4_K_M)
   - Tier 3 vision planner (`127.0.0.1:18494`): `Holo4-35B-A3B-GGUF` (Q4_K_M)

5. Run the health check and report its exact JSON output:

   ```bash
   icarus --doctor --json
   ```

6. Manual desktop step: restart or reload your Hyprland session only after adding the optional layer rules to `~/.config/hypr/skydive.lua` and `require("hypr.skydive")` in your Hyprland config. Icarus registers zero global hotkeys.

7. Uninstall or reset:

   ```bash
   icarus --quit
   rm -rf ~/.local/share/icarus
   rm -f ~/.local/bin/icarus ~/.local/bin/skydive ~/.local/share/applications/icarus.desktop
   ```

   Your config in `~/.config/skydive-agent/` stays untouched unless you delete it explicitly.

## System requirements

- Arch Linux / Omarchy, Ubuntu, Debian, or Fedora with Wayland (`zwlr_layer_shell_v1`, `zwlr_screencopy_manager_v1`, `zwlr_virtual_pointer_manager_v1`, `zwp_virtual_keyboard_manager_v1`)
- Python 3.11+
- PipeWire (`pw-record`, `pw-play`), `grim`, `wl-copy`, `wtype`
- GTK Layer Shell (`GtkLayerShell 0.1`) and WebKit2 (`WebKit2 4.1`) for the floating orb UI
- `llama-server` (Vulkan or CUDA build) for local GGUF inference

## Verify

```bash
cd ~/.local/share/icarus
PYTHONPATH=src:. .venv/bin/pytest -q \
  tests/test_kokoro_tts.py \
  tests/test_hyprland_modules.py \
  tests/test_hypr_ui_safety.py \
  tests/test_hypr_ui_wiring.py \
  tests/test_decision_engine.py \
  tests/test_security_guard.py \
  tests/test_vad_fallback.py
python3 benchmarks/desktop_bench.py --quick
```

For full Hyprland details, see [OMARCHY_HYPRLAND.md](OMARCHY_HYPRLAND.md).
