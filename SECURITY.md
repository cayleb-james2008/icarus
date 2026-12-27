# Security Policy

## Supported scope

Security fixes land on the `main` branch of `cayleb-james2008/icarus`.

Icarus binds its API and WebSocket server to loopback (`127.0.0.1:8790`) without external authentication, enforces `Host` and `Origin` checks against DNS rebinding and cross-origin browser pages, sends zero telemetry to external services, and blocks sensitive filesystem paths by default in `src/skydive_agent/safety/guardrails.py`.

## Reporting a vulnerability

Do not open a public issue for security bugs. Report them privately through **GitHub Security Advisories** (`Security` tab -> `Report a vulnerability` on this repository).

Include:
- Affected component or file path
- Minimal reproduction steps
- Expected vs. actual behavior

We will acknowledge reports and coordinate a fix before public disclosure.

## Hardening notes for users

- Keep `[server].host = "127.0.0.1"` in `~/.config/skydive-agent/config.toml`.
- Keep `guardrails.local.json` at mode `0600` if you add machine-specific protected paths or window rules.
- Use `guide` mode when running read-only demonstrations or testing untrusted screens.
