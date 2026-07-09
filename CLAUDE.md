# Whispr

Local, open-source voice dictation for Windows, inspired by Wispr Flow's UX. Press a hotkey, speak, and text appears in the focused application. Everything runs offline; no cloud APIs, no telemetry.

## Key documents

- [PROJECT_SEED.md](PROJECT_SEED.md): full project definition, technology decisions, research spikes, phased roadmap.
- [docs/superpowers/specs/2026-07-09-whispr-phase1-dictation-design.md](docs/superpowers/specs/2026-07-09-whispr-phase1-dictation-design.md): approved Phase 1 design (dictation MVP plus spikes 1 and 2).
- `docs/spikes/`: research spike findings (created as spikes complete).
- `docs/architecture/`: ADRs and diagrams (created as subsystems are designed).

Read the Phase 1 spec before implementing anything; it records decisions already made. Do not reopen decided questions without new evidence.

## Non-negotiable constraints

- The hot path (mic → STT → text insertion) never makes LLM calls or network I/O.
- Priorities when decisions conflict, in order: privacy/offline, latency, reliability, maintainability, extensibility.
- Latency budgets (hotkey release to visible text, median): under 800 ms on the RTX 3070, under 1.5 s on forced CPU.
- Dictated words are never silently lost; on insertion failure the text stays in the clipboard and the user is notified.
- English-only STT in Phase 1.

## Stack

Python 3.12+ managed with `uv`. faster-whisper (STT), Silero VAD, sounddevice (capture), pystray (tray), pydantic + YAML (config). Ollama arrives in Phase 2, not before.

GPU inference needs CUDA 12 cuBLAS + cudart, which ctranslate2 does not bundle. They live in the `cuda` optional extra: `uv sync --extra cuda` on NVIDIA machines (no system CUDA toolkit required), plain `uv sync` for CPU-only. `whispr.cuda.ensure_cuda_dll_path()` registers the DLL dirs and must run before any `faster_whisper` import; it no-ops when the extra is absent.

## Conventions

- Type hints everywhere; engines (capture, VAD, STT, inserter) sit behind small interfaces and are swappable/fake-able in tests.
- Deterministic logic in code, not prompts. Formatting is a pure function.
- No hardcoded values that belong in config.
- Composition over inheritance; readability over cleverness; no speculative abstraction.
- ADRs in `docs/architecture/` for architectural decisions; spike findings in `docs/spikes/` with sources cited and assumptions labeled with confidence levels.

## Git

- Repo-local identity: commits are authored as `fginocuevas <26106722+fginocuevas@users.noreply.github.com>`; the remote URL carries the `fginocuevas@` username hint so gh authenticates with that account for this repo only. Do not change either to the global defaults.
- Branch: `main`.
