# Whispr: a local, open-source alternative to Wispr Flow

This document seeds the project. It defines what Whispr is, the decisions already made, the questions still open, and the standards for code produced here. Once the repository has code, this content becomes the basis for CLAUDE.md.

## What Whispr is

Whispr is a voice productivity assistant for Windows, inspired by the user experience of Wispr Flow: press a hotkey, speak, and clean text appears in whatever application has focus. Everything runs locally. After installation it needs no cloud APIs, subscriptions, or network access.

Whispr does not copy proprietary code or reverse engineer Wispr Flow's internals. It studies the observable user experience and rebuilds comparable functionality from open-source components.

The target audience is experienced software engineers building a maintainable long-term project, not a proof of concept.

## What Whispr is not (non-goals)

- Not a general chat assistant. It transforms speech into text and actions.
- Not cloud-connected. No telemetry, no remote inference, no accounts.
- Not cross-platform in v1. Windows first; Linux and macOS are roadmap items.
- Not a Wispr Flow clone. Where their UX conflicts with local-first constraints, local-first wins.

## Priorities

When decisions conflict, resolve them in this order:

1. Privacy and offline execution
2. Low latency
3. Reliability
4. Maintainability and testability
5. Extensibility

## The core latency insight

Wispr Flow feels instant because dictation does not wait for AI cleanup. Whispr must preserve this: the raw transcript path (mic → STT → text insertion) is the hot path and must never block on the LLM. LLM-powered rewriting, formatting, and intent detection run as a separate opt-in path triggered by explicit commands or configuration.

Latency budgets on the reference hardware below:

| Path | Target | Ceiling |
|---|---|---|
| Hotkey release → text appears (GPU) | < 800 ms | 1.5 s |
| Hotkey release → text appears (CPU) | < 1.5 s | 3 s |
| Voice command → action executed | < 2 s | 4 s |
| LLM rewrite of a paragraph | < 3 s | 6 s |

Reference hardware: a desktop with an RTX-class GPU (8 GB+ VRAM) as the primary target, and a modern 8-core laptop CPU without a discrete GPU as the supported floor. Measure both in every latency benchmark.

## Technology decisions

Language: Python 3.12+, dependency management with `uv`, packaged as a modular `whispr` package (no monolithic scripts).

The following are working defaults, not open questions. Each has a fallback and a condition that would reopen the decision.

| Concern | Default | Fallback | Reopen if |
|---|---|---|---|
| Speech recognition | faster-whisper | whisper.cpp via bindings | faster-whisper cannot hit the CPU latency ceiling with the `small` model |
| STT models | `large-v3-turbo` on GPU, `small` on CPU | `distil-large-v3`, `base` | benchmarks show a better latency/accuracy point |
| Voice activity detection | Silero VAD | webrtcvad | Silero adds > 50 ms per chunk on the CPU floor |
| Audio capture | sounddevice | soundcard | device enumeration or WASAPI issues on Windows |
| LLM runtime | Ollama | llama-cpp-python embedded | Ollama's server model hurts startup or latency unacceptably |
| Text insertion | Clipboard paste (Ctrl+V) with clipboard restore for long text; SendInput keystroke injection for short text | keyboard/pynput | either method fails in target apps (see spike 1) |
| Configuration | YAML file, validated with pydantic | | never |

LLM default model: pick one small instruct model (3B or 4B class, e.g. `qwen2.5:3b-instruct`, `llama3.2:3b`, or `phi` family) after a short benchmark. Selection criteria: JSON/structured output reliability in Ollama, latency on reference hardware, RAM/VRAM footprint, instruction following on rewrite tasks. Multilingual quality matters but is secondary for v1. Document the benchmark results in `docs/`.

## Research spikes

Research is time-boxed and answers a specific question that blocks a decision. Do not produce broad surveys. Each spike ends with a short written finding in `docs/spikes/`, with sources cited and assumptions labeled with a confidence level.

1. **Text insertion reliability.** Test clipboard-paste and SendInput injection against: a plain Win32 app (Notepad), an Electron app (VS Code, Slack), a browser (Chrome), a UWP app, a terminal, and an elevated (admin) window. Which method works where? How do we detect failure? This decides the automation layer's design.
2. **Streaming STT feel.** Does incremental transcript display (words appearing while speaking) justify its complexity over transcribe-on-release for push-to-talk? Prototype both with faster-whisper and compare perceived latency.
3. **Wispr Flow UX study.** From public materials only (docs, videos, reviews, changelogs): document the dictation flow, rewrite commands, context handling, formatting behavior, and error recovery. Classify each observed behavior as deterministic logic, STT, LLM-driven, or OS automation. Label every inference with a confidence level; do not speculate without evidence.
4. **Default LLM benchmark.** The model selection described above.

## Prior art

Study these for architecture and design lessons, not for code reuse unless licenses allow:

- **Talon Voice**: the deepest voice command grammar and accessibility integration; closed core, scripting layer worth studying.
- **Serenade**: open-source voice coding; look at its command parsing and editor integration.
- **Handy**: open-source cross-platform push-to-talk dictation (Rust); the closest existing analog to Whispr's hot path.
- **whisper-writer**: minimal Python Whisper-to-keyboard tool; a baseline for what the simplest version looks like.
- **Buzz**: offline Whisper transcription desktop app; packaging and model management patterns.

For each project consulted, note its license, Windows support, and what Whispr borrows or rejects from its design.

## Architecture

Whispr is an event-driven pipeline. Components communicate through typed events on an internal bus, so each stage is replaceable and unit-testable.

```
Mic capture → VAD → audio buffer → STT → transcript
                                            ├── hot path: format (deterministic) → insert text
                                            └── AI path: prompt builder → Ollama → intent/rewrite → action router → automation
```

Design rules:

- The hot path contains no LLM calls and no network I/O.
- Deterministic formatting (capitalization, punctuation from STT, spacing) happens in code, not prompts, whenever possible.
- Audio capture, STT inference, and automation run on separate threads or processes; document the threading model with a diagram before implementing it.
- Every subsystem gets a state machine or sequence diagram (Mermaid) in `docs/architecture/` before its first implementation PR.
- The action router maps intents to actions through a registry, so new actions are plugins, not core edits.

### Directory structure

```
whispr/
    app/
        audio/          # capture, device management
        vad/            # voice activity detection
        transcription/  # STT engines behind a common interface
        llm/            # Ollama client, model management
        prompts/        # prompt templates, few-shot examples
        commands/       # command detection and parsing
        actions/        # action registry and implementations
        automation/     # text insertion, clipboard, app launching
        ui/             # tray icon, notifications, overlay (later)
        config/         # YAML loading, pydantic schemas
        events/         # event bus and event types
    tests/
    docs/
        architecture/
        spikes/
    scripts/
    configs/
    main.py
```

## Roadmap

### Phase 1: dictation (the real MVP)

Push-to-talk dictation that types into the focused application. Ship this before anything else.

- Global hotkey (configurable), press-and-hold and toggle modes
- Mic capture → VAD → faster-whisper → deterministic formatting → text insertion
- System tray icon with status (idle / listening / transcribing)
- YAML configuration: hotkeys, mic device, STT model, language, insertion method
- Structured logging, graceful shutdown, latency instrumentation on the hot path

Phase 1 is done when the GPU latency target is met and dictation works in the six app types from spike 1.

### Phase 2: AI cleanup and rewriting

- Ollama integration with the benchmarked default model
- Opt-in auto-cleanup of dictated text (filler removal, punctuation repair)
- Explicit rewrite commands: "rewrite professionally", "make this shorter", "bullet list", applied to selected text or the last dictation
- Prompt templates with few-shot examples; structured JSON output with schema validation

The intent/action output format:

```json
{
  "intent": "rewrite",
  "action": "replace_selection",
  "text": "...",
  "confidence": 0.9
}
```

Treat the confidence value as a routing heuristic (below threshold → ask or fall back to raw dictation), not as a calibrated probability.

### Phase 3: voice commands and actions

- Command detection (research grammar-based vs. LLM intent extraction; prefer deterministic grammar for the built-in commands, LLM for free-form)
- Built-in actions: open URL, create Markdown note, save transcript, copy to clipboard, launch application, run predefined commands
- User-defined commands in configuration

### Later

Continuous listening, wake word, streaming token display, GUI overlay (evaluate Tauri), plugin architecture, conversation memory, local embeddings and RAG, MCP integration, voice profiles, Linux and macOS support.

## Engineering standards

Code:

- Type hints everywhere; `pathlib`, `dataclasses` or pydantic models for data
- Composition over inheritance; small focused functions; docstrings on public APIs
- Dependency injection at module boundaries so engines (STT, VAD, LLM) are swappable and mockable
- Proper exception handling with structured logging; retries only where the failure is transient and retrying is safe
- No hardcoded values that belong in configuration
- Readability over cleverness; avoid speculative abstraction

Testing:

- Unit tests for every component behind the engine interfaces (with fakes for audio, STT, LLM)
- Integration tests for the pipeline with recorded audio fixtures
- Latency benchmarks as a repeatable script, run on both reference hardware profiles
- Failure scenario tests: mic disappears mid-capture, Ollama down, insertion target rejects input

Documentation:

- Architectural decisions recorded as short ADRs in `docs/architecture/`
- Comparisons justify the recommendation and cite sources; facts and assumptions clearly separated
- Installation guide covering Python, uv, Ollama, ffmpeg, CUDA/cuDNN, GPU drivers, Visual C++ runtime, microphone permissions, and troubleshooting

## Success criteria

Whispr v1 (through phase 2) is successful when:

- Dictation meets the latency budgets on both hardware profiles
- Text insertion works in all six app types from spike 1, or degrades with a clear user-visible fallback
- The machine's network can be disabled and every feature still works
- A new STT engine or LLM can be added by implementing one interface, without touching the pipeline
- A contributor can go from clone to running dictation by following the installation guide alone
