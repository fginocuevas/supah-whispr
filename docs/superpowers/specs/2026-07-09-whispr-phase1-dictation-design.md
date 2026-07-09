# Whispr Phase 1: push-to-talk dictation

Design spec, approved 2026-07-09. Derived from [PROJECT_SEED.md](../../../PROJECT_SEED.md). Covers Phase 1 (dictation MVP) plus the two research spikes that block it.

## Goal

Press a hotkey, speak, release, and clean English text appears in whatever Windows application has focus. Everything runs locally on the user's machine with no network access.

## Scope

In scope:

- Push-to-talk (hold) and toggle dictation modes via a configurable global hotkey
- Local speech-to-text with faster-whisper, English only
- Deterministic text formatting (no LLM anywhere in Phase 1)
- Text insertion into the focused application
- System tray icon with state display, plus sound cues on record start/stop
- YAML configuration validated with pydantic
- Spike 1 (text insertion reliability) and spike 2 (streaming vs transcribe-on-release)
- Structured logging, latency instrumentation, graceful shutdown
- Runs from source via `uv`

Out of scope (later phases):

- LLM cleanup, rewriting, intent detection (Phase 2)
- Voice commands and the action router (Phase 3)
- Continuous listening, wake word, on-screen overlay, installer packaging
- Multilingual support

## Decisions already made

| Concern | Decision | Rationale |
|---|---|---|
| Hardware target | Laptop with RTX 3070 (8 GB) primary; same machine with forced CPU as the floor | The user's dev machine; both seed profiles testable locally |
| STT models | `distil-large-v3` on CUDA, `small.en` on CPU | English only was confirmed, so English-optimized models win on latency |
| Language | English only | User decision; multilingual deferred |
| State feedback | Tray icon plus sound cues | Cheap, effective, matches Wispr Flow UX; overlay deferred |
| Build strategy | Walking skeleton first, then spikes on the skeleton, then the real package | De-risks integration seams earliest; spike code reuses skeleton plumbing |
| Audio capture | `sounddevice` | Seed default |
| VAD | Silero VAD | Seed default |
| Insertion | Clipboard paste with restore, SendInput as the alternative; default order decided by spike 1 | Seed default pending spike validation |
| Config | YAML plus pydantic | Seed decision |

## Latency budgets

From the seed, measured hotkey release to text visible:

| Path | Target (median) | Ceiling |
|---|---|---|
| RTX 3070 (CUDA) | < 800 ms | 1.5 s |
| Forced CPU | < 1.5 s | 3 s |

## Milestones

### M0: walking skeleton

One script in a fresh `uv` project. Hardcoded hotkey; `sounddevice` records while held; on release, faster-whisper (`distil-large-v3`, CUDA) transcribes; result is pasted into the focused app via clipboard with clipboard restore.

Done when: dictation lands in Notepad and a first end-to-end latency number is logged.

### M1: spike 1, insertion matrix

Using the skeleton's insertion code, test clipboard-paste and SendInput injection against six app types: plain Win32 (Notepad), Electron (VS Code or Slack), browser (Chrome), UWP, terminal, and an elevated (admin) window.

Output: findings in `docs/spikes/spike-1-text-insertion.md` with sources and confidence labels, the chosen default insertion strategy order, and a failure-detection approach (how the inserter knows a paste or injection did not land).

### M2: spike 2, streaming vs on-release

Prototype incremental transcription (chunks transcribed while recording) against transcribe-on-release on the skeleton. Measure both variants on short (5 s), medium (20 s), and long (60 s) dictations using two numbers: time from hotkey release to first text visible, and time to complete text visible.

Output: findings in `docs/spikes/spike-2-streaming-stt.md` and a decision. Working hypothesis: on-release is sufficient for hold mode if it fits the budget; chunked transcription matters for long toggle-mode dictations.

### M3: package scaffold

The real `whispr` package per the seed's directory layout: pydantic-validated YAML config, typed event definitions, engine interfaces (capture, VAD, STT, inserter), structured logging. No behavior yet beyond loading config and wiring the bus.

### M4: hot path

The production pipeline on threads. Both hotkey modes. Silero VAD trims silence in hold mode and segments audio in toggle mode (shape informed by spike 2). Deterministic formatter. Insertion per spike 1's findings. Latency instrumentation at every stage boundary.

### M5: tray and sound

`pystray` tray icon reflecting the state machine (idle, listening, transcribing, error), sound cues on record start/stop and on errors, quit via tray menu.

### M6: hardening

Failure scenarios implemented and tested, repeatable latency benchmark script for both hardware profiles, installation guide, manual insertion-matrix checklist rerun, acceptance run against the criteria below.

## Architecture

Phase 1 implements the seed's hot path only. The event bus and engine interfaces are shaped so the Phase 2 AI path attaches without rework.

```
hotkey listener ──RecordStart/RecordStop──▶ state machine
sounddevice capture ──frames──▶ queue ──▶ VAD ──▶ STT worker ──▶ formatter ──▶ inserter
                                                                    tray + sounds ◀── state transitions
```

### Components

Each component sits behind a small interface and can be replaced by a fake in tests.

- Hotkey listener: registers the global hotkey, emits `RecordStart` and `RecordStop` events. Hold mode starts on press and stops on release; toggle mode alternates on press.
- Audio capture: `sounddevice` callback pushing frames onto a queue. Owns device selection and recovery when a device disappears. The callback only enqueues; it never does work.
- VAD: Silero. Hold mode: trims leading and trailing silence before STT. Toggle mode: a long pause flushes the buffer to STT so text arrives during dictation rather than as one lump at the end (final shape depends on spike 2).
- STT engine: faster-whisper wrapper. The model loads once at startup and stays warm in a dedicated worker thread; transcribe calls are serialized through that thread. The interface takes audio and returns text plus timing metadata.
- Formatter: deterministic post-processing in code, not prompts. Capitalization, spacing, stripping known Whisper filler artifacts. A pure function.
- Inserter: one interface, two strategies (clipboard paste with clipboard restore; SendInput injection). Default order and failure detection come from spike 1. On total failure the text stays in the clipboard and the user is notified.
- State machine: `IDLE → RECORDING → TRANSCRIBING → INSERTING → IDLE`, with `ERROR` reachable from any state. The single source of truth for app state; the tray icon and sound cues subscribe to its transitions.
- Event bus: minimal in-process typed pub/sub. Dataclass events, thread-safe queue dispatch, no external broker. This is the seam Phase 2 attaches to.
- Tray UI and sounds: `pystray` icon per state; `winsound` (or equivalent) cues on record start, record stop, and error.
- Config: YAML loaded into pydantic models at startup. Keys: hotkey and mode, mic device, STT model and device, insertion strategy order, sounds on/off, log level, output paths.

### Threading model

The main thread runs the tray loop (a pystray requirement on Windows). The hotkey listener, audio callback, and STT worker each run on their own thread. Events cross threads through the bus's queue. The audio callback never blocks: capture enqueues frames and everything downstream consumes them.

### Data flow, hold mode

1. Hotkey press: state RECORDING, start cue plays, capture buffers frames.
2. Hotkey release: stop cue plays, state TRANSCRIBING, VAD trims, STT worker transcribes.
3. Formatter cleans the text.
4. State INSERTING, inserter delivers the text.
5. State IDLE.

Latency instrumentation timestamps every stage boundary and logs a per-dictation breakdown.

## Error handling

- Mic disappears mid-recording: capture emits a device-lost event; state machine enters ERROR, the error cue plays, the tray shows the fault. On the next hotkey press, devices are re-enumerated; if the configured device is gone, fall back to the system default.
- Model load failure at startup (missing CUDA, bad model name, no disk space): fail fast with a readable message naming the fix. If CUDA initialization specifically fails, fall back to CPU automatically with a logged warning instead of exiting, since the same build must run on the CPU floor.
- Insertion failure: try the strategy chain in configured order using spike 1's detection approach. If every strategy fails, leave the text in the clipboard, play the error cue, and show a tray notification that says the text is in the clipboard. Dictated words are never silently lost.
- Hotkey registration conflict: detected at startup, named in the error message, resolvable via config.
- Empty transcription (silence, or VAD trimmed everything): insert nothing, return to IDLE, play a distinct "nothing heard" cue.
- Graceful shutdown: tray quit and Ctrl+C both stop capture, drain any in-flight transcription with a timeout, restore the clipboard if a paste was mid-flight, and flush logs.

## Testing

- Unit tests: formatter, state machine, config validation, event bus, and each component against its interface using fakes (fake capture yields fixture frames, fake STT returns canned text, fake inserter records calls).
- Integration tests: the real pipeline runs headless with recorded WAV fixtures replacing the mic; assertions target the text handed to a fake inserter. Cases include VAD trimming and toggle-mode segmentation.
- Latency benchmark: a repeatable script pushes at least 20 fixture dictations through the real STT on CUDA and on forced CPU and reports per-stage and end-to-end percentiles against the budgets.
- Insertion matrix: spike 1's six-app checklist becomes a documented manual checklist, rerun at M6. It requires real foreground applications, so it stays manual in Phase 1.

## Acceptance criteria

Phase 1 is done when:

1. Hold-to-talk and toggle dictation both work end to end.
2. Hotkey release to visible text is under 800 ms median on the RTX 3070 and under 1.5 s median on forced CPU, per the benchmark script.
3. Insertion works in all six app types, or fails into the clipboard-plus-notification fallback. Never silently.
4. With the network disabled, every feature still works.
5. Unit and integration suites pass, and a clean clone reaches working dictation by following the installation guide alone.
6. Both spike findings are written up in `docs/spikes/` with the decisions they produced.

## Open questions resolved by spikes

- Default insertion strategy order and failure detection: spike 1 (M1).
- Whether toggle mode uses chunked transcription and at what pause threshold: spike 2 (M2).

No other open questions remain in Phase 1 scope.
