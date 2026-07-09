# Spike 2: streaming vs transcribe-on-release

Date: <fill in>. Device used: <cuda/cpu>. Script: scripts/spike_streaming.py.

| Dictation length | on-release t_complete | chunked t_first | chunked t_complete | chunked quality notes |
|---|---|---|---|---|
| ~5 s | | | | |
| ~20 s | | | | |
| ~60 s | | | | |

## Decision

- Hold mode: <on-release / chunked>, because <evidence>.
- Toggle mode (long dictations): <on-release is acceptable / chunked transcription
  needed above N seconds>, because <evidence>.
- If chunked is needed: chunk size <n>s, boundary handling <approach>.
- Confidence: <high/medium/low>.
