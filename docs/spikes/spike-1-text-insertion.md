# Spike 1: text insertion reliability

Date: <fill in>. Method: dictate the phrase "the quick brown fox" into each
target using `scripts/skeleton_dictate.py --method <m>`, twice per cell.
Result values: OK (text correct), PARTIAL (garbled/missing chars), FAIL
(nothing inserted), plus a note.

| Target | clipboard | sendinput | Notes |
|---|---|---|---|
| Win32: Notepad | | | |
| Electron: VS Code editor pane | | | |
| Browser: Chrome, a Google Docs page | | | |
| UWP: Windows Search box (Win key, type into it) | | | |
| Terminal: Windows Terminal (PowerShell prompt) | | | |
| Elevated: Notepad run as administrator | | | |

## Failure detection

How does each method's caller know insertion did not land?
- clipboard: <observations: exceptions raised? silent no-op?>
- sendinput: <observations: SendInput return count, UIPI behavior on elevated windows>

## Decision

- Default strategy order: <clipboard first / sendinput first>, because <evidence>.
- Failure detection approach for Phase 1: <e.g. SendInput return count; clipboard
  paste treated as fire-and-forget with exception handling only>.
- Confidence: <high/medium/low> based on <n> runs per cell.

## Assumptions carried forward

<list, each with a confidence level>
