---
name: session-preflight
description: Check a session script before the participant arrives - every `nigym play` line of it goes through the checks a run makes before its window (curriculum, rig, the curriculum on the rig, optionally each game built once), plus the run numbers, the data folder, the free disk space and the controller at rest. Use when asked whether a session is ready, to check or "preflight" a session script, after writing or editing one, or before an acquisition.
---

# Checking a session before it is acquired

A run stops with a message when something is wrong, before the participant's screen (AGENTS.md, rule 4). In a session that message comes at the run's turn: the fifth run's missing curriculum is found with the participant in the scanner. The preflight asks every run of the script the same questions, at the desk.

```bash
uv run python .claude/skills/session-preflight/preflight.py configs/<team>/subjects/sub-<label>/ses-<NNN>/<name>.sh --load-games --pad
```

Run it from the repository root, as the script is. It reads only: it starts no run, no recording, and writes nothing. Before `--pad`, ask for hands off the controller: it reads it at rest for one second.

## What it checks

| Check | What it catches |
|---|---|
| shell syntax; the head's `SUBJECT`, `SES`, `RIG`, against the script's folder | a copied script that still names another participant or session |
| `nigym record start` has `--session-pid $$` | a recording that would end at once |
| each `nigym play` line that is not commented out: the command line, the curriculum, the rig file, the curriculum on the rig | everything a run refuses before its devices open: `docs/sessions/what-happens-in-a-run.md`, steps 1 to 4. The message is the run's own |
| with `--load-games`, each game built, reset and closed once | step 5: a backend whose extra is not installed, a missing game file |
| the same curriculum with the same `--run` twice | a line that would be written as a second attempt of another |
| a run whose folder has data already | a wrong session number, or a session started before |
| `--resume` with no earlier run of the curriculum | no surprise that the game starts at its beginning |
| the data folder, and the free space in it (warns under 20 GB) | a session of games writes gigabytes of frames |
| with `--pad`, each controller: buttons held, axes off centre | a stuck trigger or a worn stick, which the calibration and the games then read as a press |

A line whose variables the script's head does not set (a positional `$1`, a command substitution) is reported as not checked: give the value in the environment, or check that line by hand.

## Reading the report

Every line starts with `ok`, `WARN` or `FAIL`, and the exit status is 1 with any `FAIL`.

- **`FAIL` with a run's message**: find the message in `docs/troubleshooting.md` by its beginning. Fix the cause, never the message: an edit to a rig file that only silences it lets the session run with an invisible problem.
- **`WARN: ... has no measured latencies`**: expected on a mock rig. On the acquisition rig, measure it (`docs/rig/measure-the-rig.md`).
- **`WARN: ... has data already`**: ask the experimenter. A session that is being resumed has data, and that is right (`docs/sessions/session-scripts.md`, "Resume a stopped session").
- **A controller that is not at rest**: do not calibrate over it. Find out which control it is with `uv run nigym gamepad`, which shows what the controller sends, and tell the experimenter: it is hardware until shown otherwise.

Report the `FAIL`s, then the `WARN`s, then what was not checked, with numbers. Do not edit a rig file or run `uv sync` to clear a line without asking: other sessions read the rig file, and a `uv sync` removes the extras it does not name.

## What it cannot check

Say so in the report, and point to `docs/sessions/run-a-session.md`, "The room":

- the scanner's trigger reaches the computer as the rig's key;
- the window opens on the participant's screen, at its resolution;
- the sound reaches the participant;
- the recorder may read the input devices (`docs/sessions/recording.md`, "Before the first session on a machine");
- any line of the script that is not `nigym play`: an eye tracker, another task program.

`uv run nigym rig --rig <rig> --measure` tests the display, the triggers and the controls on the rig itself.
