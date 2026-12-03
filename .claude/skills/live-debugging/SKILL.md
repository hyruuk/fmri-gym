---
name: live-debugging
description: What to do when a run stops, crashes or behaves wrongly during a session, with a participant waiting - find out what happened from the run's own records, tell a hardware fault from a software one, pick the fastest safe way to go on, and leave the proper fix for afterwards. Use during an acquisition or a rehearsal when a run quit, froze, would not start, ignored the controller or the trigger, or when asked what happened in a run that stopped.
---

# A run went wrong during a session

The experimenter decides whether a run is played again, carried on or skipped (`docs/sessions/run-a-session.md`, "When a run stops"). Your part is to say what happened, quickly and from the records, and to offer the ways to go on.

With a participant in the scanner, answer in this order: **what happened**, in one line; **the fastest safe way to go on**, as a command or an edit; then, only if asked or once the session is over, the cause and the proper fix. Say what you did not check.

## 1. What happened: read the records, not the code

A run that got past its start-up checks leaves its folder, `<data root>/sub-<label>/ses-<NNN>/beh/<run>/` (`docs/data/output.md`):

```bash
ls -dt <data root>/sub-<label>/ses-<NNN>/beh/*_run-* | head -3      # the newest run folder
tail -n 1 <run>/pygame_events.jsonl                                # run_end, and how: finished, time_up, quit, error: ...
grep '"type": "console"' <run>/pygame_events.jsonl | tail -n 20    # what the console printed last
```

| What you find | What it means |
|---|---|
| no folder for the run | its start-up checks refused it: the message is on the console, its fix in `docs/troubleshooting.md` and the `troubleshooting` skill |
| `run_end` with `how: quit` (exit status 3) | CTRL+ESCAPE, the window closed, or Ctrl+C. Nothing is wrong with the run |
| `run_end` with `how: error: ...` | the run stopped on that error; the console lines above it say where |
| no `run_end` line | the process was killed or the machine went down. At most the last second is lost |
| a block's folder with no `block_end` line in its log | the run died inside that block |
| a folder ending in `_02` | a second attempt of the same run. Both are kept; never delete or rename one |

The manifest (`<run>/manifest.json`) says what the run opened: the display, the sound output, each controller with its calibration, the trigger line, and the commit of the code (`versions.git`, `-dirty` when files were edited).

## 2. Hardware or software

Decide this before reading any code. A fault that follows the device is hardware, whatever the program says about it.

- **The controller does nothing, or acts by itself.** `uv run nigym gamepad --rig <rig>` shows what the controller sends and what is made of it. A button that shows held with hands off, or an axis that rests away from its centre, is the controller, its cable or its interface box: no calibration fixes it. If the window shows the presses and the game ignored them, look at the curriculum's `controls` and at the run's `input_event` lines.
- **The run waits for the scanner and the scanner is running.** The run's `pygame_event` lines show every key the computer received. No key at each volume: the trigger box, its cable or its mode. A key that is not the rig's `triggers.sync.key`: the rig file names the wrong key.
- **No picture, or the wrong screen.** The manifest's `display` says the monitor and the size the window got. Compare with the rig's `screen`.
- **No sound.** The manifest's `audio` says the output device opened. The operating system's default output at the run's start is the one used.
- **The calibration will not finish.** It waits on the controller, never on a clock: a step that never ends means an axis that never becomes still or never reaches its stop. Read the controller at rest (`session-preflight`'s `--pad`).

## 3. Going on

`docs/sessions/session-scripts.md`, "Resume a stopped session", is the procedure:

1. Comment out (`#`) the lines of the runs already played, and of any run that is skipped. Do not renumber: a run's `--run` is the design's.
2. A run played again uses the same line: it writes `_02` beside the first attempt and meets the same episodes. A run carried on needs `--resume` on its line.
3. Start the script again in the same session.

Fastest safe workarounds, when the cause cannot be fixed now:

- a game that cannot start: skip its line, play the next;
- a controller control that is broken: play the curricula that do not bind it (`grep -l <CONTROL_NAME> configs/**/curricula/**/*.json` lists the ones that do);
- a trigger that does not arrive: this is not a software decision. `--dummy-trigger` starts a run with no trigger and is for tests; the experimenter decides whether such a run is worth acquiring, and the manifest records it.

Change a session script, a curriculum or a controls mapping freely. Ask before changing a rig file, the code, or the installed packages, and before stopping any process. Never write in the data folder.

## 4. Afterwards

- The script is committed as it was run, commented lines included: it says what the session played.
- Write down each run that stopped: when, why, what was decided.
- A change made to the code or to a shared config during the session becomes an issue or a pull request, with the run folder that shows the problem (the `pull-request` skill). A fix that only this session needed stays on the session's branch.
- A message that had no entry in `docs/troubleshooting.md` gets one.
