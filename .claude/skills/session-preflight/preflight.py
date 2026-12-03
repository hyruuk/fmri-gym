#!/usr/bin/env python3
"""Check a session script before the participant arrives. Reads only; writes nothing.

    uv run python .claude/skills/session-preflight/preflight.py <session script> [--load-games] [--pad]

Run it from the repository root, as the session script is. Each `nigym play` line of the
script goes through the checks a run makes before its window (humans/play.py), so what is
reported here is what the run would say.
--load-games  also build, reset and close each game once (seconds per game)
--pad         also read each plugged-in controller at rest for one second: hands off
Each line of the report starts with ok, WARN or FAIL. Exit status 1 if any line is FAIL.
"""
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

from humans.config.curriculum import Curriculum
from humans.config.rig import RigConfig
from humans.config.run import RunConfig
from humans.play import build_parser
from humans.save.bids import run_label, task_label

MIN_FREE_GB = 20
fails = 0


def say(level, text):
    global fails
    fails += level == "FAIL"
    print(f"{level:4}  {text}")


def assignments(text):
    """The script's NAME=value lines, with ${NAME:-default} and earlier names filled in."""
    env = {"PWD": os.getcwd(), "HOME": str(Path.home())}
    for name, value in re.findall(r"^([A-Z_][A-Z0-9_]*)=([^\s#]*)", text, re.M):
        value = re.sub(r"\$\{%s:-([^}]*)\}" % name, r"\1", value).strip("\"'")
        env.setdefault(name, fill(value, env))
    return env


def fill(text, env):
    return re.sub(r"\$\{?([A-Za-z_][A-Za-z0-9_]*)\}?", lambda m: env.get(m.group(1), m.group(0)), text)


def play_commands(text, env):
    """The arguments of each `nigym play` line that is not commented out, variables filled in."""
    commands = []
    for line in text.replace("\\\n", " ").splitlines():
        found = re.search(r"\b(?:nigym|neuroimagym)\s+play\s+(.*)", line)
        if found and not line.lstrip().startswith("#"):
            commands.append(shlex.split(fill(found.group(1), env).rstrip(")")))
    return commands


def check_run(argv, seen):
    """One run, through the checks of humans/play.py's main, up to the devices."""
    if any("$" in word for word in argv):
        say("WARN", f"not checked, a variable this script does not set: {' '.join(argv)}")
        return None
    try:
        args = build_parser("nigym play").parse_args(argv)
        curriculum = Curriculum.load(args.curriculum)
        rig = RigConfig.open(args.rig)
        config = RunConfig.from_args(args, curriculum, rig)
        problems = config.problems(load_games="--load-games" in sys.argv)
    except (SystemExit, Exception) as error:  # the run's own message is the report
        say("FAIL", f"--run {argv[argv.index('--run') + 1] if '--run' in argv else '?'}: {error}")
        return None
    name = Path(args.curriculum).name
    label = run_label(args.subject, args.ses, task_label(args.curriculum), args.run)
    for problem in problems:
        say("FAIL", f"run {args.run}, {name}: {problem}")
    if label in seen:
        say("FAIL", f"run {args.run}, {name}: the same curriculum and --run as an earlier line, so it would "
                    "be written as a second attempt of that run")
    seen.add(label)
    for warning in (rig.fixation_warning, rig.measured_latency_warning):
        if warning and warning not in seen:
            say("WARN", f"rig: {warning}")
            seen.add(warning)
    beh = Path(rig.data_root) / args.subject / f"ses-{args.ses:03d}" / "beh"
    if (beh / label).exists():
        say("WARN", f"run {args.run}, {name}: {beh / label} has data already: this run would be attempt 2 or more")
    earlier = list((Path(rig.data_root) / args.subject).glob(f"ses-*/beh/*_task-{task_label(args.curriculum)}_run-*"))
    if not problems:
        length = f"{args.duration:g} s" if args.duration else "to the curriculum's end"
        resume = "" if not args.resume else ", resume" if earlier else ", resume (no earlier run of it: from the beginning)"
        say("ok", f"run {args.run}, {name}: {length}" + (", loop" if args.loop else "") + resume)
    return rig


def check_rig(rig):
    root = Path(rig.data_root)
    say("ok", f"data in {root.resolve()}" + ("" if root.is_absolute() else f" (data_root '{rig.data_root}', from this folder)"))
    there = root if root.exists() else Path.cwd()
    free = shutil.disk_usage(there).free / 1e9
    say("ok" if free >= MIN_FREE_GB else "WARN", f"{free:.0f} GB free there")
    print(f"      rig: {rig.status()}\n      Compare the screen, the inputs and the trigger with the room.")


def check_pad():
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ["SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS"] = "1"
    import pygame
    pygame.init()
    pads = [pygame.joystick.Joystick(i) for i in range(pygame.joystick.get_count())]
    if not pads:
        say("WARN", "no controller is plugged in")
    end = time.time() + 1
    while time.time() < end:
        pygame.event.pump()
        time.sleep(0.01)
    for pad in pads:
        held = [b for b in range(pad.get_numbuttons()) if pad.get_button(b)]
        off = {a: round(pad.get_axis(a), 2) for a in range(pad.get_numaxes()) if abs(pad.get_axis(a)) > 0.2}
        say("WARN" if held or off else "ok",
            f"{pad.get_name()} at rest: buttons held {held or 'none'}, axes off centre {off or 'none'}"
            + (" (a trigger axis rests at -1 on some controllers; any other is a fault)" if off else ""))


def main():
    paths = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(paths) != 1:
        sys.exit(__doc__)
    script = Path(paths[0])
    if not script.is_file():
        sys.exit(f"{script}: no such session script")
    syntax = subprocess.run(["sh", "-n", str(script)], capture_output=True, text=True)
    say("FAIL" if syntax.returncode else "ok", f"shell syntax {syntax.stderr.strip()}".rstrip())
    text = script.read_text()
    env = assignments(text)
    say("ok", f"SUBJECT={env.get('SUBJECT')} SES={env.get('SES')} RIG={env.get('RIG')}")
    folder = re.search(r"(sub-[A-Za-z0-9]+)/ses-(\d+)/", str(script.resolve()))
    if folder and (folder.group(1) != env.get("SUBJECT") or not str(env.get("SES", "")).isdigit()
                   or int(folder.group(2)) != int(env["SES"])):
        say("WARN", f"the script is in {folder.group(0)} and its head says otherwise")
    if "record start" in text and "--session-pid" not in text:
        say("FAIL", "nigym record start has no --session-pid $$")
    commands = play_commands(text, env)
    say("ok" if commands else "WARN", f"{len(commands)} nigym play line(s)")
    seen, rig = set(), None
    for argv in commands:
        rig = check_run(argv, seen) or rig
    if rig:
        check_rig(rig)
    if "--pad" in sys.argv:
        check_pad()
    print(f"\n{fails} FAIL" if fails else "\nNo FAIL. Read every WARN.")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
