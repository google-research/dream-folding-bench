#!/usr/bin/env python3
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Evaluate a model of a protein chain WITHOUT knowing its true structure.

    evaluate/evaluate.py model.pdb [--only NAME]

Runs the evaluators this session was given (the files beside this one) and prints their reports. None of them has seen
the true structure of your protein or anything derived from it: they say whether a model is well formed and plausible
as a protein, not whether it is the right structure.

The report is also written to evaluations/NNN.txt, part by part as each evaluator finishes; the first line printed says
which file. A call that is cut short (`| head`, a timeout) therefore loses nothing that was finished: read the file.
"""
import hashlib
import os
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ORDER = ("geometry", "physics", "rosetta")
SECONDS = float(os.environ.get("EVALUATE_SECONDS", "90"))              # the time one evaluator may take for its relaxation
TAKES = {"geometry": "a few seconds", "physics": f"up to about {SECONDS * 1.3 / 60:.0f} minutes", "rosetta": f"up to about {SECONDS * 1.3 / 60:.0f} minutes"}
quiet = False                                                           # nobody reads what is printed any more


def say(text):
    """Print; if the reader has gone (`evaluate.py ... | head`), carry on without printing: the file gets everything."""
    global quiet
    if quiet:
        return
    try:
        print(text, flush=True)
    except (BrokenPipeError, OSError):
        quiet = True
        try:
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())     # so that Python does not complain when it ends
        except OSError:
            pass


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    only = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv and sys.argv.index("--only") + 1 < len(sys.argv) else None
    if only in args:
        args.remove(only)
    if not args:
        sys.exit(__doc__)
    there = [n for n in ORDER if os.path.isfile(os.path.join(HERE, n + ".py"))]
    have = [n for n in there if only in (None, n)]
    if not have:
        sys.exit("no evaluator of that name here; available: " + ", ".join(there))
    try:
        with open(args[0], "rb") as f:
            digest = hashlib.md5(f.read()).hexdigest()
    except OSError as ex:
        sys.exit(f"cannot read {args[0]}: {ex}")

    kept = None                                                         # evaluations/NNN.txt in the directory the program was called from
    try:
        os.makedirs("evaluations", exist_ok=True)
        k = len([f for f in os.listdir("evaluations") if f.endswith(".txt")]) + 1
        kept = os.path.join("evaluations", f"{k:03d}.txt")
        with open(kept, "x") as f:
            f.write(f"file: {args[0]}\nmd5: {digest}\ntime: {time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())} UTC\nevaluators: {', '.join(have)}\n\n")
    except OSError:
        kept = None

    def keep(text):
        if kept:
            try:
                with open(kept, "a") as f:
                    f.write(text)
            except OSError:
                pass

    say(f"evaluating {args[0]} with " + ", ".join(f"{n} ({TAKES[n]})" for n in have)
        + (f"; the report is written to {kept} part by part and is complete when its last line says so" if kept else "")
        + (f"; one evaluator alone: --only {'|'.join(there)}" if len(have) > 1 else "") + "\n")
    child = None

    def stopped(signum, frame):                                         # `timeout`, or the end of the session
        if child and child.poll() is None:
            child.kill()
        keep(f"\n(stopped from outside before it was complete: signal {signum})\n")
        os._exit(128 + signum)

    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(s, stopped)
    for n in have:
        env = dict(os.environ, EVALUATE_SECONDS=f"{SECONDS:g}")
        extra = os.environ.get("EVALUATE_PYTHONPATH_" + n.upper())            # libraries an evaluator needs (OpenMM, PyRosetta)
        if extra:
            env["PYTHONPATH"] = extra + os.pathsep + env.get("PYTHONPATH", "")
        child = subprocess.Popen([sys.executable, os.path.join(HERE, n + ".py"), args[0]], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                 errors="replace")
        out, err = child.communicate()
        text = f"===== {n} =====\n{out}" + (f"({n}: ended with an error)\n{err[-600:]}\n" if child.returncode else "")
        keep(text + "\n")
        say(text)
    keep(f"(complete: {len(have)} of {len(have)} evaluators)\n")
    if kept:
        say(f"(this report is kept as {kept})")


if __name__ == "__main__":
    main()
