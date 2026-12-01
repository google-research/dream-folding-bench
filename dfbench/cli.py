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
"""Dream-Folding-Bench: how well does a general coding agent fold proteins, with no specialised protein folding model?

    dfb run --agent claude-code --model vertex/claude-fable-5-2          one command: every target of CASP16, open-book, scored
    dfb run -a AGENT -m [PROVIDER[:INTERFACE]/]MODEL [-d casp16|casp12] [--setting open-book|closed-book|sequence-only]
            [--evaluator geometry,physics|rosetta|none] [--minutes 180] [--isolation sandbox|container] [-k ATTEMPTS]
            [-n SESSIONS_AT_A_TIME] [--targets ... | --subset v0]
    dfb run -c configs/FILE.toml                                         many runs from a job file
    dfb leaderboard [RUNS_DIR ...]                                       the results of every run, grouped and ranked
    dfb table RUN1 RUN2 ...                                              runs side by side, with paired differences
    dfb doctor [--isolation container]                                   is this machine ready; what is missing
    dfb setup [--yes]                                                    what the benchmark's own side needs here; which isolation can be used
    dfb agents | providers | datasets                                    what there is to run, and with which models
    dfb fleet ...                                                        the same runs on many machines
    dfb replay RUN                                                       pages that replay the sessions of a run in 3D

A model is named with its provider, and with the interface where the provider's first is not the one to use
(vertex:openai-chat/gemini-4-neon; docs/models.md). `--isolation` says what stands between a session and the machine: the
kernel sandbox (the way of the published results), or a container of its own for every session with the same sandbox
inside it (docs/isolation.md). `dfb COMMAND --help` says more; README.md and docs/ are the manual.
"""
import argparse
import importlib
import os
import signal
import sys

from . import __version__

# every module here adds its commands with register(subparsers); a command's function gets the parsed arguments
MODULES = ("dfbench.cli_run", "dfbench.doctor", "dfbench.setup", "dfbench.report.cli", "dfbench.fleet.cli", "dfbench.replay", "dfbench.publish", "dfbench.docker")


class Parser(argparse.ArgumentParser):
    """Options are written out in full: `--runs` is not `--runs-dir`. (An abbreviation is a spelling that nothing but the
    parser knows of: not the launcher of the image, which takes `-o DIR` out of a command, and not whoever reads a log.)"""

    def __init__(self, *args, **kw):
        kw.setdefault("allow_abbrev", False)
        super().__init__(*args, **kw)


def parser():
    ap = Parser(prog="dfb", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version=f"dream-folding-bench {__version__}")
    sub = ap.add_subparsers(dest="command", metavar="COMMAND")
    for name in MODULES:
        try:
            mod = importlib.import_module(name)
        except ModuleNotFoundError as ex:                                # a part that is not installed here takes its commands with it;
            if not (ex.name and ex.name.startswith("dfbench") and (name == ex.name or name.startswith(ex.name + "."))):
                raise                                                    # a part that is there and cannot be loaded is an error
            continue
        if hasattr(mod, "register"):
            mod.register(sub)
    return ap


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "--docker":                                   # `dfb --docker COMMAND ...`: the same command inside the benchmark's image
        from . import docker
        return docker.inside(argv[1:])
    ap = parser()
    a = ap.parse_args(argv)
    if not getattr(a, "function", None):
        ap.print_help()
        return 2
    def stop(signum, frame):                                             # Ctrl-C, or the stop of a container: no session is left running without its examiner
        from . import session
        session.kill_all()                                               # (from its first line on no thread takes a session for ended or starts one)
        try:
            print("\nstopped: sessions under way were ended. The same command again goes on with what is not yet done.", file=sys.stderr, flush=True)
        finally:
            os._exit(128 + signum)

    for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        if signal.getsignal(s) is not signal.SIG_IGN:                    # a signal the command was started to ignore stays ignored: under `nohup` a run (and
            signal.signal(s, stop)                                       # the fleet's scheduler) once ended, with its sessions, when the connection dropped
    out = a.function(a)
    return out if isinstance(out, int) else 0


if __name__ == "__main__":
    sys.exit(main())
