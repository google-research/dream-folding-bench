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
"""The same runs for a scheduler of your own: one command line per run, or per part of a run.

    dfb fleet export -c JOBS.toml --format shell                 a shell script, one `dfb run` line per run
    dfb fleet export -c JOBS.toml --shards 4 --format slurm      an sbatch array script, one array task per part

Every line is a whole `dfb run ...`: it makes one run (or one part: `--shard I/N`) on the machine it is started on, which
must hold what a node of the fleet holds (docs/scaling.md). Started again under the same name, a line continues its run
with the targets not yet scored, so a task that a scheduler cut off is simply submitted again. Afterwards, with the runs'
directories in one runs directory, the parts of a run are put together with `dfb merge RUN PART ...` and read like any run.
"""
import math
import shlex

from .. import jobs
from . import place, remote
from .scheduler import selection


def lines(specs, shards=0, program="./dfb", runs_dir=None):
    """-> [{"name", "run": the run it is (a part of), "line": the command line, "spec"}], in the order of the job file.
    shards: every run in that many parts (a run with fewer targets: one part per target)."""
    out = []
    for s in specs:
        targets = len(selection(s))
        n = min(int(shards or 0), targets) if not s.get("shard") else 0
        for p in (place.part_specs(s, n, targets) if n > 1 else [s]):
            words = shlex.split(program) + jobs.command(p, "dfb")[1:] + (["-o", runs_dir] if runs_dir else [])
            env = "" if remote._carries_env() else " ".join(f"{k}={shlex.quote(str(v))}" for k, v in (p.get("env") or {}).items())   # a run's own settings: in its command, else before it
            out.append(dict(name=p["name"], run=s["name"], line=(env + " " if env else "") + " ".join(shlex.quote(w) for w in words), spec=p, targets=len(selection(p))))
    return out


def _merges(items, program):
    by_run = {}
    for x in items:
        if x["name"] != x["run"]:
            by_run.setdefault(x["run"], []).append(x["name"])
    return [f"#   {program} merge {run} {' '.join(parts)}" for run, parts in by_run.items()]


def minutes_needed(item):
    """A time limit for one line, in minutes: its sessions in as many rounds as its sessions at a time need, the starts
    spread by the start gap, one more session's time for sessions that are run a second time, and a margin for scoring."""
    s, t = item["spec"], item["targets"]
    rounds = math.ceil(t / s["n_concurrent"]) if s.get("n_concurrent") else 1
    return rounds * (s["minutes"] + 3) + t * (s.get("start_gap") if s.get("start_gap") is not None else 6) / 60 + (s["minutes"] + 3) + 30


def shell(items, source="", program="./dfb"):
    what = f"{len(set(x['run'] for x in items))} runs" + (f" of {source}" if source else "")
    head = ["#!/bin/bash",
            f"# {what} as {len(items)} command lines (dfb fleet export). Each line makes one run, or one part of a run, on the",
            "# machine it is started on; that machine must hold the benchmark, the data of the run's setting and the reference structures",
            "# (docs/scaling.md). A line that is started again continues its run. The lines do not depend on each other: start them on",
            "# as many machines as you have, or one after the other on one."]
    tail = _merges(items, program)
    if tail:
        tail = ["", "# The parts of a run, once their directories are together in one runs directory:"] + tail
    return "\n".join(head + [x["line"] for x in items] + tail) + "\n"


def slurm(items, source="", program="./dfb"):
    need = max(minutes_needed(x) for x in items)
    days, rest = divmod(math.ceil(need), 1440)
    what = f"{len(set(x['run'] for x in items))} runs" + (f" of {source}" if source else "")
    head = ["#!/bin/bash",
            "#SBATCH --job-name=dfb",
            f"#SBATCH --array=1-{len(items)}",
            "#SBATCH --nodes=1",
            "#SBATCH --exclusive",
            f"#SBATCH --time={days}-{rest // 60:02d}:{rest % 60:02d}:00",
            "#SBATCH --output=dfb_%A_%a.log",
            f"# {what} as {len(items)} array tasks (dfb fleet export): one run, or one part of a run, per task.",
            "# --exclusive: a run gives every session a physical core of its own from the cores of the machine it is on, so a task",
            "# needs a whole node. --time is for a node with a core for each of the task's sessions at a time; set what your site",
            "# allows: a task that is cut off continues when the same task is submitted again (sbatch --array=K this_file).",
            "# The node must hold the benchmark, the data of the run's setting and the reference structures (docs/scaling.md);",
            "# submit from the directory that holds ./dfb, or change the lines.",
            'case "$SLURM_ARRAY_TASK_ID" in']
    body = [f"  {k}) {x['line']} ;;" for k, x in enumerate(items, 1)]
    tail = ['  *) echo "no task $SLURM_ARRAY_TASK_ID in this file" >&2; exit 2 ;;', "esac"]
    merges = _merges(items, program)
    if merges:
        tail += ["", "# The parts of a run, once all its tasks have ended (on a shared file system: at once):"] + merges
    return "\n".join(head + body + tail) + "\n"
