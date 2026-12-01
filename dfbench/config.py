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
"""Everything that differs from machine to machine, and the limits of a session, in one place.

A value is looked up in this order:
  1. an environment variable of the same name;
  2. the machine file: the file named by DFB_MACHINE, else `machine.json` in the current directory, else `machine.json`
     beside the code (see machine.example.json);
  3. the standard layout under DFB_DATA (the data: docs/data.md) and DFB_HOME (the programs of a session);
  4. the default given here.
`dfb doctor` prints what is used and says what is missing.
"""
import json
import os
import shlex

from . import __version__

PACKAGE = os.path.dirname(os.path.abspath(__file__))     # the code
ROOT = os.path.dirname(PACKAGE)                           # the repository: agents, datasets, prompts, configs


def _machine_file():
    named = os.environ.get("DFB_MACHINE")
    if named and not os.path.isfile(named):                              # passed over in silence, a run would take another machine's settings, or none
        raise SystemExit(f"DFB_MACHINE names {named}, which is not a file here")
    for p in (named, os.path.join(os.getcwd(), "machine.json"), os.path.join(ROOT, "machine.json")):
        if p and os.path.isfile(p):
            return p
    return None


MACHINE_FILE = _machine_file()
MACHINE = {}
if MACHINE_FILE:
    try:
        with open(MACHINE_FILE) as _f:
            MACHINE = json.load(_f)
        if not isinstance(MACHINE, dict):
            raise ValueError("it must hold one JSON object")
    except (OSError, ValueError) as _ex:                                 # passed over in silence, a run would take the defaults: every core, other paths
        raise SystemExit(f"{MACHINE_FILE}: the machine file cannot be read ({_ex}). Correct it, or name another with DFB_MACHINE.")


def _p(name, default=None):
    """The value of one setting (see the order above; steps 1, 2 and 4)."""
    v = os.environ.get(name)
    if v is None or v == "":
        v = MACHINE.get(name)
    return default if v is None or v == "" else v


DATA = _p("DFB_DATA", "/data")                            # the data of the open-book setting, in the layout of docs/data.md
HOME = _p("DFB_HOME", "/opt/dfb")                         # the programs of a session, in the layout of docker/Dockerfile


def physical_cores():
    """-> [[hardware threads of one physical core], ...] of this machine, from the kernel's topology."""
    seen, out = set(), []
    base = "/sys/devices/system/cpu"
    for d in sorted((x for x in os.listdir(base) if x[3:].isdigit() and x.startswith("cpu")), key=lambda x: int(x[3:])) if os.path.isdir(base) else []:
        try:
            text = open(f"{base}/{d}/topology/thread_siblings_list").read().strip()
        except OSError:
            continue
        threads = []
        for part in text.split(","):
            a, _, b = part.partition("-")
            threads += list(range(int(a), int(b or a) + 1))
        if tuple(threads) not in seen:
            seen.add(tuple(threads))
            out.append(threads)
    return out or [[i] for i in range(os.cpu_count() or 1)]


# ---- the agent: one coding-agent session per target, in a sandboxed workspace
EFFORT = "max"                   # the effort of a run when neither the run nor the agent's description names one
MINUTES = 180                    # time limit of one session (the published runs: 180; the long runs: 600)
TURNS = int(_p("TURNS", 400))    # turn limit of one session, for agent programs that take one (the published 10-hour runs: 1500)
CORES = 2                        # hardware threads of one session (one physical core)
RUNTIME = _p("RUNTIME", os.path.join(HOME, "session-python"))    # the Python of a session: numpy, scipy; NO neural-network library
SEARCH_TOOLS = _p("SEARCH_TOOLS", os.path.join(HOME, "search"))  # hhblits, hhsearch, mmseqs (HMMER is the Python package pyhmmer)
FILE_LIMIT = int(_p("FILE_LIMIT", 500_000_000))      # bytes: the largest file a session may write (session.py says why)
START_GAP = float(_p("START_GAP", 6.0))              # seconds between two session starts (model endpoints limit tokens per minute; a session sends most at its start)

# One physical core per session, so that every run has the same compute whatever else the machine does. SESSION_CORES: how
# many physical cores sessions may take (default: all but two, which stay for scoring and for the machine itself).
# SESSION_CORES_FROM: the first of them, counted from 0 (default 0). Runs started side by side on one machine never give
# one core to two sessions: a core is held through a lock file (cores.py).
_CORES = physical_cores()
_N = min(len(_CORES), max(1, int(_p("SESSION_CORES", max(1, len(_CORES) - 2)))))
_F = min(int(_p("SESSION_CORES_FROM", 0)), max(0, len(_CORES) - _N))
SESSION_CORES = _CORES[_F:_F + _N]
SHARED_CORES = [t for c in _CORES[:_F] + _CORES[_F + _N:] for t in c] or _CORES[-1]

# How a session is kept apart from the machine, for a run that names no way. "sandbox": a process of the examiner, confined
# by the kernel sandbox (sandbox/llsandbox.py), the way of the published results. "container": a container of its own
# for every session, with the same sandbox inside it (container.py); that way needs Docker and the session image.
ISOLATION = _p("ISOLATION", "sandbox")
DOCKER = shlex.split(_p("DFB_DOCKER", "docker"))                         # the docker command of this machine, for example "sudo -n docker"
SESSION_IMAGE = _p("DFB_SESSION_IMAGE", f"dream-folding-bench-session:{__version__}")      # the image of a session's container (docker/build.sh builds it)


def _gigabytes(name, v):
    """A setting that is a number of gigabytes -> that number; None where it is absent, empty or 0 (no limit)."""
    try:                                                                 # (a truth value of the machine file too: `true` was read as no limit, and `false`
        gb = -1.0 if isinstance(v, bool) else float(v) if v is not None else 0.0      # reached a container of `dfb --docker` as the word False, refused there)
    except (TypeError, ValueError):
        gb = -1.0
    if not 0 <= gb < 1e6:                                                # (a word, "nan", a negative number: read as "no limit", a slip left the machine without its limit)
        raise SystemExit(f"{name} is {v!r}: it takes a number of gigabytes, for example 8 (absent, empty or 0: no limit)")
    return gb or None


# The most memory one session may use, in gigabytes. Under container isolation a session's container gets this limit and no
# swap beyond it (container.py): a session that grows past it is ended by the kernel inside its own container, and that is
# the session's own end. Default: none, as the published runs had none. Without a limit a machine that runs short of
# memory loses whichever process the kernel finds largest: another session's, or the examiner with every session of the
# machine. The sandbox way has no limit of this kind, whatever is set here (docs/isolation.md).
SESSION_MEMORY_GB = _gigabytes("SESSION_MEMORY_GB", _p("SESSION_MEMORY_GB"))

# ---- what a session sees (read-only)
PDB_VIEWS = _p("PDB_VIEWS", os.path.join(DATA, "pdb_views"))    # <date>/ = the PDB as released before that date
VIEW = os.path.join(PACKAGE, "viewer")                            # the viewer given to every session as `view/`
SESSION_TOOLS = os.path.join(PACKAGE, "session_tools")            # programs on every session's PATH (`time_left`)


def seqdb(key, name):
    """Where a sequence database of a dataset is on this machine: the setting `key` (dataset.json names it), else
    `<DFB_DATA>/seqdb/<name>`."""
    return _p(key, os.path.join(DATA, "seqdb", name))


# ---- evaluators a session may be given (evaluators/README.md; `--evaluator`): name -> what the task text says about it, and the
#      libraries it needs (directories the session may read and run, and what goes on PYTHONPATH for that evaluator)
_ROSETTA = _p("PYROSETTA_SITE", os.path.join(HOME, "evaluators", "pyrosetta"))
_OPENMM = _p("OPENMM_SITE", os.path.join(HOME, "evaluators", "openmm"))
_ROSETTA_LINKS = _p("PYROSETTA_LINKS", _ROSETTA)
EVALUATORS = {
    "geometry": dict(about="whether the chain is well formed (missing atoms, breaks, bond lengths and angles, peptide planes, handedness, overlapping atoms)",
                     rx=[], pythonpath=""),
    "physics": dict(about="its energy in a physical force field (Amber14 with implicit solvent), term by term, the residues under strain, and what a short relaxation changes",
                    rx=[_OPENMM], pythonpath=_OPENMM),
    "rosetta": dict(about="its Rosetta all-atom energy (ref2015; partly derived from known protein structures), term by term, the worst residues, and what a short relaxation changes",
                    rx=[_ROSETTA + "/pyrosetta", _ROSETTA + "/rosetta", _ROSETTA_LINKS], pythonpath=_ROSETTA_LINKS),
}
EVALUATORS_DEFAULT = "geometry,physics"      # the evaluator of the published main results

# ---- where things of the benchmark are (examiner side, never shown to a session)
AGENTS = os.path.join(ROOT, "agents")        # one directory per agent program (agents/README.md); DFB_AGENTS_PATH names further ones
DATASETS = os.path.join(ROOT, "datasets")    # the datasets, each with its references (datasets/README.md)
PROMPTS = os.path.join(ROOT, "prompts")      # the task text
DATASET = "casp16"                           # the dataset of a run that names none
SETTING = "open-book"                        # the setting of a run that names none
RUNS = os.path.abspath(_p("RUNS", os.path.join(os.getcwd(), "runs")))            # what runs write: results, workspaces, traces
REPLAYS = os.path.abspath(_p("REPLAYS", os.path.join(os.getcwd(), "replays")))   # the replay pages of runs


def prices():
    """List prices in US dollars per million tokens, used ONLY where an agent program reports no cost itself
    (prices.json beside this file: {"prices": {model: [input, output, cached input]}, "long": {model: [tokens, [..]]}})."""
    try:
        with open(os.path.join(PACKAGE, "prices.json")) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {"prices": {}, "long": {}}
