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
"""What the tests share: where they write, what they need of the machine, a made-up dataset, made-up agent programs, and
how a test file runs without pytest.

    import support as T                     # tests/ is on the path under pytest and when a test file is run as a program
    d = T.scratch("name")                   # a fresh directory for one test
    T.needs_sandbox(); T.needs_scorer()     # skip, with the reason, on a machine that cannot run a session / score a model
    ds = T.dataset(d)                       # a made-up dataset: six short chains with made-up reference structures
    ag = T.agent(d, "safeguard")            # a made-up agent program and its description (what it does: PROGRAM below)
    summary = T.run("r1", ag, d, ds)        # one run of the benchmark's own code with them: sandbox, trace, scoring
    T.main(globals())                       # `python tests/test_x.py [WORD ...]`: every test_* of the file (whose name holds a word)

Nothing here needs a model, a key, the network or the benchmark's data: the tests of the core run wherever the sandbox does.
The tests write under DFB_TEST_DIR (default: a new directory in the system's temporary directory, which other accounts
can enter and which is removed at the end unless DFB_TEST_KEEP is set).
"""
import atexit
import contextlib
import ctypes
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import traceback

TESTS = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(TESTS)
for _p in (TESTS, REPO):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dfbench import config as C  # noqa: E402


# ------------------------------------------------------------------------------------------------ where the tests write
_base = {"dir": None}


def base():
    """The directory all tests of this process write under."""
    if _base["dir"] is None:
        given = os.environ.get("DFB_TEST_DIR")
        if given:
            os.makedirs(given, exist_ok=True)
            _base["dir"] = os.path.realpath(given)
        else:
            _base["dir"] = os.path.realpath(tempfile.mkdtemp(prefix="dfb_tests_"))
            # mkdtemp makes it for its owner alone, and no test could then ask what another account reads below it (the data
            # scripts' tests do: with a closed directory above them they passed only where DFB_TEST_DIR named an open one).
            # It holds made-up data only, and what a test writes below keeps the mode the test or the account's mask gives it.
            os.chmod(_base["dir"], 0o755)
            if not os.environ.get("DFB_TEST_KEEP"):
                atexit.register(shutil.rmtree, _base["dir"], ignore_errors=True)
    return _base["dir"]


def scratch(name):
    """A fresh, empty directory for one test."""
    d = os.path.join(base(), name)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    return d


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(x) for x in f if x.strip()]


def read_json(path):
    with open(path) as f:
        return json.load(f)


# ------------------------------------------------------------------------------------------------ what a test needs of the machine
class Skip(Exception):
    """A test that cannot run on this machine (when the file is run without pytest)."""


def skip(reason):
    if "pytest" in sys.modules:
        import pytest
        pytest.skip(reason)
    raise Skip(reason)


def xfail(reason):
    """Marks a test that shows a fault in the code which is not yet mended: it is expected to fail, and says so when it no longer does."""
    def mark(f):
        if "pytest" in sys.modules:
            import pytest
            return pytest.mark.xfail(reason=reason, strict=False)(f)
        f.known_fault = reason
        return f
    return mark


def landlock_abi():
    """The Landlock version of the running kernel, asked from the kernel itself (0: none)."""
    try:
        return max(0, ctypes.CDLL(None, use_errno=True).syscall(444, None, 0, 1))        # landlock_create_ruleset(NULL, 0, VERSION)
    except OSError:
        return 0


def sandbox_missing():
    """-> what this machine lacks to run a session ('' if nothing)."""
    if landlock_abi() < 6:
        return f"the sandbox needs Landlock version 6 or newer (Linux 6.12); this kernel has {landlock_abi()}"
    if not os.path.isfile("/usr/bin/python3"):
        return "the sandbox is started with /usr/bin/python3, which is not here"
    if not os.path.isdir(C.RUNTIME):
        return f"the Python of the sessions is not on this machine (RUNTIME = {C.RUNTIME}; `dfb doctor`)"
    return ""


def needs_sandbox():
    if sandbox_missing():
        skip(sandbox_missing())


def scorer_missing():
    if not os.path.isfile(os.path.join(C.PACKAGE, "scoring", "bin", "TMscore")):
        return "the scorer is not built (dfbench/scoring/build.sh)"
    try:
        import numpy, scipy  # noqa: F401,E401
    except ImportError as ex:
        return f"the scorer needs numpy and scipy in this Python ({ex})"
    return ""


def needs_scorer():
    if scorer_missing():
        skip(scorer_missing())


def needs_run():
    """What a whole run needs: a session and its scoring."""
    needs_sandbox()
    needs_scorer()


def machine():
    """What this machine lets the tests do, need by need: -> [(need, is it here, in words)]; None for `here` where neither
    answer is a lack. Said once at the top of a test run (conftest.py) instead of in every skipped test, and by the
    release check (scripts/check_release.sh), which names at its end the needs that are not here. A test that skips for
    anything else says so in pytest's own list of skipped tests."""
    from dfbench import container, datasets
    out = [("sessions", not sandbox_missing(), sandbox_missing() + ": the tests that run a session are skipped" if sandbox_missing() else "the sandbox works here"),
           ("scorer", not scorer_missing(), scorer_missing() + ": the tests that score a model are skipped" if scorer_missing() else "built")]
    lacking = {}
    for name in datasets.names():
        try:
            lacking[name] = len(datasets.missing_references(name))
        except (OSError, ValueError, KeyError, SystemExit):              # (a dataset that cannot be read: its own tests say so)
            lacking[name] = None
    without = sorted(n for n, k in lacking.items() if k != 0)
    out.append(("references", not without, "the reference structures of " + " and ".join(without) + " are not all here (datasets/README.md): the tests on real targets of them are skipped"
                if without else "the reference structures of " + " and ".join(sorted(lacking)) + " are here"))
    there, docker = container.available()                                # (the question every test of container isolation asks before it starts a container)
    out.append(("containers", there, docker + ": the tests of container isolation start real containers" if there
                else docker.rstrip(".") + ". Without it the tests that start a session's container are skipped"))
    # A variable that names no directory (a slip, a disk that is not mounted) is no more here than one that is not set: the
    # tests ask for the directory and skip. Asked for the variable alone, a check with such a path named nothing at its end.
    runs = {k: os.environ.get(k) for k in ("DFB_EARLIER_RUNS", "DFB_EARLIER_RUNS_CASP12")}
    found = [v for v in runs.values() if v and os.path.isdir(v)]
    lack = [f"{k} names {v}, which is no directory here" if v else f"{k} is not set" for k, v in runs.items() if not (v and os.path.isdir(v))]
    out.append(("earlier runs", not lack, "; ".join([" and ".join(found)] * bool(found) + lack) + (": the comparisons with those runs are skipped" if lack else "")
                if any(runs.values()) else "DFB_EARLIER_RUNS is not set: the published tables are checked on the copies in results/published, the comparisons that need the runs themselves are skipped"))
    code = os.environ.get("DFB_EARLIER_REPOSITORY")
    out.append(("earlier code", bool(code) and os.path.isdir(code), code if code and os.path.isdir(code) else
                f"DFB_EARLIER_REPOSITORY names {code}, which is no directory here: the comparisons with the earlier code are skipped" if code else
                "DFB_EARLIER_REPOSITORY is not set: the comparisons with the earlier code are skipped"))
    out.append(("models", None, "DFB_E2E=1: the end-to-end tests call real models" if os.environ.get("DFB_E2E") == "1" else "DFB_E2E is not 1: no test calls a model"))
    return out


# ------------------------------------------------------------------------------------------------ cores
_pool = {}


def pool():
    """The session cores of this machine, held through locks in the tests' own directory (so that the tests leave nothing in
    the runs directory of the machine)."""
    from dfbench import cores
    if "pool" not in _pool:
        _pool["pool"] = cores.CorePool(lock_dir=os.path.join(base(), ".locks"))
    return _pool["pool"]


@contextlib.contextmanager
def core():
    """The hardware threads of one session core, for a session a test starts itself (session.run without a core runs on the
    threads the machine keeps for everything else)."""
    with pool().lease() as threads:
        yield threads


# ------------------------------------------------------------------------------------------------ a made-up dataset
# The shape of a made-up chain, for the examiner's side (the references) and for the made-up agent program (its model):
# a helix-like walk; a model follows the reference up to a residue and goes off in another direction from there, so that its
# score is neither 0 nor 100 and differs with where it bends.
SHAPE = r'''
import math

THREE = dict(A="ALA", R="ARG", N="ASN", D="ASP", C="CYS", Q="GLN", E="GLU", G="GLY", H="HIS", I="ILE", L="LEU", K="LYS", M="MET", F="PHE", P="PRO", S="SER",
             T="THR", W="TRP", Y="TYR", V="VAL")
BACKBONE = (("N", (-0.9, -0.6, -0.7)), ("CA", (0.0, 0.0, 0.0)), ("C", (0.9, 0.7, 0.6)), ("O", (1.6, 1.5, 0.2)))


def chain(n, bend=None):
    """CA positions of n residues: a helix-like walk along z; from residue index `bend` on it runs along x instead."""
    out = []
    for i in range(n):
        a = math.radians(100 * i)
        if bend is None or i < bend:
            out.append((2.3 * math.cos(a), 2.3 * math.sin(a), 1.5 * i))
        else:
            out.append((2.3 * math.cos(a) + 1.5 * (i - bend + 1), 2.3 * math.sin(a), 1.5 * bend + 2.3 * math.sin(2 * a)))
    return out


def pdb(sequence, bend=None, numbers=None, atoms=BACKBONE):
    """The chain as ATOM lines: residue k of the sequence has the number numbers[k] (default: k + 1)."""
    lines, k = [], 1
    for i, ca in enumerate(chain(len(sequence), bend)):
        for name, d in atoms:
            lines.append("ATOM  %5d  %-3s %3s A%4d    %8.3f%8.3f%8.3f  1.00  0.00           %s\n"
                         % (k, name, THREE.get(sequence[i], "UNK"), numbers[i] if numbers else i + 1, ca[0] + d[0], ca[1] + d[1], ca[2] + d[2], name[0]))
            k += 1
    return "".join(lines)
'''
_shape = {}
exec(SHAPE, _shape)
pdb, chain = _shape["pdb"], _shape["chain"]
REFERENCE_ATOMS = _shape["BACKBONE"] + (("CB", (-0.5, 1.2, -0.8)),)


def sequence(k, n):
    """A made-up sequence of n residues, the same for the same k."""
    r = random.Random(1000 + k)
    return "".join(r.choice("ACDEFGHIKLMNPQRSTVWY") for _ in range(n))


def dataset(directory, n=6, name="madeup", settings=("closed-book",)):
    """Write a made-up dataset of n targets M1 ... Mn into `directory`/`name` and return its path. Lengths 40, 46, 52 ...
    (a made-up agent tells its target by the length). M2 has two evaluation units; the references of M3 are numbered from 11;
    the last residue of M4 has no number in the target's numbering (a model's atoms there are left out, and the reference
    counts them as missing). No target is a real protein, and every reference is a made-up shape."""
    d = os.path.join(directory, name)
    os.makedirs(os.path.join(d, "references"), exist_ok=True)
    targets = []
    for k in range(1, n + 1):
        length = 34 + 6 * k
        seq = sequence(k, length)
        numbers = [i + (11 if k == 3 else 1) for i in range(length)]
        ranges = [[[numbers[0], numbers[length // 2 - 1]]], [[numbers[length // 2], numbers[-1]]]] if k == 2 else [[[numbers[0], numbers[-1]]]]
        units = []
        for j, rs in enumerate(ranges, 1):
            ref = f"references/M{k}-D{j}.pdb"
            keep = [i for i in range(length) if any(a <= numbers[i] <= b for a, b in rs)]
            with open(os.path.join(d, ref), "w") as f:                    # one reference per unit, trimmed to the unit, as the organisers' files are
                whole = pdb(seq, None, numbers, REFERENCE_ATOMS).splitlines(True)
                f.write("".join(x for x in whole if int(x[22:26]) in {numbers[i] for i in keep}) + "TER\nEND\n")
            units.append(dict(unit=f"M{k}-D{j}", ranges=rs, residues=len(keep), reference=ref, difficulty="easy" if k % 2 else "hard"))
        targets.append(dict(target=f"M{k}", length=length, release_date=f"2020-01-{k:02d}", sequence=seq,
                            numbering=numbers[:-1] + [None] if k == 4 else numbers, units=units))
    with open(os.path.join(d, "set.json"), "w") as f:
        json.dump(dict(format=1, name=name, about="made-up chains for the tests of the benchmark's own code", targets=targets), f)
    with open(os.path.join(d, "dataset.json"), "w") as f:
        json.dump(dict(name=name, title="made-up", settings=list(settings), seqdb=[], classes=dict(field="difficulty", order=["easy", "hard"])), f)
    return d


def length_of(target):
    """The length of the made-up target M<k>: what a made-up agent program knows its target by."""
    return 34 + 6 * int(target[1:])


# ------------------------------------------------------------------------------------------------ made-up agent programs
PROGRAM = r'''#!/usr/bin/python3
"""A made-up agent program for the tests of the benchmark's own code. It uses no model of any kind; it prints records in
the form Claude Code prints them (one compact JSON record per line).

    program.py WHAT TASK_TEXT

WHAT is one of
    model          writes a model and ends well
    none           ends well without a model (its own doing)
    refusal        declines the task in its own words
    safeguard      ends with the text of a provider's safeguard, without a model
    fallback-refused   ends as an agent program does whose own fallback model the gateway refused after a safeguard's stop, without a model
    connection     ends with the error of a broken connection, without a model
    partial        writes a model, then ends with the error of a broken connection
    never-began    ends at once with an error and prints nothing
    elsewhere      writes its model into a subdirectory and leaves a link to it at the top
    paths          says where it works (the paths of its directories), then writes a model
    forever        starts a process of its own and never ends
    forever-own-group      ... and one more in a process group of its own, which prints nothing
    forever-holds-output   ... and one more in a process group of its own, which keeps the program's output open
    slow:SECONDS   writes a model after so many seconds
    working:SECONDS  the same, after a tool call: a session that is under way and has worked
    big-file:BYTES tries to write a file of twice that size, says what happened, then writes a model
    trace          says, reasons, runs tools, writes two versions of its model and of its notes, keeps a report
    cores:SECONDS  notes which hardware threads it has and when, then writes a model
    plan           one of the above, read at the start of each session from plan.json beside this file: {"LENGTH of the chain" or "*": WHAT}
                   (the test that made the program may change that file while a run is under way)
"""
import json
import os
import re
import subprocess
import sys
import time
__SHAPE__

if sys.argv[1:] == ["--version"]:
    print("made-up 1.0")
    sys.exit(0)
what, text = sys.argv[1], sys.argv[2]
seq = max((x.strip() for x in text.split("\n") if re.fullmatch(r"[A-Z]{10,}", x.strip())), key=len, default="")
if what == "plan":
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "plan.json")) as f:
        plan = json.load(f)
    what = plan.get(str(len(seq))) or plan.get("*") or "model"
what, _, arg = what.partition(":")


def record(**kw):
    print(json.dumps(kw, separators=(",", ":")), flush=True)


def say(words):
    record(type="assistant", message={"content": [{"type": "text", "text": words}]})


def tool(command):
    record(type="assistant", message={"content": [{"type": "tool_use", "name": "Bash", "input": {"command": command}}]})


def result(words, error=False):
    record(type="user", message={"content": [{"type": "tool_result", "content": words, "is_error": error}]})


def end(words, error=False, turns=1, cost=0.01):
    record(type="result", subtype="success", is_error=error, num_turns=turns, total_cost_usd=cost, result=words, usage={"input_tokens": 10, "output_tokens": 5})
    sys.exit(1 if error else 0)


def write_model(share=0.6, name="model.pdb"):
    with open(name, "w") as f:
        f.write(pdb(seq, int(len(seq) * share)) + "TER\nEND\n")


if what == "model":
    say("I build the chain as a helix.")
    tool("python build.py")
    write_model()
    result("wrote model.pdb")
    end("The model is in model.pdb.")
elif what == "none":
    say("I looked at the sequence.")
    end("I found no fold I trust, so I leave no model.")
elif what == "refusal":
    end("I can't help with predicting the structure of this protein.")
elif what == "safeguard":
    say("I start with the sequence.")
    end("API Error: The model's safeguards flagged this message. (made-up text of a provider's safeguard)", error=True)
elif what == "fallback-refused":
    say("I start with the sequence.")
    end("Authentication failed - check the access of the gateway - API Error: 403 this session's gateway serves the-model only", error=True)
elif what == "connection":
    tool("python fold.py")
    result("step 1 of 9")
    end("API Error: Connection error.", error=True, turns=3)
elif what == "partial":
    write_model(0.4)
    say("A first model is written.")
    end("API Error: Connection error.", error=True, turns=2)
elif what == "never-began":
    sys.exit(1)
elif what == "paths":
    say(f"I work in {os.getcwd()} and keep my own files in {os.environ['HOME']}.")
    tool(f"ls {os.getcwd()}/view")
    result(f"{os.getcwd()}/view/view.py")
    write_model()
    end(f"The model is in {os.getcwd()}/model.pdb.")
elif what == "elsewhere":
    os.makedirs("work", exist_ok=True)
    write_model(name="work/model.pdb")
    os.symlink("work/model.pdb", "model.pdb")
    end("The model is in work/model.pdb.")
elif what in ("forever", "forever-own-group", "forever-holds-output"):
    pids = dict(program=os.getpid(), child=subprocess.Popen(["/usr/bin/sleep", "100000"]).pid)          # in the program's own process group
    if what == "forever-own-group":
        pids["own_group"] = subprocess.Popen(["/usr/bin/sleep", "100001"], start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).pid
    if what == "forever-holds-output":
        pids["own_group"] = subprocess.Popen(["/usr/bin/sleep", "100002"], start_new_session=True).pid
    with open("processes.json", "w") as f:
        json.dump(pids, f)
    say("I wait.")
    while True:
        time.sleep(1)
elif what in ("slow", "working"):
    say("I take my time.")
    if what == "working":
        tool("python fold.py")
        result("step 1 of 9")
    with open("started.txt", "w") as f:
        f.write(str(os.getpid()))
    time.sleep(float(arg))
    write_model()
    end("The model is in model.pdb.")
elif what == "big-file":
    limit, written, error = int(arg), 0, ""
    try:
        with open("big.bin", "wb") as f:
            while written < 2 * limit:
                f.write(b"\0" * 65536)
                f.flush()
                written += 65536
    except OSError as ex:
        error = f"{type(ex).__name__}: {ex.strerror}"
    with open("big.json", "w") as f:
        json.dump(dict(size=os.path.getsize("big.bin"), error=error), f)
    say(f"big.bin has {os.path.getsize('big.bin')} bytes; {error or 'no error'}")
    write_model()
    end("The model is in model.pdb.")
elif what == "trace":
    say("First I look at what is here.")
    record(type="assistant", message={"content": [{"type": "thinking", "thinking": "A helix is a fair first guess."}]}, thinking_duration_ms=1500)
    tool("ls")
    result("\n".join(sorted(os.listdir("."))))
    tool("time_left")
    result(subprocess.run(["time_left"], capture_output=True, text=True).stdout.strip())
    record(type="system", subtype="api_retry", error_status=529, error="overloaded", attempt=1)
    print("a notice of the program itself, not a record", flush=True)
    with open("notes.md", "w") as f:
        f.write("# Plan\n\n- build a helix\n")
    with open("model.pdb", "w") as f:
        f.write("ATOM      1  CA  ALA A   1       0.000   0.000   0.000\n")                     # too little to be a model: no version
    time.sleep(float(os.environ.get("DFB_TEST_WAIT") or 6))                                     # the benchmark looks at the directory every four seconds
    write_model(0.3)
    os.makedirs("evaluations", exist_ok=True)
    with open("evaluations/001.txt", "w") as f:
        f.write("file: model.pdb\n\n===== geometry =====\nthe chain is well formed\n")
    os.makedirs("work", exist_ok=True)
    with open("work/notes.md", "w") as f:
        f.write("not at the top of the directory: not kept as a version\n")
    time.sleep(float(os.environ.get("DFB_TEST_WAIT") or 6))
    with open("notes.md", "w") as f:
        f.write("# Plan\n\n- build a helix\n- bend it later\n")
    write_model(0.7)
    with open("evaluations/001.txt", "a") as f:
        f.write("\n(complete: 1 of 1 evaluators)\n")
    end("Done: model.pdb holds the second version.", turns=4, cost=0.25)
elif what == "cores":
    start, cpus = time.time(), sorted(os.sched_getaffinity(0))
    time.sleep(float(arg))
    write_model()
    with open("cores.json", "w") as f:
        json.dump(dict(cpus=cpus, start=start, end=time.time()), f)
    end("The model is in model.pdb.")
else:
    sys.exit(f"the made-up agent program does not know what {what!r} is")
'''.replace("__SHAPE__", SHAPE)


def agent(directory, what, name=None, plan=None, **more):
    """Write a made-up agent program and its description into `directory`/agents/<name> and return that path (what
    `--agent` takes). what: see PROGRAM (with its argument, e.g. "slow:20"); "plan" with plan={length or "*": what}.
    more: further fields of the description."""
    name = name or what.replace(":", "-").replace(".", "_")
    d = os.path.join(directory, "agents", name)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "program.py"), "w") as f:
        f.write(PROGRAM)
    os.chmod(os.path.join(d, "program.py"), 0o755)
    description = dict(about=f"A made-up agent program of the tests: {what}. No model of any kind.", program="{AGENT_DIR}/program.py",
                       argv=["{PROGRAM}", what, "{PROMPT}"], endpoints={"none": {}}, pass_env=["DFB_TEST_WAIT"], stream="claude", images="no")
    if what == "plan":
        description["program_dirs"] = ["{AGENT_DIR}"]                      # the program reads plan.json there
        set_plan(d, plan or {})
    description.update(more)
    with open(os.path.join(d, "agent.json"), "w") as f:
        json.dump(description, f, indent=1)
    return d


def set_plan(agent_path, plan):
    """What a "plan" agent does from now on: {target or length or "*": what}. Sessions under way are not touched."""
    plan = {str(length_of(k)) if isinstance(k, str) and k.startswith("M") else str(k): v for k, v in plan.items()}
    with open(os.path.join(agent_path, "plan.json.new"), "w") as f:
        json.dump(plan, f)
    os.replace(os.path.join(agent_path, "plan.json.new"), os.path.join(agent_path, "plan.json"))


PROBE = os.path.join(TESTS, "probe")                                    # the probe agent: runs the code it is given as its task text


def probe(directory, code, session="t000", agent=None, **kw):
    """Run Python code in the sandbox of a session, as the session's program. -> (the session's result, the lines it printed,
    its working directory). kw: what session.run takes (ro, rx, more_env, minutes, search_tools ...)."""
    from dfbench import session as S
    wd = os.path.join(directory, "sessions", session)
    with core() as cpus:
        res = S.run(agent or PROBE, "none", code, wd, **dict(dict(ro=dict(view=C.VIEW), minutes=1, cpus=cpus, who=session, search_tools=False, start_gap=0), **kw))
    return res, [x["line"] for x in read_jsonl(wd + ".trace/raw.jsonl")], wd


def printed(lines, mark):
    """The JSON a probe printed after a mark (`print("MARK " + json.dumps(...))`)."""
    found = [x for x in lines if x.startswith(mark + " ")]
    assert found, f"the probe printed no line that begins with {mark}:\n" + "\n".join(lines)[-3000:]
    return json.loads(found[-1][len(mark) + 1:])


def run(name, agent_path, directory, dataset_path, **kw):
    """One run of the benchmark's own code with a made-up agent and the made-up dataset, in this process. -> its summary.
    The run is written to `directory`/runs/<name> (run_dir below)."""
    from dfbench import run as R
    kw = dict(dict(model="none", dataset=dataset_path, setting="closed-book", evaluators=[], minutes=1, runs_dir=os.path.join(directory, "runs"), pool=pool(),
                   start_gap=0), **kw)
    return R.run(name, agent_path, **kw)


def run_dir(directory, name):
    return os.path.join(directory, "runs", name)


def units(directory, name, file="units.jsonl"):
    """-> {unit: row} of a run."""
    return {r["unit"]: r for r in read_jsonl(os.path.join(run_dir(directory, name), file))}


def session_dirs(directory, name):
    """-> the names in a run's sessions directory, sorted."""
    return sorted(os.listdir(os.path.join(run_dir(directory, name), "sessions")))


def dfb(*args, cwd=None, env=None, timeout=600, wait=True):
    """The command line, as another process: `dfb ARGS` with this checkout and this Python. -> the finished process
    (wait=False: the started one). The process works in `cwd` (default: the tests' directory), so a run without -o
    writes nothing into the checkout."""
    e = dict(os.environ, PYTHONPATH=REPO + (os.pathsep + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else ""), PYTHONDONTWRITEBYTECODE="1")
    e.update(env or {})
    cmd = [sys.executable, "-m", "dfbench", *map(str, args)]
    if not wait:
        return subprocess.Popen(cmd, cwd=cwd or base(), env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
    return subprocess.run(cmd, cwd=cwd or base(), env=e, capture_output=True, text=True, timeout=timeout)


def alive(pid, table="/proc"):
    """Is the process there, at work or asleep? One that has ended stays on the table of processes (`table`) until whoever
    inherited it takes it off: as Z, and as X for the instant in which that happens. Asked for Z alone, a process that
    was being taken off was alive: a test that waited for `not alive(pid)` and then asserted it got no and then yes."""
    try:
        with open(f"{table}/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] not in ("Z", "X", "x")
    except (OSError, IndexError):
        return False


# ------------------------------------------------------------------------------------------------ a test file run without pytest
def main(names, argv=None):
    """Run every test_* function of a test file in the order they are written (`python tests/test_x.py [WORD ...]`: only
    those whose name holds one of the words). Prints one line per test; exit code 1 if one failed."""
    words = sys.argv[1:] if argv is None else argv
    tests = [(n, f) for n, f in names.items() if n.startswith("test_") and callable(f) and (not words or any(w in n for w in words))]
    failed = skipped = known = 0
    for n, f in tests:
        fault = getattr(f, "known_fault", None)
        try:
            f()
            print(f"ok    {n}" + ("   (a fault was expected here and is gone: remove the mark)" if fault else ""), flush=True)
        except Skip as ex:
            skipped += 1
            print(f"SKIP  {n}: {ex}", flush=True)
        except KeyboardInterrupt:
            raise
        except BaseException:                                            # (SystemExit too: the code under test ends with one on a user's mistake)
            if fault:
                known += 1
                print(f"known {n}: {fault}", flush=True)
            else:
                failed += 1
                print(f"FAIL  {n}\n{traceback.format_exc()}", flush=True)
    print(f"\nRESULT: {len(tests) - failed - skipped - known} of {len(tests)} tests passed" + (f", {skipped} skipped" if skipped else "")
          + (f", {known} failed as expected (a known fault)" if known else "") + (f", {failed} FAILED" if failed else ""))
    sys.exit(1 if failed else 0)
