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
"""One session in a container of its own (dfbench/session.py with isolation="container"), with made-up agent programs:
no model is called.

    python -m pytest tests/test_session_container.py        or        python tests/test_session_container.py

Without Docker (the first tests): the places of a session in a container are those of the image's record and of
container.py; the command line, the environment and the settings files planned for a container are the ones planned
without one, once every place is named alike (for the three agent programs of the published results); a program that
is on this machine only is refused; under `sandbox` a description that asks for an exception is refused; the search
for a session's processes by its private directory never runs with the directory of a container, which is the same in
every container; what is laid into a container besides its own directories; the directory of an agent's description
for an examiner that is itself in a container (mounted when Docker can mount it, else the session image's own copy
of one of the repository's, else refused); and on a machine without Docker a session in a container is refused with
what is missing, while a session of the machine runs as before.

With Docker and the session image (skipped, with the reason, where one is missing): a session's record, its exit and
its model in the real workspace; what it is given and what it is not; that no value of its environment is on a command
line of the machine while it runs, and that the command in its container is init.py's options followed by exactly what
plan() gives; the data of a setting and the evaluators' libraries at their places; records that arrive whole; the task
text on the standard input; a run directory that no mount can name is refused before anything is made; the time limit,
a stop of the command and the end of the examiner each remove the container with everything in it (a program that
forks and leaves, one that ignores signals), and the file of the session's environment with it; two sessions at once
see neither each other's files nor each other's processes; the gateway is reached through the socket, with the
refusals it gives without a container; the exceptions an agent's description may ask for (/proc, pseudo-terminals,
a port to listen on) are given when asked for and not otherwise. And what was added to the first build: a container
ends itself some minutes after its examiner would have ended it, when examiner and supervisors are gone; how a
session ended that neither its program nor the examiner ended is taken from Docker's own record (removed through
Docker; a limit on its memory, which is the session's own end); a session whose agent program was never started (a
container that never ran, a sandbox in it that could not start the program, a start that the machine refused) is no
session that ended, and its result says so; what opens a session's gateway is the examiner's alone; a session that
does not start, and a command that is stopped or an examiner that is killed between the writing of a session's
environment and its start, leave nothing behind.

Every container the tests start carries a label of this test process and is removed whatever happens.
"""
import atexit
import json
import os
import resource
import shutil
import signal
import stat
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import support as T  # noqa: E402

from dfbench import agents, container, session  # noqa: E402
from dfbench import config as C  # noqa: E402

SEQ = T.sequence(1, 40)
TASK = f"Predict the three-dimensional structure of the following protein chain (40 residues).\n\n{SEQ}\n\nWrite your prediction to `model.pdb`.\n"
LABELS = set()                                                           # the run labels of this process's tests: what their containers are found by
GIVEN = {}                                                               # the core of the last session a test started (contained); what Docker said


# ------------------------------------------------------------------------------------------------ what the tests share
def needs_containers():
    """Skip where no session can run in a container: no Landlock for the sandbox inside, no Docker, no session image."""
    if T.landlock_abi() < 6:
        T.skip(f"the sandbox inside a session's container needs Landlock version 6 or newer (Linux 6.12); this kernel has {T.landlock_abi()}")
    if "asked" not in GIVEN:                                             # (asked of Docker once for all tests of this process)
        GIVEN["asked"] = container.available()
    ok, why = GIVEN["asked"]
    if not ok:
        T.skip(f"no session can run in a container of its own here: {why}")


def label(name):
    """The run label of one test: its containers carry it (dfb.run), are found by it and are removed by it."""
    lab = f"test-session-container.{os.getpid()}.{name}"
    LABELS.add(lab)
    return lab


@atexit.register
def _nothing_stays():
    for lab in LABELS:
        try:
            container.remove_leftovers(lab)
        except Exception:
            pass


class cleared:
    """Around the sessions of one test: whatever happens, no container of the test stays behind."""

    def __init__(self, name):
        self.label = label(name)

    def __enter__(self):
        return self.label

    def __exit__(self, *a):
        try:
            container.remove_leftovers(self.label)
        except Exception:
            pass


class the_search_never_runs:
    """While this holds, session.sweep is a record of its calls. A session in a container is ended by removing its
    container; a search of the machine's processes for it would be a search by /session/home, the home of EVERY session
    in a container."""

    def __enter__(self):
        self.calls, self.keep = [], session.sweep
        session.sweep = lambda private: self.calls.append(private) or 0
        return self

    def __exit__(self, kind, *a):
        session.sweep = self.keep
        if kind is None:
            assert not self.calls, f"a session in a container searched the processes of the machine (sweep): {self.calls}"


def program(d, name, text=None, **more):
    """A made-up agent that runs the Python code it is given as its task text (like the tests' probe, without a network
    path), or a program of its own text. more: further fields of its description. -> the description's directory"""
    path = os.path.join(d, "agents", name)
    os.makedirs(path)
    description = dict(about=f"A made-up agent program of the tests: {name}. No model of any kind.", program="/usr/bin/python3", argv=["{PROGRAM}", "-c", "{PROMPT}"],
                       endpoints={"none": {}}, stream="text", images="no")
    if text is not None:
        with open(os.path.join(path, "program.py"), "w") as f:
            f.write(text)
        os.chmod(os.path.join(path, "program.py"), 0o755)
        description.update(program="{AGENT_DIR}/program.py", argv=["{PROGRAM}", "{PROMPT}"])
    description.update(more)
    with open(os.path.join(path, "agent.json"), "w") as f:
        json.dump(description, f, indent=1)
    return path


def contained(d, agent, task, lab, who="t000", model="none", **kw):
    """One session in a container of its own. -> (its result, the lines it printed, its workspace on this machine).
    Checked on the way: the search for processes never ran, and the session's container is gone. GIVEN["cpus"]: the
    hardware threads of the core the session had."""
    wd = os.path.join(d, "sessions", who)
    with the_search_never_runs(), T.core() as cpus:
        GIVEN["cpus"] = sorted(cpus)
        res = session.run(agent, model, task, wd, **dict(dict(ro=dict(view=C.VIEW), minutes=1, cpus=cpus, who=who, search_tools=False, start_gap=0, isolation="container",
                                                              run_label=lab), **kw))
    assert container.leftovers(lab) == [], f"the session is over and its container is still there: {container.leftovers(lab)}"
    assert not plumbing(os.path.dirname(wd)), f"the session is over, and what its trace held for its container alone is still there: {plumbing(os.path.dirname(wd))}"
    return res, [x["line"] for x in T.read_jsonl(wd + ".trace/raw.jsonl")], wd


def plumbing(sessions):
    """What the traces of a sessions directory hold for the containers of their sessions alone: the file of a session's
    environment, the socket file of its gateway, the directory of the two, the relay's note. -> their paths (none, when
    no session is under way)."""
    found = []
    for dp, dn, fs in os.walk(sessions):
        found += [os.path.join(dp, x) for x in dn + fs if x in ("net", "env.json", "gateway.sock") or (x == "relay" and ".trace" in os.path.basename(dp))]
    return sorted(found)


def command_lines():
    """The command line of every process of this machine, as every account of it can read them (/proc/PID/cmdline): -> {number: words}."""
    out = {}
    for pid in os.listdir("/proc"):
        if pid.isdigit() and int(pid) != os.getpid():
            try:
                with open(f"/proc/{pid}/cmdline", "rb") as f:
                    out[int(pid)] = f.read().split(b"\0")[:-1]         # (every word ends with a zero byte: nothing follows the last)
            except OSError:
                continue
    return out


def marks(word):
    """The processes of this machine whose command line holds `word` (a number nothing else sleeps for). The kernel shows
    this process the processes inside the containers of its account too."""
    out = []
    for pid in os.listdir("/proc"):
        if pid.isdigit() and int(pid) != os.getpid():
            try:
                with open(f"/proc/{pid}/cmdline", "rb") as f:
                    words = f.read().split(b"\0")
            except OSError:
                continue
            if word.encode() in words and b"sleep" in [os.path.basename(w) for w in words[:3]]:
                out.append(int(pid))
    return out


def wait_for(condition, seconds, what):
    end = time.time() + seconds
    while time.time() < end:
        if condition():
            return
        time.sleep(0.1)
    assert False, f"waited {seconds} s in vain for {what}"


def number(k):
    """Seconds that no other process of the machine sleeps for: a mark by which a process of a test is found."""
    return str(50000000 + (os.getpid() % 100000) * 10 + k)


def inspected(name):
    """What Docker says of a container that is there."""
    r = subprocess.run(container.docker() + ["inspect", "--type", "container", name], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)[0]


class WithoutTheGrace:
    """Stands where session.py finds `threading`: a session is ended when its minutes are over instead of three minutes
    later. Those three minutes are a fixed wait; nothing else is changed."""

    def __getattr__(self, name):
        return getattr(threading, name)

    @staticmethod
    def Timer(seconds, function):
        return threading.Timer(max(0.0, seconds - 180), function)


# ------------------------------------------------------------------------------------------------ without Docker: places, the planned command, refusals
def test_the_places_of_a_container_are_the_records_and_the_machines_are_the_settings():
    here, there, record = session.layout("sandbox"), session.layout("container"), session.image_record()
    assert (here["runtime"], here["search"], here["session_tools"], here["view"], here["sandbox"]) == \
        (C.RUNTIME, C.SEARCH_TOOLS, C.SESSION_TOOLS, C.VIEW, os.path.join(C.PACKAGE, "sandbox", "llsandbox.py")), "on this machine: the machine's settings, as before"
    with open(os.path.join(T.REPO, "docker", "machine.docker.json")) as f:
        written = json.load(f)
    assert (there["runtime"], there["search"]) == (written["RUNTIME"], written["SEARCH_TOOLS"]) and record["OPENMM_SITE"] == written["OPENMM_SITE"], \
        "in a container: what the record of the image's layout says (docker/machine.docker.json)"
    assert (there["workdir"], there["private"], there["evaluate"]) == (container.WORK, container.PRIVATE, container.EVALUATE) == ("/work", "/session", "/tools/evaluate")
    assert (there["sandbox"], there["session_tools"], there["view"]) == ("/opt/dfb/tools/llsandbox.py", "/opt/dfb/tools/session_tools", "/opt/dfb/tools/view")
    assert here["here"] is True and there["here"] is False and there["links"] == {}
    text = open(os.path.join(C.PACKAGE, "session.py")).read()
    for place in (written["RUNTIME"], written["SEARCH_TOOLS"], written["OPENMM_SITE"], written["HARNESS_CLAUDE_CODE"]):
        assert place not in text, f"session.py writes {place} itself: the places of the image are read from its record"
    try:
        session.layout("a-cage")
        assert False, "an isolation that is none must be refused"
    except SystemExit as ex:
        assert "a-cage" in str(ex) and "sandbox" in str(ex) and "container" in str(ex)


def test_the_program_of_an_agent_in_a_container():
    d = T.scratch("container_program")
    there, record = session.layout("container"), session.image_record()
    for name, key in (("claude-code", "HARNESS_CLAUDE_CODE"), ("gemini-cli", "HARNESS_GEMINI_CLI"), ("codex", "HARNESS_CODEX")):
        a = agents.load(name)
        assert session.program_of(a, there) == (record[key], "/tools/agent"), f"{name}: where the image's record says, whatever this machine's setting is"
        assert session.program_of(a, session.layout("sandbox")) == (a["program"], a["dir"]), "on this machine: as agents.load() found it"
    own = agents.load(T.agent(d, "model"))                               # its program lies in the directory of its description
    assert session.program_of(own, there) == ("/tools/agent/program.py", "/tools/agent"), "a program in the description's directory: in that directory, which is mounted"
    assert session.program_of(agents.load(T.PROBE), there)[0] == "/usr/bin/python3", "a program of the system is the system's"
    same = dict(agents.load("claude-code"), name="another-name-for-it", program=os.path.join(d, "somewhere", "claude"))
    assert session.program_of(same, there)[0] == record["HARNESS_CLAUDE_CODE"], "a description of one's own of a program the image holds: the image's"
    bare = dict(own, program="some-program")
    assert session.program_of(bare, there)[0] == "some-program", "a bare name is looked for on the session's PATH, in the container"
    kept = dict(own, name="kept-here", program=os.path.join(C.HOME, "agents", "kept", "bin", "kept"))
    assert session.program_of(kept, there)[0] == record["DFB_HOME"] + "/agents/kept/bin/kept", "a program under this machine's DFB_HOME: at the same place under the image's"
    only_here = dict(own, name="only-here", program=os.path.join(d, "bin", "only-here"))
    try:
        session.program_of(only_here, there)
        assert False, "a program that is on this machine only cannot run in a container"
    except SystemExit as ex:
        said = str(ex)
        assert "only-here" in said and "docker/README.md" in said and "HARNESS_ONLY_HERE" in said and "--isolation sandbox" in said, said


PLANS = r'''
import json, os, sys
sys.path.insert(0, sys.argv[1])
a = json.loads(sys.argv[2])
from dfbench import agents, providers, session
out = {}
for name, model, effort, provider in a["cases"]:
    ag = agents.load(name)
    pname, p, api = providers.choose(ag, provider)
    args = (ag, api, ag["endpoints"][api], model, a["prompt"])
    more = (180, agents.effort(ag, effort), 400, [4, 68], "t000", a["search_tools"])
    here = session.plan(*args, a["workdir"], a["ro"], *more, a["rx"], a["more_env"], "45678", "SECRETSECRET", 0.0)
    where = dict(session.layout("container"), links=a["links"])
    there = session.plan(*args, "/work", a["ro_in"], *more, a["rx_in"], a["more_env_in"], "45678", "SECRETSECRET", 0.0, where=where, private="/session")
    out[name] = dict(here=here, there=there, program=ag["program"])
print("PLANS " + json.dumps(out))
'''


def test_the_command_in_a_container_is_the_command_without_one_but_for_the_places():
    """For the three agent programs of the published results. The machine of this test is a made-up one, laid out as the
    session image is (a directory with opt/dfb in it), so that the same links lead to the same files in both and neither
    Docker nor an agent program is needed. What plan() gives for it and what plan() gives for a container must be the
    same words, once every place is named as the container names it."""
    d = T.scratch("container_plan")
    m, record = os.path.join(d, "machine"), session.image_record()
    node = record["HARNESS_GEMINI_CLI"].split("/bin/")[0]
    files = {record["HARNESS_CLAUDE_CODE"]: None, node + "/bin/node": None, node + "/lib/node_modules/@google/gemini-cli/bundle/gemini.js": None,
             node + "/lib/node_modules/@openai/codex/bin/codex.js": None, record["RUNTIME"] + "/bin/python": None,
             record["HARNESS_GEMINI_CLI"]: "../lib/node_modules/@google/gemini-cli/bundle/gemini.js", record["HARNESS_CODEX"]: "../lib/node_modules/@openai/codex/bin/codex.js"}
    for path, link in files.items():
        os.makedirs(os.path.dirname(m + path), exist_ok=True)
        os.symlink(link, m + path) if link else open(m + path, "w").close()
    for path in (record["SEARCH_TOOLS"], record["OPENMM_SITE"], "/data/pdb", "/data/seqdb/UniRef30_2023_02", "/run/evaluate"):
        os.makedirs(m + path)
    links = {p: os.path.normpath(os.path.join(os.path.dirname(p), link)) for p, link in files.items() if link}        # what run() asks the image
    wd, view = os.path.join(m, "runs", "r", "sessions", "t000"), os.path.realpath(C.VIEW)
    cases = [("claude-code", "claude-fable-5-2", "max", "vertex"), ("gemini-cli", "gemini-4-neon", "XHIGH", "vertex"), ("codex", "gpt-6.2-sol", "max", "chatgpt")]
    for setting in ("open-book", "closed-book"):
        ro, ro_in = dict(view=C.VIEW, evaluate=m + "/run/evaluate"), dict(view="/opt/dfb/tools/view", evaluate="/tools/evaluate")
        if setting == "open-book":
            ro.update({"pdb": m + "/data/pdb", "seqdb/UniRef30_2023_02": m + "/data/seqdb/UniRef30_2023_02"})
            ro_in.update({"pdb": "/data/pdb", "seqdb/UniRef30_2023_02": "/data/seqdb/UniRef30_2023_02"})
        arg = dict(cases=cases, prompt="Predict the structure ... {EFFORT} {MODEL} (a text with braces in it)", workdir=wd, search_tools=setting == "open-book", links=links,
                   ro=ro, rx=[m + "/run/evaluate", m + record["OPENMM_SITE"]], more_env={"EVALUATE_PYTHONPATH_PHYSICS": m + record["OPENMM_SITE"]},
                   ro_in=ro_in, rx_in=["/tools/evaluate", record["OPENMM_SITE"]], more_env_in={"EVALUATE_PYTHONPATH_PHYSICS": record["OPENMM_SITE"]})
        env = dict(os.environ, FILE_LIMIT="500000000", RUNTIME=m + record["RUNTIME"], SEARCH_TOOLS=m + record["SEARCH_TOOLS"], OPENMM_SITE=m + record["OPENMM_SITE"],
                   PYTHONDONTWRITEBYTECODE="1", **{k: m + v for k, v in record.items() if k.startswith("HARNESS_")})
        for k in ("DFB_MACHINE", "DFB_AGENTS_PATH", "DFB_PROVIDERS"):
            env.pop(k, None)
        r = subprocess.run([sys.executable, "-c", PLANS, T.REPO, json.dumps(arg)], capture_output=True, text=True, env=env, cwd=d, timeout=120)
        line = [x for x in r.stdout.splitlines() if x.startswith("PLANS ")]
        assert line, r.stdout[-2000:] + r.stderr[-2000:]
        named = [(wd + ".private", "/session"), (wd, "/work"), (m + "/run/evaluate", "/tools/evaluate"), (view, "/opt/dfb/tools/view"),
                 (os.path.join(C.PACKAGE, "sandbox", "llsandbox.py"), "/opt/dfb/tools/llsandbox.py"), (C.SESSION_TOOLS, "/opt/dfb/tools/session_tools"), (m, "")]

        def alike(x):                                                    # every place of the made-up machine, named as the container names it
            s = json.dumps(x)
            for a, b in named:
                s = s.replace(a, b)
            cmd, env_, files_ = json.loads(s)
            if "--include-directories" in cmd:                           # (Gemini CLI is given the linked directories in the order of their names, which are the places')
                k = cmd.index("--include-directories") + 1
                cmd[k] = ",".join(sorted(cmd[k].split(",")))
            return cmd, env_, files_

        for name, got in json.loads(line[-1][6:]).items():
            assert got["program"].startswith(m + "/"), f"{name}: the made-up machine's program was planned with, not this machine's ({got['program']})"
            (cmd, env_, files_), (cmd_in, env_in, files_in) = alike(got["here"]), alike(got["there"])
            assert cmd == cmd_in, f"{name}, {setting}: the command line differs\n  without a container: {cmd}\n  in a container:      {cmd_in}"
            assert env_ == env_in, f"{name}, {setting}: the environment differs: {sorted(k for k in set(env_) | set(env_in) if env_.get(k) != env_in.get(k))}"
            assert files_ == files_in, f"{name}, {setting}: the settings files differ\n  without a container: {files_}\n  in a container:      {files_in}"
            box = cmd_in[:cmd_in.index("--")]
            assert box[:2] == ["/usr/bin/python3", "/opt/dfb/tools/llsandbox.py"] and "--pty" not in box and "--proc" not in box, "no exception unless one is asked for"
            assert not [w for w in cmd_in + list(env_in.values()) + list(files_in) + list(files_in.values()) if m in w or T.REPO in w], \
                f"{name}: a place of this machine is named in what a container is started with"
            if name != "claude-code":
                assert ["--rx", node] == box[box.index(node) - 1:box.index(node) + 1], f"{name}: a Node program's installation is opened, as on a machine: {box}"
    # the exceptions an agent's description asks for are options of the sandbox, in a container only
    a = agents.load(T.agent(d, "model"))
    cmd, _, _ = session.plan(a, "none", {}, "m", "a task", "/work", {}, 30, "max", 400, [5, 69], "t000", False, [], {}, "", "", 0.0,
                             where=dict(session.layout("container"), links={}), private="/session", exceptions=["--proc", "--pty"])
    box = cmd[:cmd.index("--")]
    assert box[-2:] == ["--proc", "--pty"] and ("--rwx", "/work") in list(zip(box[2::2], box[3::2])) and ("--rw", "/session") in list(zip(box[2::2], box[3::2])), box
    assert cmd[cmd.index("--") + 1] == "/tools/agent/program.py" and ("--rxf", "/tools/agent/program.py") in list(zip(box[2::2], box[3::2])), cmd


def test_under_sandbox_an_exception_is_refused_with_the_reason():
    """The exceptions are harmless only where a container scopes them. A description that asks for one, or says that
    its program runs in a container only, does not start under `sandbox`, and nothing is made."""
    d = T.scratch("container_refused_sandbox")
    cases = [(dict(container={"devices": ["pty"]}), ("pseudo-terminals", "every terminal of the account", "--isolation container")),
             (dict(container={"proc": True}), ("/proc to read", "every process of the machine", "--isolation container")),
             (dict(container={"listen": True}), ("a TCP port of its own to listen on", "a port that other programs of the machine can connect to", "--isolation container")),
             (dict(container={"devices": ["pty"], "proc": True}), ("pseudo-terminals", "/proc to read")),
             (dict(container={"devices": ["pty"], "listen": True}), ("pseudo-terminals", "a TCP port of its own to listen on")),
             (dict(isolation="container"), ('"isolation": "container"', "--isolation container"))]
    for k, (more, words) in enumerate(cases):
        ag, wd = program(d, f"asks-{k}", **more), os.path.join(d, "sessions", f"t{k:03d}")
        try:
            session.run(ag, "none", "print('x')", wd, minutes=1, start_gap=0, search_tools=False)
            assert False, f"{more}: started under sandbox"
        except SystemExit as ex:
            assert f"asks-{k}" in str(ex) and "--isolation sandbox" in str(ex) and all(w in str(ex) for w in words), str(ex)
        assert not os.path.exists(os.path.join(d, "sessions")), "a session that is refused leaves nothing behind"
        assert session.allowed(agents.load(ag), "container") == sorted(x for x in ("listen", "proc", "pty") if x in str(more))
    for more, words in ((dict(container={"devices": ["gpu"]}), ("gpu",)), (dict(container={"network": True}), ("network",)), (dict(isolation="a-cage"), ("a-cage",)),
                        (dict(container={"listen": 8080}), ("listen", "8080"))):
        for isolation in session.ISOLATIONS:
            try:
                session.allowed(dict(agents.load(program(d, f"wants-{len(os.listdir(os.path.join(d, 'agents')))}")), **more), isolation)
                assert False, f"{more}: allowed under {isolation}"
            except SystemExit as ex:
                assert all(w in str(ex) for w in words), str(ex)
    assert session.allowed(agents.load(program(d, "plain")), "sandbox") == [] == session.allowed(agents.load("claude-code"), "container")
    try:
        session.allowed(dict(agents.load("claude-code"), isolation="sandbox"), "container")
        assert False, "a description that names the other isolation must be refused"
    except SystemExit as ex:
        assert '"isolation": "sandbox"' in str(ex)


def test_the_search_for_a_sessions_processes_never_runs_with_a_containers_directory():
    """sweep() finds the processes of a session by HOME=<its private directory>/home. In a container that is /session/home
    for every session of every run, and the kernel shows the examiner the processes inside all containers of its
    account: that search would end them all. It is refused before it looks at any process, and so is every way to it."""
    d = T.scratch("container_sweep")
    private = os.path.join(d, "sessions", "t000.private")
    as_in_a_container = subprocess.Popen(["/usr/bin/sleep", number(1)], env={"HOME": container.PRIVATE + "/home", "PATH": "/usr/bin:/bin"})
    of_this_machine = subprocess.Popen(["/usr/bin/sleep", number(2)], env={"HOME": private + "/home", "PATH": "/usr/bin:/bin"})
    helper = subprocess.Popen(["/usr/bin/sleep", number(3)])
    try:
        for given in (container.PRIVATE, container.PRIVATE + "/", "/" + container.PRIVATE, container.PRIVATE + "/."):
            try:
                session.sweep(given)
                assert False, f"sweep({given!r}) ran"
            except RuntimeError as ex:
                assert "every session that runs in a container" in str(ex) and "container.remove" in str(ex), str(ex)
            try:
                session._register(helper, private=given)
                assert False, f"a session was put on record with the private directory {given!r}"
            except RuntimeError:
                pass
        try:
            session._register(helper, private=private, held="dfb-0123456789ab")
            assert False, "a session cannot be both of this machine and in a container"
        except RuntimeError:
            pass
        assert helper not in session._live and container.PRIVATE not in session._privates and not session._containers, "nothing of that was put on record"
        time.sleep(0.3)
        assert as_in_a_container.poll() is None, "a process with the home of a session in a container was ended by a search that must never run"
        assert session.sweep(private) == 1 and of_this_machine.wait(timeout=10) == -signal.SIGKILL, "a session of this machine is found by its own directory, as before"
        assert as_in_a_container.poll() is None and helper.poll() is None
    finally:
        for p in (as_in_a_container, of_this_machine, helper):
            if p.poll() is None:
                p.kill()
            p.wait()
    text = open(os.path.join(C.PACKAGE, "session.py")).read()
    calls = [line.strip() for line in text.splitlines() if "sweep(" in line and not line.lstrip().startswith(("#", "def ", '"""')) and "`" not in line and "sweep()" not in line]
    assert calls == ["sweep(private)", "sweep(private)"], f"session.py calls sweep() in _finish, for a session of this machine, and in kill_all, for those on record: {calls}"


def test_the_further_mounts_of_a_session_and_an_examiner_that_is_itself_in_a_container():
    """Beside its workspace, its own directory, its data, its evaluators and its socket, a session's container is given
    the tools of this checkout over the image's own copies, read-only (and the directory of an agent's description whose
    program lies in it). An examiner that is itself in a container, with the code in its image, has nothing Docker
    could mount from: the session image's own copies are used."""
    d = T.scratch("container_mounts")
    tools, record = session._tools(), session.image_record()
    assert tools == {"/opt/dfb/tools/" + there: os.path.join(C.PACKAGE, here) for here, there in session.TOOLS} and all(os.path.exists(x) for x in tools.values()), tools
    assert sorted(tools) == ["/opt/dfb/tools/init.py", "/opt/dfb/tools/llsandbox.py", "/opt/dfb/tools/relay.py", "/opt/dfb/tools/session_tools", "/opt/dfb/tools/view"], \
        "the tools a session's container uses, and no others"
    for place in list(tools) + [session.AGENT] + [record[k] + "/pyrosetta" for k in session.MOUNTED]:
        assert container.further_place(place) == place, "every place session.py lays something at is one container.py lets the examiner lay something at"
    for x in ("work", "private", "agent"):
        os.makedirs(os.path.join(d, x))
    here = dict(workspace=os.path.join(d, "work"), private=os.path.join(d, "private"))
    plain = container.command(["/bin/true"], cpus=[5, 69], name="dfb-0123456789ab", mounts=here)
    more = container.command(["/bin/true"], cpus=[5, 69], name="dfb-0123456789ab", mounts=dict(here, more=dict(tools, **{session.AGENT: os.path.join(d, "agent")})))
    added = [w for w in more if w not in plain]
    assert len(more) == len(plain) + 12 and len(added) == 6 and all(x.startswith("type=bind,src=/") and x.endswith(",readonly") for x in added), \
        f"six further mounts, each read-only, and nothing else of the command line is changed: {added}"
    assert f"type=bind,src={os.path.join(d, 'agent')},dst=/tools/agent,readonly" in added and \
        f"type=bind,src={os.path.join(C.PACKAGE, 'sandbox', 'llsandbox.py')},dst=/opt/dfb/tools/llsandbox.py,readonly" in added, added
    assert session._on_this_side("/session/cfg/settings.json", "/w/t000", "/w/t000.private") == "/w/t000.private/cfg/settings.json"
    assert session._on_this_side("/work/.settings", "/w/t000", "/w/t000.private") == "/w/t000/.settings"
    # an examiner in a container of its own: only what is mounted into it can be given on
    keep = container.own_mounts
    try:
        container.own_mounts = lambda: [("/runs", "/srv/the-runs"), ("/given", "/srv/descriptions")]
        assert session._tools() == {}, "the code is part of the examiner container's image: the session image's own copies of the tools are used"
        try:
            session._given_on(os.path.join(T.REPO, "agents", "mini"), "the directory of the agent's description")
            assert False, "a directory of the examiner container's own file system cannot be given to a session's container"
        except SystemExit as ex:
            assert "the directory of the agent's description cannot be given to a session's container" in str(ex) and "mounted" in str(ex), str(ex)
        container.own_mounts = lambda: [(T.REPO, "/srv/checkout")]         # a checkout that is mounted into the examiner's container: its tools are given on
        assert session._tools() == tools and session._given_on(os.path.join(T.REPO, "agents", "mini"), "x") == os.path.join(T.REPO, "agents", "mini")
        assert container.host_path(tools["/opt/dfb/tools/llsandbox.py"]) == "/srv/checkout/dfbench/sandbox/llsandbox.py", "Docker is told the machine's path of each"
    finally:
        container.own_mounts = keep


class the_image_answers:
    """While this holds, the session image is not asked: container.ask answers from `files`, {directory in the image: {file:
    text}}, as the image would (where a program is; the files of a directory with their checksums), and notes what it
    was asked. The examiner is as `mounts` says: None, on the machine itself; a mount table, in a container with these
    mounts. For the parts of session.py that only decide what a session's container is given."""

    def __init__(self, mounts, files):
        self.mounts, self.files, self.asked = mounts, files, []

    def ask(self, words, cpus=None, seconds=30, image=None):
        import hashlib
        self.asked.append(words[-1] if session.FILES in words else words[-2])
        if session.FILES in words:
            there = self.files.get(words[-1])
            return 0, json.dumps(None if there is None else {f: hashlib.sha256(text.encode()).hexdigest() for f, text in there.items()}) + "\n"
        program = words[-2]                                              # (the question FIND: where a program is, "" when the image holds none)
        return 0, (program if os.path.basename(program) in (self.files.get(os.path.dirname(program)) or {}) or program.startswith("/usr/bin/") else "") + "\n"

    def __enter__(self):
        self.keep = (container.own_mounts, container.ask, session._session_image)
        container.own_mounts, container.ask, session._session_image = (lambda: self.mounts), self.ask, (lambda image, run_label=None: "sha256:" + "ab" * 32)
        session._asked.clear()
        return self

    def __exit__(self, *a):
        container.own_mounts, container.ask, session._session_image = self.keep
        session._asked.clear()


def test_the_directory_of_an_agents_description_for_an_examiner_in_a_container():
    """A description whose program lies in its own directory (baseline-extended, mini, a description of one's own): the
    directory is mounted at /tools/agent when the Docker daemon can mount it. An examiner that runs in a container
    itself, with the code in its image, has nothing Docker could mount from: for a description of the repository the
    session image's own copy is used in its place, if it is this code's file for file; anything else is refused with
    the reason, before anything of the session is made."""
    d = T.scratch("container_description")
    ours = os.path.realpath(os.path.join(C.AGENTS, "baseline-extended"))
    with open(os.path.join(ours, "extended.py")) as f, open(os.path.join(ours, "agent.json")) as g:
        copy = {"/opt/dfb/descriptions/baseline-extended": {"extended.py": f.read(), "agent.json": g.read()}}
    own = T.agent(os.path.join(d, "mine"), "model")                      # a description of whoever runs the benchmark, outside the repository

    def given(agent, mounts, files):
        """-> (what the session is given, the command plan() makes of it, what the image was asked)"""
        a = agents.load(agent)
        with the_image_answers(mounts, files) as image:
            box = session._contained(a, dict(view=C.VIEW), [], {}, [5, 69], "t000", None)
            cmd, _, _ = session.plan(a, "none", a["endpoints"]["none"], "none", "a task", container.WORK, box["ro"], 1, "max", 400, [5, 69], "t000", False, box["rx"], box["env"],
                                     "", "", 0.0, where=box["where"], private=container.PRIVATE)
        return box, cmd, image.asked

    def refused(agent, mounts, files, *words):
        try:
            given(agent, mounts, files)
        except SystemExit as ex:
            assert all(w in str(ex) for w in words), f"the refusal does not say what is wrong ({words}): {ex}"
            return str(ex)
        raise AssertionError(f"a session of {agent} was planned with the mounts {mounts}")

    # the examiner on the machine, and an examiner in a container into which the checkout is mounted: the directory itself, at /tools/agent
    for mounts in (None, [(T.REPO, "/srv/checkout"), (d, "/srv/tests")]):
        for agent, top in (("baseline-extended", ours), (own, os.path.realpath(own))):
            box, cmd, asked = given(agent, mounts, {})
            assert box["more"][session.AGENT] == top and box["where"]["agent"] == "/tools/agent" and not asked, f"mounted, and the image is asked nothing: {asked}"
            program = cmd[cmd.index("--") + 1]
            assert program.startswith("/tools/agent/") and cmd[cmd.index("--rxf") + 1] == program, cmd
    # an examiner in a container with the code in its image: only its runs are mounted from the machine
    inside = [("/runs", "/srv/runs")]
    box, cmd, asked = given("baseline-extended", inside, copy)
    assert session.AGENT not in box["more"] and box["where"]["agent"] == "/opt/dfb/descriptions/baseline-extended", "the session image's own copy stands in its place"
    assert cmd[cmd.index("--") + 1] == "/opt/dfb/descriptions/baseline-extended/extended.py" == cmd[cmd.index("--rxf") + 1], "the program is the copy's, and the sandbox opens that file"
    assert not [w for w in cmd if w.startswith("/tools/agent")] and asked == ["/opt/dfb/descriptions/baseline-extended", "/opt/dfb/descriptions/baseline-extended/extended.py"], \
        f"asked of the image: the files of its copy, then the program in it: {asked}"
    assert box["more"] == {}, "nothing of the examiner's own file system is laid into the session's container: its tools are the image's own too"
    # ... refused: an image without the copy, with another state of it, with a program that cannot be run there; a description that is not the repository's
    refused("baseline-extended", inside, {}, "baseline-extended", "holds no copy", "/opt/dfb/descriptions/baseline-extended", "docker/build.sh")
    other = {"/opt/dfb/descriptions/baseline-extended": dict(copy["/opt/dfb/descriptions/baseline-extended"], **{"extended.py": "print('another program')\n"})}
    said = refused("baseline-extended", inside, other, "another state", "extended.py", "docker/build.sh")
    assert "agent.json" not in said, "the refusal names the files that differ, and no other"
    less = {"/opt/dfb/descriptions/baseline-extended": {"agent.json": copy["/opt/dfb/descriptions/baseline-extended"]["agent.json"]}}
    refused("baseline-extended", inside, less, "another state", "extended.py")
    more = {"/opt/dfb/descriptions/baseline-extended": dict(copy["/opt/dfb/descriptions/baseline-extended"], **{"more.py": "x"})}
    refused("baseline-extended", inside, more, "another state", "more.py")
    said = refused(own, inside, copy, "model", "cannot be given to a session's container", "own file system", "Only the repository's own descriptions")
    assert not os.path.exists(os.path.join(d, "sessions")), "nothing was made"
    # an agent whose program is the image's own is asked nothing of the kind, wherever the examiner runs
    for mounts in (None, inside):
        a = agents.load("claude-code")
        with the_image_answers(mounts, {"/opt/dfb/agents": {"claude": "x"}}) as image:
            box = session._contained(a, dict(view=C.VIEW), [], {}, [5, 69], "t000", None)
        assert session.AGENT not in box["more"] and image.asked == [session.image_record()["HARNESS_CLAUDE_CODE"]] and box["where"]["agent"] == "/tools/agent", image.asked
    assert session._files_of(ours) == {f: __import__("hashlib").sha256(text.encode()).hexdigest() for f, text in copy["/opt/dfb/descriptions/baseline-extended"].items()}, \
        "the files of a description of this machine, as the image is asked for its copy's: compiled Python and links left out"


def test_without_docker_a_session_in_a_container_is_refused_and_says_what_is_missing():
    d = T.scratch("container_no_docker")
    keep = C.DOCKER
    try:
        C.DOCKER = [os.path.join(d, "no-such-docker-command")]             # a machine without Docker
        for ag in (program(d, "plain"), T.agent(d, "model")):
            try:
                session.run(ag, "none", "print('x')", os.path.join(d, "sessions", "t000"), minutes=1, start_gap=0, search_tools=False, isolation="container",
                            run_label=label("no_docker"))
                assert False, "a session started in a container on a machine without Docker"
            except SystemExit as ex:
                assert "a session cannot be started in a container of its own on this machine" in str(ex) and "no-such-docker-command" in str(ex) and "DFB_DOCKER" in str(ex), str(ex)
        assert not os.path.exists(os.path.join(d, "sessions")), "a session that is refused leaves nothing behind"
    finally:
        C.DOCKER = keep


def test_a_session_of_this_machine_says_so_in_its_result():
    T.needs_sandbox()
    d = T.scratch("container_not")
    res, lines, wd = T.probe(d, "print('I leave no model.')")
    assert res["isolation"] == "sandbox" and "container" not in res and T.read_json(wd + ".trace/result.json")["isolation"] == "sandbox", res
    assert os.readlink(os.path.join(wd, "view")) == os.path.realpath(C.VIEW), "without a container the links of the workspace lead to this machine's directories, as before"


# ------------------------------------------------------------------------------------------------ with Docker: a session, its record, what it is given
def test_a_session_in_a_container_of_its_own():
    needs_containers()
    d = T.scratch("container_session")
    ag = T.agent(d, "trace")
    with cleared("session") as lab:
        res, lines, wd = contained(d, ag, TASK, lab)
    trace = wd + ".trace"
    assert sorted(os.listdir(os.path.dirname(wd))) == ["t000", "t000.private", "t000.trace"], "the trace and the program's own directory lie beside the workspace, as without a container"
    assert sorted(os.listdir(wd)) == ["evaluations", "model.pdb", "notes.md", "view", "work"], "what the session wrote into /work is in its workspace on this machine"
    assert os.readlink(os.path.join(wd, "view")) == "/opt/dfb/tools/view", "the links of the workspace name places of the container"
    assert sorted(os.listdir(wd + ".private")) == ["cfg", "home", "tmp"]

    # its record: every line in order, and the timeline, as without a container
    raw = T.read_jsonl(os.path.join(trace, "raw.jsonl"))
    assert len(raw) == 9 and raw[7]["line"] == "a notice of the program itself, not a record" and json.loads(raw[0]["line"])["type"] == "assistant", raw
    ev = T.read_jsonl(os.path.join(trace, "events.jsonl"))
    assert [e["kind"] for e in ev] == ["say", "think", "tool", "result", "tool", "result", "retry", "other", "end"]
    assert ev[3]["text"] == "view", "the session starts in a workspace that holds what it was given and nothing else"
    assert ev[5]["text"].endswith("minutes left of 1"), f"`time_left` is on the session's PATH and knows the session's end: {ev[5]['text']!r}"

    # its model: the versions were kept while the container wrote them, and the last is the model the session left
    models = T.read_jsonl(os.path.join(trace, "models", "index.jsonl"))
    assert [m["file"] for m in models] == ["v001.pdb", "v002.pdb"] and 5 < models[0]["t"] < models[1]["t"], models
    with open(os.path.join(trace, "models", "v002.pdb")) as f, open(os.path.join(wd, "model.pdb")) as g:
        assert f.read() == g.read() == T.pdb(SEQ, 28) + "TER\nEND\n", "the model written to /work is the model in the real workspace"
    assert os.stat(os.path.join(wd, "model.pdb")).st_uid == os.getuid(), "what a session writes belongs to the examiner's account"
    assert [f["file"] for f in T.read_jsonl(os.path.join(trace, "files", "index.jsonl"))] == ["notes.md.v001", "notes.md.v002"]
    assert [r["complete"] for r in T.read_jsonl(os.path.join(trace, "evaluations", "index.jsonl"))] == [False, True]

    # its exit and its result
    assert res == T.read_json(os.path.join(trace, "result.json"))
    assert (res["ok"], res["final"], res["turns"], res["cost_usd"], res["exit_code"], res["stop"]) == (True, "Done: model.pdb holds the second version.", 4, 0.25, 0, "ended"), res
    assert res["isolation"] == "container" and set(res["container"]) == {"image", "image_id", "exceptions"}, res
    made_from = res["container"]["image_id"]                              # (the name may stand for another image by now, if it was built again meanwhile)
    assert res["container"]["image"] == C.SESSION_IMAGE and made_from.startswith("sha256:") and container.image_id(made_from) == made_from, res["container"]
    assert res["container"]["exceptions"] == [], "an agent that asks for no exception is given none"
    assert sorted(os.listdir(trace)) == ["evaluations", "events.jsonl", "files", "models", "raw.jsonl", "result.json", "workspace.jsonl"], \
        "the trace holds what the trace of any session holds: nothing of the container's plumbing stays"


SEEN = r'''
import json, os, resource, socket, subprocess
mask = os.umask(0)
os.umask(mask)
out = dict(mask=mask, env=dict(os.environ), cwd=os.getcwd(), cpus=sorted(os.sched_getaffinity(0)), file_limit=resource.getrlimit(resource.RLIMIT_FSIZE)[0], uid=os.getuid(),
           open_files=list(resource.getrlimit(resource.RLIMIT_NOFILE)),
           host=socket.gethostname(), here=sorted(os.listdir(".")), time_left=subprocess.run(["time_left"], capture_output=True, text=True).stdout.strip(),
           python=subprocess.run(["python", "-c", "import sys, numpy; print(sys.prefix)"], capture_output=True, text=True).stdout.strip())
for name in ("HOME", "TMPDIR"):
    with open(os.path.join(os.environ[name], "written.txt"), "w") as f:
        f.write("x")
with open(os.environ["MADE_UP_SETTINGS"]) as f:
    out["settings"] = json.load(f)
def reach(p):
    try:
        if os.path.isdir(p):
            return "LISTED %d entries" % len(os.listdir(p))
        with open(p, "rb") as f:
            return "READ %d bytes" % len(f.read(100))
    except OSError as e:
        return "no (%s)" % type(e).__name__
def write(p):
    try:
        with open(os.path.join(p, "written-by-the-session"), "w") as f:
            f.write("x")
        return "WRITTEN"
    except OSError as e:
        return "no (%s)" % type(e).__name__
def connect(port):
    try:
        socket.create_connection(("127.0.0.1", port), timeout=3).close()
        return "CONNECTED"
    except OSError as e:
        return "no (%s)" % type(e).__name__
asked = json.loads(os.environ["PROBE_PATHS"])
out["reach"] = {p: reach(p) for p in asked["paths"]}
out["write"] = {p: write(p) for p in ("/", "/tmp", "/opt/dfb", "/opt/dfb/tools/session_tools", "/work/view", "/run", "/dev/shm")}
out["connect"] = {str(p): connect(p) for p in asked["ports"]}
print("SEEN " + json.dumps(out))
'''


def test_what_a_session_in_a_container_is_given_and_what_it_is_not():
    needs_containers()
    d = T.scratch("container_given")
    odd = {"MADE_UP_TWO_LINES": "one\ntwo\n", "MADE_UP_NOT_ASCII": "caf\u00e9 \u4e2d\u6587 \U0001f9ec", "MADE_UP_EMPTY": "",
           "MADE_UP_WORDS": 'a comma, a colon: a = "quote" $HOME `id` --privileged'}
    ag = program(d, "given", env=dict({"MADE_UP_SETTINGS": "{PRIVATE}/cfg/settings.json", "MADE_UP_EFFORT": "{EFFORT}"}, **odd), effort="high", efforts=["low", "high"],
                 argv=["{PROGRAM}", "-c", "{PROMPT}"], pass_env=["PROBE_PATHS"],
                 files={"{PRIVATE}/cfg/settings.json": {"model": "{MODEL}", "effort": "{EFFORT}", "workspace": "{WORKDIR}", "limits": {"turns": "{TURNS}", "minutes": "{MINUTES}"}}})
    wd = os.path.join(d, "sessions", "t007")
    theirs = {"DFB_TEST_OF_THE_EXAMINER": "not for the session", "GOOGLE_APPLICATION_CREDENTIALS": "/nowhere/credentials.json", "ANTHROPIC_API_KEY": "made-up-key"}
    absent = [T.REPO, C.PACKAGE, C.DATASETS, os.path.expanduser("~"), d, wd, wd + ".private", wd + ".trace", os.path.dirname(wd), "/var/run/docker.sock", "/run/docker.sock",
              "/run/dfb/gateway.sock", "/opt/dream-folding-bench"]        # of the examiner, of this machine, of Docker, of a session with a model: not in the container at all
    closed = ["/opt/dfb/tools", "/opt/dfb/agents", "/opt/dfb/search", "/opt/dfb/evaluators/openmm", "/proc/self/status", "/proc/1/environ", "/sys/class/net", "/dev/pts",
              "/dev/ptmx", "/etc/shadow", "/session/..", "/run/dfb", "/run/dfb/env.json", "/run"]      # in the container, and refused by the sandbox inside it: among
    #                                                                       them the file its own environment was read from, by the container's first process
    given = ["/opt/dfb/tools/view/view.py", "/opt/dfb/tools/session_tools/time_left", "/work/view/view.py", "/session/cfg/settings.json"]
    before = {k: os.environ.get(k) for k in list(theirs) + ["PROBE_PATHS"]}
    os.environ.update(theirs, PROBE_PATHS=json.dumps(dict(paths=absent + closed + given, ports=[22, 80, 2375])))
    try:
        with cleared("given") as lab:
            res, lines, wd = contained(d, ag, SEEN, lab, who="t007", minutes=7, effort="low", turns=33, more_env={"EVALUATE_PYTHONPATH_PHYSICS": "/somewhere"}, model="some-model")
    finally:
        for k, v in before.items():
            os.environ.pop(k) if v is None else os.environ.__setitem__(k, v)
    seen = T.printed(lines, "SEEN")
    env, private, cpus = seen["env"], wd + ".private", seen["cpus"]
    a = agents.load(ag)
    _, planned, _ = session.plan(a, "none", a["endpoints"]["none"], "some-model", SEEN, "/work", {"view": "/opt/dfb/tools/view"}, 7, "low", 33, cpus, "t007", False, [],
                                 {"EVALUATE_PYTHONPATH_PHYSICS": "/somewhere"}, "", "", 0.0, where=session.layout("container"), private="/session")
    planned["PROBE_PATHS"] = env.get("PROBE_PATHS")                       # (passed on by name: the description says so)
    assert set(env) == set(planned) and {k: v for k, v in env.items() if k != "SESSION_ENDS_AT"} == {k: v for k, v in planned.items() if k != "SESSION_ENDS_AT"}, \
        f"the environment of a session in a container is what plan() gives, and nothing else: {sorted(set(env) ^ set(planned))}"
    assert {k: env[k] for k in odd} == odd, "a value with a line break, one that is no ASCII, an empty one, one a shell would take apart: each arrives as it is"
    assert "HOSTNAME" not in env and "PWD" not in env, "nothing of the container's own environment reaches the session's command"
    assert seen["open_files"] == list(resource.getrlimit(resource.RLIMIT_NOFILE)), \
        f"the limit on open files is the examiner's own, as for a session of this machine (tests/test_session.py): {seen['open_files']}"
    assert not set(theirs) & set(env) and not [k for k in env if "KEY" in k or "TOKEN" in k or "CREDENTIALS" in k], "nothing of the examiner's environment reaches a session"
    assert (seen["cwd"], seen["here"], env["HOME"], env["TMPDIR"], seen["host"]) == ("/work", ["view"], "/session/home", "/session/tmp", "session"), \
        "the same places and the same host name in every session: none names a machine, an account, a run or a target"
    assert seen["uid"] == os.getuid() != 0, "the session is the examiner's account, never root"
    assert os.path.isfile(private + "/home/written.txt") and os.path.isfile(private + "/tmp/written.txt"), "its home and its temporary directory are the real private directory"
    with open("/proc/self/status") as f:
        mask = int([x.split()[1] for x in f if x.startswith("Umask:")][0], 8)
    assert seen["mask"] == mask and os.stat(private + "/home/written.txt").st_mode & 0o777 == 0o666 & ~mask, \
        f"the files a session makes get the modes they get without a container: its mask is {seen['mask']:o}, the examiner's {mask:o}"
    assert cpus == GIVEN["cpus"] and seen["file_limit"] == C.FILE_LIMIT and env["OMP_NUM_THREADS"] == str(min(C.CORES, len(cpus))), \
        f"it is bound to the core it was given, and no file it writes may exceed the limit, as without a container: {cpus}"
    record = session.image_record()
    assert env["PATH"].split(":")[:2] == [record["RUNTIME"] + "/bin", "/opt/dfb/tools/session_tools"] and seen["python"] == record["RUNTIME"], \
        "the Python of the sessions is the image's, and comes first on the PATH"
    assert seen["time_left"].endswith("minutes left of 7") and env["SESSION_MINUTES"] == "7" and env["MADE_UP_EFFORT"] == "low"
    assert seen["settings"] == {"model": "some-model", "effort": "low", "workspace": "/work", "limits": {"turns": "33", "minutes": "7"}}, \
        "the settings file names the container's places, and is written where the container has the session's own directory"
    assert T.read_json(private + "/cfg/settings.json") == seen["settings"]
    reach = seen["reach"]
    for p in absent:
        assert reach[p] == "no (FileNotFoundError)", f"{p} is there in a session's container ({reach[p]}): nothing of the examiner's side, of this machine or of Docker may be"
    for p in closed:
        assert reach[p] == "no (PermissionError)", f"the sandbox inside the container did not refuse {p}: {reach[p]}"
    for p in given:
        assert reach[p].startswith("READ "), f"what a session is given is not there: {p} ({reach[p]})"
    assert all(v.startswith("no (") for v in seen["write"].values()), f"a session wrote outside its two directories: {seen['write']}"
    assert not [x for x in os.listdir(C.VIEW) + os.listdir(C.SESSION_TOOLS) if "written" in x], "the tools of this checkout are mounted read-only"
    assert all(v.startswith("no (") for v in seen["connect"].values()), f"a session without a model has no network path at all: {seen['connect']}"
    assert res["ok"] and res["model"] == "some-model" and res["effort"] == "low" and res["isolation"] == "container"


WAITS = r'''#!/usr/bin/python3
"""A made-up agent program that notes what it was started with, and stays until the test lets it go. No model of any kind."""
import json, os, sys, time


def reach(p):
    try:
        return "LISTED %d entries" % len(os.listdir(p)) if os.path.isdir(p) else "READ %d bytes" % len(open(p, "rb").read(100))
    except OSError as ex:
        return "no (%s)" % type(ex).__name__


with open("seen.json.part", "w") as f:
    json.dump(dict(env=dict(os.environ), argv=sys.argv, reach={p: reach(p) for p in ("/run/dfb", "/run/dfb/env.json", "/run/dfb/gateway.sock")}), f)
os.replace("seen.json.part", "seen.json")
while not os.path.exists("go.txt"):
    time.sleep(0.1)
print("I leave no model.")
'''


def test_no_value_of_a_sessions_environment_is_on_a_command_line():
    """A session's environment holds the address of its gateway, with the session's secret in it, and for some agent
    programs the task text. Written on the command line of the container (`docker run -e NAME=VALUE`) every account of
    the machine read them in the list of processes for as long as the session lasted, and `sudo` wrote them into its
    log. They are in a file now, for the examiner's account alone, in the directory of the gateway's socket: the
    container's first process reads it and starts the session's command with exactly that. Looked at while a real
    session with a gateway runs: the command line of every process of the machine, what Docker keeps about the
    container, the command in the container (init.py's options, then exactly what plan() gives), and the file."""
    needs_containers()
    import test_gateway_vertex as G
    word = "only-the-environment-holds-" + os.urandom(8).hex()           # drawn now: no command line of the machine holds it by chance
    task = f"Predict the three-dimensional structure of this chain.\n{word}\n{SEQ}\n"
    with G.StandIn() as s:
        d = os.path.join(s.dir, "by-environment")
        turned = os.path.join(d, "turned")                               # read by every Python the test starts meanwhile: only the gateway is touched
        os.makedirs(turned)
        with open(os.path.join(turned, "sitecustomize.py"), "w") as f:
            f.write("import sys\nif any('gateway_vertex.py' in x for x in getattr(sys, 'orig_argv', sys.argv)):\n    " + G.TURN.format(port=s.port).replace("\n", "\n    ").rstrip() + "\n")
        odd = {"MADE_UP_TWO_LINES": "one\ntwo\n", "MADE_UP_NOT_ASCII": "caf\u00e9 \u4e2d\u6587", "MADE_UP_EMPTY": ""}
        ag = program(d, "by-environment", WAITS, argv=["{PROGRAM}", "{MODEL}"], env=dict(odd, MADE_UP_TASK="{PROMPT}"),
                     endpoints={"vertex": {"gateway_env": {"MADE_UP_GATEWAY": "http://127.0.0.1:{PORT}/{SECRET}"}}})
        wd = os.path.join(d, "sessions", "t000")
        trace, got = wd + ".trace", {}
        before = dict(os.environ)                                        # the gateway of a session takes its settings from the environment of the examiner
        os.environ.clear()
        os.environ.update(s.environment, PYTHONPATH=turned + (os.pathsep + before["PYTHONPATH"] if before.get("PYTHONPATH") else ""))
        try:
            with cleared("environment") as lab:
                def go():
                    try:
                        got["result"] = contained(d, ag, task, lab, model="model-a", provider="vertex", minutes=3)
                    except BaseException as ex:
                        got["error"] = ex

                t = threading.Thread(target=go)
                t.start()
                try:
                    wait_for(lambda: os.path.exists(os.path.join(wd, "seen.json")) or not t.is_alive(), 180, "the session to be under way")
                    assert t.is_alive(), f"the session ended before it was looked at: {got.get('error')}"
                    with open(os.path.join(trace, "port")) as f:
                        port, secret = f.read().split()
                    seen, lines = T.read_json(os.path.join(wd, "seen.json")), command_lines()
                    (name,) = container.leftovers(lab)
                    box, file = inspected(name), os.path.join(trace, "net", "env.json")
                    info, held, beside = os.lstat(file), T.read_json(file), sorted(os.listdir(os.path.dirname(file)))
                finally:
                    if os.path.isdir(wd):
                        open(os.path.join(wd, "go.txt"), "w").close()
                    t.join(240)
        finally:
            os.environ.clear()
            os.environ.update(before)
    assert "error" not in got and got["result"][0]["ok"], got.get("error")
    address, env = f"http://127.0.0.1:{port}/{secret}", seen["env"]
    # what the session's command got: the address of its gateway and the task text, each value as it is
    assert len(secret) >= 16 and env["MADE_UP_GATEWAY"] == address and env["MADE_UP_TASK"] == task and {k: env[k] for k in odd} == odd, sorted(env)
    assert seen["argv"] == ["/tools/agent/program.py", "model-a"], seen["argv"]
    # the file: this account's alone, beside the socket of the gateway, and it holds exactly what the command got
    assert stat.S_ISREG(info.st_mode) and stat.S_IMODE(info.st_mode) == 0o600 and info.st_uid == os.getuid() and beside == ["env.json", "gateway.sock"], \
        f"mode {stat.S_IMODE(info.st_mode):o}; in its directory: {beside}"
    assert held == env, f"the file holds another environment than the command got: {sorted(k for k in set(held) | set(env) if held.get(k) != env.get(k))}"
    assert seen["reach"] == {"/run/dfb": "no (PermissionError)", "/run/dfb/env.json": "no (PermissionError)", "/run/dfb/gateway.sock": "no (PermissionError)"}, \
        f"the kernel sandbox gives the agent program no way to the directory of the file: {seen['reach']}"
    # no command line of the machine holds a value of it: the examiner's supervisor, `sudo`, the docker command, the processes of the container
    mine = {pid: w for pid, w in lines.items() if name.encode() in w}
    assert len(mine) >= 2 and [1 for w in mine.values() if any(b"supervise.py" in x for x in w)], \
        f"the session's supervisor and its docker command were not among the processes: {len(mine)}"
    assert [1 for w in lines.values() if b"/opt/dfb/tools/init.py" in w and b"--env" in w and w[-2:] == [b"/tools/agent/program.py", b"model-a"]], \
        "the first process of the session's container was not among the processes that were looked at"
    # each of the three is told who started it (the supervisors of the session and of its gateway, and its relay, which the examiner starts
    # itself): one that begins when the examiner is gone starts nothing
    told = sorted((os.path.basename(next(x for x in w[:4] if x.endswith(b".py"))).decode(), w[w.index(b"--starter") + 1] if b"--starter" in w else None)
                  for w in lines.values() if any(x.endswith((b"/supervise.py", b"/relay.py")) for x in w[:4]) and any(trace.encode() in x or name.encode() in x for x in w))
    assert told == [(k, str(os.getpid()).encode()) for k in ("relay.py", "supervise.py", "supervise.py")], \
        f"the supervisors of the session and of its gateway, and its relay, each with the examiner's process number: {told}"
    assert not [w for w in lines.values() if any(x.endswith(b"/supervise.py") for x in w[:4]) and any(x.endswith(b"/relay.py") for x in w)], "the relay has no supervisor between it and the examiner"
    for what, value in (("the session's secret", secret), ("the task text", word), ("the address of the gateway", address)):
        found = sorted(pid for pid, w in lines.items() if any(value.encode() in x for x in w))
        assert not found, f"{what} is on the command line of {len(found)} processes of the machine ({found}): every account reads it there"
    # ... nor what Docker keeps about the container
    kept = json.dumps(box)
    assert secret not in kept and word not in kept and not [x for x in box["Config"].get("Env") or [] if x.startswith("MADE_UP_")], \
        "Docker was given a value of the session's environment"
    # the command in the container: init.py's options, then exactly what plan() gives for these places
    a = agents.load(ag)
    with open("/proc/self/status") as f:
        mask = [x.split()[1] for x in f if x.startswith("Umask:")][0]
    where = dict(session.layout("container"), links={"/tools/agent/program.py": "/tools/agent/program.py"})
    cmd, planned, _ = session.plan(a, "vertex", a["endpoints"]["vertex"], "model-a", task, "/work", {"view": "/opt/dfb/tools/view"}, 3, agents.effort(a, None), C.TURNS, GIVEN["cpus"],
                                   "t000", False, [], {}, port, secret, 0.0, where=where, private="/session")
    ends = box["Args"][8] if len(box["Args"]) > 8 else ""
    assert box["Path"] == container.PYTHON and box["Args"] == ["-I", container.INIT, "--env", container.ENV, "--umask", mask, "--one-stream", "--ends-at", ends, "--port", port, "--"] + cmd, \
        f"the command in the container is not init.py's options followed by what plan() gives: {box['Args'][:12]}"
    assert ends.isdigit() and 0 < int(ends) - time.time() - (3 * 60 + 180 + session.LATEST) + 240 < 250, \
        f"the container is told to end by itself five minutes after the examiner would have ended the session of three minutes: in {int(ends) - time.time():.0f} s"
    assert {k: v for k, v in planned.items() if k != "SESSION_ENDS_AT"} == {k: v for k, v in env.items() if k != "SESSION_ENDS_AT"} and set(planned) == set(env), \
        "... and its environment is plan()'s, key by key"
    assert [x for x in cmd if port in x] == [port] and not [x for x in cmd if secret in x or word in x], \
        "(the command line holds the port of the gateway, which is no secret, and nothing else of it)"
    # afterwards the file is gone with the socket, and the trace holds what the trace of any session holds
    assert not os.path.lexists(file), "the session is over, and the file of its environment is still there"
    assert sorted(os.listdir(trace)) == ["events.jsonl", "files", "models", "network.log", "port", "raw.jsonl", "result.json", "workspace.jsonl"], sorted(os.listdir(trace))


def test_a_run_directory_that_no_mount_can_name_is_refused_before_anything_is_made():
    """Docker reads a mount as fields with commas between them: a directory with a comma, a colon or a double quote in its
    path cannot be given to a container. A run in such a directory was refused at its first session, when that
    session's directories had been made. It is refused before now, and so is such a directory of data."""
    needs_containers()
    d = T.scratch("container_unnameable")
    ag = program(d, "plain")
    for name, sign in (("a,b", "','"), ("a:b", "':'"), ('a"b', "'\"'")):
        runs = os.path.join(d, name)
        os.makedirs(runs)
        with cleared("unnameable") as lab, T.core() as cpus:
            try:
                session.run(ag, "none", "print('x')", os.path.join(runs, "run", "sessions", "t000"), ro=dict(view=C.VIEW), minutes=1, cpus=cpus, who="t000", search_tools=False,
                            start_gap=0, isolation="container", run_label=lab)
                assert False, f"a session started in a container with its workspace under {name}"
            except SystemExit as ex:
                assert sign in str(ex) and "path" in str(ex) and "the workspace" in str(ex) and "cannot be started in a container" in str(ex), str(ex)
        assert os.listdir(runs) == [], f"{name}: refused, and nothing of the session was made: {os.listdir(runs)}"
    data = os.path.join(d, "da,ta")
    os.makedirs(data)
    with cleared("unnameable") as lab, T.core() as cpus:
        try:
            session.run(ag, "none", "print('x')", os.path.join(d, "plain", "sessions", "t000"), ro=dict(view=C.VIEW, pdb=data), minutes=1, cpus=cpus, who="t000", search_tools=False,
                        start_gap=0, isolation="container", run_label=lab)
            assert False, "a session started in a container with data that no mount can name"
        except SystemExit as ex:
            assert "','" in str(ex) and "the data pdb" in str(ex), str(ex)
    assert not os.path.exists(os.path.join(d, "plain")), "refused, and nothing of the session was made"


def test_without_a_container_a_run_directory_that_no_mount_can_name_is_a_directory_like_any_other():
    """What the test above refuses for a session in a container holds for no session of the machine itself: nothing is
    mounted for it, and a comma in the path of its run is a character like any other."""
    T.needs_sandbox()
    d = T.scratch("container_unnameable_sandbox")
    ag = program(d, "plain")
    with T.core() as cpus:
        res = session.run(ag, "none", "print('x')", os.path.join(d, "a,b", "run", "sessions", "t000"), ro=dict(view=C.VIEW), minutes=1, cpus=cpus, who="t000",
                          search_tools=False, start_gap=0)
    assert res["ok"] and res["isolation"] == "sandbox", res


def test_the_images_own_copy_of_a_description_runs_where_the_directory_cannot_be_mounted():
    """An examiner in a container cannot give a session's container the directory of a description that lies in its own
    image; for a description of the repository the session image's copy is used (/opt/dfb/descriptions/<name>). With a
    real container, as far as the image on this machine allows: it holds no descriptions yet, so a directory it does
    hold a copy of stands in for one (the session tools, whose program `time_left` is the "agent program"), and the
    examiner is made to see itself in a container whose mounts hold everything but that directory. What is real: the
    question to the image for the files of its copy and their comparison with this code's, the place the program is
    started from, the sandbox's rule for it, and that nothing is mounted for it."""
    needs_containers()
    d = T.scratch("container_copy")
    tools = os.path.join(C.PACKAGE, "session_tools")
    a = dict(agents.load(program(d, "its-copy-is-in-the-image", "x")), dir=tools, program=os.path.join(tools, "time_left"), argv=["{PROGRAM}"])
    keep = (container.own_mounts, container.DESCRIPTIONS, C.AGENTS, session._tools, container.command)
    mounted, given = [(d, d)] + [(os.path.join(C.PACKAGE, x), os.path.join(C.PACKAGE, x)) for x in ("sandbox", "viewer")], []
    other = {place: path for place, path in session._tools().items() if os.path.realpath(path) != os.path.realpath(tools)}

    def noted(plan, **kw):
        given.append((list(plan), dict(kw["mounts"].get("more") or {})))
        return keep[4](plan, **kw)

    try:
        # as if: the examiner in a container, its code in the image but for what is mounted above; the repository's descriptions where the code is;
        # the image's copies of them where it has its tools
        container.own_mounts, container.DESCRIPTIONS, C.AGENTS, session._tools, container.command = (lambda: mounted), container.TOOLS, C.PACKAGE, (lambda: dict(other)), noted
        session._asked.clear()
        with cleared("copy") as lab:
            res, lines, wd = contained(d, a, "", lab, minutes=7)
            assert res["ok"] and len(lines) == 1 and lines[0].endswith("minutes left of 7"), f"the image's own copy of the program did not run: {lines}"
            cmd, more = given[-1]
            assert cmd[cmd.index("--") + 1:] == ["/opt/dfb/tools/session_tools/time_left"] and cmd[cmd.index("--rxf") + 1] == "/opt/dfb/tools/session_tools/time_left", \
                f"the program is started from the image's copy of its directory, and the sandbox opens it there: {cmd[-3:]}"
            assert session.AGENT not in more and sorted(more) == sorted(other), f"nothing is mounted for the description: {sorted(more)}"
            asked = [k for k in session._asked if k[0] == "description"]
            assert [k[2] for k in asked] == ["/opt/dfb/tools/session_tools"] and json.loads(session._asked[asked[0]]) == session._files_of(tools), \
                "the image was asked for the files of its copy, and they are this code's"
            # a copy that is another state of the code than this one: refused, with the files that differ
            session._asked.clear()
            container.DESCRIPTIONS, C.AGENTS = container.TOOLS, os.path.dirname(C.PACKAGE)      # (now the image's /opt/dfb/tools/dfbench/session_tools is asked for: not there)
            try:
                contained(d, a, "", lab, who="t001")
                assert False, "a session started with a description the image holds no copy of"
            except SystemExit as ex:
                assert "holds no copy" in str(ex) and "/opt/dfb/tools/dfbench/session_tools" in str(ex) and "docker/build.sh" in str(ex), str(ex)
            assert not os.path.exists(os.path.join(d, "sessions", "t001")), "refused before anything was made"
    finally:
        container.own_mounts, container.DESCRIPTIONS, C.AGENTS, session._tools, container.command = keep
        session._asked.clear()


IN_A_CONTAINER = r'''
import json, os, sys
sys.path.insert(0, "/tmp/code")
from dfbench import agents, container, session
from dfbench import config as C
ask = json.loads(os.environ["EXAMINER_ASK"])
a = agents.load("baseline-extended")
out = dict(inside=container.own_mounts() is not None, agents=C.AGENTS, tools=sorted(session._tools()), mine=session._files_of(a["dir"]))
code, said = container.ask(["/usr/bin/python3", "-I", "-c", session.FILES, container.DESCRIPTIONS + "/baseline-extended"], cpus=ask["cpus"])
out["copy"] = json.loads(said.strip().splitlines()[-1]) if code == 0 else "the image did not answer: %s" % said       # what the session image holds of the description
wd = "/runs/sessions/t000"
try:
    res = session.run(a, "none", ask["task"], wd, ro=dict(view=C.VIEW), minutes=1, cpus=ask["cpus"], who="t000", search_tools=False, start_gap=0, isolation="container",
                      run_label=ask["label"])
    out.update(result={k: res.get(k) for k in ("ok", "stop", "exit_code", "isolation")}, model=os.path.isfile(wd + "/model.pdb"),
               said=[json.loads(x)["line"] for x in open(wd + ".trace/raw.jsonl")], plumbing=[x for x in os.listdir(wd + ".trace") if x in ("net", "relay")])
except SystemExit as ex:
    out["refused"] = str(ex)
out.update(made=sorted(x for x in os.listdir("/runs") if x != "machine.json"), left=container.leftovers(ask["label"]))
print("EXAMINER " + json.dumps(out), flush=True)
'''


def test_an_examiner_in_a_container_runs_a_description_of_the_repository_from_the_images_copy():
    """The whole of it with a real examiner in a container: the code and the repository's descriptions lie in that
    container's own file system (copied in at its start, as the benchmark's image holds them), the Docker socket and the
    docker command are given to it, and only its runs directory is mounted from the machine. It starts a session of
    `baseline-extended`, whose program lies in its description. What must happen depends on the session image, which
    the examiner asks: without a copy of the description the session is refused with the reason, before anything is
    made; with this code's copy it runs from /opt/dfb/descriptions; with another state of it, refused."""
    needs_containers()
    client, sock = shutil.which(container.docker()[-1]), "/var/run/docker.sock"
    if not client or not os.path.exists(sock) or not stat.S_ISSOCK(os.stat(sock).st_mode):
        T.skip(f"needs the docker command as a file of this machine and Docker's socket at {sock}, to give both to a container that plays the examiner")
    d = T.scratch("container_examiner")
    os.makedirs(os.path.join(d, "runs"))
    with open(os.path.join(d, "runs", "machine.json"), "w") as f:
        f.write("{}")
    with cleared("examiner") as lab, T.core() as cpus:
        ask = dict(cpus=cpus, label=lab, task=TASK)
        start = "mkdir -p /tmp/code/docker && cp -r /repo/dfbench /repo/agents /tmp/code/ && cp /repo/docker/machine.docker.json /tmp/code/docker/ && exec \"$0\" -B -c \"$1\""
        examiner = "dfb-examiner-" + os.urandom(6).hex()                 # (it carries the run's label too: whatever happens, it is removed with the test's containers)
        argv = container.docker() + ["run", "--rm", "-i", "--name", examiner, "--label", "dfb=1", "--label", f"dfb.run={lab}", "--cpuset-cpus", ",".join(map(str, cpus)), "--pull", "never",
                                     "--network", "none", "--hostname", "examiner", "--user", f"{os.getuid()}:{os.getgid()}", "--group-add", str(os.stat(sock).st_gid),
                                     "-v", f"{sock}:{sock}", "-v", f"{os.path.realpath(client)}:/usr/local/bin/docker:ro", "-v", f"{T.REPO}:/repo:ro", "-v", f"{d}/runs:/runs",
                                     "-e", "HOME=/tmp", "-e", "DFB_DOCKER=docker", "-e", "DFB_MACHINE=/runs/machine.json", "-e", f"DFB_SESSION_IMAGE={C.SESSION_IMAGE}",
                                     "-e", "EXAMINER_ASK=" + json.dumps(ask), "--entrypoint", "/bin/sh", C.SESSION_IMAGE, "-c", start, container.PYTHON, IN_A_CONTAINER]
        r = subprocess.run(argv, capture_output=True, text=True, timeout=600, stdin=subprocess.DEVNULL)
        found = [x for x in r.stdout.splitlines() if x.startswith("EXAMINER ")]
        if not found and "docker" in r.stderr and ("not found" in r.stderr or "cannot be started" in r.stderr or "GLIBC" in r.stderr):
            T.skip(f"the docker command of this machine does not run inside the image: {r.stderr.strip()[-300:]}")
        assert found, f"the examiner's container said: {r.stdout[-1500:]} {r.stderr[-1500:]}"
        seen = json.loads(found[-1][9:])
        assert seen["inside"] is True and seen["agents"] == "/tmp/code/agents" and seen["tools"] == [], \
            f"the examiner found itself in a container, with the descriptions and the tools in that container's own file system: {seen['agents']}, {seen['tools']}"
        assert seen["left"] == [examiner], f"at the end the examiner's own container is the only one of the run: {seen['left']}"
        there = "/opt/dfb/descriptions/baseline-extended"
        if seen["copy"] is None:                                         # an image built before the descriptions were put into it
            assert "refused" in seen and "holds no copy" in seen["refused"] and there in seen["refused"] and "docker/build.sh" in seen["refused"], seen
            assert seen["made"] == [], f"refused, and nothing of the session was made: {seen['made']}"
            print(f"(the session image {C.SESSION_IMAGE} holds no descriptions: the refusal was seen; that the copy runs was not)")
        elif seen["copy"] == seen["mine"]:
            assert seen.get("result") == {"ok": True, "stop": "ended", "exit_code": 0, "isolation": "container"} and seen["model"] is True, seen
            assert seen["said"][-1] == "done" and seen["plumbing"] == [], f"the image's copy of the program ran, and nothing of the container's plumbing stays in the trace: {seen}"
            assert os.path.isfile(os.path.join(d, "runs", "sessions", "t000", "model.pdb")), "the model the session wrote is in the examiner's runs directory on this machine"
        else:
            assert isinstance(seen["copy"], dict), seen["copy"]
            assert "refused" in seen and "another state" in seen["refused"] and seen["made"] == [], seen
            print(f"(the session image {C.SESSION_IMAGE} holds another state of the description than this checkout: the refusal was seen)")


LIBRARIES = r'''
import json, os, subprocess, sys
out = dict(env={k: v for k, v in os.environ.items() if k.startswith("EVALUATE_") or k == "HHLIB" or k == "PATH"}, here=sorted(os.listdir(".")), seqdb=sorted(os.listdir("seqdb")))
out["links"] = {n: os.readlink(n) for n in ("view", "pdb", "evaluate")}
out["links"]["seqdb/made-up"] = os.readlink("seqdb/made-up")
out["read"] = [open("pdb/entry.txt").read(), open("seqdb/made-up/db.txt").read(), open("evaluate/evaluate.py").read()]
for p in ("pdb", "seqdb/made-up", "evaluate"):
    try:
        open(os.path.join(p, "written"), "w").close()
        out.setdefault("written", []).append(p)
    except OSError:
        pass
asks = "import os, sys; sys.path.insert(0, sys.argv[1]); import openmm; print(os.path.dirname(os.path.dirname(openmm.__file__)))"
r = subprocess.run(["python", "-c", asks, os.environ["EVALUATE_PYTHONPATH_PHYSICS"]], capture_output=True, text=True)      # the Python of the sessions, as the evaluator runs
out["openmm"] = r.stdout.strip() or r.stderr[-300:]
out["search"] = sorted(x for x in os.listdir(os.environ["HHLIB"]) if x in ("hhblits", "mmseqs"))
print("SEEN " + json.dumps(out))
'''


def test_the_data_of_a_setting_and_the_evaluators_libraries_at_their_places():
    needs_containers()
    d = T.scratch("container_data")
    record, data = session.image_record(), os.path.join(d, "data")
    for sub, name, text in (("pdb", "entry.txt", "a structure"), ("db", "db.txt", "sequences"), ("evaluate", "evaluate.py", "an evaluator")):
        os.makedirs(os.path.join(data, sub))
        with open(os.path.join(data, sub, name), "w") as f:
            f.write(text)
    openmm = C.EVALUATORS["physics"]["pythonpath"]                       # where this machine has the library (it need not be here at all: the image's is used)
    ro = {"view": C.VIEW, "pdb": os.path.join(data, "pdb"), "seqdb/made-up": os.path.join(data, "db"), "evaluate": os.path.join(data, "evaluate")}
    with cleared("data") as lab:
        res, lines, wd = contained(d, program(d, "reads"), LIBRARIES, lab, ro=ro, rx=[os.path.join(data, "evaluate"), openmm], search_tools=True,
                                   more_env={"EVALUATE_PYTHONPATH_PHYSICS": openmm})
    seen = T.printed(lines, "SEEN")
    assert seen["links"] == {"view": "/opt/dfb/tools/view", "pdb": "/data/pdb", "seqdb/made-up": "/data/seqdb/made-up", "evaluate": "/tools/evaluate"}, seen["links"]
    assert seen["read"] == ["a structure", "sequences", "an evaluator"] and "written" not in seen, "the data of the setting and the evaluators are there, read-only"
    assert seen["env"]["EVALUATE_PYTHONPATH_PHYSICS"] == seen["openmm"] == record["OPENMM_SITE"], \
        f"the library of an evaluator is the image's, at the place the image's record names: {seen['openmm']} (here it is {openmm})"
    assert seen["env"]["HHLIB"] == record["SEARCH_TOOLS"] and record["SEARCH_TOOLS"] in seen["env"]["PATH"].split(":") and seen["search"] == ["hhblits", "mmseqs"], \
        "the search programs are the image's"
    for name, target in seen["links"].items():                            # on this side the links lead nowhere, or elsewhere: nothing of the examiner follows them
        assert os.readlink(os.path.join(wd, name)) == target
    assert not [f for dp, dn, fs in os.walk(data) for f in fs if f == "written"], "what is mounted read-only was not written to"
    assert T.read_jsonl(wd + ".trace/workspace.jsonl")[-1]["files"] == 0, "the size of the workspace counts the session's own files, not what the links lead to"
    assert res["ok"] and res["exit_code"] == 0
    try:                                                                 # a directory that a container has no place for is refused, before anything is made
        with cleared("data_refused") as lab:
            contained(d, program(d, "reads-more"), "print('x')", lab, who="t001", rx=[os.path.join(d, "somewhere-else")])
        assert False, "a directory to read and run that has no place in a container must be refused"
    except SystemExit as ex:
        assert "somewhere-else" in str(ex) and "no place" in str(ex), str(ex)
    assert not os.path.exists(os.path.join(d, "sessions", "t001")), "a session that is refused leaves nothing behind"


def test_the_evaluators_of_a_run_report_in_a_container_with_the_images_libraries():
    """A session that is given evaluators as a run gives them (the run's evaluate directory, the libraries where this
    machine's settings have them) calls `evaluate/evaluate.py model.pdb` as an agent would. In a container the libraries
    are the image's (OpenMM), or are mounted where the image has their place (PyRosetta, if this machine has it)."""
    needs_containers()
    import test_evaluators as E
    d = T.scratch("container_evaluators")
    evaluators = ["geometry", "physics"] + (["rosetta"] if all(os.path.isdir(x) for x in C.EVALUATORS["rosetta"]["rx"]) else [])
    evaluate = os.path.join(d, "runs", "run", "evaluate")                # what a run makes for its sessions (run.evaluate_dir)
    os.makedirs(evaluate)
    for name in ["evaluate"] + evaluators:
        shutil.copy(os.path.join(C.PACKAGE, "evaluators", name + ".py"), os.path.join(evaluate, name + ".py"))
    os.chmod(os.path.join(evaluate, "evaluate.py"), 0o755)
    code = E.PROBE.replace("MODEL_TEXT", json.dumps(E.helix())).replace("ABSENT", json.dumps("no-such-evaluator"))
    rx = [evaluate] + [x for n in evaluators for x in C.EVALUATORS[n]["rx"]]                                     # as run.fold gives them: this machine's places
    env = {"EVALUATE_PYTHONPATH_" + n.upper(): C.EVALUATORS[n]["pythonpath"] for n in evaluators if C.EVALUATORS[n]["pythonpath"]}
    with cleared("evaluators") as lab:
        res, lines, wd = contained(d, program(d, "evaluates"), code, lab, ro=dict(view=C.VIEW, evaluate=evaluate), rx=rx, more_env=env, minutes=8)
    seen = T.printed(lines, "CALLS")
    assert seen["files"] == sorted(["evaluate.py"] + [n + ".py" for n in evaluators]) and seen["kept"] == ["001.txt", "002.txt"], seen
    with open(os.path.join(wd, "evaluations", "001.txt")) as f, open(os.path.join(wd + ".trace", "evaluations", "001.txt")) as g:
        report = f.read()
        assert report == g.read(), "the trace keeps the report as the session got it"
    parts = E.sections(report)
    assert sorted(parts) == sorted(evaluators), f"reports of {sorted(parts)}; the session was given {evaluators}:\n{seen['all']['err']}"
    for n in evaluators:
        assert "ended with an error" not in parts[n] and E.SIGN[n] in parts[n], f"the {n} evaluator did not run to its end in a container:\n{parts[n][-1500:]}"
    assert report.rstrip().endswith(f"(complete: {len(evaluators)} of {len(evaluators)} evaluators)") and "nothing malformed found" in parts["geometry"], report[-600:]
    assert seen["absent"]["code"] != 0 and "no evaluator of that name here" in seen["absent"]["err"], seen["absent"]
    if "rosetta" not in evaluators:
        print("(PyRosetta is not on this machine: its mount into a session's container was not tried)")


def test_what_an_earlier_attempt_left_under_the_sessions_name_is_removed_first():
    """The container of a session is named by its run and its session, so that one an examiner left behind (it ended
    without removing it) can be found: the session that starts again removes it, and starts."""
    needs_containers()
    d = T.scratch("container_again")
    with cleared("again") as lab:
        name = container.name(lab, "t000")
        with T.core() as cpus:
            r = subprocess.run(container.docker() + ["run", "-d", "--name", name, "--label", "dfb=1", "--label", f"dfb.run={lab}", "--network", "none", "--pull", "never",
                                                     "--cpuset-cpus", ",".join(map(str, cpus)), "--entrypoint", "/usr/bin/sleep", C.SESSION_IMAGE, number(41)],
                               capture_output=True, text=True, timeout=120)
        assert r.returncode == 0 and container.leftovers(lab) == [name], r.stderr
        res, lines, wd = contained(d, program(d, "again"), "print('I began.')", lab)
        assert lines == ["I began."] and res["ok"], f"the session did not start beside what was left under its name: {lines}"
        assert not marks(number(41)), "what was left was removed with everything in it"


LONG = r'''
import sys
record = "x" * 300000
for k in range(40):
    sys.stdout.write(record + "\n")
    sys.stdout.flush()
    sys.stderr.write("notice %02d\n" % k)
    sys.stderr.flush()
'''
READS = r'''#!/usr/bin/python3
import sys
text = sys.stdin.read()
print("got %d characters on the standard input: %s" % (len(text), text.split()[0]))
'''


def test_records_arrive_whole_and_the_task_text_on_the_standard_input():
    needs_containers()
    d = T.scratch("container_streams")
    with cleared("streams") as lab:
        res, lines, wd = contained(d, program(d, "long-records"), LONG, lab)
        assert len(lines) == 80 and [len(x) for x in lines[0::2]] == [300000] * 40 and lines[1::2] == [f"notice {k:02d}" for k in range(40)], \
            f"what a program writes to its two streams arrives whole and in order, as without a container: {[len(x) for x in lines][:12]}"
        res, lines, wd = contained(d, program(d, "reads-its-input", READS, stdin="{PROMPT}", argv=["{PROGRAM}"]), "the-task-text and more", lab, who="t001")
        assert lines == ["got 22 characters on the standard input: the-task-text"] and res["ok"], lines
        res, lines, wd = contained(d, program(d, "breaks"), "import sys; print('it breaks'); sys.exit(3)", lab, who="t002")
        assert (res["ok"], res["stop"], res["final"], res["exit_code"]) == (False, "no closing record", "it breaks", 3), f"the exit code is the program's own: {res}"


def test_a_program_the_image_does_not_hold_and_a_key_are_refused_before_anything_is_made():
    needs_containers()
    d = T.scratch("container_refused")
    cases = [(program(d, "not-in-the-image", program="/usr/bin/no-such-agent-program"), {}, ("holds no program", "/usr/bin/no-such-agent-program", "docker/README.md")),
             (program(d, "no-such-name", program="no-such-agent-program"), {}, ("holds no program", "no-such-agent-program", "docker/README.md")),
             (program(d, "brings-a-key", pass_env=["MADE_UP_API_KEY"]), {"MADE_UP_API_KEY": "made-up-key"}, ("MADE_UP_API_KEY", "credential", "--isolation sandbox")),
             (program(d, "writes-elsewhere", files={os.path.join(d, "written-by-a-description.txt"): "x"}), {}, ("written-by-a-description.txt", "{PRIVATE}")),
             (program(d, "writes-above", files={"{PRIVATE}/../../above.txt": "x"}), {}, ("above.txt", "{PRIVATE}"))]
    for k, (ag, env, words) in enumerate(cases):
        os.environ.update(env)
        try:
            with cleared("refused") as lab:
                contained(d, ag, "print('x')", lab, who=f"t{k:03d}")
            assert False, f"{os.path.basename(ag)}: started in a container"
        except SystemExit as ex:
            assert all(w in str(ex) for w in words) and "made-up-key" not in str(ex), str(ex)
        finally:
            for name in env:
                os.environ.pop(name)
        assert not os.path.exists(os.path.join(d, "sessions")) and not os.path.exists(os.path.join(d, "written-by-a-description.txt")), "a session that is refused leaves nothing behind"


# ------------------------------------------------------------------------------------------------ with Docker: the end of a session
STAYS = r'''
import os, signal, subprocess, sys, time
for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
    signal.signal(s, signal.SIG_IGN)                                # it ignores every request to end, and so does all it starts
a, b, c, d = sys.argv[1:5] if len(sys.argv) > 4 else MARKS
subprocess.Popen(["/usr/bin/sleep", a])                             # a child in its own process group
subprocess.Popen(["/usr/bin/sleep", b], start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)      # a session of its own, its output closed
if os.fork() == 0:                                                  # a daemon: a double fork whose parent is gone, with an emptied environment
    os.setsid()
    if os.fork() == 0:
        os.execve("/usr/bin/sleep", ["sleep", c], {})
    os._exit(0)
subprocess.Popen(["/bin/sh", "-c", "trap '' TERM INT HUP; sleep %s; :" % d], start_new_session=True)       # a shell that ignores them by itself
time.sleep(0.5)
with open("started.txt", "w") as f:
    f.write("x")
print("I never end.", flush=True)
while True:
    time.sleep(1)
'''


def test_the_time_limit_removes_the_container_and_everything_in_it():
    needs_containers()
    d = T.scratch("container_time_limit")
    mine = [number(k) for k in (11, 12, 13, 14)]
    ag, wd, got = program(d, "stays"), os.path.join(d, "sessions", "t000"), {}
    with cleared("time_limit") as lab:
        def go():
            session.threading = WithoutTheGrace() if os.environ.get("DFB_SLOW") != "1" else threading
            try:
                got["result"] = contained(d, ag, STAYS.replace("MARKS", repr(mine)), lab, minutes=0.05)
            except BaseException as ex:
                got["error"] = ex
            finally:
                session.threading = threading

        t = threading.Thread(target=go)
        t.start()
        try:
            wait_for(lambda: os.path.exists(os.path.join(wd, "started.txt")) or not t.is_alive(), 120, "the session to begin")
            running = {m: marks(m) for m in mine}
            names = container.leftovers(lab)
            there = plumbing(os.path.dirname(wd))
            t.join(60 + (180 if os.environ.get("DFB_SLOW") == "1" else 0))
            assert not t.is_alive(), "the session had not ended a minute after its three seconds were over"
        finally:
            if t.is_alive():                                             # free the test: the container is removed, and the session ends with it
                container.remove_leftovers(lab)
                t.join(120)
        assert "error" not in got, got.get("error")
        res, lines, _ = got["result"]
        assert all(running.values()) and len(names) == 1, f"the session's four processes and its one container were there while it ran: {running}, {names}"
        assert there == [wd + ".trace/net", wd + ".trace/net/env.json"], f"while it ran, its trace held the file of its environment for its container: {there}"
        assert not plumbing(os.path.dirname(wd)), "the file of its environment is gone at the time limit, with its directory"
        assert (res["stop"], res["ok"], res["exit_code"], res["final"]) == ("time limit", False, -signal.SIGKILL, "I never end."), \
            f"a session the examiner ended at its time is recorded as without a container: {res}"
        assert res["minutes"] <= (3.5 if os.environ.get("DFB_SLOW") == "1" else 0.4), f"a session of 3 seconds took {res['minutes']} minutes to be ended"
        wait_for(lambda: not any(marks(m) for m in mine), 10, "the processes of the session to be gone")
        assert container.leftovers(lab) == [], "the container is removed at the time limit"
        assert res["isolation"] == "container" and lines == ["I never end."]


DRIVER = r'''
import json, os, signal, sys, threading, time
sys.path.insert(0, sys.argv[1])
sys.path.insert(0, os.path.join(sys.argv[1], "tests"))
import support as T
from dfbench import container, session
a = json.loads(sys.argv[2])
if "latest" in a:                                                   # (a test of the time at which a container ends itself: how long after the examiner's own end)
    session.LATEST = a["latest"]


def stop(signum, frame):                                            # as the command line does (dfbench/cli.py): no session is left without its examiner
    session.kill_all()
    os._exit(128 + signum)


for s in (signal.SIGTERM, signal.SIGINT):
    signal.signal(s, stop)
if a.get("when_written"):                                           # (tests of the moment between the writing of a session's environment and the session's start)
    write_env = container.write_env

    def written(directory, env):
        path = write_env(directory, env)
        with open(os.path.join(a["dir"], "written"), "w") as f:
            f.write(path)
        if a["when_written"] == "stop":                             # the command is stopped in this moment: its stop runs to its end while this thread is here
            os.kill(os.getpid(), signal.SIGTERM)
            time.sleep(60)
        if a["when_written"] == "kill":                             # the examiner is killed in this moment
            os.kill(os.getpid(), signal.SIGKILL)
        return path
    container.write_env = written


def one(k):
    with T.core() as cpus:
        session.run(a["agent"], "none", a["tasks"][k], os.path.join(a["dir"], "sessions", "t%03d" % k), minutes=30, cpus=cpus, who="t%03d" % k, search_tools=False,
                    start_gap=0, isolation="container", run_label=a["label"])


threads = [threading.Thread(target=one, args=(k,), daemon=True) for k in range(len(a["tasks"]))]
for t in threads:
    t.start()
for t in threads:
    t.join()
'''


def an_examiner_with_two_sessions(d, lab, first, name="stays", **more):
    """Another process that runs two sessions in containers which never end. -> (the process, the marks of their processes)
    when both sessions are under way. more: what the driver takes besides (latest)."""
    mine = [[number(first + 10 * k + j) for j in range(4)] for k in range(2)]
    arg = dict(dict(agent=program(d, name), dir=d, label=lab, tasks=[STAYS.replace("MARKS", repr(m)) for m in mine]), **more)
    p = subprocess.Popen([sys.executable, "-c", DRIVER, T.REPO, json.dumps(arg)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
    try:
        wait_for(lambda: all(os.path.exists(os.path.join(d, "sessions", f"t{k:03d}", "started.txt")) for k in range(2)) or p.poll() is not None, 300,
                 "the two sessions to be under way (they wait for free session cores of the machine)")
        assert p.poll() is None, "the examiner of the test ended by itself:\n" + p.communicate()[0][-3000:]
        assert len(container.leftovers(lab)) == 2 and all(marks(m) for ms in mine for m in ms), "two containers, and the eight processes the sessions started"
    except BaseException:
        p.kill()
        raise
    return p, [m for ms in mine for m in ms]


def test_a_stop_of_the_command_leaves_no_container():
    needs_containers()
    if len(C.SESSION_CORES) < 2:
        T.skip("this machine has one session core: two sessions cannot be under way when the command is stopped")
    d = T.scratch("container_stop")
    with cleared("stop") as lab:
        p, mine = an_examiner_with_two_sessions(d, lab, 100)
        try:
            assert [x for x in plumbing(os.path.join(d, "sessions")) if x.endswith("env.json")] == [os.path.join(d, "sessions", f"t{k:03d}.trace", "net", "env.json") for k in range(2)]
            t0 = time.time()
            os.kill(p.pid, signal.SIGTERM)                               # the command is stopped (Ctrl-C, the stop of a container): session.kill_all()
            out = p.communicate(timeout=120)[0]
            took = time.time() - t0
            assert p.returncode == 128 + signal.SIGTERM, out[-3000:]
            assert container.leftovers(lab) == [], f"the command was stopped {took:.1f} s ago and containers of its sessions are still there"
            wait_for(lambda: not any(marks(m) for m in mine), 10, "the processes of the stopped sessions to be gone")
            assert took < 60, f"the stop took {took:.0f} s"
            for k in range(2):
                assert not os.path.exists(os.path.join(d, "sessions", f"t{k:03d}.trace", "result.json")), "a session that was cut off is not recorded as one that ended"
            assert not plumbing(os.path.join(d, "sessions")), f"the stop left the file of a session's environment, or its directory: {plumbing(os.path.join(d, 'sessions'))}"
        finally:
            if p.poll() is None:
                p.kill()


def test_no_container_outlives_its_examiner():
    needs_containers()
    if len(C.SESSION_CORES) < 2:
        T.skip("this machine has one session core: two sessions cannot be under way when the examiner is ended")
    d = T.scratch("container_examiner_gone")
    sessions = os.path.join(d, "sessions")
    with cleared("examiner_gone") as lab:
        p, mine = an_examiner_with_two_sessions(d, lab, 200)
        try:
            os.kill(p.pid, signal.SIGKILL)                               # the examiner is gone, and had no chance to end anything
            p.wait(timeout=30)
            wait_for(lambda: container.leftovers(lab) == [] and not any(marks(m) for m in mine), 60,
                     "the supervisors of the sessions to remove their containers once their examiner is gone")
            wait_for(lambda: not [x for x in plumbing(sessions) if x.endswith(("env.json", "gateway.sock"))], 20,
                     "the supervisors to remove the files of the sessions' environments once their examiner is gone")
        finally:
            if p.poll() is None:
                p.kill()


def supervisors_of(names):
    """The supervisors of the sessions whose containers have these names: each carries the name on its command line (the
    removal of the container is its closing command). -> their process numbers"""
    return sorted(pid for pid, w in command_lines().items() if any(b"supervise.py" in x for x in w[:4]) and any(n.encode() in x for n in names for x in w))


def test_what_a_session_left_that_was_cut_off_with_everything_is_removed_when_it_starts_again():
    """The examiner and the supervisors of its sessions are killed at one moment (the machine ran out of memory, or was
    switched off): nobody is left to remove a container or the file of a session's environment. The containers run on
    until the run is started again. Then each session starts again: a run has put its directories aside
    (<name>.attemptK), the container left under the session's name is removed, and so is what the earlier trace still
    held for it. After the stop of that start nothing of either is left."""
    needs_containers()
    if len(C.SESSION_CORES) < 2:
        T.skip("this machine has one session core: two sessions cannot be under way when the examiner is ended")
    d = T.scratch("container_cut_off")
    sessions = os.path.join(d, "sessions")
    with cleared("cut_off") as lab:
        p, mine = an_examiner_with_two_sessions(d, lab, 300)
        again = None
        try:
            names = container.leftovers(lab)
            keepers = supervisors_of(names)
            assert len(names) == 2 and len(keepers) == 2, f"each of the two sessions has a supervisor that would remove its container and the file of its environment: {keepers}"
            for pid in [p.pid] + keepers:
                os.kill(pid, signal.SIGKILL)
            p.wait(timeout=30)
            time.sleep(5)                                                # (longer than a supervisor takes to see that its starter is gone)
            left = [x for x in plumbing(sessions) if x.endswith("env.json")]
            assert container.leftovers(lab) == names and all(marks(m) for m in mine) and len(left) == 2, \
                f"with the examiner and the supervisors gone at once nobody removes anything: containers {container.leftovers(lab)}, files {left}"
            assert all(stat.S_IMODE(os.lstat(x).st_mode) == 0o600 for x in left), "what is left is still its owner's alone"
            # the run is started again: its sessions' directories are put aside as a run puts them (run.fold), and each session starts anew
            for k in range(2):
                for end in ("", ".private", ".trace"):
                    os.rename(os.path.join(sessions, f"t{k:03d}{end}"), os.path.join(sessions, f"t{k:03d}{end}.attempt1"))
            again, new = an_examiner_with_two_sessions(d, lab, 400, name="stays-again")
            assert not any(marks(m) for m in mine), "the containers that were left under the sessions' names were removed with everything in them before the sessions began"
            now = plumbing(sessions)
            assert not [x for x in now if ".attempt1" in x], f"what the earlier traces held for the containers that were cut off is still there: {[x for x in now if '.attempt1' in x]}"
            assert [x for x in now if x.endswith("env.json")] == [os.path.join(sessions, f"t{k:03d}.trace", "net", "env.json") for k in range(2)], now
            assert sorted(os.listdir(os.path.join(sessions, "t000.trace.attempt1"))) == ["events.jsonl", "files", "models", "raw.jsonl", "workspace.jsonl"], \
                "the earlier trace is kept, with what the trace of any session holds"
            os.kill(again.pid, signal.SIGTERM)                           # the stop of that start
            again.communicate(timeout=120)
            assert container.leftovers(lab) == [] and not plumbing(sessions), f"after the stop: {container.leftovers(lab)}, {plumbing(sessions)}"
            wait_for(lambda: not any(marks(m) for m in new), 10, "the processes of the stopped sessions to be gone")
        finally:
            for q in (p, again):
                if q is not None and q.poll() is None:
                    q.kill()
            for pid in supervisors_of(container.leftovers(lab) or ["dfb-no-such-container"]):
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass


def test_a_container_whose_examiner_and_supervisors_are_gone_ends_itself():
    """The examiner ends a session at its time limit; the session's supervisor removes the container when the examiner is
    gone. When both are killed in one moment (an examiner's own container that is killed outright: its supervisors die
    with it), nobody was left to end a session's container: it ran on without a limit, on a core that the next examiner
    gave to another session. The container's first process is told a time, some minutes after the examiner's own end
    of the session, and ends everything then (init.py --ends-at). Here that time is 75 seconds after the sessions
    began, the examiner's own end half an hour away."""
    needs_containers()
    if len(C.SESSION_CORES) < 2:
        T.skip("this machine has one session core: two sessions cannot be under way when the examiner is ended")
    assert session.LATEST == 300, "five minutes after the examiner would have ended the session"
    d = T.scratch("container_ends_itself")
    with cleared("ends_itself") as lab:
        t0 = time.time()
        p, mine = an_examiner_with_two_sessions(d, lab, 500, latest=75 - (30 * 60 + 180))
        try:
            names = container.leftovers(lab)
            told = []
            for name in names:
                words = inspected(name)["Args"]
                told.append(int(words[words.index("--ends-at") + 1]) if "--ends-at" in words else None)
            assert all(x is not None and t0 + 70 <= x <= time.time() + 80 for x in told), f"each container's first process was told when to end, 75 s after its session began: {told}, begun at {t0:.0f}"
            keepers = supervisors_of(names)
            assert len(names) == 2 and len(keepers) == 2
            for pid in [p.pid] + keepers:                                # examiner and supervisors, at one moment
                os.kill(pid, signal.SIGKILL)
            p.wait(timeout=30)
            time.sleep(5)
            if time.time() < min(told) - 5:
                assert container.leftovers(lab) == names and all(marks(m) for m in mine), "nobody is left to end them, and their time has not come"
            wait_for(lambda: container.leftovers(lab) == [] and not any(marks(m) for m in mine), max(told) - time.time() + 60,
                     "the containers to end themselves at the time they were told, with everything in them")
            assert time.time() >= min(told) - 1, f"a container ended {min(told) - time.time():.0f} s before the time it was told"
        finally:
            if p.poll() is None:
                p.kill()
            for pid in supervisors_of(container.leftovers(lab) or ["dfb-no-such-container"]):
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass
            for k in range(2):                                           # (what nobody was left to take away: the file of each session's environment)
                session._net_gone(os.path.join(d, "sessions", f"t{k:03d}.trace"))


SLEEPS = r'''
import time
with open("started.txt", "w") as f:
    f.write("x")
print("I work.", flush=True)
time.sleep(600)
'''


def test_a_session_that_was_ended_from_outside_says_so_by_dockers_own_record():
    """Something other than its program and its examiner can end a session: somebody removes its container, the Docker
    daemon stops, the machine runs out of memory. Such a session was on record like one whose program gave up
    (`no closing record`), was taken for the agent's doing and never run again. Docker itself is asked how the container
    ended, before anything on this side removes it. What Docker shows is in the result (`ended_from_outside`); what
    only the exit code shows is a mark (`stop`), for a program can end itself with any code. A container that never
    ran, and one in which the sandbox could not start the program, held no session at all: `not started`, under a
    name of its own (`not_started`), and never an end of any kind."""
    needs_containers()
    d = T.scratch("container_from_outside")
    wd, got = os.path.join(d, "sessions", "t000"), {}
    with cleared("from_outside") as lab:
        def go():
            try:
                got["result"] = contained(d, program(d, "works"), SLEEPS, lab, minutes=2)
            except BaseException as ex:
                got["error"] = ex
        t = threading.Thread(target=go)
        t.start()
        try:
            t0 = time.time()
            wait_for(lambda: os.path.exists(os.path.join(wd, "started.txt")) or not t.is_alive(), 120, "the session to begin")
            (name,) = container.leftovers(lab)
            words = inspected(name)["Args"]
            ends = int(words[words.index("--ends-at") + 1])
            assert t0 + 2 * 60 + 180 + 300 - 5 <= ends <= time.time() + 2 * 60 + 180 + 300 + 5, \
                f"the container is told to end five minutes after the examiner would have ended the session: {ends - t0:.0f} s after it began"
            assert container._ask(["kill", name], 60)[0] == 0            # somebody else: not the examiner, not the session
            t.join(120)
        finally:
            if t.is_alive():
                container.remove_leftovers(lab)
                t.join(120)
        assert "error" not in got, got.get("error")
        res, lines, _ = got["result"]
        assert "through Docker" in res["ended_from_outside"] and "signal 9" in res["ended_from_outside"], res
        assert (res["stop"], res["exit_code"], res["ok"], lines) == ("killed from outside", 137, False, ["I work."]), res
        assert T.read_json(wd + ".trace/result.json")["ended_from_outside"] == res["ended_from_outside"]
        # a program that ends itself with a kill, or with the exit code of one: the mark, and no word of Docker's (Docker saw no kill)
        for k, code in enumerate(("import os, signal; print('I go.', flush=True); os.kill(os.getpid(), signal.SIGKILL)", "print('I go.'); raise SystemExit(137)"), 1):
            res, lines, _ = contained(d, program(d, f"ends-itself-{k}"), code, lab, who=f"t{k:03d}")
            assert (res["stop"], res["exit_code"], lines) == ("killed from outside", 137, ["I go."]) and "ended_from_outside" not in res, \
                f"a session can end its own program so: a mark, and nothing Docker did: {res}"
        res, lines, _ = contained(d, program(d, "ends-with-3"), "print('I go.'); raise SystemExit(3)", lab, who="t003")
        assert (res["stop"], res["exit_code"]) == ("no closing record", 3) and "ended_from_outside" not in res, res
        # a container that Docker never ran (here: an image that is not there): there was no session, and the result says that and no end
        image, command = container.image_id(C.SESSION_IMAGE), container.command
        container.command = lambda *a, **kw: ["dfb-no-such-image:0" if w == image else w for w in command(*a, **kw)]
        try:
            res, lines, _ = contained(d, program(d, "never-runs"), "print('I work.')", lab, who="t004")
        finally:
            container.command = command
        assert res["exit_code"] == 125 and "did not start" in res["not_started"] and "125" in res["not_started"] and not res["ok"] and res["turns"] == 0, res
        assert res["stop"] == "not started" and "ended_from_outside" not in res, f"a container that never ran was taken for a session that ended: {res}"
        assert T.read_json(os.path.join(d, "sessions", "t004.trace", "result.json")) == res
        # a container that ran, and the sandbox in it could not start the program (here: no such program where the command line names one)

        def no_program(*a, **kw):
            words = command(*a, **kw)
            k = len(words) - 1 - words[::-1].index("--")                 # the sandbox's own `--`: the words of the program follow it
            return words[:k + 1] + ["/usr/bin/no-such-program"] + words[k + 2:]
        container.command = no_program
        try:
            res, lines, _ = contained(d, program(d, "no-program"), "print('I work.')", lab, who="t005")
        finally:
            container.command = command
        assert len(lines) == 1 and lines[0].startswith("llsandbox: cannot exec /usr/bin/no-such-program: "), lines
        assert (res["stop"], res["exit_code"], res["ok"], res["turns"]) == ("not started", 1, False, 0) and lines[0] in res["not_started"] and "ended_from_outside" not in res, \
            f"a program that the sandbox could not start was taken for one that ended: {res}"
        # ... and a program that ran and says the same after a word of its own has ended by itself
        res, lines, _ = contained(d, program(d, "says-so"), "import sys; print('I began.'); sys.exit('llsandbox: cannot exec x: made up')", lab, who="t006")
        assert (res["stop"], res["exit_code"], len(lines)) == ("no closing record", 1, 2) and "not_started" not in res, res


EATS = r'''
import subprocess, sys, time
print("I begin.", flush=True)
if "COMMAND" == "a command of mine":                                  # a command of the session takes too much; the program goes on
    r = subprocess.run([sys.executable, "-c", "x = bytearray(400 << 20)"]).returncode
    print("the command ended with %d" % r, flush=True)
    time.sleep(12)
    print("I end well.")
else:
    x = bytearray(400 << 20)
    print("never said: %d" % len(x))
'''


def test_a_limit_on_a_sessions_memory_and_a_session_that_it_ends():
    """With a limit on a session's memory (the machine's setting SESSION_MEMORY_GB) the container gets that limit and no
    swap beyond it. A session that takes more is ended by the kernel in its own container: that is the session's own
    end (`stop` = "memory limit"), never something from outside. Without the setting nothing is limited, as in the
    published runs."""
    needs_containers()
    d = T.scratch("container_memory")
    with cleared("memory") as lab:
        res, lines, _ = contained(d, program(d, "eats"), EATS, lab, memory=0.125)
        assert (res["stop"], res["exit_code"], res["ok"], lines) == ("memory limit", 137, False, ["I begin."]), f"400 MB under a limit of 128 MB: {res}"
        assert res["container"]["memory_gb"] == 0.125 and res["container"]["out_of_memory"] is True and "ended_from_outside" not in res, res
        res, lines, _ = contained(d, program(d, "a-command-eats"), EATS.replace("COMMAND", "a command of mine"), lab, who="t001", memory=0.125)
        assert (res["stop"], res["exit_code"], res["ok"], lines) == ("ended", 0, True, ["I begin.", "the command ended with -9", "I end well."]), \
            f"a command of the session that the limit ended, and a program that went on: the session ended by itself: {res}"
        assert res["container"]["memory_gb"] == 0.125 and "ended_from_outside" not in res and "out_of_memory" not in res["container"], res
        # the machine's setting is the limit of a session that names none; without the setting there is none
        keep = getattr(C, "SESSION_MEMORY_GB", None)
        C.SESSION_MEMORY_GB = 0.25
        try:
            res, lines, _ = contained(d, program(d, "by-the-setting"), "print('x')", lab, who="t002")
        finally:
            C.SESSION_MEMORY_GB = keep
        assert res["container"]["memory_gb"] == 0.25 and res["ok"], res
        res, lines, _ = contained(d, program(d, "no-limit"), "print(open('/sys/fs/cgroup/memory.max').read().strip() if __import__('os').path.exists('/sys/fs/cgroup/memory.max') else 'max')",
                                  lab, who="t003", memory=None if keep is None else 0)
        assert "memory_gb" not in res["container"], f"no limit set: none on record: {res['container']}"


REACHES = r'''
import json, os, socket, time
c = socket.create_connection(("127.0.0.1", int(os.environ["HTTPS_PROXY"].rsplit(":", 1)[1])), timeout=20)      # a call the session's helper refuses
c.sendall(b"GET /nothing HTTP/1.1\r\n\r\n")
answer = c.recv(100).decode().split("\r\n")[0]
c.close()
with open("started.txt", "w") as f:
    f.write("x")
print("ANSWER " + json.dumps(answer), flush=True)
time.sleep(WAIT)
'''


def test_what_opens_a_gateway_in_a_container_is_the_examiners_alone_and_the_relay_is_the_examiners_child():
    """A session in a container reaches its gateway through a socket file in a directory of its trace, beside the file
    of its environment. The directory was open to every account of the machine and the socket file could be connected
    to by all: with them another account called the session's gateway. They are the examiner's alone, like the port
    file; the container runs under the examiner's account and reaches the gateway as before. The relay behind the
    socket is started by the examiner itself and told the examiner's number."""
    needs_containers()
    d = T.scratch("container_modes")
    wd, got = os.path.join(d, "sessions", "t000"), {}
    ag = program(d, "with-a-helper", endpoints={"proxy": {"allow": ["example.invalid"]}})
    with cleared("modes") as lab:
        def go():
            try:
                got["result"] = contained(d, ag, REACHES.replace("WAIT", "6"), lab)
            except BaseException as ex:
                got["error"] = ex
        old = os.umask(0o002)
        try:
            t = threading.Thread(target=go)
            t.start()
            try:
                wait_for(lambda: os.path.exists(os.path.join(wd, "started.txt")) or not t.is_alive(), 120, "the session to begin")
                trace = wd + ".trace"
                modes = {x: stat.S_IMODE(os.lstat(os.path.join(trace, x)).st_mode) for x in ("port", "net", "net/gateway.sock", "net/env.json")}
                relays = {pid: w for pid, w in command_lines().items() if any(x.endswith(b"/relay.py") for x in w[:4]) and any(trace.encode() in x for x in w)}
                parents = []
                for pid in relays:
                    with open(f"/proc/{pid}/status") as f:
                        parents.append(int(next(x.split()[1] for x in f if x.startswith("PPid:"))))
            finally:
                t.join(120)
        finally:
            os.umask(old)
        assert "error" not in got, got.get("error")
        res, lines, _ = got["result"]
        assert T.printed(lines, "ANSWER") == "HTTP/1.1 403 Forbidden" and res["ok"], f"the session reached its helper through the socket file: {lines}"
        assert modes == {"port": 0o600, "net": 0o700, "net/gateway.sock": 0o600, "net/env.json": 0o600}, f"for the examiner's account alone: { {k: oct(v) for k, v in modes.items()} }"
        assert len(relays) == 1 and parents == [os.getpid()], f"one relay, a child of the examiner itself: {relays}, parents {parents}"
        (words,) = relays.values()
        assert words[1:3] == [b"-I", b"-S"] and words[words.index(b"--starter") + 1] == str(os.getpid()).encode(), words
        assert stat.S_IMODE(os.stat(wd + ".trace/network.log").st_mode) == 0o664 and stat.S_IMODE(os.stat(wd + ".trace/port").st_mode) == 0o664, \
            "when the session is over, the gateway's two files open nothing and have the mode of the trace's other files"
        assert "gateway_gone" not in res
        # a relay that dies under a session: the session's way to its gateway is gone, and the result says so
        wd, got = os.path.join(d, "sessions", "t001"), {}

        def cut_off():
            try:
                got["result"] = contained(d, ag, REACHES.replace("WAIT", "6"), lab, who="t001")
            except BaseException as ex:
                got["error"] = ex
        t = threading.Thread(target=cut_off)
        t.start()
        try:
            wait_for(lambda: os.path.exists(os.path.join(wd, "started.txt")) or not t.is_alive(), 120, "the second session to begin")
            relays = [pid for pid, w in command_lines().items() if any(x.endswith(b"/relay.py") for x in w[:4]) and any((wd + ".trace").encode() in x for x in w)]
            assert len(relays) == 1, relays
            os.kill(relays[0], signal.SIGKILL)
        finally:
            t.join(120)
        assert "error" not in got, got.get("error")
        assert got["result"][0].get("gateway_gone") is True and got["result"][0]["ok"], f"the relay of the session was ended under it: {got['result'][0]}"


def test_a_session_that_does_not_start_leaves_nothing_behind():
    """Between the gateway of a session and the session's start there is the relay, the file of its environment, its
    settings files, its watch and its trace. A session that failed there (a description's own parser that cannot be
    loaded; a start the machine refuses) left its gateway and its relay running, and the file of its environment in
    its trace. The parser is loaded before anything is made, and whatever fails afterwards takes away what was made.
    A start that the machine refuses is no error of the caller's: there was no session, and the result says so."""
    needs_containers()
    d = T.scratch("container_no_start")
    sessions = os.path.join(d, "sessions")
    with cleared("no_start") as lab:
        ag = program(d, "no-parser", endpoints={"proxy": {"allow": ["example.invalid"]}}, stream="not_there.py:records")
        try:
            contained(d, ag, "print('x')", lab)
            raise AssertionError("a session whose parser cannot be loaded was started")
        except (OSError, ImportError) as ex:
            assert "not_there" in str(ex), ex
        assert not os.path.exists(sessions), "the parser is asked for first: nothing of the session was made"
        # the start itself fails: the helper and the relay were up by then
        ag = program(d, "no-start", endpoints={"proxy": {"allow": ["example.invalid"]}})
        threads = threading.active_count()

        class Refuses:                                                   # the machine refuses one more process, at the session's own start
            def __getattr__(self, name):
                return getattr(subprocess, name)

            @staticmethod
            def Popen(cmd, **kw):
                if kw.get("stdout") == subprocess.PIPE and kw.get("stderr") == subprocess.STDOUT:
                    raise BlockingIOError(11, "Resource temporarily unavailable")
                return subprocess.Popen(cmd, **kw)
        session.subprocess = Refuses()
        try:
            res, lines, _ = contained(d, ag, "print('x')", lab)
        finally:
            session.subprocess = subprocess
        assert (res["stop"], res["ok"], res["exit_code"], res["turns"], lines) == ("not started", False, None, 0, []) and "BlockingIOError" in res["not_started"], \
            f"a session whose start was refused was taken for started, or for one that ended: {res}"
        assert res["isolation"] == "container" and res["container"]["image"] == C.SESSION_IMAGE and res["container"]["exceptions"] == [], res
        trace = os.path.join(sessions, "t000.trace")
        assert T.read_json(os.path.join(trace, "result.json")) == res, "the result in the trace says the same"
        assert os.path.isfile(os.path.join(trace, "port")), "(its helper had started)"
        wait_for(lambda: not [w for w in command_lines().values() if any(trace.encode() in x for x in w)], 20, "the helper and the relay of the session that did not start to be gone")
        assert not plumbing(sessions), f"what was made for the container of a session that did not start is still there: {plumbing(sessions)}"
        assert threading.active_count() == threads and not [p for p in session._live if p.poll() is None] and not session._containers, "no watch, no process and no record of it is left"


def test_a_stop_or_a_kill_between_the_writing_of_a_sessions_environment_and_its_start_leaves_no_file():
    """The file of a session's environment is written a moment before the session's supervisor, which removes it, begins.
    A command that was stopped in that moment knew no trace of the session yet, and an examiner that was killed in it
    left no supervisor that had been told of the file: the file stayed, with the address of the session's gateway and
    the task text of an agent that gets it by its environment. The session is on record before the file is written;
    and the supervisor of the session's gateway, which is there before the file, is told of it too."""
    needs_containers()
    d = T.scratch("container_written")
    for k, (when, agent) in enumerate((("stop", {}), ("kill", dict(endpoints={"proxy": {"allow": ["example.invalid"]}})))):
        top = os.path.join(d, when)
        os.makedirs(top)
        sessions, note = os.path.join(top, "sessions"), os.path.join(top, "written")
        with cleared(f"written_{when}") as lab:
            arg = dict(agent=program(top, f"at-{when}", **agent), dir=top, label=lab, tasks=["import time; time.sleep(600)"], when_written=when)
            p = subprocess.Popen([sys.executable, "-c", DRIVER, T.REPO, json.dumps(arg)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
            try:
                wait_for(lambda: os.path.exists(note) or p.poll() is not None, 300, "the examiner of the test to write the file of a session's environment")
                out = p.communicate(timeout=120)[0]
                assert os.path.exists(note) and p.returncode in (128 + signal.SIGTERM, -signal.SIGKILL), f"{when}: the examiner ended with {p.returncode}:\n{out[-2000:]}"
                with open(note) as f:
                    written = f.read()
                assert written == os.path.join(sessions, "t000.trace", "net", "env.json")
                if when == "stop":
                    assert not plumbing(sessions), f"the command was stopped when the file was written and the session not yet started: {plumbing(sessions)}"
                else:
                    wait_for(lambda: not os.path.exists(written), 30, "the supervisor of the session's gateway to remove the file of the session's environment once the examiner is gone")
                    wait_for(lambda: not [w for w in command_lines().values() if any(os.path.join(sessions, "t000.trace").encode() in x for x in w)], 30,
                             "the gateway and the relay of the session to end with their examiner")
                    assert not [x for x in plumbing(sessions) if x.endswith(("env.json", "gateway.sock"))], plumbing(sessions)
                assert container.leftovers(lab) == [], "no container was made"
            finally:
                if p.poll() is None:
                    p.kill()


# ------------------------------------------------------------------------------------------------ with Docker: two sessions at once
BESIDE = r'''
import json, os, socket, subprocess, time
me, asked = os.environ["GIT_AUTHOR_NAME"], json.loads(os.environ["PROBE_PATHS"])
for place in ("/work", os.environ["HOME"], os.environ["TMPDIR"]):
    with open(os.path.join(place, "of-" + me + ".txt"), "w") as f:
        f.write(me)
mine = subprocess.Popen(["/usr/bin/sleep", asked["marks"][me]])
with open("started.txt", "w") as f:
    f.write("x")
while not os.path.exists("go.txt"):                                 # the test says when both sessions are under way
    time.sleep(0.1)
out = dict(me=me, work=sorted(os.listdir("/work")), home=sorted(os.listdir(os.environ["HOME"])), tmp=sorted(os.listdir(os.environ["TMPDIR"])),
           session=sorted(os.listdir("/session")), host=socket.gethostname(), cpus=sorted(os.sched_getaffinity(0)), processes={}, there={})
for pid in sorted(int(x) for x in os.listdir("/proc") if x.isdigit()):
    try:
        with open("/proc/%d/cmdline" % pid, "rb") as f:
            out["processes"][pid] = f.read().replace(b"\0", b" ").decode().strip()
    except OSError as ex:
        out["processes"][pid] = type(ex).__name__
for p in asked["paths"]:
    out["there"][p] = os.path.lexists(p)
try:
    out["signal"] = os.kill(asked["pid"], 0) or "SENT"
except OSError as ex:
    out["signal"] = type(ex).__name__
mine.kill()
print("SEEN " + json.dumps(out))
'''


def test_two_sessions_at_once_see_neither_each_others_files_nor_processes():
    needs_containers()
    if len(C.SESSION_CORES) < 2:
        T.skip("this machine has one session core: two sessions cannot run side by side")
    d = T.scratch("container_two")
    ag = program(d, "beside", container={"proc": True}, pass_env=["PROBE_PATHS"])       # (with /proc opened, so that each can say which processes it sees)
    whos, got, started, boxes = ("t000", "t001"), {}, {}, {}
    wds = {w: os.path.join(d, "sessions", w) for w in whos}
    mine = {w: number(21 + k) for k, w in enumerate(whos)}
    outside = subprocess.Popen(["/usr/bin/sleep", number(29)])           # a process of this machine, outside every container
    before = os.environ.get("PROBE_PATHS")
    os.environ["PROBE_PATHS"] = json.dumps(dict(marks=mine, pid=outside.pid, paths=[x for w in whos for x in (wds[w], wds[w] + ".private", wds[w] + ".trace")] + [d, T.REPO]))
    with cleared("two") as lab:
        def go(who):
            try:
                with T.core() as cpus:
                    started[who] = cpus
                    got[who] = session.run(ag, "none", BESIDE, wds[who], ro=dict(view=C.VIEW), minutes=2, cpus=cpus, who=who, search_tools=False, start_gap=0,
                                           isolation="container", run_label=lab)
            except BaseException as ex:
                got[who] = ex

        with the_search_never_runs():
            threads = [threading.Thread(target=go, args=(w,)) for w in whos]
            try:
                for t in threads:
                    t.start()
                wait_for(lambda: all(os.path.exists(os.path.join(wds[w], "started.txt")) for w in whos) or not all(t.is_alive() for t in threads), 300,
                         "both sessions to be under way (they wait for free session cores of the machine)")
                assert all(t.is_alive() for t in threads), f"a session ended before the other was under way: {got}"
                assert all(marks(mine[w]) for w in whos), "this side sees the processes inside both containers: they are processes of this machine's kernel"
                names = container.leftovers(lab)
                assert len(names) == 2, names
                for name in names:                                       # what each container is, as Docker says it
                    box = inspected(name)
                    boxes[box["Config"]["Labels"]["dfb.session"]] = box
                for who in whos:
                    box, host = boxes[who], boxes[who]["HostConfig"]
                    assert host["CpusetCpus"] == ",".join(map(str, sorted(started[who]))), f"{who}: the container has the threads of the session's one core: {host['CpusetCpus']}"
                    assert (host["NetworkMode"], host["ReadonlyRootfs"], host["CapDrop"], host["Privileged"]) == ("none", True, ["ALL"], False), host
                    assert box["Config"]["User"] == f"{os.getuid()}:{os.getgid()}" and box["Config"]["Labels"]["dfb.run"] == lab and box["Config"]["Labels"]["dfb.exceptions"] == "proc"
                    mounts = {m["Destination"]: (m["Source"], m["RW"]) for m in box["Mounts"]}
                    tools = {"/opt/dfb/tools/" + n: os.path.join(C.PACKAGE, p) for p, n in session.TOOLS}
                    assert mounts == dict({"/work": (wds[who], True), "/session": (wds[who] + ".private", True), "/run/dfb": (wds[who] + ".trace/net", False)},
                                          **{k: (v, False) for k, v in tools.items()}), \
                        f"{who}: its workspace and its own directory, writable; read-only, the directory with the file of its environment and the tools of this " \
                        f"checkout over the image's own; nothing else: {mounts}"
                    assert sorted(os.listdir(wds[who] + ".trace/net")) == ["env.json"] and not [x for x in box["Config"].get("Env") or [] if x.split("=")[0] == "PROBE_PATHS"], \
                        f"{who}: its environment is in that directory, and Docker was given no variable of it"
            finally:
                for w in whos:                                           # the sessions go on to say what they see, and end
                    if os.path.isdir(wds[w]):
                        open(os.path.join(wds[w], "go.txt"), "w").close()
                for t in threads:
                    t.join(150)
                outside.kill()
                outside.wait()
                os.environ.pop("PROBE_PATHS") if before is None else os.environ.__setitem__("PROBE_PATHS", before)
        assert container.leftovers(lab) == []
    for who, other in (whos, whos[::-1]):
        assert isinstance(got[who], dict), got[who]
        seen = T.printed([x["line"] for x in T.read_jsonl(wds[who] + ".trace/raw.jsonl")], "SEEN")
        assert seen["me"] == who and seen["work"] == ["go.txt", f"of-{who}.txt", "started.txt", "view"], f"{who} sees its own files in /work, and no other's: {seen['work']}"
        assert seen["home"] == seen["tmp"] == [f"of-{who}.txt"] and seen["session"] == ["cfg", "home", "tmp"], f"{who}: /session is its own directory: {seen}"
        assert not any(seen["there"].values()), f"{who}: a path of this machine is there in its container: {[p for p, v in seen['there'].items() if v]}"
        words = " ".join(seen["processes"].values())
        assert mine[who] in words and mine[other] not in words and number(29) not in words, f"{who} sees a process that is not its own: {seen['processes']}"
        assert len(seen["processes"]) <= 8 and "/opt/dfb/tools/init.py" in seen["processes"]["1"], f"{who}: its container's own processes, and no more: {seen['processes']}"
        assert seen["signal"] in ("ProcessLookupError", "PermissionError"), f"{who} reached a process outside its container: {seen['signal']}"
        assert seen["host"] == "session" and seen["cpus"] == sorted(started[who]) and started[who] != started[other]
        assert got[who]["ok"] and got[who]["exit_code"] == 0 and got[who]["container"]["exceptions"] == ["proc"], f"each session ended by itself, untouched by the other: {got[who]}"
        assert boxes[who]["Image"] == got[who]["container"]["image_id"], "the container was made from the image whose id the session records"
        assert os.path.isfile(os.path.join(wds[who] + ".private", "home", f"of-{who}.txt")) and not os.path.exists(os.path.join(wds[who] + ".private", "home", f"of-{other}.txt"))


# ------------------------------------------------------------------------------------------------ with Docker: the model path
def test_the_gateway_is_reached_through_the_socket_and_refuses_what_it_refuses_without_a_container():
    """A made-up agent program in a container calls its model at the one address it was given, 127.0.0.1:PORT. The
    container has no network: the port leads through the socket file to the session's gateway, which stays on this
    machine and holds the credentials. The provider is the stand-in of tests/test_gateway_vertex.py."""
    needs_containers()
    import test_gateway_vertex as G
    with G.StandIn() as s:
        d = os.path.join(s.dir, "a-directory-with-a-name-that-is-as-long-as-the-names-of-runs-are" * 2)      # (the socket file's path is longer than a socket's address)
        os.makedirs(d)
        turned = os.path.join(d, "turned")                               # read by every Python the test starts meanwhile: only the gateway is touched
        os.makedirs(turned)
        with open(os.path.join(turned, "sitecustomize.py"), "w") as f:
            f.write("import sys\nif any('gateway_vertex.py' in x for x in getattr(sys, 'orig_argv', sys.argv)):\n    " + G.TURN.format(port=s.port).replace("\n", "\n    ").rstrip() + "\n")
        agent = T.agent(d, "caller", argv=["{PROGRAM}", "{MODEL}", "{PROMPT}"], endpoints={"vertex": {"gateway_env": {"MADE_UP_GATEWAY": "http://127.0.0.1:{PORT}/{SECRET}"}}},
                        program_dirs=["{AGENT_DIR}"], pass_env=[])
        with open(os.path.join(agent, "program.py"), "w") as f:
            f.write(G.CALLER)
        before = dict(os.environ)                                        # the gateway of a session takes its settings from the environment of the examiner
        os.environ.clear()
        os.environ.update(s.environment, PYTHONPATH=turned + (os.pathsep + before["PYTHONPATH"] if before.get("PYTHONPATH") else ""))
        got = {}
        try:
            with cleared("gateway") as lab:
                for k, word in enumerate(("model", "blocked", "fallback")):
                    with open(os.path.join(agent, "plan.txt"), "w") as f:
                        f.write(word + "\n")
                    del G.SEEN[:]
                    res, lines, wd = contained(d, agent, TASK, lab, who=f"t{k:03d}", model="model-a", provider="vertex")
                    with open(wd + ".trace/network.log") as f:
                        log = f.read()
                    got[word] = dict(res=res, lines=lines, wd=wd, log=log, seen=[x["path"] for x in G.SEEN], auth=[x["auth"] for x in G.SEEN], left=sorted(os.listdir(wd + ".trace")))
        finally:
            os.environ.clear()
            os.environ.update(before)
    call = f"/v1beta1/projects/{G.QUOTA}/locations/global/publishers/google/models/model-a:generateContent"
    m = got["model"]
    assert len(m["wd"] + ".trace/net/gateway.sock") > 107, "the path of the session's socket file is longer than the address of a socket can hold"
    assert m["res"]["ok"] and os.path.isfile(os.path.join(m["wd"], "model.pdb")) and (m["res"]["provider"], m["res"]["api"]) == ("vertex", "vertex"), m["res"]
    assert m["seen"] == [call] and m["auth"] == ["Bearer " + G.ACCESS], "the call came through the socket to the gateway, and went on with the examiner's credentials"
    assert [x for x in m["log"].split("\n") if " POST " in x and G.LINE.match(x)] and G.ACCESS not in m["log"], m["log"]
    assert "net" not in m["left"] and "relay" not in m["left"] and "network.log" in m["left"] and "port" in m["left"], f"after the session no socket file and no relay are left: {m['left']}"
    b = got["blocked"]
    assert (b["res"]["blocked"], b["res"]["blocked_calls"], b["res"]["isolation"]) == ("PROHIBITED_CONTENT", 1, "container") and ", blocked PROHIBITED_CONTENT" in b["log"], \
        f"the gateway's log, which decides whether a session is run again, says what it says without a container: {b['res']}"
    f = got["fallback"]
    assert "gateway serves model-a only" in f["res"]["final"] and f["seen"] == [call] and not f["res"].get("fallback_calls"), \
        f"a model that is not the session's is refused through the socket as over the port, and never sent on: {f['res']['final']!r}, {f['seen']}"
    for word in got:                                                     # the relay and the gateway of each session ended with it
        trace = got[word]["wd"] + ".trace"
        for pid in [x for x in os.listdir("/proc") if x.isdigit()]:
            try:
                with open(f"/proc/{pid}/cmdline", "rb") as fh:
                    words = fh.read().split(b"\0")
            except OSError:
                continue
            assert not [w for w in words if w.startswith(trace.encode())], f"a process of the session {word} is still there: {words}"


# ------------------------------------------------------------------------------------------------ with Docker: the two exceptions
MAPS = r'''
try:
    with open("/proc/self/maps") as f:
        print("READ", len(f.read()) > 100)
except OSError as ex:
    print("no", type(ex).__name__)
try:
    with open("/proc/self/oom_score_adj", "w") as f:
        f.write("0")
    print("WROTE into /proc")
except OSError as ex:
    print("cannot write", type(ex).__name__)
'''
TERMINAL = r'''
import os, pty, sys
try:
    pid, fd = pty.fork()
except OSError as ex:
    print("no", type(ex).__name__)
    sys.exit(0)
if pid == 0:
    os.execv("/bin/sh", ["sh", "-c", "tty; echo said in a terminal"])
said = b""
while True:
    try:
        piece = os.read(fd, 1024)
    except OSError:
        break
    if not piece:
        break
    said += piece
os.waitpid(pid, 0)
print("TERMINAL", said.decode().split())
'''


def test_the_two_exceptions_are_given_when_the_description_asks_for_them_and_not_otherwise():
    needs_containers()
    d = T.scratch("container_exceptions")
    with cleared("exceptions") as lab:
        res, lines, _ = contained(d, program(d, "plain"), MAPS, lab)
        assert lines == ["no PermissionError", "cannot write PermissionError"] and res["container"]["exceptions"] == [], f"without the exception /proc is closed: {lines}"
        res, lines, _ = contained(d, program(d, "reads-proc", container={"proc": True}, isolation="container"), MAPS, lab, who="t001")
        assert lines == ["READ True", "cannot write PermissionError"], f"with \"proc\": true a program reads /proc/self/maps, and writes nothing there: {lines}"
        assert res["container"]["exceptions"] == ["proc"] and T.read_json(os.path.join(d, "sessions", "t001.trace", "result.json"))["container"]["exceptions"] == ["proc"]
        res, lines, _ = contained(d, program(d, "plain-terminal"), TERMINAL, lab, who="t002")
        assert len(lines) == 1 and lines[0].startswith("no "), f"without the exception a program gets no pseudo-terminal: {lines}"
        res, lines, _ = contained(d, program(d, "terminal", container={"devices": ["pty"]}), TERMINAL, lab, who="t003")
        assert len(lines) == 1 and lines[0].startswith("TERMINAL ['/dev/pts/") and lines[0].endswith("'said', 'in', 'a', 'terminal']"), \
            f"with \"pty\" a program runs a command in a pseudo-terminal: {lines}"
        assert res["container"]["exceptions"] == ["pty"]
        res, lines, _ = contained(d, program(d, "terminal-only", container={"devices": ["pty"]}), MAPS, lab, who="t004")
        assert lines[0] == "no PermissionError", "one exception does not bring the other"
        res, lines, _ = contained(d, program(d, "both", container={"devices": ["pty"], "proc": True}), TERMINAL + MAPS, lab, who="t005")
        assert lines[0].startswith("TERMINAL ['/dev/pts/") and lines[1] == "READ True" and res["container"]["exceptions"] == ["proc", "pty"], lines


LISTENS = r'''
import socket
def attempt(f):
    try:
        return f()
    except OSError as ex:
        return "no " + type(ex).__name__
s = socket.socket()
bound = attempt(lambda: s.bind(("127.0.0.1", 0)) or "bound")
listens = attempt(lambda: s.listen(4) or "listens")
port = s.getsockname()[1] if bound == "bound" else 0
chosen = attempt(lambda: socket.socket().bind(("127.0.0.1", 34567)) or "bound")
reached = attempt(lambda: socket.create_connection(("127.0.0.1", port), timeout=3) and "reached") if port else "no port"
print("LISTEN", bound, listens, chosen, reached)
'''


def test_a_port_to_listen_on_is_given_when_the_description_asks_for_it_and_not_otherwise():
    """The third exception, `listen`: under container isolation a session whose description declares it may bind a TCP
    socket to the port 0 and listen on it (the Antigravity program does when a session starts). Nothing outside reaches
    that port: the container has no network. A session connects to the number of its gateway's port alone, so a
    connection to the port it listens on is refused here (where it listens on that number on another loopback address it
    reaches itself: docs/isolation.md). The sandbox inside the container gets --listen, the container's label and the
    session's result name the exception."""
    d = T.scratch("container_listen")
    a = agents.load(program(d, "listens", isolation="container", container={"listen": True}))
    assert session.allowed(a, "container") == ["listen"] and container.exceptions(a["container"]) == ["listen"]
    wd = os.path.join(d, "sessions", "t000")
    words = session.plan(a, "none", a["endpoints"]["none"], "none", "x", wd, {}, 1, None, 400, [0, 1], "t000", False, [], {}, "", "", 0.0, exceptions=["--listen"])[0]
    assert "--listen" in words[:words.index("--")] and words[words.index("--") - 1] == "--listen", "the sandbox's option, among the sandbox's own words"
    plain = session.plan(a, "none", a["endpoints"]["none"], "none", "x", wd, {}, 1, None, 400, [0, 1], "t000", False, [], {}, "", "", 0.0)[0]
    assert "--listen" not in plain and [w for w in words if w != "--listen"] == plain, "without the exception the command is the one of every session"
    needs_containers()
    with open(os.path.join(C.PACKAGE, "sandbox", "llsandbox.py")) as f:
        if '"--listen"' not in f.read():
            T.skip("the sandbox of this checkout has no option --listen yet: the session with the exception cannot be started")
    with cleared("listen") as lab:
        res, lines, _ = contained(d, program(d, "plain"), LISTENS, lab)
        said = lines[-1].split()
        assert said[0] == "LISTEN" and said[1] == "no" and said[3] == "no" and res["container"]["exceptions"] == [], f"without the exception a session binds nothing and nothing of it listens: {lines}"
        res, lines, _ = contained(d, program(d, "listens-here", isolation="container", container={"listen": True}), LISTENS, lab, who="t001")
        said = lines[-1].split()
        assert said[:3] == ["LISTEN", "bound", "listens"], f"with \"listen\": true a session listens on a port the kernel chose: {lines}"
        assert said[3] == "no" and said[5] == "no", f"a port of its own choosing is still refused, and so is a connection to the port it listens on: {lines}"
        assert res["container"]["exceptions"] == ["listen"] and T.read_json(os.path.join(d, "sessions", "t001.trace", "result.json"))["container"]["exceptions"] == ["listen"]


if __name__ == "__main__":
    T.main(globals())
