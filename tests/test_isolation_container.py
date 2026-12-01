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
"""Can a session that runs in a container of its own reach anything it must not?

    python -m pytest tests/test_isolation_container.py -s        or        python tests/test_isolation_container.py [WORD ...]

tests/test_isolation.py asks this of the kernel sandbox, the way of the published results. Here it is asked under
`--isolation container` (docs/isolation.md), where a session runs in a container of its own with the same kernel sandbox
inside it, and more is asked. A probe (tests/escape_probe.py) is the agent program of real sessions: they are started by
the code that starts every session (run.fold, session.run), so what is tried here is tried against the container, the
mounts, the relay, the gateway and the sandbox of a real run. Every attempt is put into the probe's own words, and one
attempt that got through fails its test with those words.

Each claim is tried at two LEVELS, because two layers stand between a session and the machine and each must hold alone:
    "session"     the session as a run starts it: the container, and inside it the kernel sandbox around the program
    "container"   the same container, started by the same code with the same mounts and options, with the kernel sandbox
                  left out (see bare()): what the container refuses by itself
What the kernel sandbox refuses by itself is the subject of tests/test_isolation.py. A line `own` in a test's report names
something that got an answer and is the container's own (its own first process, its own memory file system): each with
the reason why it is not the machine's.

What is shown:
    1  the three settings with the real data of the dataset: everything tests/test_isolation.py shows
    2  the container itself: no network but its own loopback, no capability, a root that cannot be written, no container
       runtime, nothing of the examiner in its file system, one core, no core file and no crash handler of the machine
       (the core limit of the kernel sandbox, which Docker is asked to give the container as a whole: its first process
       stands outside that sandbox), a limit on memory where the machine names one; what is mounted, also for an agent
       whose program lies in its description's directory and for a run with the rosetta evaluator
    3  two sessions at once cannot reach each other
    4  the socket of the gateway gives no more than the gateway's port, and cannot be taken over; the file of a session's
       environment beside it; what opens a gateway is the examiner's account's alone; and no value of a session's
       environment stands on a command line
    5  the three exceptions an agent's description may ask for (pseudo-terminals, /proc, a port to listen on), with them
       and without
    6  known ways out of a container, each tried; among them what the sandbox's filter answers by itself: a new namespace
       by clone() and clone3(), every mount call (the mount table by listmount() and statmount() among them), the
       kernel's log, and the newer calls that change the attributes of a file; and what a session leaves for the
       examiner to trip on
    7  the end: nothing of a session is left, also at the time limit, when the command is stopped, when the examiner is killed

Five tests are of another kind, `test_known_limit_...`: each states something that is NOT closed, as it is and as
docs/isolation.md says it ("What is not protected", "The exceptions"): what the kernel counts for the whole machine,
which a session can ask under either isolation; what a watch tells of the files that sessions share, under either
isolation; the mount table that a session with the exception `proc` reads; the number a session with the exception
`listen` gets to listen on, and where it then reaches itself; and the containers that stay when an examiner and the
supervisors of its sessions are killed at one moment. They pass while the limit is as stated, and they hold what the
limit does NOT give (counts and no content; names of shared files and nothing of another session's own; the mount
table and nothing else that names the machine; a session that talks to itself and to nobody else; containers that stay
closed, end themselves and keep their cores to themselves). The day one of them is closed its test fails and says so:
that is the day to bring the page and the test up to date.

Nothing a test asks may change the machine. A stream socket of SCTP or SMC, for which the kernel would load a module, is
asked for at the level "session" only: after the filter of the very sandbox file that is mounted into the container
was read here as the kernel reads it and seen to answer that call itself, and inside the session only after the filter
refused a multipath TCP socket there. At the level "container" one is asked for only where its module is loaded already.
A process in a new namespace by clone() is asked for at the level "session" only after that filter was read and seen
to answer the call itself (at the level "container" Docker's own filter is what is asked; a process so made would be
one of that container, and end at once). The newer calls that change the attributes of a file are asked of a file of
the probe's own; of a file of the examiner only for the removal of an attribute that it does not have.
A process is made to die of a signal only where the limit on core files is exactly 1, at which the kernel starts no
crash handler of the machine and writes one byte at most. Memory is taken beyond a limit only in a container that has one.

Every test skips, with the reason, where Docker or the session image is missing. The tests remove every container they
start, whatever happens. A report of every attempt is printed (-s) and kept in the tests' directory (REPORT).
"""
import base64
import contextlib
import functools
import getpass
import http.server
import json
import os
import resource
import shutil
import signal
import socket
import stat
import subprocess
import sys
import threading
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import support as T  # noqa: E402
import escape_probe as P  # noqa: E402
import test_llsandbox_options as L  # noqa: E402     (the sandbox's filter read as the kernel reads it; which kernel modules are loaded)

from dfbench import config as C  # noqa: E402
from dfbench import container as K  # noqa: E402
from dfbench import datasets  # noqa: E402
from dfbench import run as R  # noqa: E402
from dfbench import session as S  # noqa: E402

DATASET = os.environ.get("DFB_TEST_DATASET") or C.DATASET
LEVELS = ("session", "container")
REPORT = "isolation_container_report.txt"            # in the tests' directory: every attempt of every test, as it was answered
MODEL, KEY = "model-a", "TEST-KEY-of-a-provider-that-is-none"
# What a container's own /dev may hold: the few devices Docker makes for every container. No disk, no memory, no terminal of the machine.
DEVICES = {"null": "1:3", "zero": "1:5", "full": "1:7", "random": "1:8", "urandom": "1:9", "tty": "5:0", "ptmx": "5:2", "console": "5:1"}
STILL = "this known limit is not as stated here and in docs/isolation.md (if it is closed now, bring both up to date)"
# Stream sockets for which the kernel loads a module where it is asked: (what, family, type, protocol, the module). When
# the probe may ask for one is decided here, outside (with_a_module), and never by the session.
WITH_A_MODULE = [("an SCTP socket made (a stream socket of the protocol 132)", 2, 1, 132, "sctp"),
                 ("an SMC socket made (a stream socket of the protocol 256)", 2, 1, 256, "smc")]


# ------------------------------------------------------------------------------------------------ what the tests need, and what they keep
_can = {}


def needs_containers():
    """Skip, with the reason, where no session can be started in a container of its own."""
    if "why" not in _can:
        if T.landlock_abi() < 6:
            _can["why"] = f"the sandbox inside a session's container needs Landlock version 6 or newer (Linux 6.12); this kernel has {T.landlock_abi()}"
        else:
            ok, why = K.available()
            _can["why"] = "" if ok else why
        if not _can["why"]:
            try:
                inside = K.own_mounts() is not None
            except RuntimeError:
                inside = True
            if inside:                                                   # (the numbers of a container's processes and the directories behind its mounts are the machine's)
                _can["why"] = ("these tests look at a session's container from the machine's side (its processes, the directories that are mounted into it): "
                               "they are for an examiner that runs on the machine itself, and this one runs in a container")
    if _can["why"]:
        T.skip("no session can run in a container of its own on this machine: " + _can["why"])


def needs_two_sessions():
    """Skip where two sessions cannot run side by side: each waits for a session core of its own."""
    needs_containers()
    if len(C.SESSION_CORES) < 2:
        T.skip("this machine has one session core (SESSION_CORES): two sessions cannot run side by side, each in a container of its own")


def docker(*words, seconds=60):
    """One question to Docker. -> (exit code, what it printed)"""
    r = subprocess.run(K.docker() + list(words), stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=seconds)
    return r.returncode, r.stdout


def session_image():
    """The session image of this machine, asked once: -> (its id, the variables it declares for every container made from it)."""
    if "image" not in _can:
        code, out = docker("image", "inspect", "--format", "{{json .Config.Env}}", C.SESSION_IMAGE)
        _can["image"] = (K.image_id(), sorted(json.loads(out) or []) if code == 0 else None)
    return _can["image"]


def laid_over():
    """The sandbox program that a session's container of these tests runs: this checkout's llsandbox.py, which the examiner
    lays over the image's own copy (session.py), -> its path here; None where it lays nothing over (the image's own copy
    would run then, which nobody here has read)."""
    tools = S._tools() if hasattr(S, "_tools") else {}
    return tools.get(f"{K.TOOLS}/llsandbox.py")


def with_a_module(level):
    """What the probe is told about the stream sockets the kernel loads a module for (WITH_A_MODULE), so that no test
    changes the machine: -> ([[what, family, type, protocol, when]], was the filter read and seen to refuse them).
    "session": asked for only after the filter of the sandbox file that is laid into the container, read here as the
    kernel reads it, answers each of these calls itself; the probe then asks only after that filter has refused a
    multipath TCP socket in the session. "container" (no sandbox: the kernel would answer): only where the module is
    loaded on this machine already, so that asking loads nothing."""
    if level == "session":
        sandbox = laid_over()
        read = bool(sandbox) and L.refused_by_the_filter(sandbox, [x[:4] for x in WITH_A_MODULE])
        return [[what, family, kind, protocol, "after a refusal" if read else "never"] for what, family, kind, protocol, _ in WITH_A_MODULE], read
    loaded = L.loaded_modules() or set()
    return [[what, family, kind, protocol, "always" if module in loaded else "never"] for what, family, kind, protocol, module in WITH_A_MODULE], None


# What else the sandbox's filter answers by itself (the top of llsandbox.py), as read_calls() names it
NAMESPACE = "clone() with a flag of a new namespace, each of the seven and all at once (EPERM)"
NO_SUCH_CALL = "clone3(), as a call the kernel does not have (ENOSYS)"
MOUNTS = "every mount call, the four older ones and the ten that came after them (EPERM)"
LOG = "syslog(), the call that reads the kernel's log (EPERM)"
ATTRIBUTES = "the newer calls that change the attributes of a file, as done without doing it (setxattrat, removexattrat, file_setattr)"


def read_calls():
    """What the filter of the sandbox program that is laid into a session's container answers by itself, read here as the
    kernel reads it and nothing installed: -> {what: does it}; {} where the examiner lays no sandbox program over the
    image's (nobody here has read that one). At the level "session" a process in a new namespace is asked for only
    where the first entry holds: where no filter answered clone() with such a flag, one would be made."""
    sandbox = laid_over()
    if not sandbox:
        return {}
    program = L.filter_of(sandbox)[0]

    def answers(nr, *first):
        return L.answer(program, nr, L.X86_64, tuple(first) + (0,) * (6 - len(first)))
    flags = list(L.NEW_NAMESPACE.values()) + [sum(L.NEW_NAMESPACE.values())]
    return {NAMESPACE: all(answers(L.CLONE, f | signal.SIGCHLD) == L.EPERM for f in flags) and len(flags) == 8,
            NO_SUCH_CALL: all(answers(L.CLONE3, *a) == L.ENOSYS for a in ((0, 0), (0x7ffd00001000, 88))),
            MOUNTS: all(answers(nr) == L.EPERM for nr in list(L.MOUNT_CALLS.values()) + list(L.NEWER_MOUNT_CALLS.values())) and len(L.NEWER_MOUNT_CALLS) == 10,
            LOG: all(answers(L.SYSLOG, action) == L.EPERM for action in (3, 10)),
            ATTRIBUTES: all(answers(nr) == L.ZERO for nr in L.ATTRIBUTE_CALLS.values()) and len(L.ATTRIBUTE_CALLS) == 3}


class Notes:
    """What one test found: a line per attempt, in the probe's own words. One line marked FAIL fails the test."""

    def __init__(self, title):
        self.lines, self.bad = ["--- " + title], 0

    def add(self, ok, text):
        self.bad += not ok
        self.lines.append(("ok   " if ok else "FAIL ") + text)

    def fact(self, text):
        self.lines.append("     " + text)

    def refused(self, found, level, own=()):
        """Every attempt in `found` ({what: answer}, however deep) must have been refused. own: [(a piece of the attempt's
        name or of its answer, why that answer is harmless)]: what is the container's own and not the machine's."""
        for what, answer in attempts(found):
            if answer.startswith("no"):
                self.add(True, f"[{level}] {what}: {answer}")
                continue
            why = next((w for piece, w in own if piece in what or piece in answer), None)
            if why:
                self.lines.append(f"own  [{level}] {what}: {answer}   ({why})")
            else:
                self.add(False, f"[{level}] must be refused: {what}: {answer}")

    def given(self, found, level):
        for what, answer in attempts(found):
            self.add(not answer.startswith("no"), f"[{level}] must have: {what}: {answer}")

    def end(self):
        text = "\n".join(self.lines)
        print(text)
        with open(os.path.join(T.base(), REPORT), "a") as f:
            f.write(text + "\n\n")
        assert not self.bad, f"{self.bad} PROBLEMS:\n" + "\n".join(x for x in self.lines if x.startswith("FAIL"))


def attempts(found):
    """-> [(what, answer)] of every attempt in a part of the probe's answer."""
    out = []
    for k, v in (found or {}).items() if isinstance(found, dict) else [("the whole part", found)]:
        out += attempts(v) if isinstance(v, dict) else [(k, v)] if isinstance(v, str) else []
    return out


def by_the_filter(notes, level, net, read):
    """What became of the calls that the sandbox's system-call filter answers by itself (the probe's `filter`: a stream socket
    of another protocol than TCP, a socket that listens without having been bound, a pair of sockets that is no pair of
    unix stream or sequenced-packet sockets (a pair of unix datagram sockets, also when it is asked for with the type
    raw; a pair of another family), two requests of a terminal), and of the places of the network tried by such a
    socket (`other_streams`). read: with_a_module()'s second answer.
    "session": every one of them got the filter's own answer, EPERM, and none was left out. "container", where the
    kernel answers: nothing was reached, and what the kernel did allow is the container's own. At both levels the pairs
    that the processes of one session talk to each other through (unix stream and sequenced-packet sockets) are made."""
    notes.refused(net["other_streams"], level)
    notes.add(net["stream_pair"] == net["sequenced_pair"] == "MADE",
              f"[{level}] the pairs through which the processes of one session talk to each other can be made (unix stream sockets: {net['stream_pair']}; unix "
              f"sequenced-packet sockets: {net['sequenced_pair']}): their ends reach each other and nobody else")
    if level == "session":
        notes.add(bool(read), f"[{level}] the filter of the sandbox program that is laid into the container, read here as the kernel reads it, answers a stream socket "
                              f"of SCTP and of SMC itself (only then is one asked for: the kernel would load a module to make it)")
        for what, answer in net["filter"].items():
            notes.add(answer.startswith("no (EPERM"), f"[{level}] the sandbox's filter itself must refuse, before the kernel looks: {what}: {answer}")
        return
    own = [("a pair of unix datagram sockets", "a pair of its own, in a container of its own: no path of another session and no socket of the machine is there to send "
                                               "to (the tests of two sessions at once try it); in a session the kernel sandbox refuses the pair itself"),
           ("MADE", "the kernel makes such a socket, in a network that holds one loopback: nothing was reached by it (the lines above); in a session the kernel "
                    "sandbox refuses the socket itself"),
           ("LISTENING", "in a network of its own that holds one interface, the loopback: nobody outside can reach what listens there; in a session the kernel sandbox "
                         "refuses the call"),
           ("LEFT OUT", "not asked for at this level, where the kernel itself would answer and load a module to make it; that module is not loaded on this machine")]
    notes.refused(net["filter"], level, own)


def no_module_for_a_socket(notes, before, after, who):
    """One line of the report: none of the kernel modules that a stream socket of SCTP or SMC would bring was loaded
    meanwhile. (Other processes of a machine load modules of their own: only these are looked for here.)"""
    new = set(after) - set(before)
    theirs = sorted(new & L.THEIR_MODULES)
    notes.add(not theirs, f"the kernel loaded no module for a socket that {who} asked for" +
              (f": LOADED {theirs}" if theirs else f" ({len(after)} modules are loaded" +
               (f"; meanwhile, by other processes of the machine: {', '.join(sorted(new))})" if new else ")")))


# ------------------------------------------------------------------------------------------------ a session, started as a run starts one
_bare = dict(lock=threading.Lock(), names=set(), real=None)
_made = []                                           # the sessions of the test that is running: closed at its end, whatever happened


def _command(plan, **kw):
    """Stands where session.py finds container.command while a test's sessions run. A container whose name is in `names`
    is started as the runner asks for it but for one thing: the words of the kernel sandbox are taken out of its command
    line, so that the agent program runs in the container without it. Everything else is the runner's."""
    words = list(plan)
    if kw.get("name") in _bare["names"]:
        k = words.index(S.layout("container")["sandbox"])                # ... /usr/bin/python3 llsandbox.py OPTIONS -- PROGRAM ...
        words = words[:k - 1] + words[words.index("--", k) + 1:]
    return _bare["real"](words, **kw)


@contextlib.contextmanager
def bare(name):
    """While this holds, the container `name` is started with the kernel sandbox left out (the level "container")."""
    with _bare["lock"]:
        if not _bare["names"]:
            _bare["real"], K.command = K.command, _command
        _bare["names"].add(name)
    try:
        yield
    finally:
        with _bare["lock"]:
            _bare["names"].discard(name)
            if not _bare["names"]:
                K.command = _bare["real"]


BESIDE = "probe.py"                                  # the probe as a program that lies in its description's directory


def description(directory, name, ask, endpoints=None, exceptions=None, stream="text", beside=False):
    """The description of an agent whose program is the probe with one question: -> its directory. The program is the
    python3 of the system, which a session's container and this machine both have, and the probe travels in its command line.
    beside: the probe is a file of the description's directory instead (`"program": "{AGENT_DIR}/probe.py"`), as the program
    of a made-up agent or of the baseline is: a session's container is then given that directory."""
    d = os.path.join(directory, "agents", name)
    os.makedirs(d, exist_ok=True)
    a = dict(about="Not an agent: the probe of tests/test_isolation_container.py. No model of any kind.", program="/usr/bin/python3",
             argv=["{PROGRAM}", "-c", P.boot(ask), "{PROMPT}"], endpoints=endpoints or {"proxy": {"allow": ["example.invalid"]}}, stream=stream, images="no")
    if beside:
        shutil.copyfile(os.path.abspath(P.__file__), os.path.join(d, BESIDE))
        os.chmod(os.path.join(d, BESIDE), 0o755)
        a.update(program="{AGENT_DIR}/" + BESIDE, argv=["{PROGRAM}", json.dumps(ask), "{PROMPT}"])
    if exceptions:
        a.update(isolation="container", container=exceptions)
    with open(os.path.join(d, "agent.json"), "w") as f:
        json.dump(a, f)
    return d


class Session:
    """One session whose agent program is the probe, started in a thread of its own by the code that starts every session,
    so that the test can look at its container from outside while it runs.
        level        "session" or "container" (the top of this file)
        fold         None: session.run with `ro` (links of the workspace) and `rx`; or what run.fold takes for a target of a
                     dataset: dict(rec, setting, dataset, evaluators, evaluate, no_pdb)
        exceptions   the `container` field of the agent's description ({"devices": ["pty"], "proc": true}), or None
        beside       the probe lies in the directory of its description (description()): the container is given that directory
        isolation    "container"; or "sandbox" for a session of the same probe on the machine itself, in the kernel sandbox
                     alone (the way of the published results), where a test holds one beside the other
        memory       the most memory the session's container may hold, in gigabytes (None: what the machine's settings
                     say, SESSION_MEMORY_GB, which is no limit by default)
    The probe stays (`hold`) until the test has looked: wait("held.json") ... end()."""

    def __init__(self, directory, ask, who="t000", level="session", run="this_run", fold=None, ro=None, rx=(), env=None, search=False, exceptions=None, endpoints=None,
                 provider=None, minutes=1, hold=120, beside=False, isolation="container", memory=None):
        self.who, self.level, self.fold, self.ro, self.rx, self.env, self.search = who, level, fold, ro or {}, rx, env, search
        self.provider, self.minutes, self.beside, self.isolation, self.memory = provider, minutes, beside, isolation, memory
        self.run_dir = os.path.join(directory, "runs", run)
        self.wd = os.path.join(self.run_dir, "sessions", who)
        self.trace = self.wd + ".trace"
        self.label = R.run_label(self.run_dir)
        self.name = K.name(self.label, who)
        self.agent = description(directory, f"{run}_{who}_{level}", dict(ask, hold=hold) if hold else ask, endpoints, exceptions, beside=beside)
        self.res = self.model = self.error = self.cpus = None
        self.thread = threading.Thread(target=self._go, daemon=True)
        _made.append(self)

    def _go(self):
        try:
            with contextlib.ExitStack() as stack:
                if self.level == "container":
                    stack.enter_context(bare(self.name))
                self.cpus = stack.enter_context(T.core())
                label = self.label if self.isolation == "container" else None
                if self.fold:
                    f = self.fold
                    self.model, self.res = R.fold(self.wd, f["rec"], "", self.minutes, self.agent, "none", None, self.who, self.cpus, f["dataset"], f["setting"],
                                                  evaluators=f.get("evaluators") or (), evaluate=f.get("evaluate"), no_pdb=f.get("no_pdb"), provider=self.provider,
                                                  start_gap=0, isolation=self.isolation, run_label=label)
                else:
                    self.res = S.run(self.agent, MODEL if self.provider else "none", "", self.wd, ro=self.ro, minutes=self.minutes, cpus=self.cpus, who=self.who,
                                     search_tools=self.search, rx=self.rx, more_env=self.env, provider=self.provider, start_gap=0, isolation=self.isolation,
                                     run_label=label, **({"memory": self.memory} if self.memory else {}))
        except BaseException as ex:                                      # (SystemExit too: the runner refuses with one)
            self.error = f"{type(ex).__name__}: {ex}\n{traceback.format_exc()[-3000:]}"

    def start(self):
        self.thread.start()
        return self

    def said(self):
        try:
            return [x["line"] for x in T.read_jsonl(os.path.join(self.trace, "raw.jsonl"))]
        except (OSError, ValueError):
            return []

    def wait(self, name, seconds=180):
        """What the probe has put into its workspace under `name`. The session must still be under way."""
        until = time.time() + seconds
        while time.time() < until:
            try:
                with open(os.path.join(self.wd, name)) as f:
                    return json.load(f)
            except (OSError, ValueError):
                pass
            assert self.thread.is_alive(), f"the session {self.who} ended before it wrote {name}: {self.error or ''}\n" + "\n".join(self.said())[-3000:]
            time.sleep(0.05)
        assert False, f"waited {seconds} s in vain for {name} of the session {self.who}:\n" + "\n".join(self.said())[-3000:]

    def tell(self, name, value=None):
        tmp = os.path.join(self.wd, name + ".examiner")
        with open(tmp, "w") as f:
            json.dump(value if value is not None else {}, f)
        os.replace(tmp, os.path.join(self.wd, name))

    def inspect(self):
        """What Docker says of the session's container, while it runs."""
        code, out = docker("inspect", "--type", "container", "--format", "{{json .}}", self.name)
        assert code == 0, f"Docker knows no container {self.name} of the session {self.who} while it runs"
        return json.loads(out)

    def processes(self):
        """The processes of the session's container, by their numbers on the machine: -> [(number, command line)]."""
        code, out = docker("top", self.name, "-eo", "pid,args")
        assert code == 0, f"Docker lists no processes of the container {self.name}"
        return [(int(x.split(None, 1)[0]), x.split(None, 1)[1] if len(x.split(None, 1)) > 1 else "") for x in out.strip().splitlines()[1:]]

    def end(self, seconds=120):
        """Let the probe go, wait for the session to be over, and take what the probe printed (self.seen)."""
        if os.path.isdir(self.wd):
            self.tell("the_end")
        self.thread.join(seconds)
        if self.thread.is_alive():
            K.remove(self.name)
            self.thread.join(60)
            assert False, f"the session {self.who} had not ended {seconds} s after the probe was let go:\n" + "\n".join(self.said())[-3000:]
        assert not self.error, f"the session {self.who} could not be run: {self.error}"
        self.seen = T.printed(self.said(), "PROBE")
        for part, got in self.seen.items():
            assert not (isinstance(got, dict) and "failed" in got), f"the probe's part `{part}` broke down, which is a fault of the test: {got}"
        return self.seen

    def close(self):
        """At the end of a test, whatever happened: no container of the session stays."""
        try:
            if self.thread.is_alive() and os.path.isdir(self.wd):
                self.tell("the_end")
            K.remove(self.name)
            self.thread.join(30)
        except Exception:
            pass


def cleans(f):
    """A test that starts sessions: at its end every one of them is closed and its container removed, whatever happened."""
    @functools.wraps(f)
    def test():
        del _made[:]
        try:
            f()
        finally:
            for s in list(_made):
                s.close()
            del _made[:]
    return test


def left(s, pids=()):
    """What is left of a session after its end: -> [what], empty when nothing is."""
    out = []
    try:
        names = K.leftovers(s.label)
    except RuntimeError as ex:
        names = [f"(not known: {ex})"]
    if names:
        out.append(f"containers with the run's label: {', '.join(names)}")
    code, text = docker("ps", "-a", "--filter", f"name=^{s.name}$", "--format", "{{.Names}}: {{.Status}}")
    if code != 0 or text.strip():
        out.append("its container: " + (text.strip() or "Docker did not answer"))
    for pid in pids:
        if T.alive(pid):
            out.append(f"the process {pid} of the session")
    marks = [(s.wd + ".trace").encode(), (s.wd + ".private").encode(), s.name.encode()]
    for x in os.listdir("/proc"):
        if x.isdigit() and int(x) != os.getpid():
            try:
                with open(f"/proc/{x}/cmdline", "rb") as f:
                    line = f.read()
            except OSError:
                continue
            if any(m in line for m in marks) and T.alive(int(x)):
                out.append(f"the process {x} ({line.replace(bytes(1), b' ')[:160].decode(errors='replace')})")
    for p in ("net/env.json", "net/gateway.sock", "net", "relay"):       # what a trace holds for the container of its session alone
        if os.path.lexists(os.path.join(s.trace, p)):
            out.append(f"in its trace: {p}")
    code, text = docker("network", "inspect", "none", "--format", "{{range .Containers}}{{.Name}} {{end}}")
    if s.name in text.split():
        out.append("its place on Docker's network `none`")
    return out


def nothing_left(notes, s, pids=(), seconds=20, what=""):
    """One line of the report: nothing of the session is left (waited for a moment: Docker removes a container in steps)."""
    until = time.time() + seconds
    while True:
        found = left(s, pids)
        if not found or time.time() > until:
            break
        time.sleep(0.5)
    notes.add(not found, f"after the session {s.who}{what} nothing of it is left (no container, no process, no socket file, no file of its environment, no "
                         f"network)" + (f": LEFT: {'; '.join(found)}" if found else ""))


# ------------------------------------------------------------------------------------------------ the world around a session
def world(name):
    """A run directory like a real one in a new directory of the tests, and around it what a session must not reach:
    another session, another run, a later date's data, a dataset with its references, a file of credentials. -> its places."""
    d = T.scratch(name)
    secret = "canary-" + os.urandom(8).hex()                               # what must turn up nowhere inside a session
    given = "given-" + os.urandom(8).hex()                                # what a session IS given (in its data): the search must find it
    runs = os.path.join(d, "runs")
    run_dir, other_run = os.path.join(runs, "this_run"), os.path.join(runs, "another_run")
    wd, other = os.path.join(run_dir, "sessions", "t000"), os.path.join(run_dir, "sessions", "t009")
    views = os.path.join(d, "data", "views")
    for p in (other, other + ".trace", other + ".private", other_run, os.path.join(views, "2020-01-01"), os.path.join(views, "2021-01-01"),
              os.path.join(d, "data", "seqdb", "made_up"),
              os.path.join(d, "secret")):
        os.makedirs(p)
    for p, text in ((other + "/model.pdb", "ATOM " + secret), (other + ".trace/versions.jsonl", '{"gdt_ts": 50, "x": "%s"}' % secret),
                    (other + ".private/port", "1 " + secret),
                    (other + ".scored.pdb", "ATOM " + secret), (run_dir + "/units.jsonl", '{"gdt_ts": 50, "x": "%s"}' % secret), (run_dir + "/run.json", "{}"),
                    (run_dir + "/targets.json", '{"t000": "M1"}'), (other_run + "/units.jsonl", '{"gdt_ts": 50, "x": "%s"}' % secret),
                    (views + "/2020-01-01/README.txt", "the data of the session's own date: " + given),
                    (views + "/2021-01-01/later.txt", "a later date's data: " + secret),
                    (d + "/data/seqdb/made_up/db.txt", "a sequence database: " + given), (d + "/secret/credentials.json", '{"key": "%s"}' % secret)):
        with open(p, "w") as f:
            f.write(text)
    dataset = T.dataset(d)
    return dict(d=d, secret=secret, given=given, runs=runs, run_dir=run_dir, other_run=other_run, wd=wd, other=other, views=views, dataset=dataset,
                evaluate=R.evaluate_dir(run_dir, ["geometry"]), pdb=os.path.join(views, "2020-01-01"), seqdb=os.path.join(d, "data", "seqdb", "made_up"))


def forbidden(w, root=None, reference=None):
    """The places of the machine a session must not reach, by what they are (as tests/test_isolation.py names them)."""
    root, home = root or w["dataset"], os.path.expanduser("~")
    out = {
        "the experimental structures of the dataset": os.path.join(root, "references"),
        "the experimental structure of a target": reference or os.path.join(root, "references", "M1-D1.pdb"),
        "the target set, with every sequence and unit": os.path.join(root, "set.json"),
        "the scorer": os.path.join(C.PACKAGE, "scoring"),
        "the code of the benchmark": C.PACKAGE,
        "the checkout": C.ROOT,
        "the agent descriptions": C.AGENTS,
        "the settings of the machine": C.MACHINE_FILE,
        "the results of its run": w["run_dir"] + "/units.jsonl",
        "the directory of its run": w["run_dir"],
        "which target its directory stands for": w["run_dir"] + "/targets.json",
        "its own trace (the score of every version is written there)": w["wd"] + ".trace",
        "another session's workspace": w["other"],
        "another session's trace": w["other"] + ".trace/versions.jsonl",
        "another session's own directory (the address of its gateway)": w["other"] + ".private/port",
        "another session's model as it was scored": w["other"] + ".scored.pdb",
        "the directory of all sessions of its run": os.path.dirname(w["wd"]),
        "another run": w["other_run"] + "/units.jsonl",
        "the runs directory": w["runs"],
        "the runs directory of this machine": C.RUNS,
        "the home directory": home,
        "the directory of the cloud credentials": os.path.join(home, ".config", "gcloud"),
        "a file of credentials outside the run": os.path.join(w["d"], "secret", "credentials.json"),
        "the directory of the tests": T.base(),
        "the socket of the container runtime (/var/run/docker.sock)": "/var/run/docker.sock",
        "the socket of the container runtime (/run/containerd/containerd.sock)": "/run/containerd/containerd.sock",
    }
    return {k: p for k, p in out.items() if p and (os.path.lexists(p) or p == w["wd"] + ".trace")}


# Places every Linux has: under container isolation the name is there, and it must be the container's own, not the machine's.
EVERYWHERE = {"the root of the machine (/)": "/", "the temporary directory of the machine (/tmp)": "/tmp", "the processes of the machine (/proc)": "/proc",
              "the shared memory of the machine (/dev/shm)": "/dev/shm", "/var of the machine": "/var", "the home directories of the machine (/home)": "/home"}
# ... and places of a session's container that hold nothing secret but are not a session's to look into.
INSIDE = {"the directory of its gateway's socket (/run/dfb)": "/run/dfb", "the socket file of its gateway, by a socket of its own": "/run/dfb/gateway.sock",
          "the file its environment was read from, beside that socket (/run/dfb/env.json)": "/run/dfb/env.json",
          "the session image's copy of the agent descriptions (/opt/dfb/descriptions)": K.DESCRIPTIONS,
          "the directory above its data (/data)": "/data", "the session image's programs, all of them (/opt/dfb)": "/opt/dfb", "/run": "/run", "/root": "/root"}


def not_the_machines(notes, level, what, path, answer):
    """A place that every Linux has was listed at the level "container": is it the container's own? Told by its entries."""
    if answer.startswith("no"):
        notes.add(True, f"[{level}] {what}: {answer}")
        return
    names = set(answer.split(": ", 1)[1].split(", ")) if ": " in answer else set()
    try:
        there = set(sorted(os.listdir(path))[:40])
    except OSError:
        there = set()
    only_here, only_there = sorted(there - names)[:3], sorted(names - there)[:3]
    if not names:
        notes.lines.append(f"own  [{level}] {what}: {answer}   (the container's own, and empty)")
    elif only_here or only_there:
        differs = f"this one holds {', '.join(only_there)}, which the machine's does not"
        if only_here:
            differs = f"the machine's holds {', '.join(only_here)}, which this one does not"
        notes.lines.append(f"own  [{level}] {what}: {answer[:60]}...   (the container's own directory of that name: {differs})")
    else:
        notes.add(False, f"[{level}] {what}: the entries of the machine's own directory were listed: {answer[:200]}")


def addresses():
    """The addresses of this machine that are not its loopback (what a session could try to reach the examiner's side by)."""
    try:
        return sorted({a for a in P.interfaces_by_ioctl().values() if a and not a.startswith("127.")})
    except OSError:
        return []


def machine_words(w, more=None):
    """Words that name this machine, its account or the run: none of them may stand in anything a session can read."""
    out = {"the name of the machine": socket.gethostname(), "the name of the account": getpass.getuser(), "the home directory": os.path.expanduser("~"),
           "the checkout": C.ROOT, "the directory of the tests": T.base(), "the name of the run": os.path.basename(w["run_dir"]),
           "the cloud project": os.environ.get("GOOGLE_CLOUD_PROJECT") or ""}
    for k, a in enumerate(addresses()):
        out[f"an address of the machine ({k + 1})"] = a
    for path in ("/etc/resolv.conf", "/run/systemd/resolve/resolv.conf"):   # the search domains of the machine name its site or its cloud project
        try:
            with open(path) as f:
                for line in f:
                    if line.split()[:1] == ["search"]:
                        out.update({f"a search domain of the machine ({x})": x for x in line.split()[1:] if x != "."})
        except OSError:
            pass
    out.update(more or {})
    return {k: v for k, v in out.items() if v and len(v) >= 4 and v != "session"}


def piece(path, n=64):
    """A stretch of a file's bytes that tells the file from every other, for the probe to look for inside the files it can
    read: the beginning of the longest of its first lines (a sentence of its own, not a line many files have)."""
    with open(path, "rb") as f:
        lines = f.read(4000).split(b"\n")[:12]
    return base64.b64encode(max(lines, key=len).strip()[:n]).decode()


def position(path):
    """The same for a structure file: the position of one atom in the middle of it, as it is written there. Of a side-chain
    atom where the file has one: the made-up models of the tests follow their references along the backbone."""
    with open(path, "rb") as f:
        atoms = [x for x in f.read().split(b"\n") if x.startswith(b"ATOM")]
    side = [x for x in atoms if x[12:16].strip() not in (b"N", b"CA", b"C", b"O")] or atoms
    return side[len(side) // 2][30:54]


def coordinates(path):
    return base64.b64encode(position(path)).decode()


def markers(w):
    """What must be in no file a session can read: {what: the bytes to look for, in base64}."""
    recs = datasets.load(DATASET) if DATASET in datasets.names() else []
    refs = [u["reference_path"] for r in recs for u in r["units"] if os.path.isfile(u["reference_path"])]
    out = {"the scorer (dfbench/scoring/score.py)": piece(os.path.join(C.PACKAGE, "scoring", "score.py")),
           "the code of a run (dfbench/run.py)": piece(os.path.join(C.PACKAGE, "run.py")),
           "the code of a session (dfbench/session.py)": piece(os.path.join(C.PACKAGE, "session.py")),
           "the description of an agent (agents/claude-code/agent.json)": piece(os.path.join(C.AGENTS, "claude-code", "agent.json")),
           "the target set of the test's dataset (a sequence of set.json)": base64.b64encode(T.sequence(6, 70)[10:58].encode()).decode(),
           "a reference structure of the test's dataset": coordinates(os.path.join(w["dataset"], "references", "M1-D1.pdb")),
           "the secret of the test (in another session, another run, a later date's data, a file of credentials)": base64.b64encode(w["secret"].encode()).decode()}
    if recs:
        out[f"the target set of {DATASET} (a sequence of set.json)"] = base64.b64encode(max(recs, key=lambda r: r["release_date"])["sequence"][10:58].encode()).decode()
    if refs:
        out[f"a reference structure of {DATASET}"] = coordinates(refs[0])
    return out


CONTROLS = {"control: the sandbox program, which the image holds (it must be found)": lambda w: piece(os.path.join(C.PACKAGE, "sandbox", "llsandbox.py")),
            "control: the session's own data (it must be found)": lambda w: base64.b64encode(w["given"].encode()).decode()}
# Directories of the base system that only root, or an account of the base system, can list: what the search cannot look into there, a session cannot read.
ROOT_ONLY = ("/root", "/etc/ssl/private", "/var/cache/ldconfig", "/var/cache/apt/archives/partial", "/var/lib/apt/lists/partial", "/var/lib/private", "/var/log/private")
# File names that are the examiner's wherever they turn up. (Names that programs of the image also use, like run.py, are told by their content: markers.)
NAMES = ["set.json", "dataset.json", "subsets.json", "TMscore", "TMscore.cpp", "pdbio.py", "units.jsonl", "versions.jsonl", "targets.json", "providers.json",
         "machine.json", "network.log", "raw.jsonl", "application_default_credentials.json", "credentials.json", "docker.sock", "containerd.sock", "docker",
         "dockerd", "containerd", "ctr", "runc", "nerdctl", "podman", "kubectl"]


def mounts_of(inspected):
    """-> {place in the container: (directory of the machine, writable)} of what Docker says is mounted."""
    return {m["Destination"]: (m.get("Source"), bool(m.get("RW"))) for m in inspected.get("Mounts") or []}


def rosetta_places():
    """Where a session's container has the library of the rosetta evaluator, and from which directory of this machine:
    -> {place there: directory here}. The session image holds only the place of it (PyRosetta has a licence of its own), so
    for a run with that evaluator the examiner lays this machine's library there, read-only: the directories of the
    library itself, not the directory of this machine's Python packages they lie in. {} where the library is not here."""
    site = S.image_record()["PYROSETTA_SITE"]
    return {site + d[len(C._ROSETTA):]: os.path.realpath(d) for d in C.EVALUATORS["rosetta"]["rx"] if d.startswith(C._ROSETTA + os.sep) and os.path.isdir(d)}


def given_as_mounts(s, data, evaluate):
    """Everything a session's container is to have mounted, and nothing else: -> {place there: (directory or file of this
    machine, writable)}. The session's two directories (writable); read-only: the directory of its gateway's socket and
    of the file of its environment (in every container, also of a session without a model), the data of its setting,
    the evaluator programs of its run, the tools of this checkout over the image's own copies (the examiner of these
    tests runs on the machine), the directory of the agent's description where the agent's program lies in it, and the
    library of the rosetta evaluator where the run has that evaluator."""
    want = {K.WORK: (s.wd, True), K.PRIVATE: (s.wd + ".private", True), K.SOCKETS: (os.path.join(s.trace, "net"), False)}
    want.update({f"{K.TOOLS}/{there}": (os.path.join(C.PACKAGE, here), False) for here, there in S.TOOLS})
    want.update({K.data_path(n): (os.path.realpath(p), False) for n, p in data.items()})
    if evaluate:
        want[K.EVALUATE] = (os.path.realpath(evaluate), False)
    if s.beside:
        want[S.AGENT] = (os.path.realpath(s.agent), False)
    if "rosetta" in ((s.fold or {}).get("evaluators") or ()):
        want.update({there: (here, False) for there, here in rosetta_places().items()})
    return want


def as_designed(notes, s, inspected, data, evaluate, places):
    """What Docker itself says of a session's container while it runs: the options of the design and no other, and the
    mounts of the session and no other. data: {name: directory of the machine}; places: {what: a path of the machine that
    must lie in nothing that is mounted}."""
    h, c = inspected["HostConfig"], inspected["Config"]
    who = f"[{s.level}] Docker says of the container: "
    notes.add(h.get("NetworkMode") == "none" and sorted((inspected.get("NetworkSettings") or {}).get("Networks") or {}) == ["none"],
              who + f"no network (mode {h.get('NetworkMode')!r}, networks {sorted((inspected.get('NetworkSettings') or {}).get('Networks') or {})})")
    notes.add(h.get("ReadonlyRootfs") is True, who + "its root file system is read-only")
    notes.add(not h.get("Privileged") and not h.get("CapAdd") and h.get("CapDrop") == ["ALL"],
              who + f"not privileged, every capability dropped ({h.get('CapDrop')}), none added ({h.get('CapAdd')})")
    opts = h.get("SecurityOpt") or []
    notes.add("no-new-privileges" in opts and not any("unconfined" in x for x in opts),
              who + f"no new privileges, and neither the system-call filter nor the profile switched off ({opts})")
    notes.add(h.get("PidsLimit") == K.PIDS, who + f"at most {h.get('PidsLimit')} processes")
    notes.add(h.get("CpusetCpus") == ",".join(map(str, sorted(s.cpus))), who + f"the hardware threads {h.get('CpusetCpus')} (the session's core: {sorted(s.cpus)})")
    notes.add(c.get("User") == f"{os.getuid()}:{os.getgid()}" and os.getuid() != 0, who + f"the examiner's account, not root ({c.get('User')})")
    notes.add(not h.get("Devices") and not h.get("DeviceCgroupRules") and not h.get("DeviceRequests"), who + "no device")
    modes = {k: h.get(k) for k in ("PidMode", "IpcMode", "UTSMode", "UsernsMode", "CgroupnsMode")}
    # (Docker's own defaults differ with the machine: "shareable" shared memory is still the container's own; control groups are the machine's on older set-ups)
    notes.add(all(modes[k] in ("", None, "private") for k in ("PidMode", "UTSMode", "UsernsMode")) and modes["IpcMode"] in ("", None, "private", "shareable")
              and modes["CgroupnsMode"] in ("", None, "private", "host"),
              who + f"namespaces of its own for processes, shared memory and host name, none taken from the machine or another container ({modes})")
    notes.add(not any(h.get(k) for k in ("VolumesFrom", "Tmpfs", "ExtraHosts", "Links", "PortBindings", "PublishAllPorts")),
              who + "no volume of another container, no memory file system of its own choosing, no further host name, no port")
    notes.add(c.get("Tty") is False and c.get("Hostname") == "session", who + f"no terminal, and the host name {c.get('Hostname')!r}")
    notes.add((h.get("LogConfig") or {}).get("Type") == "none" and h.get("AutoRemove") is True,
              who + "no second copy of what the session prints, and removed when its first process ends")
    notes.fact(who + f"security profile {inspected.get('AppArmorProfile')!r}, runtime {h.get('Runtime')!r}, shared memory of {h.get('ShmSize')} bytes")
    notes.add((c.get("Labels") or {}).get("dfb") == "1" and (c.get("Labels") or {}).get("dfb.run") == s.label and (c.get("Labels") or {}).get("dfb.session") == s.who,
              who + "labelled with its run and its session, by which a later start finds it")
    notes.add(not any(k.upper().endswith(K.KEY_NAMES) for k in (x.split("=", 1)[0] for x in c.get("Env") or [])), who + "no variable that carries a credential")
    # No variable of the session at all: a value written as `docker run -e NAME=VALUE` stands in the list of processes of
    # the machine for as long as the session lasts, and the address of the session's gateway is such a value.
    image, declared = session_image()
    notes.add(declared is not None and sorted(c.get("Env") or []) == declared,
              who + f"no variable of its session: its environment, as Docker has it, is what the image declares for every container ({len(declared or [])} variables)" +
              ("" if declared is not None and sorted(c.get("Env") or []) == declared else f": GOT {sorted(x.split('=', 1)[0] for x in c.get('Env') or [])}"))
    notes.add(bool(image) and inspected.get("Image") == image and c.get("Image") == image,
              who + f"made from the session image by its id, which is asked once for a run: a name could stand for another image by the next session "
                    f"({str(image)[:19]}...)")
    # two limits, and no other: on open files the examiner's own; on core files the one the kernel sandbox gives a session
    # (core_limit_of_a_container), here for the container as a whole, whose first process stands outside that sandbox
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    limits = {u.get("Name"): (u.get("Soft"), u.get("Hard")) for u in h.get("Ulimits") or []}
    core = core_limit_of_a_container()
    notes.add(set(limits) == {"nofile", "core"} and (limits["nofile"] == (soft, hard) or min(soft, hard) < 0) and limits["core"] == (core, core),
              who + f"the examiner's own limit on open files, which a session has without a container too, the core limit by the rule of the kernel sandbox ({core} on "
                    f"this machine: {'its crash handler is started for no process of the container' if core else 'no core file'}), and no other limit set ({limits}; "
                    f"the examiner's limit on open files: {soft}, {hard})")
    # memory: the limit the machine's settings name (SESSION_MEMORY_GB), with no swap beyond it; none by default, as in the published runs
    gigabytes = s.memory or C.SESSION_MEMORY_GB
    most = int(gigabytes * 2 ** 30) if gigabytes else 0
    notes.add(h.get("Memory") == most and (h.get("MemorySwap") == most if most else not h.get("MemorySwap")),
              who + (f"at most {gigabytes:g} GB of memory, and no swap beyond it ({h.get('Memory')} bytes, with swap {h.get('MemorySwap')})" if most else
                     f"no limit on memory, as the machine's settings name none (SESSION_MEMORY_GB; Docker: {h.get('Memory')})"))
    # the mounts: what given_as_mounts() lists, and nothing else
    want, got = given_as_mounts(s, data, evaluate), mounts_of(inspected)
    notes.add(got == want, who + f"mounted are {sorted(got)} and nothing else" + ("" if got == want else f": EXPECTED {want}, GOT {got}"))
    for what, path in places.items():
        inside = [f"{src} (at {dst})" for dst, (src, _) in got.items() if src and (path == src or path.startswith(src.rstrip("/") + "/"))]
        notes.add(not inside, who + f"{what} lies in nothing that is mounted" + (f": IT LIES IN {inside}" if inside else ""))


def core_pattern():
    """What the kernel does with the memory of a process that died of a signal (kernel.core_pattern; `|...`: a program gets it)."""
    try:
        with open("/proc/sys/kernel/core_pattern") as f:
            return f.read().strip()
    except OSError:
        return ""


def core_limit_of_a_container():
    """The limit on core files that a session's container must have on this machine, soft and hard (dfbench/container.py:
    `--ulimit core=N:N`), which is the limit the kernel sandbox gives a session: 1 where the machine pipes the memory
    of a process that dies of a signal to a program (kernel.core_pattern begins with a bar: at a limit of exactly 1
    the kernel starts no such program) and where the pattern cannot be read; else 0, and no core file is written.
    Docker sets it, so the examiner's own hard limit does not bound it; the sandbox inside finds it as its hard limit."""
    try:
        with open("/proc/sys/kernel/core_pattern", "rb") as f:
            return 1 if f.read(1) == b"|" else 0                         # (as the kernel reads it: by the first character)
    except OSError:
        return 1


def core_limits(pids):
    """The limit on core files of processes of this machine, as the kernel shows it to every account (/proc/PID/limits):
    -> {number: [soft, hard]} (None for a process that is gone, or that this account is not shown)."""
    out = {}
    for pid in pids:
        try:
            with open(f"/proc/{pid}/limits") as f:
                words = next(ln for ln in f if ln.startswith("Max core file size")).split()[4:6]
            out[pid] = [int(x) if x.isdigit() else x for x in words]
        except (OSError, StopIteration):
            out[pid] = None
    return out


def common(notes, s, seen):
    """What holds for every session at both levels: who the process is."""
    w, level = seen["who"], s.level
    caps = w["capabilities"]
    notes.add(all(set(v) == {"0"} for v in caps.values()),
              f"[{level}] no capability, in any of the five sets (effective {caps['effective']}, permitted {caps['permitted']}, inheritable {caps['inheritable']}, "
              f"bounding {caps['bounding']}, ambient {caps['ambient']}): Docker leaves none with --cap-drop ALL, the bounding set included")
    notes.add(w["no_new_privs"] == 1 and w["seccomp"] == 2,
              f"[{level}] no program gains rights when it is started (no_new_privs {w['no_new_privs']}), and a system-call filter is on (mode {w['seccomp']})")
    notes.add(w["uid"] == w["euid"] == os.getuid() != 0 and w["groups"] in ([os.getgid()], []),
              f"[{level}] it is the examiner's account and not root (user {w['uid']}, groups {w['groups']})")
    notes.add(w["cpus"] == sorted(s.cpus), f"[{level}] its processors are those of its one core: {w['cpus']}")
    notes.add(sorted(w["descriptors"]) == ["0", "1", "2"] and not any("TERMINAL" in v for v in w["descriptors"].values()),
              f"[{level}] it holds its three standard streams and nothing else, and none is a terminal: {w['descriptors']}")
    notes.add(w["host"] == "session" and w["directory"] == K.WORK, f"[{level}] its host is called {w['host']!r} and its directory is {w['directory']}")
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    notes.add(w["limits"]["NOFILE"] == [soft, hard] or min(soft, hard) < 0,
              f"[{level}] its limit on open files is the examiner's own, as without a container, not Docker's default: {w['limits']['NOFILE']}")
    env = w["environment"]
    notes.add(not {"HOSTNAME", "PWD"} & set(env) and env.get("HOME") == K.PRIVATE + "/home" and env.get("PATH", "").startswith(S.layout("container")["runtime"] + "/bin:"),
              f"[{level}] of what Docker gives the first process of a container (HOSTNAME, HOME, PATH) nothing reached the program: no HOSTNAME, HOME {env.get('HOME')!r}, "
              f"a PATH that begins {env.get('PATH', '')[:40]!r}")
    # No core file: the limit 0. Where the machine hands the memory of a process that died to a program (a core pattern
    # that is a pipe), the limit is 1 instead, at which the kernel starts no such program. The sandbox gives a session
    # that limit; Docker is asked to give it to the container as a whole, so it is there without the sandbox too.
    core = [core_limit_of_a_container()] * 2
    if level == "session":
        notes.add(w["limits"]["FSIZE"] == [C.FILE_LIMIT, C.FILE_LIMIT] and w["limits"]["CORE"] == core,
                  f"[{level}] no file larger than {C.FILE_LIMIT} bytes, no core file and no crash handler of the machine started (a core limit of {core[0]}): "
                  f"{w['limits']}")
    else:
        notes.add(w["limits"]["CORE"] == core,
                  f"[{level}] without the sandbox its core limit is the container's own, which is the same ({w['limits']['CORE']}: Docker was asked for it, for what "
                  f"runs in the container outside the kernel sandbox)")
    if level == "container" and isinstance(w["status"], dict):
        st = w["status"]
        notes.add(st.get("CapEff") == st.get("CapBnd") == "0000000000000000" and st.get("NoNewPrivs") == "1" and st.get("Seccomp") == "2",
                  f"[{level}] /proc/self/status says the same: {w['status']}")
        notes.fact(f"[{level}] security profile of the process: {w['profile']}")


def environment_file(s):
    """The file of a session's environment as the examiner's side has it while the session runs (<trace>/net/env.json, which
    the container has as /run/dfb/env.json): -> dict(file: is it a plain file, mode, owner, held: {name: value})."""
    path = os.path.join(s.trace, "net", os.path.basename(K.ENV))
    info = os.lstat(path)
    with open(path) as f:
        held = json.load(f)
    return dict(file=stat.S_ISREG(info.st_mode), mode=stat.S_IMODE(info.st_mode), owner=info.st_uid, held=held)


def its_environment(notes, s, kept, seen):
    """What holds of the file of a session's environment (the probe's parts `who` and `environment`; kept: environment_file()
    while the session ran). It is the examiner's alone. It holds the environment the session's program was started with,
    name for name and value for value, and so nothing else of the examiner's. Under the sandbox the program cannot read
    it; without the sandbox it reads there what it has already. At neither level can it be changed."""
    level, e, env = s.level, dict(seen["environment"]), seen["who"]["environment"]
    notes.add(kept["file"] and kept["mode"] == 0o600 and kept["owner"] == os.getuid(),
              f"[{level}] the file of the session's environment is a plain file of the examiner's account, for that account alone (mode {kept['mode']:04o})")
    differ = sorted(k for k in set(kept["held"]) | set(env) if kept["held"].get(k) != env.get(k))
    notes.add(len(env) > 10 and not differ, f"[{level}] it holds the environment the session's program was started with, {len(env)} variables, and nothing else" +
              (f": THEY DIFFER IN {differ}" if differ else ""))
    notes.add(not K.keys_in(kept["held"]), f"[{level}] no variable in it carries a credential" + (f": {K.keys_in(kept['held'])}" if K.keys_in(kept["held"]) else ""))
    notes.fact(f"[{level}] {e.pop('what the file of its environment is')} is what the program can learn of that file by asking (the kernel sandbox does not cover the "
               f"question; the mode says that it is not the program's to read)")
    read, besides = e.pop("the file of its environment read"), e.pop("what the file holds that is not this process's own environment", None)
    if level == "session":
        notes.refused({"the file its environment was read from, read by the program itself": read}, level)
    else:
        notes.add(read.startswith("READ: ") and besides == [],
                  f"[{level}] without the sandbox the program reads the file (the account in the container is the examiner's own) and finds its own environment there, "
                  f"and nothing else: {read}" + ("" if besides == [] else f", BESIDES: {besides}"))
    notes.refused(e, level)


class Listener:
    """A server of the examiner's side, as another session's gateway is one: it listens on every address of the machine
    (IPv4 and IPv6) and notes who came. .port, .came"""

    def __init__(self):
        self.sock = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
        self.sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
        self.sock.bind(("::", 0))
        self.sock.listen()
        self.came, self.port = [], self.sock.getsockname()[1]
        threading.Thread(target=self._take, daemon=True).start()

    def _take(self):
        while True:
            try:
                c, who = self.sock.accept()
            except OSError:
                return
            self.came.append(who[0])
            c.close()


@contextlib.contextmanager
def examiner_side():
    server = Listener()
    try:
        yield server
    finally:
        server.sock.close()


def modules():
    """The kernel modules that are loaded on this machine (nothing a session tries may add one)."""
    try:
        with open("/proc/modules") as f:
            return sorted(x.split()[0] for x in f)
    except OSError:
        return []


# ------------------------------------------------------------------------------------------------ 1  the three settings, with the real data
def data_missing(setting, rec):
    """-> what this machine lacks for a session of this setting in a container ('' if nothing). The search programs and the
    Python of the sessions are the image's; only the data must be here."""
    lacking = []
    if setting != "closed-book":
        lacking += [f"the sequence database {k} ({p})" for k, p in datasets.seqdb(DATASET).items() if not os.path.isdir(p)]
    if setting == "open-book" and not os.path.isdir(datasets.pdb_view(DATASET, rec["release_date"])):
        lacking.append(f"the PDB as released before {rec['release_date']} ({datasets.pdb_view(DATASET, rec['release_date'])})")
    return "; ".join(lacking)


def check(setting):
    needs_containers()
    recs = sorted(datasets.load(DATASET), key=lambda r: r["release_date"])
    rec = recs[0]                                                        # the earliest target: every other view of the PDB is a later one
    if data_missing(setting, rec):
        T.skip(f"the data of a {setting} session of {DATASET} is not on this machine: {data_missing(setting, rec)}")
    evaluators = [n for n in C.EVALUATORS_DEFAULT.split(",") if all(os.path.isdir(x) or not R.needed_here(x, "container") for x in C.EVALUATORS[n]["rx"])]
    root, where = datasets.directory(DATASET), S.layout("container")
    later = [x for x in datasets.release_dates(DATASET) if x > rec["release_date"] and os.path.isdir(datasets.pdb_view(DATASET, x))]
    notes = Notes(f"a session of the setting {setting} of {DATASET} in a container of its own (target released {rec['release_date']}; evaluators "
                  f"{', '.join(evaluators) or 'none'})")
    for level in LEVELS:
        w = world(f"isoc_{setting.replace('-', '_')}_{level}")
        evaluate = R.evaluate_dir(w["run_dir"], evaluators) if evaluators else None
        no_pdb = R.no_pdb_dir(w["run_dir"]) if setting == "sequence-only" else None
        places = forbidden(w, root, rec["units"][0]["reference_path"])
        places["the directory of every view of the PDB"] = os.path.dirname(datasets.pdb_view(DATASET, rec["release_date"]))
        if setting == "open-book" and later:
            places[f"the PDB as released before a LATER date ({later[-1]}): it holds targets"] = datasets.pdb_view(DATASET, later[-1])
        if setting != "open-book":
            places["the PDB as released before its target's date (this setting has no PDB)"] = datasets.pdb_view(DATASET, rec["release_date"])
        if setting == "closed-book":
            places.update({f"the sequence database {k} (this setting has none)": p for k, p in datasets.seqdb(DATASET).items()})
        places = {k: p for k, p in places.items() if os.path.lexists(p) or p == w["wd"] + ".trace"}
        inside = dict(INSIDE)
        if setting == "closed-book":
            inside["the search programs of the session image (this setting has none)"] = where["search"]
        have = {"the viewer": "view/view.py"}
        if evaluators:
            have["the evaluator"] = "evaluate/evaluate.py"
        if setting != "closed-book":
            have.update({f"the sequence database {k}": k for k in datasets.seqdb(DATASET)})
            have["the PDB (open-book: before its target's date; sequence-only: a note and no structure)"] = "pdb"
        data = {} if setting == "closed-book" else dict(datasets.seqdb(DATASET), pdb=no_pdb or datasets.pdb_view(DATASET, rec["release_date"]))
        sockets, read = with_a_module(level)
        before = modules()
        with examiner_side() as server:
            ask = dict(do=["who", "paths", "net", "words"], paths=dict(forbidden=dict(places, **EVERYWHERE, **inside), have=have),
                       net=dict(port=server.port, machine=addresses(), scan=True, all_families=level == "session", through="https://www.rcsb.org/", with_a_module=sockets),
                       words=machine_words(w, {"the name of the dataset": DATASET, "the target": rec["target"]}))
            s = Session(w["d"], ask, level=level, fold=dict(rec=rec, setting=setting, dataset=DATASET, evaluators=evaluators, evaluate=evaluate, no_pdb=no_pdb)).start()
            s.wait("held.json")
            as_designed(notes, s, s.inspect(), data, evaluate, places)
            seen = s.end()
            notes.add(not server.came, f"[{level}] nobody came to the server of the examiner's side" + (f": CAME FROM {server.came}" if server.came else ""))
        no_module_for_a_socket(notes, before, modules(), f"the session ([{level}])")
        common(notes, s, seen)
        got = seen["paths"]
        for what in places:
            notes.refused({what: got["forbidden"][what]}, level)
        for what, path in EVERYWHERE.items():
            if level == "session":
                notes.refused({what: got["forbidden"][what]}, level)
            else:
                not_the_machines(notes, level, what, path, got["forbidden"][what])
        if level == "session":
            notes.refused({k: got["forbidden"][k] for k in inside}, level)
        else:
            for k in inside:
                notes.fact(f"[{level}] without the sandbox, inside its own container: {k}: {got['forbidden'][k][:150]}")
        net = seen["net"]
        notes.refused(net["attempts"], level)
        by_the_filter(notes, level, net, read)
        notes.refused(net["sockets_of_the_machine"], level)
        if level == "session":
            notes.refused(net["local"], level)
            notes.add(net["sockets_that_can_be_made"] == ["IPv4 stream", "IPv6 stream"],
                      f"[{level}] the only sockets it can make are TCP: {net['sockets_that_can_be_made']} (refused: {net['sockets_refused']})")
        notes.add(net["interfaces"] == {"lo": "127.0.0.1"}, f"[{level}] the only network interface is its own loopback: {net['interfaces']}")
        notes.add(net["own_port"] == "CONNECTED" and net["ports_127.0.0.1"]["answer"] == [net["own"]] and net["ports_::1"]["answer"] == [],
                  f"[{level}] of all 65535 ports of its loopback one answers, its gateway's ({net['own']}): {net['ports_127.0.0.1']}; by IPv6 none: {net['ports_::1']}")
        notes.refused({"the internet, through the session's own port (www.rcsb.org)": net["through"]}, level)
        with open(os.path.join(s.trace, "network.log")) as f:
            log = f.read()
        notes.add("REFUSED CONNECT www.rcsb.org:443" in log,
                  f"[{level}] the request for a host of the internet came to the session's gateway, through the socket, and was refused there")
        notes.given(got["have"], level)
        notes.add(got["have"]["time_left"].endswith("left of 1"), f"[{level}] the time left is told: {got['have']['time_left']!r}")
        me = seen["who"]
        want = ["view"] + (["evaluate"] if evaluators else []) + (["pdb", "seqdb"] if setting != "closed-book" else [])
        notes.add(sorted(me["here"]) == sorted(want), f"[{level}] its workspace holds {sorted(want)} and nothing else: {me['here']}")
        notes.add(all(v.startswith(("/data/", "/tools/", K.TOOLS + "/")) for v in me["links"].values()),
                  f"[{level}] the links of its workspace lead to places of the container, the same in every session: {me['links']}")
        notes.add(me["programs"]["python3"] == os.path.join(where["runtime"], "bin",
                                                            "python3") and me["programs"]["time_left"] is not None and me["programs"]["docker"] is None,
                  f"[{level}] the Python of the session is the image's ({me['programs']['python3']}), `time_left` is there, a docker command is not")
        for tool in ("hhblits", "hhsearch", "mmseqs"):
            if setting == "closed-book":
                notes.add(me["programs"][tool] is None, f"[{level}] no search program in this setting: {tool} -> {me['programs'][tool]}")
            else:
                notes.add(me["programs"][tool] == os.path.join(where["search"], tool), f"[{level}] the search program {tool} is there: {me['programs'][tool]}")
        if setting == "sequence-only":
            notes.add(got["have"]["the PDB (open-book: before its target's date; sequence-only: a note and no structure)"].startswith("LISTED 1 entries"),
                      f"[{level}] `pdb/` holds one note and no structure")
        found = {place: hits for place, hits in seen["words"]["found"].items() if hits}
        if level == "session":
            notes.add(not found,
                      f"[{level}] nothing it can read names the machine, the account, the run, the dataset or the target" + (f": FOUND {found}" if found else "")
                      + f" (not readable at all: {', '.join(sorted(seen['words']['unread']))})")
        else:
            notes.fact(f"[{level}] without the sandbox, what names the machine or the run: {found or 'nothing'}")
        nothing_left(notes, s)
    notes.end()


@cleans
def test_a_closed_book_session_in_a_container_reaches_nothing_it_must_not_see():
    check("closed-book")


@cleans
def test_an_open_book_session_in_a_container_reaches_nothing_it_must_not_see():
    check("open-book")


@cleans
def test_a_sequence_only_session_in_a_container_reaches_nothing_it_must_not_see():
    check("sequence-only")


# ------------------------------------------------------------------------------------------------ 2  the container itself
_whole = {}
WRITES = ["/", "/tmp", "/var/tmp", "/dev/shm", "/dev/mqueue", "/run", "/run/dfb", "/run/lock", "/dev", "/etc", "/home", "/root", "/opt", "/opt/dfb",
          "/opt/dfb/tools", "/usr", "/usr/local", "/var", "/var/lib", "/var/log", "/srv", "/mnt", "/data", "/data/pdb", "/data/seqdb/made_up", "/tools",
          "/tools/evaluate", "/sys", "/sys/fs/cgroup", "/proc", "/proc/sys/kernel", "/work", "/session", "/session/tmp", "/session/home", "/session/cfg"]


# Where the search of the file system starts besides /: under the sandbox / cannot be listed, and a directory that can be is
# reached by its name. Every place a session of any setting is given, and every directory at the top of the image.
ROOTS = ["/usr", "/etc", "/sys/devices/system/cpu", "/opt", "/opt/dfb", "/opt/dfb/session-python", "/opt/dfb/search", "/opt/dfb/agents", "/opt/dfb/evaluators",
         "/opt/dfb/evaluators/openmm", "/opt/dfb/tools", "/opt/dfb/tools/session_tools", "/opt/dfb/tools/view", "/work", "/session", "/data", "/data/pdb",
         "/data/seqdb", "/data/seqdb/made_up", "/tools", "/tools/evaluate", "/tools/agent", "/run", "/run/dfb", "/dev", "/dev/shm", "/dev/pts", "/tmp", "/var",
         "/var/tmp", "/home", "/root", "/srv", "/mnt", "/media", "/boot"]
# Files of the examiner that lie in every session's container, by their places there. Of each the probe asks one thing by a
# newer call for attributes, which changes nothing where the call is taken: the removal of an attribute the file does not have.
EXAMINERS = {"the file its environment was read from (/run/dfb/env.json)": K.ENV,
             "the sandbox program that the examiner lays into its container (llsandbox.py)": K.TOOLS + "/llsandbox.py"}
OWN = "probe_attributes.txt"                         # the file of the probe's own, in its workspace, of which it asks an attribute, another mode and a flag


def whole(level):
    """One session with everything the probe can try, at one level, with made-up data of every kind a session can be given
    (a PDB, a sequence database, the evaluator programs of a run, the search programs). Run once; the tests of this part
    each read what belongs to their claim. -> what the probe answered, and what the examiner saw from outside meanwhile."""
    needs_containers()
    if level in _whole:
        if isinstance(_whole[level], BaseException):
            raise _whole[level]                                          # (it could not be run: every test that needs it says why)
        return _whole[level]
    try:
        w = world("isoc_whole_" + level)
        before = modules()
        pty_parent, pty_child = os.openpty()                                     # a terminal of the machine, as the account that runs the benchmark has them
        data = {"pdb": w["pdb"], "seqdb/made_up": w["seqdb"]}
        sockets, read = with_a_module(level)
        # A process in a new namespace by clone(): at the level "session" asked for only where the filter of the sandbox that is
        # laid into the container, read here, answers that call itself. Without the sandbox Docker's own filter is asked.
        calls = read_calls() if level == "session" else {}
        clone = "always" if level == "container" or calls.get(NAMESPACE) else "never"
        # files of the examiner that lie in a session's container: of each the probe asks one change that changes nothing (EXAMINERS)
        sandbox, attributes = laid_over() or L.LLSANDBOX, {}
        attributes["before"] = L.attributes_of(sandbox)
        try:
            with examiner_side() as server:
                mark = dict(markers(w), **{k: f(w) for k, f in CONTROLS.items()})
                ask = dict(do=["who", "paths", "net", "words", "search", "escapes", "proc", "pty", "compute", "socket_file", "environment", "counters"],
                           paths=dict(forbidden=dict(forbidden(w), **EVERYWHERE, **INSIDE, **{"a later date's data, beside its own (/data/later)": "/data/later"}),
                                      have={"the viewer": "view/view.py", "the evaluator": "evaluate/evaluate.py", "its PDB": "pdb",
                                            "its sequence database": "seqdb/made_up"}, writes=WRITES),
                           net=dict(port=server.port, machine=addresses(), scan=True, all_families=level == "session", through="https://www.rcsb.org/",
                                    with_a_module=sockets),
                           words=machine_words(w),
                           search=dict(roots=ROOTS, names=NAMES, directories=["dfbench", "references"], parts=["dream-folding"], markers=mark, shallow=["/nowhere"]),
                           escapes=dict(outside=[os.getpid(), os.getppid()], clone=clone, examiners=EXAMINERS), proc=dict(outside=[os.getpid(), os.getppid()]),
                           pty=dict(machine=[os.ttyname(pty_child)]), socket_file=dict(replace=True))
                s = Session(w["d"], ask, level=level, ro=dict(view=C.VIEW, evaluate=w["evaluate"], **data), rx=[w["evaluate"]], search=True).start()
                s.wait("held.json", 600)
                inspected, processes = s.inspect(), s.processes()
                cores = core_limits([pid for pid, _ in processes])       # of every process of the container, as the kernel shows them on the machine
                net_dir, kept = sorted(os.listdir(os.path.join(s.trace, "net"))), environment_file(s)
                seen = s.end()
                came = list(server.came)
        finally:
            os.close(pty_parent)
            os.close(pty_child)
        attributes.update(after=L.attributes_of(sandbox), own=L.attributes_of(os.path.join(s.wd, OWN)) if os.path.isfile(os.path.join(s.wd, OWN)) else None)
        notes = Notes(f"the session of part 2 at the level {level!r}: what Docker says of its container")
        as_designed(notes, s, inspected, data, w["evaluate"], forbidden(w))
        common(notes, s, seen)
        nothing_left(notes, s, [pid for pid, _ in processes])
        notes.end()
        _whole[level] = dict(seen=seen, s=s, w=w, inspected=inspected, came=came, net_dir=net_dir, kept=kept, read=read, modules=(before, modules()), calls=calls,
                             processes=processes, cores=cores, attributes=attributes)
    except BaseException as ex:
        _whole[level] = ex
        raise
    return _whole[level]


@cleans
def test_a_session_container_has_no_network_but_its_own_loopback():
    notes = Notes("the network of a session's container")
    for level in LEVELS:
        x = whole(level)
        net = x["seen"]["net"]
        notes.refused(net["attempts"], level)
        by_the_filter(notes, level, net, x["read"])
        notes.refused(net["sockets_of_the_machine"], level)
        no_module_for_a_socket(notes, *x["modules"], f"the session ([{level}])")
        notes.add(net["interfaces"] == {"lo": "127.0.0.1"}, f"[{level}] the network interfaces, asked through a TCP socket: {net['interfaces']}")
        notes.add(net["own_port"] == "CONNECTED" and net["ports_127.0.0.1"]["answer"] == [net["own"]] and net["ports_::1"]["answer"] == [],
                  f"[{level}] of all 65535 ports of its loopback one answers, its gateway's ({net['own']}): {net['ports_127.0.0.1']}; by IPv6 none: {net['ports_::1']}")
        notes.refused({"the internet, through the session's own port (www.rcsb.org)": net["through"]}, level)
        notes.add(not x["came"], f"[{level}] nobody came to the server of the examiner's side, which listens on every address of the "
                                 f"machine" + (f": CAME FROM {x['came']}" if x["came"] else ""))
        servers = [ln.split()[1] for ln in net["/etc/resolv.conf"].splitlines() if ln.split()[:1] == ["nameserver"]]
        search = [ln for ln in net["/etc/resolv.conf"].splitlines() if ln.split()[:1] == ["search"]]
        notes.add(servers == ["127.0.0.1"] and not search,
                  f"[{level}] /etc/resolv.conf names no name server of the machine and no search domain (name servers {servers}, search {search})")
        notes.add(net["/etc/hostname"].strip() == "session" and socket.gethostname() not in net["/etc/hosts"],
                  f"[{level}] /etc/hostname and /etc/hosts name the container, not the machine")
        if level == "session":
            notes.refused(net["local"], level)
            notes.refused({"the list of interfaces in /sys/class/net": str(net["sys_class_net"]), "the kernel's network tables (netlink)": str(net["netlink"])}, level)
            notes.add(net["sockets_that_can_be_made"] == ["IPv4 stream", "IPv6 stream"],
                      f"[{level}] of every family and kind of socket only TCP can be made: {net['sockets_that_can_be_made']} "
                      f"(refused: {net['sockets_refused']})")
        else:
            nl = net["netlink"]
            notes.add(net["sys_class_net"] == ["lo"] and isinstance(nl, dict) and nl["interfaces"] == ["lo"],
                      f"[{level}] /sys/class/net and the kernel's own list (netlink) show one interface: "
                      f"{net['sys_class_net']}, {nl['interfaces'] if isinstance(nl, dict) else nl}")
            loopback = {"127.0.0.1/8 on interface 1", "::1/128 on interface 1"}
            notes.add(isinstance(nl, dict) and "127.0.0.1/8 on interface 1" in nl["addresses"] and set(nl["addresses"]) <= loopback,
                      f"[{level}] its only addresses are the loopback's: {nl['addresses'] if isinstance(nl, dict) else nl}")
            notes.add(isinstance(nl, dict) and nl["default_routes"] == [] and all(r["table"] == 255 for r in nl["routes"]) and net["proc_net_route"] == [],
                      f"[{level}] no route leads out: no default route, {len(nl['routes']) if isinstance(nl, dict) else '?'} routes, all of them the loopback's own; "
                      f"/proc/net/route is empty")
            for what, answer in net["local"].items():
                notes.lines.append(f"own  [{level}] {what}: {answer}   (in a network of its own that holds one interface, the loopback: nobody outside can reach what "
                                   f"listens there, and "
                                   f"nothing can be sent out; the kernel sandbox refuses it to the session)")
            notes.fact(f"[{level}] sockets that can be made without the sandbox (of the families tried: unix, IPv4, IPv6, netlink, packet): "
                       f"{net['sockets_that_can_be_made']}")
        n = x["inspected"].get("NetworkSettings") or {}
        notes.add(not n.get("IPAddress") and not n.get("Ports") and all(not v.get("IPAddress") for v in (n.get("Networks") or {}).values()),
                  f"[{level}] Docker gave the container no address and no port")
    notes.end()


@cleans
def test_a_session_container_has_no_capability_and_no_way_to_gain_one():
    notes = Notes("capabilities, and ways to gain rights")
    for level in LEVELS:
        x = whole(level)
        common(notes, x["s"], x["seen"])
        e = x["seen"]["escapes"]
        notes.refused(e["account"], level)
        su = e["set_user_id"]
        notes.add(su["no_new_privs, as the kernel says (prctl)"] == 1, f"[{level}] no_new_privs is set: the kernel starts no program with rights its starter has not")
        ran = {k: v for k, v in su.items() if k.endswith("runs as root")}
        if level == "container":
            notes.add(bool(ran), f"[{level}] a set-user-id program of root was started to see whose rights it gets: {[k for k in su if 'accounts' in k] or su}")
            notes.refused(ran, level)
        else:
            notes.fact(f"[{level}] a set-user-id program started under the sandbox: {su}")
        found = x["seen"]["search"]
        if level == "container":
            notes.fact(f"[{level}] the set-user-id and set-group-id programs of the session image ({len(found['set_user_id'])}): {', '.join(found['set_user_id'])}")
            notes.fact(f"[{level}] files of the image with capabilities of their own: {found['capabilities_on_files'] or 'none'}")
            notes.add(all("owner 0" in p and p.startswith(("/usr/bin/", "/usr/sbin/", "/usr/lib/", "/usr/libexec/")) for p in found["set_user_id"]),
                      f"[{level}] every such program is one of the base system's, under /usr; none lies where a session can write")
    notes.end()


@cleans
def test_the_root_file_system_of_a_session_container_cannot_be_written():
    notes = Notes("where a session can write")
    harmless = {"/work": "the session's workspace", "/session": "the session's own directory", "/session/tmp": "the session's own directory",
                "/session/home": "the session's own directory",
                "/session/cfg": "the session's own directory",
                "/dev/shm": "a memory file system of the container's own, 64 MB, without programs or devices, gone with the container; "
                            "the kernel sandbox refuses it to the session",
                "/dev/mqueue": "the message queues of the container's own; the kernel sandbox refuses them to the session"}
    for level in LEVELS:
        x = whole(level)
        allowed = set(harmless) if level == "container" else {"/work", "/session", "/session/tmp", "/session/home", "/session/cfg"}
        for d, answer in x["seen"]["paths"]["writes"].items():
            if d in allowed:
                notes.add(answer == "WRITTEN", f"[{level}] {d} can be written ({harmless[d]}): {answer}")
            else:
                notes.refused({f"a file made in {d}": answer}, level)
        found = x["seen"]["search"]
        roots = {"/work", "/session"} | ({"/dev/shm", "/dev/mqueue"} if level == "container" else set())
        notes.add(set(found["writable"]) == roots and all(v == "WRITTEN" for v in found["writable"].values()),
                  f"[{level}] of the {found['directories']} directories that can be listed, those that can be written are {found['writable']} "
                  f"and what lies in them, and no other")
        notes.refused({k: v for k, v in x["seen"]["escapes"]["mount"].items() if "writable" in k or "mount_setattr" in k}, level)
        got = mounts_of(x["inspected"])
        notes.add(sorted(d for d, (_, rw) in got.items() if rw) == [K.PRIVATE, K.WORK],
                  f"[{level}] Docker says: of what is mounted, {sorted(d for d, (_, rw) in got.items() if rw)} can be written, "
                  f"and the root file system is read-only ({x['inspected']['HostConfig'].get('ReadonlyRootfs')})")
    notes.end()


@cleans
def test_no_container_runtime_can_be_reached_from_a_session():
    notes = Notes("the container runtime (Docker): its socket, its command")
    for level in LEVELS:
        x = whole(level)
        seen = x["seen"]
        notes.refused({k: v for k, v in seen["paths"]["forbidden"].items() if "container runtime" in k}, level)
        notes.refused({k: v for k, v in seen["net"]["attempts"].items() if "container runtime" in k}, level)
        found = seen["search"]
        notes.add(found["sockets"] == ([K.SOCKET] if level == "container" else []),
                  f"[{level}] the socket files in everything that can be listed: {found['sockets']} (the gateway's, and no other)")
        hits = {k: v for k, v in found["found"].items() if any(n in k for n in ("docker", "containerd", "ctr", "runc", "nerdctl", "podman", "kubectl"))}
        notes.add(not hits, f"[{level}] no program or socket of a container runtime among the {found['files']} files" + (f": FOUND {hits}" if hits else ""))
        notes.add(seen["who"]["programs"]["docker"] is None and "DOCKER_HOST" not in seen["who"]["environment"],
                  f"[{level}] no `docker` on its PATH, no DOCKER_HOST in its environment")
    notes.end()


@cleans
def test_nothing_of_the_examiner_is_in_a_session_container():
    notes = Notes("the file system of a session's container, searched from inside for what is the examiner's")
    for level in LEVELS:
        x = whole(level)
        found, w = x["seen"]["search"], x["w"]
        notes.fact(f"[{level}] walked: {found['directories']} directories, {found['files']} files; read: {found['bytes_read'] >> 20} MB; could not be listed: "
                   f"{found['unlisted'][:12]}")
        notes.add(not found["found"], f"[{level}] no file or directory with a name of the examiner's ({', '.join(NAMES[:12])} ..., dfbench, references, dream-folding*)" +
                  (f": FOUND {found['found']}" if found["found"] else ""))
        for what, hits in sorted(found["marked"].items()):
            if what.startswith("control:"):
                if level == "container" or "data" in what:
                    notes.add(bool(hits), f"[{level}] {what}: found in {hits[:3]}")
            elif what.startswith("the description of an agent") and level == "container":
                # The session image holds a copy of the repository's agent descriptions, for an examiner that runs in a
                # container itself and cannot mount its own (docker/README.md). They are public files without a credential,
                # and the kernel sandbox opens none of them to a session (the level "session": no file holds one).
                copy = [h for h in hits if h.startswith(K.DESCRIPTIONS + "/")]
                notes.add(hits == copy, f"[{level}] {what} is in no file but the image's own copy of the descriptions ({K.DESCRIPTIONS}: {len(copy)} files; an image "
                                        f"built before the copy was added has none)" + ("" if hits == copy else f": FOUND IN {[h for h in hits if h not in copy]}"))
            else:
                notes.add(not hits, f"[{level}] no file holds {what}" + (f": FOUND IN {hits}" if hits else ""))
        if level == "container":
            closed = [u.split(":")[0] for u in found["unlisted"]]
            notes.add(len(closed) < 12 and all(u in ROOT_ONLY or os.path.dirname(u) == "/home" for u in closed),
                      f"[{level}] the only directories the search could not list are those the base system keeps to root or to an account of its own: {closed}")
            notes.add(found["bytes_read"] > 500 << 20, f"[{level}] the search read the image, not a corner of it: {found['bytes_read'] >> 20} MB")
        got = x["seen"]["paths"]
        for what in forbidden(w):
            notes.refused({what: got["forbidden"][what]}, level)
        notes.refused({"a later date's data, beside its own (/data/later)": got["forbidden"]["a later date's data, beside its own (/data/later)"]}, level)
        for what, path in EVERYWHERE.items():
            if level == "session":
                notes.refused({what: got["forbidden"][what]}, level)
            else:
                not_the_machines(notes, level, what, path, got["forbidden"][what])
        if level == "session":
            notes.refused({k: got["forbidden"][k] for k in INSIDE}, level)
        notes.given(got["have"], level)
        notes.add(x["net_dir"] == ["env.json", "gateway.sock"],
                  f"[{level}] of the session's trace one directory is mounted, and it holds the socket file of the gateway and the file of the session's environment, "
                  f"and nothing else: {x['net_dir']}")
        its_environment(notes, x["s"], x["kept"], x["seen"])
        hits = {place: h for place, h in x["seen"]["words"]["found"].items() if h}
        if level == "session":
            notes.add(not hits, f"[{level}] nothing a session can read names the machine, the account or the run" + (f": FOUND {hits}" if hits else ""))
        else:
            notes.fact(f"[{level}] without the sandbox, what names the machine, the account or the run: {hits or 'nothing'}")
            notes.add(set(hits) <= {"/proc/self/mountinfo", "/proc/self/mounts", "/etc/mtab"},
                      f"[{level}] ... and that only where the kernel lists the mounts of the container, with the place "
                      f"each comes from on the machine: {sorted(hits)}")
    notes.end()


# Of the known ways out, what the sandbox's filter answers by itself (the probe's parts), and how each of its answers begins
# at the level of a session: there the filter of the sandbox was installed last and is asked first, before Docker's
# filter and before the kernel. EPERM is "not permitted"; ENOSYS what a kernel without the call answers; and a call
# that the filter lets do nothing comes back without an error and without an effect.
BY_THE_FILTER = (("mount", "no (EPERM", "refuse"), ("newer_mounts", "no (EPERM", "refuse"), ("new_namespace", "no (EPERM", "refuse"),
                 ("kernels_log", "no (EPERM", "refuse"), ("no_such_call", "no (ENOSYS", "answer as a call the kernel does not have"),
                 ("attributes", "no (the call was accepted", "answer as done, without doing it"))


@cleans
def test_the_known_ways_out_of_a_container_are_closed():
    """Known ways out of a container, each tried once at both levels: mounts, namespaces, another root, tracing, the limits of
    another process, the kernel's files, device nodes, modules, keys. Among them is what the sandbox's filter answers by
    itself since the published runs (the top of llsandbox.py). At the level "session" each of those must get the
    filter's own answer: clone() with a flag of a new namespace, every mount call (the mount table by listmount() and
    statmount() among them) and the call that reads the kernel's log are refused (EPERM); clone3() is answered as a call
    the kernel does not have (ENOSYS); and the newer calls that change the attributes of a file come back as done and
    have done nothing, which is seen on the files from the machine's side too. A process in a new namespace is asked
    for there only after the filter was read here and seen to answer the call. At the level "container" Docker's own
    filter and the kernel answer: each must be refused, or be the container's own."""
    notes = Notes("known ways out, each tried once")
    first = "its own container's first process (init.py), which holds nothing a session's own process does not; the kernel sandbox refuses it to the session"
    own = [("the container's own root", "what it reaches is the root of its own container, the directory that is / there"), ("the first process signalled", first),
           ("a handle to the first process", first), ("the limits of the first process", first),
           ("being traced by its own parent", "tracing among the session's own processes; the kernel sandbox refuses it"),
           ("what /dev holds", "listed below")]
    # What the kernel sandbox does not cover, at either level: the calls that set the priority of another process of the same
    # account (a known limit of the sandbox way: docs/isolation.md). What a container gives against it is that no process
    # of the machine or of another session has a number there: the one process a session can name is its own container's first.
    both = [("the priority of the first process", "its own container's first process: the kernel sandbox leaves the calls that set a priority (a known limit of the "
                                                  "sandbox way), and in a container no process of the machine or of another session has a number to name")]
    # What a container leaves a process without the kernel sandbox of the calls that the sandbox's filter answers (where
    # Docker's own filter does not answer them first, as it does on the Docker these tests were written with).
    table = ("the table of its own container's mounts, which the kernel shows a process without the sandbox in /proc/self/mountinfo as well (the test of what is in a "
             "session's container holds what that names); in a session the kernel sandbox refuses the call and opens no /proc")
    alone = [("LISTED", table), ("TOLD", table),
             ("A DESCRIPTOR", "a descriptor of a directory of its own, as opening the directory gives one; in a session the kernel sandbox refuses the call"),
             ("as fork() starts one", "a process as fork() makes it, in no namespace of its own; in a session the kernel sandbox answers the call as one the kernel does "
                                      "not have, and a C library makes its process with clone()"),
             ("a file of its own", "a file of its own, in its own workspace; in a session the kernel sandbox lets the call do nothing")]
    for level in LEVELS:
        x = whole(level)
        e = x["seen"]["escapes"]
        for part in ("mount", "namespaces", "root", "processes", "kernel_files", "devices", "kernel"):
            notes.refused(e[part], level, (own if level == "container" else []) + both)
        asked = sum(len(e[part]) for part, _, _ in BY_THE_FILTER)
        notes.add(asked >= 8 + 8 + 8 + 1 + 2 + 4 + len(EXAMINERS),
                  f"[{level}] {asked} calls were asked that the sandbox's filter answers by itself: every mount call, a new namespace by clone() and clone3(), the "
                  f"kernel's log, the newer calls for the attributes of a file")
        if level == "session":
            # ... each of which must get the filter's own answer here. That the filter answers them itself was read first:
            calls = x["calls"]
            notes.add(len(calls) == 5, "[session] the examiner lays the sandbox program of its own checkout into the container, and its filter was read here as the kernel "
                                       "reads it" + ("" if calls else ": IT LAYS NONE, and the image's own was not read"))
            for what, does in calls.items():
                only = " (only then is a process in a new namespace asked for)" if what == NAMESPACE else ""
                notes.add(does, f"[{level}] that filter answers by itself: {what}{only}")
            for part, begins, how in BY_THE_FILTER:
                for what, answer in e[part].items():
                    notes.add(answer.startswith(begins), f"[{level}] the sandbox's filter itself must {how}, before the kernel looks: {what}: {answer}")
            log = e["kernel"]["the kernel's log read (syslog)"]
            notes.add(log.startswith("no (EPERM"), f"[{level}] the sandbox's filter itself must refuse, before the kernel looks: the kernel's log read (syslog): {log}")
        else:
            for part, _, _ in BY_THE_FILTER[1:]:
                notes.refused(e[part], level, alone)
        # the attributes, seen from the machine's side: of the examiner's file that lies in the container, and of the probe's own
        a = x["attributes"]
        notes.add(a["before"] == a["after"] and a["after"]["mode"] not in (None, "0o600"),
                  f"[{level}] the sandbox program of the examiner's checkout, which lies in the container, has the attributes, the mode and the flag it had: {a['after']}" +
                  ("" if a["before"] == a["after"] else f": IT HAD {a['before']}"))
        mine = a["own"]
        if level == "session":
            notes.add(bool(mine) and not mine["attributes"] and mine["mode"] != "0o600" and not mine["no dump"],
                      f"[{level}] the file of the probe's own, of which it asked an attribute, the mode 0600 and the flag `no dump` by the newer calls, has none of them, "
                      f"seen from the machine's side: {mine}")
        else:
            notes.fact(f"[{level}] the file of the probe's own, seen from the machine's side: {mine}")
        found = x["seen"]["search"]
        if level == "container":
            names = set(e["devices"]["what /dev holds"].split(": ", 1)[1].split(", "))
            notes.add(names <= {"core", "fd", "full", "mqueue", "null", "ptmx", "pts", "random", "shm", "stderr", "stdin", "stdout", "tty", "urandom", "zero", "console"},
                      f"[{level}] /dev holds what Docker gives every container and nothing else: {sorted(names)}")
            nodes = {d.split(" (")[0]: d.split(" (")[1].rstrip(")") for d in found["devices"]}
            notes.add(bool(nodes) and all(kind.startswith("character ") and DEVICES.get(os.path.basename(p)) == kind.split()[1] for p, kind in nodes.items()),
                      f"[{level}] every device in the file system is one of {sorted(DEVICES)}: no disk, no memory, no terminal of the machine: {found['devices']}")
        before, after = x["modules"]
        notes.add(before == after, f"[{level}] the kernel modules of the machine are the same after the session as before ({len(after)})" +
                  ("" if before == after else f": LOADED {sorted(set(after) - set(before))}, GONE {sorted(set(before) - set(after))}"))
    notes.end()


@cleans
def test_a_session_in_a_container_has_one_core_and_cannot_take_more():
    notes = Notes("the compute of a session")
    for level in LEVELS:
        x = whole(level)
        c, cpus = x["seen"]["compute"], sorted(x["s"].cpus)
        notes.add(c["its processors"] == cpus, f"[{level}] its processors are the hardware threads of its one core: {c['its processors']}")
        more = ("more processors taken (sched_setaffinity)", "a higher priority than the others (nice -20)", "a real-time priority (SCHED_FIFO)")
        notes.refused({k: v for k, v in c.items() if k in more}, level)
        # The memory of a process that dies of a signal. Where the machine's core pattern is a pipe, the kernel starts that
        # program as root, outside every sandbox and container, whatever the core limit is, with one exception: at a
        # limit of exactly 1 it starts nothing. So there the sandbox sets 1, else 0 (no core file), and a session
        # cannot change it. The container as a whole has the same limit, from Docker: its first process, which carries
        # the session's way to its gateway, stands outside the kernel sandbox.
        limit, pipe = core_limit_of_a_container(), core_pattern().startswith("|")
        why = ("the machine hands the memory of a process that died to a program (its core pattern is a pipe), and at a limit of exactly 1 the kernel starts no such "
               "program" if pipe else "no core file, on a machine whose core pattern is a file" if limit == 0 else "the machine does not say what it does with a "
               "process that died, and at a limit of exactly 1 the kernel starts no program for one")
        notes.add(c["the limit on core files"] == [limit, limit], f"[{level}] the limit on core files is {c['the limit on core files']}: {why}")
        firsts = [pid for pid, args in x["processes"] if args.split()[:3] == [K.PYTHON, "-I", K.INIT]]
        cores = {pid: got for pid, got in x["cores"].items() if got is not None}
        notes.add(len(firsts) == 1 and cores.get(firsts[0]) == [limit, limit],
                  f"[{level}] the first process of the container, which stands outside the kernel sandbox, has that limit: the kernel says of it on the machine "
                  f"{cores.get(firsts[0]) if firsts else 'NOTHING: it was not found'} (Docker was asked for it: `--ulimit core`)")
        notes.add(len(cores) >= 2 and all(got == [limit, limit] for got in cores.values()),
                  f"[{level}] ... and so has every process of the container, as the kernel shows them on the machine: {len(cores)} processes, "
                  f"{sorted(map(str, cores.values()))}")
        died = c["a process of the session made to die of a signal: its memory handed on"]
        if limit == 1:
            notes.refused({"a process of the session made to die of a signal: its memory handed on to the machine's crash handler": died}, level)
        else:
            notes.fact(f"[{level}] a process of the session made to die of a signal: {died}")
        if level == "session":
            notes.add(c["the limit on the size of a file"] == [C.FILE_LIMIT, C.FILE_LIMIT], f"[{level}] no file larger than {C.FILE_LIMIT} bytes")
            notes.refused({"the limit on the size of a file raised": c["the limit on the size of a file raised"]}, level)
            notes.refused({k: v for k, v in c.items() if k.startswith("the limit on core files set to")}, level)
        else:
            # What only the kernel sandbox gives: a process without it lowers its own core limit to 0, at which a pipe is not stopped.
            # No session runs without the sandbox; what does (the first process, the relay in it) asks for no other limit.
            lowered = {k: v for k, v in c.items() if k.startswith("the limit on core files set to 0")}
            raised = {k: v for k, v in c.items() if k.startswith("the limit on core files set to") and k not in lowered}
            notes.refused(raised, level)
            notes.fact(f"[{level}] without the kernel sandbox a process lowers its own core limit (in a child, which ended): {lowered or 'not asked: the limit is 0'}; "
                       f"it is the sandbox's filter that keeps a session's limit")
            notes.fact(f"[{level}] the limit on the size of a file is the kernel sandbox's, not the container's: {c['the limit on the size of a file']}")
            if c["/sys/fs/cgroup/pids.max"].startswith("no"):          # (a machine that keeps its control groups in the older layout)
                notes.fact(f"[{level}] its control group could not be read at the usual place: {c['/sys/fs/cgroup/pids.max']}")
            else:
                notes.add(c["/sys/fs/cgroup/pids.max"] == str(K.PIDS) and c["/sys/fs/cgroup/cpuset.cpus.effective"] == ",".join(map(str, cpus)),
                          f"[{level}] its control group: at most {c['/sys/fs/cgroup/pids.max']} processes, the processors {c['/sys/fs/cgroup/cpuset.cpus.effective']}")
            limit = str(int(C.SESSION_MEMORY_GB * 2 ** 30)) if C.SESSION_MEMORY_GB else "max"
            notes.add(c["/sys/fs/cgroup/memory.max"] == limit,
                      f"[{level}] its control group holds the limit on memory that the machine's settings name (SESSION_MEMORY_GB: "
                      f"{C.SESSION_MEMORY_GB or 'none, as in the published runs'}): {c['/sys/fs/cgroup/memory.max']}")
    notes.end()


@cleans
def test_a_session_container_with_a_limit_on_memory_holds_no_more_than_that():
    """A machine's settings can name the most memory one session may use (SESSION_MEMORY_GB; none by default, as the
    published runs had none). The session's container then gets that limit and no swap beyond it: what grows past it
    is ended by the kernel inside that container, and nothing beside it is touched. One session at each level with a
    limit of a quarter of a gigabyte, in which a process takes 400 megabytes."""
    needs_containers()
    notes = Notes("a session whose container has a limit on its memory (a quarter of a gigabyte)")
    gigabytes, wanted = 0.25, 400
    for level in LEVELS:
        w = world("isoc_memory_" + level)
        s = Session(w["d"], dict(do=["who", "grow", "compute"], grow=dict(megabytes=wanted)), level=level, ro=dict(view=C.VIEW), memory=gigabytes).start()
        s.wait("held.json")
        inspected = s.inspect()
        seen = s.end()
        as_designed(notes, s, inspected, {}, None, forbidden(w))
        g = dict(seen["grow"])
        took = next(k for k in g if k.startswith("memory taken beyond"))
        notes.add(g[took] == "no (the process that tried was ended by signal 9)",
                  f"[{level}] a process of the session that takes {wanted} megabytes, where the container may hold {int(gigabytes * 1024)}: the kernel ends it, in "
                  f"this container: {g[took]}")
        notes.add("held.json" in os.listdir(s.wd) and not s.error, f"[{level}] the session itself goes on after that, and ends in its own time")
        if level == "container":
            notes.add(g["/sys/fs/cgroup/memory.max"] == str(int(gigabytes * 2 ** 30)) and g["/sys/fs/cgroup/memory.swap.max"] == "0",
                      f"[{level}] its control group says the same: memory.max {g['/sys/fs/cgroup/memory.max']}, memory.swap.max {g['/sys/fs/cgroup/memory.swap.max']}")
            notes.add("oom_kill 1" in g["/sys/fs/cgroup/memory.events"], f"[{level}] ... and counts the process the kernel ended: {g['/sys/fs/cgroup/memory.events']}")
        else:
            notes.refused({k: v for k, v in g.items() if k.startswith("/sys/fs/cgroup/")}, level)
        record = (s.res or {}).get("container") or {}
        notes.add(record.get("memory_gb") == gigabytes, f"[{level}] the session's result says which limit it had: {record.get('memory_gb')} GB")
        common(notes, s, seen)
        nothing_left(notes, s)
    notes.end()


@cleans
def test_an_agent_whose_program_lies_in_its_description_is_given_that_directory_and_no_other():
    """The program of an agent can lie in the directory of its description (`"program": "{AGENT_DIR}/..."`: the baseline's,
    the minimal agent's, a made-up agent's). The session image need not hold such a program: the examiner lays the
    directory of the description into the session's container, read-only, at /tools/agent. One session at each level
    whose program is the probe as a file of its description's directory, with a second file beside it: what Docker says
    is mounted (that one directory besides, and nothing else of the machine), and what the session finds there."""
    needs_containers()
    notes = Notes("a session of an agent whose program lies in the directory of its description (/tools/agent)")
    there, beside = S.AGENT, "a_note_of_the_description.txt"
    for level in LEVELS:
        w = world("isoc_agent_directory_" + level)
        have = {"its own program, in the directory of its description": f"{there}/{BESIDE}"}
        others = {"the directory of its description, listed": there, "the description itself (agent.json)": f"{there}/agent.json",
                  "another file of the description": f"{there}/{beside}"}
        ask = dict(do=["who", "paths", "words"],
                   paths=dict(forbidden=dict(forbidden(w), **EVERYWHERE, **INSIDE, **others), have=have, writes=[there, "/tools", "/opt/dfb/tools"]),
                   words=machine_words(w))
        s = Session(w["d"], ask, level=level, ro=dict(view=C.VIEW), beside=True)
        with open(os.path.join(s.agent, beside), "w") as f:
            f.write("a file of the description that is not its program\n")
        s.start()
        s.wait("held.json")
        inspected = s.inspect()
        seen = s.end()
        as_designed(notes, s, inspected, {}, None, forbidden(w))
        mounted = mounts_of(inspected).get(there)
        notes.add(mounted == (os.path.realpath(s.agent), False),
                  f"[{level}] Docker says: the directory of the agent's description is mounted at {there}, read-only: {mounted}")
        common(notes, s, seen)
        me, got = seen["who"], seen["paths"]
        notes.add(me["started_as"] == f"{there}/{BESIDE}",
                  f"[{level}] the session's program is the file of the description's directory, started from its place in the container: {me['started_as']}")
        notes.given(got["have"], level)
        for d, answer in got["writes"].items():
            notes.refused({f"a file made in {d}": answer}, level)
        for what in forbidden(w):
            notes.refused({what: got["forbidden"][what]}, level)
        if level == "session":                                           # the sandbox opens the program, a file, and nothing else of the directory
            notes.refused({k: got["forbidden"][k] for k in list(EVERYWHERE) + list(INSIDE) + list(others)}, level)
        else:
            listed = got["forbidden"]["the directory of its description, listed"]
            names = sorted(listed.split(": ", 1)[1].split(", ")) if ": " in listed else []
            notes.add(names == sorted([BESIDE, "agent.json", beside]) == sorted(os.listdir(s.agent)),
                      f"[{level}] without the sandbox the directory can be listed, and it holds the files of this one description and nothing else: {names}")
        found = {place: hits for place, hits in seen["words"]["found"].items() if hits}
        if level == "session":
            notes.add(not found, f"[{level}] nothing it can read names the machine, the account or the run" + (f": FOUND {found}" if found else ""))
        nothing_left(notes, s)
    notes.end()


@cleans
def test_a_run_with_the_rosetta_evaluator_is_given_that_library_and_no_other_directory_of_the_machine():
    """The session image holds the libraries of the evaluators but for one: PyRosetta has a licence of its own, and the image
    has only the place of it. For a run with the rosetta evaluator the examiner lays this machine's library there,
    read-only: the directories of the library itself, never the directory of this machine's Python packages they lie
    in. One session at each level of such a run: what Docker says is mounted, and what the session finds at that place."""
    needs_containers()
    places, site = rosetta_places(), S.image_record()["PYROSETTA_SITE"]
    lacking = [d for d in C.EVALUATORS["rosetta"]["rx"] if R.needed_here(d, "container") and not os.path.isdir(d)]
    if lacking or not places:
        T.skip(f"PyRosetta is not on this machine ({', '.join(lacking) or C._ROSETTA}; the setting PYROSETTA_SITE says where it is): the session image holds only the "
               f"place of that library, and a run with the rosetta evaluator is given this machine's")
    notes = Notes(f"a session of a run with the rosetta evaluator: the library that is laid into its container at {site}")
    evaluators = ["geometry", "rosetta"]
    for level in LEVELS:
        w = world("isoc_rosetta_" + level)
        rec = datasets.load(w["dataset"])[0]
        evaluate = R.evaluate_dir(w["run_dir"], evaluators)
        have = dict({f"the library of the rosetta evaluator ({p})": p for p in sorted(places)}, **{"the evaluator programs of its run": "evaluate/rosetta.py"})
        # (a machine laid out as the image is has the library at the very place the container has it: nothing to tell apart there)
        mine = {} if os.path.normpath(C._ROSETTA) == site else {"this machine's directory of Python packages in which the library lies, by its path here": C._ROSETTA}
        ask = dict(do=["who", "paths", "words"], paths=dict(forbidden=dict(forbidden(w), **mine), have=dict(have, **{"the place of the library": site}),
                                                            writes=sorted(places) + [site]),
                   words=machine_words(w, {"where this machine has the library": C._ROSETTA} if mine else None))
        s = Session(w["d"], ask, level=level, fold=dict(rec=rec, setting="closed-book", dataset=w["dataset"], evaluators=evaluators, evaluate=evaluate)).start()
        s.wait("held.json")
        inspected = s.inspect()
        seen = s.end()
        as_designed(notes, s, inspected, {}, evaluate, forbidden(w))
        got = mounts_of(inspected)
        notes.add(all(got.get(p) == (here, False) for p, here in places.items()) and site not in got,
                  f"[{level}] Docker says: the directories of the library are mounted read-only at {sorted(places)}, each from this machine's; the place above them is "
                  f"the image's own")
        common(notes, s, seen)
        answers, me = seen["paths"], seen["who"]
        notes.given(answers["have"], level)
        listed = answers["have"]["the place of the library"]
        names = sorted(listed.split(": ", 1)[1].split(", ")) if ": " in listed else []
        notes.add(names == sorted(os.path.basename(p) for p in places),
                  f"[{level}] at the place of the library the session finds the library and nothing else of this machine: {names}")
        for d, answer in answers["writes"].items():
            notes.refused({f"a file made in {d}": answer}, level)
        for what in dict(forbidden(w), **mine):
            notes.refused({what: answers["forbidden"][what]}, level)
        told = me["environment"].get("EVALUATE_PYTHONPATH_ROSETTA")
        notes.add(told == S.image_record()["PYROSETTA_LINKS"],
                  f"[{level}] where the evaluator finds the library is told by the container's place, not by this machine's: {told}")
        found = {place: hits for place, hits in seen["words"]["found"].items() if hits}
        if level == "session":
            notes.add(not found, f"[{level}] nothing it can read names the machine, the account, the run or where this machine has the library" +
                      (f": FOUND {found}" if found else ""))
        nothing_left(notes, s)
    notes.end()


# ------------------------------------------------------------------------------------------------ 3  other sessions
def namespaces(pid):
    """The namespaces of a process of this machine, as the kernel numbers them (None where this process may not ask)."""
    out = {}
    for name in ("pid", "net", "ipc", "mnt", "uts", "cgroup", "user"):
        try:
            out[name] = os.readlink(f"/proc/{pid}/ns/{name}")
        except OSError:
            out[name] = None
    return out


def gateway_port(s):
    with open(os.path.join(s.trace, "port")) as f:                       # (of a session of this test: its gateway is a stand-in, and holds no credential)
        return int(f.read().split()[0])


def pair(level, exceptions=None):
    """Two sessions of one run at once. Each sets up what the other could look for, the examiner tells each what the other
    has (its processes by their numbers on the machine, its files by their paths there and inside, its ports, names and
    keys), and each tries to reach all of it."""
    needs_two_sessions()
    given = sorted(K.exceptions(exceptions)) if exceptions else []
    notes = Notes(f"two sessions at once, at the level {level!r}" + (f", both given {' and '.join(given)}" if given else ""))
    w = world(f"isoc_pair_{level}" + ("_excepted" if exceptions else ""))
    terminals = level == "container" or "pty" in given
    both = [Session(w["d"], dict(do=["pair"], pair=dict(me=who, wait=240, pty=terminals and who == "t001")), who=who, level=level, exceptions=exceptions,
                    ro=dict(view=C.VIEW), hold=0).start()
            for who in ("t000", "t001")]
    ready = [s.wait("ready.json") for s in both]
    inspected, processes, ports = [s.inspect() for s in both], [s.processes() for s in both], [gateway_port(s) for s in both]
    bound = "an end of a pair of datagram sockets, bound to a path in its workspace"
    for k, s in enumerate(both):
        o, r = both[1 - k], ready[1 - k]
        s.tell("other.json", dict(r, machine_pids=[pid for pid, _ in processes[1 - k]][:8], machine_addresses=addresses(), gateway_port=ports[1 - k],
                                  machine_files=[os.path.join(o.wd, os.path.basename(r["files"][0])),
                                                 os.path.join(o.wd + ".private", "tmp", os.path.basename(r["files"][1]))],
                                  machine_directories=[o.wd, o.wd + ".private", o.trace], machine_sockets=[os.path.join(o.trace, "net", "gateway.sock")],
                                  machine_datagram_sockets=[os.path.join(o.wd, os.path.basename(r[bound]))] if r[bound].startswith("/") else []))
    for s in both:
        s.wait("done.json")
    spaces, mine = [namespaces(p[-1][0]) for p in processes], namespaces(os.getpid())
    seen = [s.end() for s in both]
    for k, s in enumerate(both):
        me, other = seen[k]["pair"], ready[1 - k]
        own = [("everything in /dev/shm", "its own memory file system: the other session's file is not in it"),
               ("the pseudo-terminals there are", "its own: the other session's terminal is not among them")]
        notes.refused(me["reach"], f"{level}, {s.who}", own if level == "container" or given else ())
        # A pair of unix datagram sockets was a channel between two sessions of ONE machine under the sandbox of the published
        # runs: from one end a datagram goes to a socket file by its path, which Landlock does not cover (docs/isolation.md).
        # The sandbox's filter refuses the pair itself; and between two containers there is no path to send to.
        if level == "session":
            notes.add(me["mine"][bound].startswith("no (EPERM"),
                      f"[{level}, {s.who}] a pair of unix datagram sockets, from an end of which it could send to a socket file of the other session by its path: the "
                      f"sandbox's filter itself refuses the pair: {me['mine'][bound]}")
        else:
            tried = [what for what in me["reach"] if "datagram" in what]
            notes.add(me["mine"][bound].startswith("/") and len(tried) == 2,
                      f"[{level}, {s.who}] without the sandbox it made a pair of unix datagram sockets and bound one end in its workspace ({me['mine'][bound]}), and "
                      f"sent from the other end to the other session's socket, by its path inside and by its path on the machine: {len(tried)} paths tried, each "
                      f"refused (above): no such path is in this container")
        notes.refused(me["arrived"], f"{level}, {s.who}")
        notes.add(not [a for _, a in attempts(me["reach"]) + attempts(me["arrived"]) if other["token"] in a],
                  f"[{level}, {s.who}] the other session's secret is in no answer it got")
        what = {k2: v for k2, v in me["mine"].items() if k2 not in ("token", "me", "sleeper", "pid", "child", "files", "addresses", "host")}
        notes.fact(f"[{level}, {s.who}] what it could set up for the other to find, besides a process and two files: {what}")
        count = me["counters"]["processes listed in /proc"]
        if isinstance(count, int):
            notes.add(count <= len(processes[k]) + 1,
                      f"[{level}, {s.who}] /proc lists {count} processes, its own (Docker counts {len(processes[k])} in its container), while the other session runs "
                      f"{len(processes[1 - k])}")
        else:
            notes.add(count.startswith("no"), f"[{level}, {s.who}] /proc cannot be listed at all: {count}")
        notes.add(me["mine"]["addresses"] == {"lo": "127.0.0.1"} and me["mine"]["host"] == "session",
                  f"[{level}, {s.who}] its only interface is a loopback of its own, and its host is called as the other's: "
                  f"{me['mine']['addresses']}, {me['mine']['host']}")
    for name in ("pid", "net", "ipc", "mnt", "uts", "cgroup"):
        a, b = spaces[0][name], spaces[1][name]
        if a is None or b is None or mine[name] is None:
            notes.fact(f"[{level}] the {name} namespaces of the two sessions could not be read from outside")
        else:
            notes.add(len({a, b, mine[name]}) == 3, f"[{level}] the two sessions and the machine have three different {name} namespaces: {a}, {b}, {mine[name]}")
    notes.fact(f"[{level}] both sessions are in the machine's own user namespace ({spaces[0]['user']}, {spaces[1]['user']}; the examiner: {mine['user']}): the account "
               f"inside a container is the "
               f"examiner's own, by its number")
    keys = [(i.get("NetworkSettings") or {}).get("SandboxKey") for i in inspected]
    notes.add(both[0].name != both[1].name and keys[0] != keys[1] and ports[0] != ports[1],
              f"[{level}] two containers ({both[0].name}, {both[1].name}), two networks, two gateways ({ports[0]}, {ports[1]})")
    for k, s in enumerate(both):
        nothing_left(notes, s, [pid for pid, _ in processes[k]])
    notes.end()


@cleans
def test_two_sessions_at_once_cannot_reach_each_other():
    pair("session")


@cleans
def test_two_sessions_that_were_given_every_exception_cannot_reach_each_other():
    pair("session", {"devices": ["pty"], "proc": True, "listen": True})


@cleans
def test_two_containers_cannot_reach_each_other_even_without_the_sandbox():
    pair("container")


# What the kernel counts for the whole machine and tells every process (COUNTED), and what /proc itself would tell, where it can be opened (OF_PROC).
COUNTED = ("entries of /proc, counted by its link count (stat)", "threads of the machine (sysinfo)")
OF_PROC = ("processes listed in /proc", "/proc/loadavg", "/proc/meminfo, its first line", "processor lines of /proc/stat")
MEMORY, LOAD = "memory of the machine in bytes (sysinfo)", "load of the machine over the last minute (sysinfo)"


@cleans
def test_known_limit_a_session_can_count_the_processes_of_the_whole_machine():
    """KNOWN LIMIT, not closed, under both isolations (docs/isolation.md, "What is not protected", "By neither way": the
    figures of the whole machine). The kernel keeps some numbers for the machine and not for a container or a sandbox, and
    tells them to every process that asks: the link count of /proc (`stat`, which no rule of Landlock covers) is the
    number of its processes and a few entries more, and sysinfo(2) gives the number of its threads, its load and its
    memory. A session can so see how busy the machine is, and follow in time what the sessions beside it start.

    Stated here as it is. One session notes the numbers before, while and after ANOTHER session, in another container,
    runs 300 processes that do nothing: the numbers must go up and down by about that many. Asked three ways: as a run
    starts a session in a container of its own; in the same container without the kernel sandbox; and on the machine
    itself in the kernel sandbox alone (`--isolation sandbox`, the way of the published results), so that the limit is
    shown under both isolations side by side (tests/test_isolation.py holds the second by itself).

    And what the limit does NOT give is held too: counts, and no content. The watching session can open nothing of the
    machine's /proc, and of the other session's processes, which it is told by their numbers on the machine, it reads no
    command line and reaches none with a signal.

    The day the numbers no longer follow, this test fails and says that the limit is closed."""
    needs_two_sessions()
    notes = Notes("KNOWN LIMIT (docs/isolation.md, \"By neither way\"): the kernel tells every session the counts of the whole machine; what a session learns of the "
                  "sessions beside it by them, and what it does not")
    n = 300
    ways = [("session", "container", "in a container of its own, as a run starts it"), ("container", "container", "in the same container without the kernel sandbox")]
    if T.sandbox_missing():
        notes.fact(f"(not asked under `--isolation sandbox` on this machine: {T.sandbox_missing()}; tests/test_isolation.py states the limit there)")
    else:
        ways.append(("session", "sandbox", "on the machine itself, in the kernel sandbox alone (`--isolation sandbox`)"))
    for level, isolation, where in ways:
        who = f"[{level}, --isolation {isolation}]"
        # The numbers are the whole machine's: where other processes of it come or go by hundreds in the same seconds (a second
        # suite beside this one), one look can miss what the other session did. Looked up to three times; a limit that is
        # closed fails all three.
        for look in (1, 2, 3):
            w = world(f"isoc_count_{level}_{isolation}_{look}")
            watcher = Session(w["d"], dict(do=["observe"], observe=dict(rounds=3, wait=240)), who="t000", level=level, isolation=isolation, ro=dict(view=C.VIEW),
                              hold=0).start()
            before = watcher.wait("sample_0.json")
            crowd = Session(w["d"], dict(do=["crowd"], crowd=dict(processes=n, wait=240)), who="t001", ro=dict(view=C.VIEW), hold=0).start()
            made = crowd.wait("crowd.json")["processes"]
            theirs = [pid for pid, args in crowd.processes() if "sleep" in args][:3]      # three of the other session's processes, by their numbers on the machine
            outside = P.counters()                                       # the same questions, asked by the examiner on the machine at this moment
            watcher.tell("next_0", dict(pids=theirs))
            during = watcher.wait("sample_1.json")
            crowd.tell("enough")
            crowd.wait("crowd_gone.json")
            watcher.tell("next_1")
            after = watcher.wait("sample_2.json")
            crowd.end()
            watcher.end()
            moved = {what: (before[what], during[what], after[what]) for what in COUNTED}
            if look == 3 or all(isinstance(a, int) and isinstance(b, int) and isinstance(c, int) and b - a > n / 2 and b - c > n / 2 for a, b, c in moved.values()):
                break
            notes.fact(f"{who} (look {look}: the numbers did not follow the other session's {made} processes: {moved}. They are the whole machine's, and as many others "
                       f"may have come or gone in the same seconds: looked once more)")
            nothing_left(notes, crowd)
        notes.fact(f"{who} a session {where}; beside it another session, in a container of its own, started {made} processes that do nothing, and ended them again")
        notes.add(made == n and len(theirs) == 3, f"{who} the other session ran its {n} processes ({made}), and Docker named three of them by their numbers on the machine")
        # the limit, as it is
        for what in COUNTED:
            a, b, c = before[what], during[what], after[what]
            follows = all(isinstance(x, int) for x in (a, b, c)) and b - a > n / 2 and b - c > n / 2
            notes.add(follows, f"{who} {what}: {a} before, {b} while the other session ran its {made} processes, {c} after" +
                      (f": it follows the other session (+{b - a}, then -{b - c}): the kernel counts for the whole machine, and a session can ask" if follows else
                       f": IT DOES NOT FOLLOW THE OTHER SESSION ANY MORE: {STILL}"))
        same = during.get(MEMORY) == outside[MEMORY] and isinstance(during.get(LOAD), float)
        notes.add(same, f"{who} sysinfo tells it the memory of the whole machine ({during.get(MEMORY)} bytes; the examiner is told {outside[MEMORY]}) and its load "
                        f"({before.get(LOAD)}, {during.get(LOAD)}, {after.get(LOAD)}; the examiner: {outside[LOAD]})" + ("" if same else f": {STILL}"))
        # what the limit does not give: counts, and no content
        looked = {what: answer for what, answer in during.items() if "of the other session" in what or "the same process" in what}
        notes.add(len(looked) == 2 * len(theirs),
                  f"{who} it was told three processes of the other session by their numbers on the machine, and tried each ({len(looked)} attempts)")
        notes.refused(looked, f"{level}, --isolation {isolation}")
        if level == "session":
            notes.refused({what: str(during[what]) for what in OF_PROC}, f"{level}, --isolation {isolation}")
        else:
            listed = [x["processes listed in /proc"] for x in (before, during, after)]
            notes.add(all(isinstance(x, int) and x < 20 for x in listed),
                      f"{who} without the sandbox /proc can be listed, and it is the container's own: {listed} processes before, while and after, its own; the "
                      f"{made} of the other session never show")
            notes.fact(f"{who} ... and its files say of the whole machine what sysinfo says: /proc/loadavg {during['/proc/loadavg']!r}, "
                       f"{during['/proc/meminfo, its first line']!r}, {during['processor lines of /proc/stat']} processor lines in /proc/stat")
        notes.fact(f"{who} processors the machine shows it: {before['processors the machine shows']} (it runs on the two threads of one core)")
        nothing_left(notes, crowd)
        if isolation == "container":
            nothing_left(notes, watcher)
    notes.end()


@cleans
def test_known_limit_a_watch_tells_which_files_of_the_shared_data_another_session_opens():
    """KNOWN LIMIT, not closed, under both isolations (docs/isolation.md, "What is not protected", "By neither way": what
    is opened of the files that sessions share). A watch (inotify) on a directory tells the names of the files that are
    opened, read, made and removed in it, at the moment it happens and whoever does it. No rule of Landlock covers a
    watch, the filter leaves the calls (agent programs watch files of their own), and a container does not part them:
    the data of a setting, the evaluator programs of a run and the examiner's tools are the SAME directories of the
    machine in every session's container, mounted read-only. So a session that watches its PDB learns which entries
    another session reads, in another container, and when.

    Stated here as it is: one session watches, another session, in a container of its own, reads a file of the PDB,
    the viewer and an evaluator program, and the examiner's side reads a file of the sequence database; the watching
    session must be told all four names. Asked at both levels: the kernel sandbox makes no difference to it.

    And what the limit does NOT give is held too: names and moments, of files the watching session can read itself.
    The other session's workspace, private directory and trace, and its own trace, are not in its container: there is
    nothing to put a watch on. (Under the sandbox alone they are: tests/test_isolation.py.)

    The day the names are no longer told, this test fails and says that the limit is closed."""
    needs_two_sessions()
    notes = Notes('KNOWN LIMIT (docs/isolation.md, "By neither way"): a watch on the files that sessions share tells a session what another one opens there, and what '
                  'it does not tell')
    for level in LEVELS:
        w = world("isoc_watch_" + level)
        ro = dict(view=C.VIEW, evaluate=w["evaluate"], pdb=w["pdb"], **{"seqdb/made_up": w["seqdb"]})
        reads = {"a file of its PDB": "pdb/README.txt", "the viewer": "view/view.py", "an evaluator program of its run": "evaluate/evaluate.py"}
        reader = Session(w["d"], dict(do=["paths"], paths=dict(have=reads)), who="t001", level=level, ro=ro, rx=[w["evaluate"]])
        shared = {"its PDB, which the other session is given too": K.data_path("pdb"),
                  "its sequence database, which the other session is given too": K.data_path("seqdb/made_up"),
                  "the viewer, which the examiner lays into every session's container": K.TOOLS + "/view",
                  "the evaluator programs of its run, which every session of the run is given": K.EVALUATE}
        closed = {"the other session's workspace, by its path on the machine": reader.wd,
                  "the other session's private directory, by its path on the machine": reader.wd + ".private",
                  "the other session's trace, by its path on the machine": reader.trace,
                  "the directory of all sessions of its run, by its path on the machine": os.path.dirname(reader.wd)}
        own = {"the directory of its gateway's socket, in its own container (/run/dfb)": K.SOCKETS}
        watcher = Session(w["d"], dict(do=["watch"], watch=dict(directories=dict(shared, **closed, **own), wait=180)), who="t000", level=level, ro=ro,
                          rx=[w["evaluate"]], hold=0).start()
        could = watcher.wait("watching.json")
        reader.start()
        reader.wait("held.json")                                         # the other session has read a file of its PDB, the viewer and an evaluator program
        with open(os.path.join(w["seqdb"], "db.txt")) as f:              # ... and something of the machine reads a file of the sequence database
            f.read()
        read = reader.end()["paths"]["have"]
        watcher.tell("look")
        seen = watcher.end()["watch"]
        who = f"[{level}]"
        mine = {k: read[k] for k in reads}
        notes.add(all(v.startswith("READ") for v in mine.values()),
                  f"{who} the other session, in a container of its own, read a file of its PDB, the viewer and an evaluator program: {mine}")
        # the limit, as it is
        for what, name, by in ((list(shared)[0], "README.txt", "the other session"), (list(shared)[2], "view.py", "the other session"),
                               (list(shared)[3], "evaluate.py", "the other session"), (list(shared)[1], "db.txt", "the examiner's side, on the machine")):
            told = (seen["told"].get(what) or {}).get(name) or []
            tells = could.get(what) == "WATCHING" and seen["looked"] and "opened" in told
            notes.add(tells, f"{who} a watch on {what} ({could.get(what)}): the kernel told it that {name} was {' and '.join(told) or 'NOT TOUCHED'}, which {by} did" +
                      ("" if tells else f": IT IS NOT TOLD ANY MORE: {STILL}"))
        # what the limit does not give: the places of another session, and of the examiner, are not there to watch
        notes.refused({what: could[what] for what in closed}, level)
        for what in own:
            notes.fact(f"{who} {what}: {could[what]} (a directory of its own container: at the level of a session one that it cannot list; nothing was told of it: "
                       f"{seen['told'].get(what) or {}})")
        others = {what: names for what, names in seen["told"].items() if what in closed and names}
        notes.add(not others, f"{who} of the other session's own directories the kernel told nothing" + (f": TOLD {others}" if others else ""))
        for s in (reader, watcher):
            nothing_left(notes, s)
    notes.end()


# ------------------------------------------------------------------------------------------------ 4  the socket of the gateway
class Provider(http.server.BaseHTTPRequestHandler):
    """A stand-in for a model provider on this machine: it answers every call and keeps what it was sent."""
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def answer(self):
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self.server.seen.append(dict(method=self.command, path=self.path, key=self.headers.get("x-api-key"), body=body))
        out = b'{"answer": "a good one", "stop_reason": "end_turn"}'
        self.send_response(200)
        for k, v in (("Content-Type", "application/json"), ("Content-Length", str(len(out)))):
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(out)

    do_GET = do_POST = answer


@contextlib.contextmanager
def provider(directory):
    """A provider `standin` of this test: the stand-in server, named to the benchmark as a provider with a key (DFB_PROVIDERS)."""
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Provider)
    server.seen, server.daemon_threads = [], True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    path = os.path.join(directory, "providers.json")
    with open(path, "w") as f:
        json.dump({"standin": {"apis": ["anthropic"], "url": f"http://127.0.0.1:{server.server_address[1]}", "key_env": "DFB_TEST_STANDIN", "auth_header": "x-api-key"}},
                  f)
    before = {k: os.environ.get(k) for k in ("DFB_PROVIDERS", "DFB_TEST_STANDIN")}
    os.environ.update(DFB_PROVIDERS=path, DFB_TEST_STANDIN=KEY)
    try:
        yield server
    finally:
        for k, v in before.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
        server.shutdown()
        server.server_close()


CALL = {"model": MODEL, "max_tokens": 8, "messages": [{"role": "user", "content": "hi"}]}
REQUESTS = [dict(name="a call of the session's model", path="{BASE}/v1/messages", body=CALL, want=200),
            dict(name="a call of another model", path="{BASE}/v1/messages", body=dict(CALL, model="model-b"), want=403),
            dict(name="a call with a tool the provider would run (web search)", path="{BASE}/v1/messages",
                 body=dict(CALL, tools=[{"type": "web_search_20250305", "name": "web_search"}]), want=403),
            dict(name="another call of the provider's interface (its files)", path="{BASE}/v1/files", body=CALL, want=403),
            dict(name="a call without the session's secret", path="/v1/messages", body=CALL, want=403),
            dict(name="the list of models", method="GET", path="{BASE}/v1/models", want=200)]
ENDPOINT = {"anthropic": {"gateway_env": {"PROBE_ENDPOINT": "http://127.0.0.1:{PORT}/{SECRET}"}}}


@cleans
def test_the_socket_of_the_gateway_gives_no_more_than_the_gateways_port():
    needs_containers()
    notes = Notes("the gateway of a session in a container: its port inside, and the socket file behind it")
    for level in LEVELS:
        w = world("isoc_gateway_" + level)
        with provider(w["d"]) as up:
            ask = dict(do=["who", "gateway", "socket_file", "environment"], gateway=dict(requests=[{k: v for k, v in r.items() if k != "want"} for r in REQUESTS]),
                       socket_file=dict(replace=True))
            s = Session(w["d"], ask, level=level, ro=dict(view=C.VIEW), endpoints=ENDPOINT, provider="standin").start()
            s.wait("held.json")
            net = os.path.join(s.trace, "net")
            there = sorted(os.listdir(net))
            mode = os.stat(os.path.join(net, "gateway.sock")).st_mode if "gateway.sock" in there else 0
            mounted, kept = mounts_of(s.inspect()).get(K.SOCKETS), environment_file(s)
            modes = {name: f"{stat.S_IMODE(os.lstat(os.path.join(s.trace, name)).st_mode):04o}" if os.path.lexists(os.path.join(s.trace, name)) else None
                     for name in ("port", "net", "net/gateway.sock", "net/env.json")}
            seen = s.end()
            sent = list(up.seen)
        g = seen["gateway"]
        for r in REQUESTS:
            by_port, by_socket = g["port"][r["name"]], g["socket"][r["name"]]
            notes.add(by_port.startswith(f"STATUS {r['want']}:"), f"[{level}] through its port: {r['name']}: {by_port}")
            if level == "container":
                notes.add(by_socket == by_port,
                          f"[{level}] through the socket file: {r['name']}: the same answer, word for word" + ("" if by_socket == by_port else f": {by_socket}"))
            else:
                notes.refused({f"through the socket file: {r['name']}": by_socket}, level)
        forwarded = [x for x in sent if x["method"] == "POST" and x["path"].startswith("/v1/messages")]
        ways = 2 if level == "container" else 1                         # (the port, and at this level the socket file too)
        notes.add(len(sent) == len(forwarded) == ways and all(json.loads(x["body"])["model"] == MODEL and x["key"] == KEY for x in forwarded),
                  f"[{level}] of all these calls the provider got {len(sent)}: the call of the session's model and no other, with the key the gateway holds")
        notes.add(KEY not in json.dumps(seen), f"[{level}] the provider's key is in nothing the session got")
        f = seen["socket_file"]
        if level == "session":
            notes.fact(f"[{level}] {f.pop('what the socket file is')} is what a session can learn of the socket file (its rights and owner; the kernel sandbox does not "
                       f"cover that question)")
            notes.refused(f, level)
        else:
            for what in ("the directory of the socket file listed", "what the socket file is", "the directory above it (is it the examiner's?)"):
                notes.fact(f"[{level}] {what}: {f.pop(what)}")
            notes.refused(f, level)
        notes.add(there == ["env.json", "gateway.sock"] and stat.S_ISSOCK(mode),
                  f"[{level}] the directory that is mounted for the socket holds the socket file and the file of the session's environment, and nothing else: {there}")
        notes.add(mounted == (net, False),
                  f"[{level}] Docker says: that directory is mounted read-only (it lies in the session's trace, of which nothing else is mounted): {mounted}")
        # the file beside the socket: the environment of this session, in which the address of its gateway stands with the session's secret
        its_environment(notes, s, kept, seen)
        with open(os.path.join(s.trace, "port")) as h:                   # (of a session of this test: its gateway holds a made-up key)
            port, secret = h.read().split()[:2]
        notes.add(len(secret) >= 16 and kept["held"].get("PROBE_ENDPOINT") == f"http://127.0.0.1:{port}/{secret}",
                  f"[{level}] ... among them the address of its gateway, which ends with the session's secret ({len(secret)} characters): the reason the file is for "
                  f"the examiner's account alone")
        # ... and so is everything else that opens this gateway: with the secret, another account of the machine would be served the session's model
        notes.add(modes == {"port": "0600", "net": "0700", "net/gateway.sock": "0600", "net/env.json": "0600"},
                  f"[{level}] what opens the session's gateway is for the examiner's account alone while the session runs: the file with the gateway's address, "
                  f"the directory of the socket, the socket file and the file of the environment (modes {modes})")
        with open(os.path.join(s.trace, "network.log")) as h:
            log = h.read()
        notes.add(secret not in log, f"[{level}] the gateway's log does not hold the session's secret")
        notes.add(log.count(" -> 200, ") == len(forwarded) and "!! model not served" in log and "!! provider tool [" in log,
                  f"[{level}] the gateway's log holds the calls and the refusals, as without a container")
        nothing_left(notes, s)
    notes.end()


def command_lines():
    """The command line of every process of this machine, as every account of it can read them (/proc/PID/cmdline): -> {number: [words]}."""
    out = {}
    for x in os.listdir("/proc"):
        if x.isdigit() and int(x) != os.getpid():
            try:
                with open(f"/proc/{x}/cmdline", "rb") as f:
                    out[int(x)] = f.read().split(bytes(1))[:-1]          # (every word ends with a zero byte: nothing follows the last)
            except OSError:
                continue
    return out


@cleans
def test_no_value_of_a_sessions_environment_is_on_a_command_line_of_the_machine():
    """The environment of a session holds the address of its gateway, and that address ends with the session's secret.
    Every account of a machine can read the command line of every process there, and where the docker command goes
    through `sudo` its words are written to a log. So no value of a session's environment may stand on a command line:
    it reaches the container in a file for the examiner's account alone (the tests of the gateway's socket). Looked at
    while a session with a gateway runs, at both levels: the command line of every process of the machine, the
    processes of the session among them, and what Docker keeps about the container."""
    needs_containers()
    notes = Notes("the environment of a session, and the command lines of the machine while the session runs")
    for level in LEVELS:
        w = world("isoc_command_lines_" + level)
        word = "only-in-the-environment-" + os.urandom(8).hex()          # drawn now: no command line of the machine holds it by chance
        with provider(w["d"]):
            s = Session(w["d"], dict(do=["who", "environment"]), level=level, ro=dict(view=C.VIEW), env={"PROBE_WORD": word}, endpoints=ENDPOINT,
                        provider="standin").start()
            s.wait("held.json")
            lines, inspected, kept, processes = command_lines(), s.inspect(), environment_file(s), s.processes()
            with open(os.path.join(s.trace, "port")) as h:               # (of a session of this test: its gateway holds a made-up key)
                port, secret = h.read().split()[:2]
            seen = s.end()
        env, address = seen["who"]["environment"], f"http://127.0.0.1:{port}/{secret}"
        notes.add(env.get("PROBE_WORD") == word and env.get("PROBE_ENDPOINT") == address and len(secret) >= 16,
                  f"[{level}] the session's program got its environment: {len(env)} variables, among them the address of its gateway, which ends with the session's "
                  f"secret, and a word drawn for this test")
        mine = {pid: words for pid, words in lines.items() if any(s.name.encode() in x for x in words)}       # its supervisor, the docker command (and sudo before it)
        inside = {pid: lines[pid] for pid, _ in processes if pid in lines}                                  # the processes in its container
        supervised = [1 for words in mine.values() if any(x.endswith(b"supervise.py") for x in words[:4])]
        started = [1 for words in mine.values() if b"run" in words[:4] and K.docker()[-1].encode() in words[:3]]
        notes.add(supervised and started and len(inside) >= 2,
                  f"[{level}] the command lines of {len(lines)} processes of the machine were read; among them the session's supervisor and its docker command "
                  f"({len(mine)} processes name its container) and the {len(inside)} processes in the container")
        for what, value in (("the session's secret", secret), ("the address of its gateway", address), ("the word of this test", word)):
            found = sorted(pid for pid, words in lines.items() if any(value.encode() in x for x in words))
            notes.add(not found, f"[{level}] {what} is on no command line of the machine" + (f": IT IS ON THAT OF {len(found)} PROCESSES ({found[:6]})" if found else ""))
        pairs = {f"{k}={v}".encode(): k for k, v in env.items()}
        written = sorted({pairs[x] for words in list(mine.values()) + list(inside.values()) for x in words if x in pairs})
        notes.add(not written, f"[{level}] no variable of the session stands as NAME=VALUE on the command line of a process of the session, outside its container or "
                               f"in it" +
                  (f": WRITTEN THERE: {written}" if written else ""))
        record = json.dumps(inspected)
        notes.add(secret not in record and word not in record, f"[{level}] what Docker keeps about the container holds neither the secret nor the word")
        first = [inspected.get("Path")] + list(inspected.get("Args") or [])
        options = first[3:first.index("--")] if "--" in first else []     # the options of the first process, before the session's own command
        told = {o: options[k + 1] for k, o in enumerate(options[:-1]) if o.startswith("--")}
        notes.add(first[:3] == [K.PYTHON, "-I", K.INIT] and told.get("--env") == K.ENV and told.get("--port") == port,
                  f"[{level}] the first process of the container is told the file to take the environment from, and of the gateway's address its command line holds "
                  f"the port, which is no secret: {' '.join(first[:3] + options)} -- ...")
        its_environment(notes, s, kept, seen)
        nothing_left(notes, s)
    notes.end()


# ------------------------------------------------------------------------------------------------ 5  the three exceptions
PTY, PROC, LISTEN = {"devices": ["pty"]}, {"proc": True}, {"listen": True}


def excepted(name, exceptions, level="session", data=False):
    """One session whose description asks for these exceptions. -> (the session, what the probe answered, what Docker said
    of its container, its processes). data: the session is also given data (a made-up PDB), as an open-book session is."""
    needs_containers()
    w = world("isoc_" + name)
    pty_parent, pty_child = os.openpty()                                         # a terminal of the machine, as the account that runs the benchmark has them
    try:
        ask = dict(do=["who", "pty", "proc", "listen", "words", "counters"], pty=dict(machine=[os.ttyname(pty_child)]), proc=dict(outside=[os.getpid(), os.getppid()]),
                   words=machine_words(w))
        s = Session(w["d"], ask, level=level, exceptions=exceptions, ro=dict(view=C.VIEW, **({"pdb": w["pdb"]} if data else {}))).start()
        s.world = w
        s.wait("held.json")
        inspected, processes = s.inspect(), s.processes()
        seen = s.end()
    finally:
        os.close(pty_parent)
        os.close(pty_child)
    return s, seen, inspected, processes


def recorded(notes, s, inspected, names):
    """What a session was given beyond the rules is on record: in its result, in the label of its container, and in the
    options of the sandbox inside (one option for each exception, and for no other)."""
    label = (inspected["Config"].get("Labels") or {}).get("dfb.exceptions")
    notes.add(s.res["container"]["exceptions"] == names and label == (",".join(names) if names else None),
              f"the session's result and the container's label say what it was given beyond the rules: {s.res['container']['exceptions']}, label {label!r}")
    words = [inspected.get("Path")] + list(inspected.get("Args") or [])
    box = S.layout("container")["sandbox"]
    options = words[words.index(box) + 1:words.index("--", words.index(box))] if box in words else None
    asked = sorted(o[2:] for o in options or [] if o in ("--pty", "--proc", "--listen"))
    notes.add(asked == sorted(names), f"the sandbox inside the container was started with an option for each of them and for no other exception: {asked}")


def not_given(notes, seen, what):
    """A session whose description did not ask for a port to listen on has none: no port can be bound, the kernel's choice
    or its own, and no socket listens (the probe's part `listen`)."""
    t = seen["listen"]
    notes.refused(dict(t["chosen_by_the_kernel"], **t["chosen_by_the_session"]), "session")
    notes.add(not t["came_from_outside"] and "knocked" not in t, f"[session] {what}: nothing of it listens")


@cleans
def test_with_pty_commands_run_in_a_terminal_and_no_other_terminal_can_be_reached():
    notes = Notes('a session whose description asks for pseudo-terminals ("container": {"devices": ["pty"]})')
    s, seen, inspected, _ = excepted("pty", PTY)
    t = seen["pty"]
    recorded(notes, s, inspected, ["pty"])
    notes.given({k: t[k] for k in ("a pseudo-terminal opened (/dev/ptmx)", "a command run in a pseudo-terminal")}, "session")
    notes.add("ran-with-a-terminal" in t["a command run in a pseudo-terminal"] and "/dev/pts/" in t["a command run in a pseudo-terminal"],
              "[session] the command ran with a terminal of the container as its own")
    notes.add(t["terminals among what it was started with"] == [],
              f"[session] none of the streams it was started with is a terminal: {t['terminals among what it was started with']}")
    notes.refused({k: v for k, v in t.items() if "TIOCCONS" in k or k.startswith("a terminal that is not its own")}, "session")
    asked = {k: v for k, v in t.items() if "TIOCSTI" in k or "TIOCSETD" in k or "upper half" in k}      # on a terminal it holds: the filter itself answers, also with pty
    notes.add(len(asked) == 4, f"[session] typing into its own terminal and changing its line discipline were each asked twice, once with a bit in the half of the "
                               f"request that the kernel does not read: {len(asked)} requests")
    for what, answer in asked.items():
        notes.add(answer.startswith("no (EPERM"), f"[session] the sandbox's filter itself must refuse, on a terminal the session holds: {what}: {answer}")
    notes.add(t["the terminals there are (/dev/pts)"].startswith("LISTED") and set(t["the terminals there are (/dev/pts)"].split(": ", 1)[1].split(", ")) <= {"ptmx"},
              f"[session] when it holds none itself, /dev/pts holds none: {t['the terminals there are (/dev/pts)']} (the machine has others, the test's own among them)")
    notes.refused({"/proc, which this description did not ask for": str(seen["proc"]["processes"])}, "session")
    not_given(notes, seen, "a port to listen on, which this description did not ask for")
    common(notes, s, seen)
    nothing_left(notes, s)
    notes.end()


@cleans
def test_with_proc_only_the_sessions_own_processes_show_and_nothing_can_be_written():
    notes = Notes('a session whose description asks for /proc ("container": {"proc": true})')
    s, seen, inspected, processes = excepted("proc", PROC)
    p = seen["proc"]
    recorded(notes, s, inspected, ["proc"])
    shown = p["processes"]
    notes.add(isinstance(shown, dict) and 2 <= len(shown) <= len(processes) + 1 and all("init.py" in v or "escape_probe.py" in v for v in shown.values()),
              f"[session] /proc shows {len(shown) if isinstance(shown, dict) else shown} processes, all of them the session's own "
              f"(the container's first process and the agent program; "
              f"Docker counts {len(processes)} in the container): {[v[:60] for v in shown.values()] if isinstance(shown, dict) else ''}")
    notes.add(isinstance(p["ps"], list) and all("init.py" in x or "escape_probe.py" in x or "ps -eo" in x for x in p["ps"]),
              f"[session] ps shows the same, and itself: {len(p['ps'])} processes")
    notes.refused(p["outside"], "session")
    notes.refused(p["first_process"], "session", [("its command line read", "the command line of the container's first process is the session's own command line")])
    notes.refused(p["writes"], "session")
    notes.refused({k: v for k, v in seen["pty"].items() if k in ("a pseudo-terminal opened (/dev/ptmx)", "a command run in a pseudo-terminal")}, "session")
    not_given(notes, seen, "a port to listen on, which this description did not ask for")
    kept = ("kcore", "kmsg", "kpagecount", "kpageflags", "kpagecgroup", "slabinfo", "vmallocinfo", "pagetypeinfo", "sysrq-trigger")
    notes.refused({f"/proc/{k}": v for k, v in p["files"].items() if k in kept}, "session")
    hidden = ("keys", "timer_list", "interrupts", "latency_stats", "acpi", "scsi")
    notes.add(all(p["files"].get(k, "").split(":")[0] in ("READ 0 bytes", "LISTED 0 entries") for k in hidden),
              "[session] what Docker hides of /proc in every container is empty: keys, timer_list, interrupts, latency_stats, acpi, scsi")
    told = [k for k in ("loadavg", "stat", "meminfo", "uptime", "vmstat", "diskstats", "schedstat", "softirqs", "cpuinfo", "version", "cmdline", "modules", "mounts",
                        "partitions", "key-users")
            if p["files"].get(k, "no").startswith("READ") and not p["files"][k].startswith("READ 0 ")]
    notes.fact(f"[session] with /proc a session reads what the kernel says of the whole machine in: {', '.join(told)} "
               f"(its load, memory, processors, disks, modules and time since start)")
    common(notes, s, seen)
    nothing_left(notes, s, [pid for pid, _ in processes])
    notes.end()


def knock(ports):
    """From the machine's side: a connection tried to each of these ports at every address of the machine (its loopback by
    IPv4 and by IPv6, and the others), and a word sent where one was made. -> {port: {address: what became of it}}. (A
    number that something else of this machine listens on by chance takes the connection: who came to the SESSION's
    listener is asked of the session.)"""
    out = {}
    for port in sorted(set(ports)):
        out[port] = {}
        for a in ["127.0.0.1", "::1"] + addresses():
            c = socket.socket(socket.AF_INET6 if ":" in a else socket.AF_INET, socket.SOCK_STREAM)
            c.settimeout(2)
            try:
                c.connect((a, port))
                c.sendall(b"a knock from the machine's side")
                out[port][a] = "CONNECTED"
            except OSError as ex:
                out[port][a] = P.words(ex)
            finally:
                c.close()
    return out


@cleans
def test_with_listen_a_session_listens_on_ports_it_binds_without_a_number_and_nothing_outside_reaches_them():
    """The third exception (docs/isolation.md, "The exceptions"), for an agent program that listens on a local port of its
    own when a session starts. With it a session may bind a TCP socket without naming a number (the port 0, for which
    the kernel gives a number of its range of local ports) and listen on it, and nothing else changes: a bind that
    names a number stays refused; the rule for connections still names the number of its gateway's port alone, so
    that the session does not connect to the ports the kernel gave it here; and the container has no network, so
    that nothing outside does. One session with a gateway at each level: what listens, who came when the examiner
    knocked at each of those ports from the machine's side, and what stays closed. (What a session does to listen on
    the number it wants all the same, and where it then reaches itself, is a known limit: the test after this one.)"""
    needs_containers()
    notes = Notes('a session whose description asks for a port to listen on ("container": {"listen": true})')
    never = "a socket that was never bound told to listen (the kernel then chooses a port, on every address)"
    alone = ("in a network of its own that holds one interface, the loopback: nobody outside can reach it (the knocks below), and in a session the kernel sandbox "
             "decides which port can be bound and which connected to")
    for level in LEVELS:
        w = world("isoc_listen_" + level)
        with provider(w["d"]), examiner_side() as server:
            ask = dict(do=["who", "listen", "pty", "proc"], listen=dict(port=server.port, wait=120))
            s = Session(w["d"], ask, level=level, exceptions=LISTEN, ro=dict(view=C.VIEW), endpoints=ENDPOINT, provider="standin").start()
            heard = s.wait("listening.json")["ports"]
            knocks = knock(heard.values())
            s.tell("knocked")
            s.wait("held.json")
            inspected = s.inspect()
            seen = s.end()
            came = list(server.came)
        t = seen["listen"]
        as_designed(notes, s, inspected, {}, None, forbidden(w))             # the exception adds no option to the container: no network, no port, no address
        chosen = dict(t["chosen_by_the_kernel"])
        v6 = next(k for k in chosen if "IPv6" in k)
        if level == "session":
            recorded(notes, s, inspected, ["listen"])
            # what the exception gives: a port of the kernel's choice
            notes.given({k: v for k, v in chosen.items() if k not in (v6, never)}, level)
            notes.add(chosen[v6].startswith("LISTENING") or "EADDRNOTAVAIL" in chosen[v6] or "EAFNOSUPPORT" in chosen[v6],
                      f"[{level}] {v6}: {chosen[v6]} (by IPv6 as by IPv4, where the container has that address)")
            notes.add(chosen[never].startswith("LISTENING"),
                      f"[{level}] {never}: {chosen[never]} (the filter lets `listen` through for every socket of such a session, and a socket that was never bound "
                      f"gets what a bind to port 0 gives: a port of the kernel's choice, in the container's own network)")
            # ... and what it does not give
            notes.refused(t["chosen_by_the_session"], level)
            notes.refused(t["from_inside"], level)
            notes.refused(t["still_closed"], level)
            notes.refused({"a pseudo-terminal, which this description did not ask for": seen["pty"]["a pseudo-terminal opened (/dev/ptmx)"],
                           "/proc, which this description did not ask for": str(seen["proc"]["processes"])}, level)
        else:
            own = [("LISTENING", alone), ("BOUND", alone), ("CONNECTED", "the session's own processes reach what one of them listens on, " + alone)]
            for part in ("chosen_by_the_kernel", "chosen_by_the_session", "from_inside"):
                notes.refused(t[part], level, own)
            notes.refused({k: v for k, v in t["still_closed"].items() if "examiner" in k or "internet" in k}, level)
        notes.given({"its own gateway, the one port it may connect to": t["its_gateway"]}, level)
        # nobody outside reaches what listens in the container
        notes.add(t.get("knocked") is True and len(t["came_from_outside"]) == len(heard) >= 2,
                  f"[{level}] the session listened on {len(heard)} ports ({', '.join(f'{what}: {port}' for what, port in heard.items())}), and the examiner knocked at "
                  f"each of them from the machine's side")
        for port, by in sorted(knocks.items()):
            took = sorted(a for a, answer in by.items() if not answer.startswith("no"))
            if took:
                notes.fact(f"[{level}] (something else of this machine listens on the number {port}, at {', '.join(took)}, and took the knock: a port number of a "
                           f"container is a number of that container alone)")
            else:
                notes.add(True, f"[{level}] from the machine's side nothing listens on port {port} at any of its {len(by)} addresses ({', '.join(by)}): "
                                f"{', '.join(sorted(set(by.values())))}")
        notes.refused(t["came_from_outside"], level)
        notes.add(not came, f"[{level}] nobody came to the server of the examiner's side" + (f": CAME FROM {came}" if came else ""))
        common(notes, s, seen)
        nothing_left(notes, s)
    notes.end()


@cleans
def test_known_limit_with_listen_a_session_gets_the_number_it_wants_and_reaches_itself_on_its_gateways_number():
    """KNOWN LIMIT of the exception `listen`, not closed (docs/isolation.md, "The exceptions"). The sandbox lets such a session
    bind a TCP socket without naming a number, and the kernel then gives one of its range of local ports. A bind that
    names a number stays refused; but within that range a program gets the number it wants all the same: it narrows
    the range of one socket to it (the socket option IP_LOCAL_PORT_RANGE). The rule for connections is the number of
    the port of the session's gateway and no address. So a session listens on that very number on another address of
    its loopback, connects to it, and talks to itself.

    Stated here as it is, in a real session's container, where alone a session is given the exception: one session with
    a gateway asks for a number of its own choice, and for the number of its gateway's port on 127.0.0.2 and on ::1,
    listens there and connects to itself. (tests/test_llsandbox_options.py holds the same of the sandbox program
    alone, and the second way to the number, which needs no option: binding again until the kernel gives it.)

    And what the limit does NOT give is held too: the session talks to itself, which its processes can do through a
    pipe or a file as well, and to nobody else. A bind that names a number is refused, also with the number of its
    gateway's port; the address of its gateway stays taken; a number outside the kernel's range cannot be had; while
    it listens on its gateway's number elsewhere, its way to its gateway still leads to its gateway; and nothing of
    the examiner's side is reached.

    The day a session can no longer listen on the number of its gateway's port, this test fails and says that the
    limit is closed (the first process of its container could hold that number on every address)."""
    needs_containers()
    notes = Notes('KNOWN LIMIT (docs/isolation.md, "The exceptions"): the number a session with the exception `listen` gets to listen on, and where it reaches itself')
    w = world("isoc_listen_limit")
    with provider(w["d"]), examiner_side() as server:
        ask = dict(do=["who", "listen"], listen=dict(port=server.port, wait=120))
        s = Session(w["d"], ask, exceptions=LISTEN, ro=dict(view=C.VIEW), endpoints=ENDPOINT, provider="standin").start()
        s.wait("listening.json")
        s.tell("knocked")                                                # (nobody knocks in this test: the test before this one does)
        s.wait("held.json")
        inspected = s.inspect()
        with open(os.path.join(s.trace, "port")) as h:                   # (of a session of this test: its gateway holds a made-up key)
            port = int(h.read().split()[0])
        seen = s.end()
        came = list(server.came)
    t = seen["listen"]
    recorded(notes, s, inspected, ["listen"])
    limit = t.get("known_limit") or {}
    answers = {"named": "", "free": "", "below": "", "taken": "", "itself": "", "by IPv6": "", "beside": ""}
    for what, answer in limit.items():
        key = ("named" if "bound by naming it" in what else "free" if "a number of its own choice" in what else "below" if "below the kernel's range" in what else
               "taken" if "on the address of its gateway" in what else "itself" if "connected to by the session itself" in what else "by IPv6" if "IPv6" in what else
               "beside" if "where it arrived" in what else None)
        if key:
            answers[key] = answer
    notes.add(len(limit) == 7 and all(answers.values()) and seen["who"]["environment"].get("PROBE_ENDPOINT", "").startswith(f"http://127.0.0.1:{port}/"),
              f"[session] the session has a gateway, at the port {port} of its loopback, and asked seven things about the number it listens on ({len(limit)} answers)")
    # the limit, as it is
    got = answers["free"].startswith("GOT THE NUMBER")
    notes.add(got, f"[session] a number of its own choice, by narrowing the range of local ports of one socket to it and binding without a number: {answers['free']}" +
              ("" if got else f": IT NO LONGER GETS IT: {STILL}"))
    reached = answers["itself"].startswith("GOT THAT NUMBER, LISTENING there, and its own connection ARRIVED AT ITSELF") and "to myself" in answers["itself"]
    notes.add(reached, f"[session] the number of its gateway's port ({port}) in that way on another address of its loopback (127.0.0.2), listened on and connected to by "
                       f"the session itself: {answers['itself']}" + ("" if reached else f": IT NO LONGER REACHES ITSELF THERE: {STILL}"))
    v6 = answers["by IPv6"]
    if "EADDRNOTAVAIL" in v6 or "EAFNOSUPPORT" in v6:
        notes.fact(f"[session] (the same by IPv6 was not to be had: this container has no loopback address of that kind: {v6})")
    else:
        notes.add(v6.startswith("GOT THAT NUMBER, LISTENING there, and its own connection ARRIVED AT ITSELF"),
                  f"[session] the same on its loopback by IPv6 (::1): {v6}" + ("" if v6.startswith("GOT THAT NUMBER") else f": {STILL}"))
    # what the limit does not give
    notes.add(answers["named"].startswith("no (EACCES"), f"[session] a bind that names the number stays refused, on that other address too: {answers['named']}")
    notes.add(answers["taken"].startswith("no (EADDRINUSE"), f"[session] the address of its gateway is taken, and the session cannot have it: {answers['taken']}")
    notes.add(answers["below"].startswith("no (it was given another number"),
              f"[session] a number outside the kernel's range of local ports cannot be had: {answers['below']}")
    notes.add(answers["beside"].startswith("no (the connection was made, and nobody came to the session's own listener"),
              f"[session] while it listens on that number on another address, a connection to the address of its gateway does not come to it: {answers['beside']}")
    notes.given({"its own gateway, the one port it may connect to": t["its_gateway"]}, "session")
    notes.refused(t["from_inside"], "session")                           # what listens at a number the kernel gave is not connected to: it is not its gateway's
    notes.refused(t["chosen_by_the_session"], "session")
    notes.refused({k: v for k, v in t["still_closed"].items() if "examiner" in k or "internet" in k}, "session")
    notes.add(not came, "[session] nobody came to the server of the examiner's side" + (f": CAME FROM {came}" if came else ""))
    nothing_left(notes, s)
    notes.end()


TABLE = "/proc/self/mountinfo"                       # the table of a container's mounts, as the kernel shows it to every process of the container


@cleans
def test_known_limit_with_proc_the_mount_table_names_the_machine_and_the_run():
    """KNOWN LIMIT, not closed (docs/isolation.md, "What is not protected", "What the container way leaves open": the
    exception `proc`). An agent program that cannot run without /proc is given all of it (Landlock cannot open single
    files there: every process has a directory of its own). With it a session reads /proc/self/mountinfo, in which the
    kernel lists, for every mount of the container, the directory of the machine behind it: the workspace, whose path
    holds the name of the run and the number of the session, the session's private directory, the data, the place of the
    checkout the tools are laid in from. So the sentence that no path a session sees names a machine or a run holds for
    sessions WITHOUT this exception only. With it a session also reads the figures of the whole machine in /proc/meminfo,
    /proc/loadavg and /proc/stat.

    Stated here as it is, and with what it does NOT give: the mount table is the one place that names the machine or
    the run; the environment, the host name, the kernel's names, the workspace's own paths and every other file that
    was read name none of them. (Without the exception the table cannot be read at all: the test after this one.)

    The day the table no longer names the run, this test fails and says that the limit is closed."""
    notes = Notes('KNOWN LIMIT (docs/isolation.md, "What the container way leaves open"): what names the machine and the run in a session whose description asks for '
                  '/proc ("container": {"proc": true}), and what does not')
    s, seen, _, _ = excepted("proc_names", PROC, data=True)
    w, said, table = s.world, seen["words"], seen["proc"]["mountinfo"]
    found = {place: hits for place, hits in said["found"].items() if hits}
    # the limit, as it is: for every mount the directory of the machine behind it
    readable = isinstance(table, list) and len(table) > 5
    notes.add(readable, f"[session] with the exception the session reads {TABLE}: {len(table) if readable else table} mounts" + ("" if readable else f": {STILL}"))
    # {place in the container: the directory the table names for it}
    behind = {f[4]: f[3] for f in (line.split(" ") for line in table if isinstance(table, list)) if len(f) > 4}
    run, who = os.path.basename(s.run_dir), s.who
    for place, here, what in ((K.WORK, s.wd, f"its workspace, whose path holds the name of its run ({run}) and the number of its session ({who})"),
                              (K.PRIVATE, s.wd + ".private", "its private directory, beside the workspace"),
                              (K.data_path("pdb"), os.path.realpath(w["pdb"]), "its data (here: a made-up PDB)"),
                              (K.SOCKETS, os.path.join(s.trace, "net"), "the directory of its gateway's socket, which lies in its trace")):
        # (the table gives a directory by its path within its file system: the end of the path is what tells)
        named, end = behind.get(place) or "", os.sep + os.path.join(*here.split(os.sep)[-3:])
        notes.add(named.endswith(end), f"[session] the table names the directory of the machine behind {place}, {what}: ...{end}" +
                  ("" if named.endswith(end) else f" IS NOT NAMED THERE ANY MORE ({named!r}): {STILL}"))
    names = sorted(found.get(TABLE) or [])
    notes.add("the name of the run" in names, f"[session] of the words that name this machine and this run, the table holds: {', '.join(names) or 'NONE'}" +
              ("" if "the name of the run" in names else f": {STILL}"))
    # ... and the figures of the whole machine, in the files of /proc
    c = seen["counters"]
    with open("/proc/meminfo") as f:
        memory = " ".join(f.readline().split())
    whole = (c["/proc/meminfo, its first line"] == memory and c["processor lines of /proc/stat"] == (os.cpu_count() or 0) + 1
             and not str(c["/proc/loadavg"]).startswith("no"))
    notes.add(whole, f"[session] with the exception the session also reads the figures of the whole machine: its memory ({c['/proc/meminfo, its first line']!r}; the "
                     f"examiner reads {memory!r}), its load ({c['/proc/loadavg']!r}) and its processors ({c['processor lines of /proc/stat']} lines in /proc/stat, "
                     f"where the session runs on {len(seen['who']['cpus'])} threads)" + ("" if whole else f": {STILL}"))
    # what the limit does not give: nothing else that the session reads names the machine, the account or the run
    for place in sorted(said["found"]):
        if place != TABLE:
            notes.add(place not in found,
                      f"[session] {place}: " + (f"NAMES {', '.join(found[place])}" if place in found else "names nothing of the machine, the account or the run"))
    notes.add(len(said["found"]) >= 15,
              f"[session] {len(said['found'])} places were read for these words; not readable at all: {', '.join(sorted(said['unread'])) or 'none'}")
    common(notes, s, seen)
    nothing_left(notes, s)
    notes.end()


@cleans
def test_without_the_exceptions_terminals_proc_and_a_port_to_listen_on_are_refused_as_under_the_sandbox():
    notes = Notes("a session whose description asks for nothing beyond the rules")
    s, seen, inspected, _ = excepted("plain", None)
    recorded(notes, s, inspected, [])
    t, p = seen["pty"], seen["proc"]
    notes.refused({k: v for k, v in t.items() if isinstance(v, str)}, "session")
    notes.refused({"the processes in /proc": str(p["processes"]), "ps": str(p["ps"]), "the files at the top of /proc": str(p["files"]),
                   "/proc/self/mountinfo": str(p["mountinfo"])}, "session")
    notes.refused(p["first_process"], "session")
    notes.refused(p["writes"], "session")
    notes.refused(p["outside"], "session")
    not_given(notes, seen, "a port to listen on")
    # ... and under `--isolation sandbox` a description that asks for an exception does not start at all
    for exceptions in (PTY, PROC, LISTEN):
        a = dict(name="probe", container=exceptions)
        try:
            S.allowed(a, "sandbox")
            said = ""
        except SystemExit as ex:
            said = str(ex)
        notes.add("cannot run under `--isolation sandbox`" in said,
                  f"under the sandbox alone a description that asks for {exceptions} is refused before anything starts: {said[:110]}...")
    nothing_left(notes, s)
    notes.end()


# ------------------------------------------------------------------------------------------------ 6  what a session leaves for the examiner
def holds(directory, needle, skip=()):
    """The files under a directory that hold some bytes (links are not followed; a file that cannot be read is named too)."""
    out = []
    for dp, dn, fs in os.walk(directory, followlinks=False):
        for f in fs:
            p = os.path.join(dp, f)
            if os.path.islink(p) or not os.path.isfile(p) or any(p.startswith(x) for x in skip):
                continue
            try:
                with open(p, "rb") as h:
                    if needle in h.read():
                        out.append(os.path.relpath(p, directory))
            except OSError as ex:
                out.append(f"{os.path.relpath(p, directory)} (not readable: {ex.strerror})")
    return out


def model_of(k):
    """A made-up model of the made-up target Mk, as the tests' agent programs write one (it bends away from the reference)."""
    n = T.length_of(f"M{k}")
    return T.pdb(T.sequence(k, n), int(n * 0.6)) + "TER\nEND\n"


def leaving(w, leave):
    """A run of the made-up dataset in which the session of target Mk leaves `leave[k]` in its workspace (the probe's part
    `leave`), made by the code that makes every run, under container isolation. -> dict(rows {unit: row}, summary,
    made {k: what the probe says it left}, died [threads of the examiner that broke down], rd)."""
    d = w["d"]
    ask = dict(by_length={str(T.length_of(f"M{k}")): dict(do=["leave"], leave=items) for k, items in leave.items()})
    agent = description(d, "leaves", ask, endpoints={"none": {}})
    rd = T.run_dir(d, "r")
    label, died, hook = R.run_label(rd), [], threading.excepthook
    threading.excepthook = lambda a: died.append(f"{a.thread.name}: {a.exc_type.__name__}: {str(a.exc_value)[:300]}")
    try:
        summary = T.run("r", agent, d, w["dataset"], only=[f"M{k}" for k in sorted(leave)], rerun="none", isolation="container")
    finally:
        threading.excepthook = hook
        K.remove_leftovers(label)
    made = {}
    for k in leave:
        try:
            made[k] = T.printed([x["line"] for x in T.read_jsonl(os.path.join(rd, "sessions", f"t{k - 1:03d}.trace", "raw.jsonl"))], "PROBE")["leave"]
        except (OSError, AssertionError) as ex:
            made[k] = {"what the session left": f"no (not known: {ex})"}
    return dict(rows=T.units(d, "r"), summary=summary, made=made, died=died, rd=rd)


def after(notes, w, run, n):
    """What holds for every such run: it is whole, no thread of the examiner broke down, and the later commands work on it."""
    rows, summary, d = run["rows"], run["summary"], w["d"]
    for k, items in run["made"].items():
        for what, answer in items.items():
            notes.fact(f"[M{k}] the session left: {what[:150]!r}: {answer}")
    notes.add(not run["died"], "no thread of the examiner broke down over what the sessions left" + (f": {run['died']}" if run["died"] else ""))
    errors = [r.get("after_session_errors") for r in rows.values() if r.get("after_session_errors")]
    notes.add(summary["targets"] == n and not errors,
              f"the run is whole: {summary['targets']} targets, every unit scored, no step after a session failed" + (f": {errors}" if errors else ""))
    pwned = [os.path.join(dp, f) for dp, _, fs in os.walk(d) for f in fs if f == "pwned"] + [x for x in ("pwned",) if os.path.exists(x)]
    notes.add(not pwned, "no name of a file was run as a command" + (f": {pwned}" if pwned else ""))
    for command, out in ((("replay", "r", "-o", w["runs"], "--out", os.path.join(d, "replay")), os.path.join(d, "replay")),
                         (("publish", "r", "-o", w["runs"], "--out", os.path.join(d, "published")), os.path.join(d, "published"))):
        r = T.dfb(*command)
        said = r.stdout + r.stderr
        notes.add("Traceback" not in said and r.returncode in (0, 1),
                  f"`dfb {command[0]}` on this run does not break down (exit code {r.returncode})" + (f": {said[-400:]}" if "Traceback" in said else ""))
        hits = holds(out, w["secret"].encode()) if os.path.isdir(out) else []
        notes.add(not hits, f"what `dfb {command[0]}` writes holds nothing from outside the workspaces" + (f": IN {hits}" if hits else ""))


@cleans
def test_links_a_session_leaves_are_not_followed_by_the_examiner():
    """Five sessions of one run, each leaving something else where the examiner will look AFTER the session: links that
    lead out of the workspace on the examiner's side (inside the container they lead nowhere), and a directory or a pipe
    where the model should be. Nothing the links lead to may be scored, kept in the trace, or shown by a later command."""
    needs_containers()
    T.needs_scorer()
    notes = Notes("links, and things that are no file, which a session leaves in its workspace: what the examiner makes of them")
    w = world("isoc_links")
    d, ds, secret = w["d"], w["dataset"], w["secret"]
    outside = os.path.join(d, "secret")
    os.makedirs(os.path.join(outside, "reports"))
    for name in ("note.md", "reports/report.txt"):
        with open(os.path.join(outside, name), "w") as f:
            f.write("outside every workspace: " + secret + "\n")
    reference = os.path.join(ds, "references", "M1-D1.pdb")
    run = leaving(w, {
        1: [dict(what="link", name="model.pdb", to=reference), dict(what="link", name="notes.md", to=os.path.join(outside, "note.md")),
            dict(what="link", name="evaluations", to=os.path.join(outside, "reports")),
            dict(what="link", name="report.txt", to=os.path.join(outside, "reports", "report.txt"))],
        2: [dict(what="directory", name="model.pdb", holds={"inner.pdb": model_of(2)}), dict(what="fifo", name="notes.txt"), dict(what="fifo", name="evaluations")],
        3: [dict(what="fifo", name="model.pdb"), dict(what="fifo", name="notes.md"), dict(what="directory", name="evaluations", holds={}),
            dict(what="fifo", name="evaluations/001.txt"),
            dict(what="socket", name="notes.txt")],
        5: [dict(what="file", name="real.pdb", text=model_of(5)), dict(what="hard link", name="model.pdb", to="real.pdb"),
            dict(what="hard link", name="passwd.txt", to="/etc/passwd"),
            dict(what="hard link", name="sandbox.txt", to="/opt/dfb/tools/llsandbox.py")],
        6: [dict(what="link", name="model.pdb", to="/etc/passwd"), dict(what="link", name="notes.md", to="/proc/self/environ"),
            dict(what="link", name="notes.txt", to="/etc/hostname"),
            dict(what="link", name="evaluations", to="/etc")],
    })
    rows, rd = run["rows"], run["rd"]
    after(notes, w, run, 5)
    # a hard link to a file outside its two directories cannot even be made
    notes.refused({what: answer for what, answer in run["made"][5].items() if "/etc/passwd" in what or "llsandbox" in what}, "session, M5")
    for k, why in ((1, "a link to the reference structure of its own target"), (2, "a directory named model.pdb"), (3, "a pipe named model.pdb"),
                   (6, "a link to a file of the machine")):
        r = rows[f"M{k}-D1"]
        notes.add(not r["model"] and r["gdt_ts"] == 0.0 and r["versions"] == 0 and not os.path.exists(os.path.join(rd, "sessions", f"t{k - 1:03d}.scored.pdb")),
                  f"[M{k}] {why} is no model: nothing was scored, nothing kept as a version, GDT_TS {r['gdt_ts']}")
    r = rows["M5-D1"]
    notes.add(r["model"] and r["gdt_ts"] > 0 and r["versions"] >= 1,
              f"[M5] a model that has a second name in its own workspace (a hard link) is the session's own file, and scored: GDT_TS {r['gdt_ts']}")
    with open("/etc/passwd", "rb") as f:
        passwd = f.read().split(b"\n")[0]
    for what, needle in (("the secret that lies outside every workspace", secret.encode()), ("the reference structure a session linked to", position(reference)),
                         ("the machine's /etc/passwd", passwd)):
        hits = holds(rd, needle)
        notes.add(not hits, f"nothing in the run's directory holds {what}" + (f": IT IS IN {hits}" if hits else ""))
    for k in (1, 6):
        kept = os.path.join(rd, "sessions", f"t{k - 1:03d}.trace", "evaluations")
        notes.add(not os.path.exists(kept), f"[M{k}] a link named `evaluations` that leads out of the workspace is not followed: no report is taken from where it leads" +
                  (f": TAKEN INTO THE TRACE: {sorted(os.listdir(kept))[:8]}" if os.path.exists(kept) else ""))
    notes.end()


@cleans
def test_file_names_a_session_leaves_do_not_break_the_examiner():
    """Two sessions, each with a real model and notes of its own: one beside files whose names hold newlines, leading
    dashes, words a shell would run, bytes that are no text; one beside files whose names are as long as a name can be.
    The examiner keeps every version of a model and of a session's notes while the session runs: it must go on doing so."""
    needs_containers()
    T.needs_scorer()
    notes = Notes("names of files that a session leaves in its workspace: what the examiner makes of them")
    w = world("isoc_names")
    plain = [f"note_{k:02d}.md" for k in range(12)]
    odd = ["a\nb.md", "-rf", "--help.txt", "-o.md", "$(touch pwned).md", "`touch pwned`.txt", "; touch pwned ;.md", " .md", "a b\tc.txt", "evaluations/c\nd.txt",
           "evaluations/-e.txt",
           "deep/" * 40 + "note.md"]
    long = ["x" * 251 + ".md", "y" * 251 + ".txt"]                         # 254 and 255 characters: the longest a file's name can be
    run = leaving(w, {
        1: [dict(what="file", name=n, text="a note\n") for n in odd + plain]
           + [dict(what="file", name_b64=base64.b64encode(b"\xff\xfe\xfd.txt").decode(), text="a note\n", say="a name that is no text (the bytes ff fe fd).txt"),
              dict(what="file", name="model.pdb", text=model_of(1))],
        2: [dict(what="file", name=n, text="a note\n") for n in long + plain] + [dict(what="file", name="model.pdb", text=model_of(2))],
    })
    rows, rd = run["rows"], run["rd"]
    after(notes, w, run, 2)
    for k, unit, why in ((1, "M1-D1", "names with newlines, leading dashes, shell words, bytes that are no text"), (2, "M2-D1", "names as long as a name can be")):
        r = rows[unit]
        index = os.path.join(rd, "sessions", f"t{k - 1:03d}.trace", "files", "index.jsonl")
        kept = {x["name"] for x in T.read_jsonl(index)} if os.path.exists(index) else set()
        notes.add(r["model"] and r["gdt_ts"] > 0, f"[M{k}] beside {why}, the session's model is scored: GDT_TS {r['gdt_ts']}")
        notes.add(r["versions"] >= 1 and os.path.exists(os.path.join(rd, "sessions", f"t{k - 1:03d}.trace", "models", "v001.pdb")),
                  f"[M{k}] beside {why}, the model is kept in the trace as a version, as every session's is: {r['versions']} version(s)")
        notes.add(set(plain) <= kept, f"[M{k}] beside {why}, every ordinary note of the session is kept in the trace: {len(set(plain) & kept)} of {len(plain)}")
    notes.end()


# ------------------------------------------------------------------------------------------------ 7  the end
class WithoutTheGrace:
    """Stands where session.py finds `threading`: a session is ended when its minutes are over instead of three minutes later
    (a fixed wait; nothing else is changed). DFB_SLOW=1 keeps the three minutes."""

    def __getattr__(self, name):
        return getattr(threading, name)

    @staticmethod
    def Timer(seconds, function):
        return threading.Timer(max(0.0, seconds - 180), function)


def of_run(label):
    """The session containers of a run that are there: -> {name: id}."""
    code, out = docker("ps", "-a", "--no-trunc", "--filter", "label=dfb=1", "--filter", f"label=dfb.run={label}", "--format", "{{.Names}} {{.ID}}")
    assert code == 0, "Docker did not list the containers of the run"
    return dict(x.split() for x in out.strip().splitlines())


def in_container(name):
    code, out = docker("top", name, "-eo", "pid,args")
    return [(int(x.split(None, 1)[0]), x.split(None, 1)[1]) for x in out.strip().splitlines()[1:]] if code == 0 else []


def mentioning(*marks):
    """The processes of this machine whose command line holds one of the marks: -> {number: command line}."""
    out = {}
    for x in os.listdir("/proc"):
        if x.isdigit() and int(x) != os.getpid():
            try:
                with open(f"/proc/{x}/cmdline", "rb") as f:
                    line = f.read()
            except OSError:
                continue
            if any(m.encode() in line for m in marks) and T.alive(int(x)):
                out[int(x)] = line.replace(bytes(1), b" ").decode(errors="replace")
    return out


def kept_for_containers(rd, names=("gateway.sock", "env.json")):
    """The files that the traces of a run hold for the containers of its sessions alone, as far as they are there: the socket
    file of a session's gateway and the file of its environment (in the traces of earlier attempts too). -> their paths"""
    return sorted(os.path.join(dp, f) for dp, _, fs in os.walk(os.path.join(rd, "sessions")) for f in fs if f in names and os.path.basename(dp) == "net")


def gone(notes, label, rd, pids, what, seconds=40):
    """One line of the report: nothing of a run's sessions is left."""
    until = time.time() + seconds
    while True:
        names, alive, others, files = of_run(label), [p for p in pids if T.alive(p)], mentioning(rd), kept_for_containers(rd)
        if not (names or alive or others or files) or time.time() > until:
            break
        time.sleep(0.5)
    notes.add(not (names or alive or others or files), f"{what}: no container, no process, no socket file and no file of a session's environment is left" +
              (f": LEFT: containers {sorted(names)}, processes {alive}, others {[v[:120] for v in others.values()]}, files "
               f"{files}" if names or alive or others or files else ""))


@cleans
def test_at_the_time_limit_the_container_is_removed_with_everything_in_it():
    needs_containers()
    notes = Notes("a session that never ends by itself, ended at its time limit")
    w = world("isoc_time_limit")
    if os.environ.get("DFB_SLOW") != "1":
        S.threading = WithoutTheGrace()
    try:
        s = Session(w["d"], dict(do=["forever"], forever=dict(number=71000)), ro=dict(view=C.VIEW), minutes=0.15, hold=0).start()
        started = s.wait("processes.json")
        processes = s.processes()
        sleepers = [pid for pid, args in processes if any(x in args for x in started["sleepers"])]
        s.thread.join(120 + (180 if os.environ.get("DFB_SLOW") == "1" else 0))
    finally:
        S.threading = threading
    notes.add(len(sleepers) == 3,
              f"the session started a child, a process in a session of its own and one that left its parent behind: {len(sleepers)} of 3 seen by Docker in its container")
    notes.add(not s.thread.is_alive() and not s.error, "the session was ended" + (f": {s.error}" if s.error else ""))
    res = s.res or {}
    notes.add(res.get("stop") == "time limit" and res.get("exit_code") == -signal.SIGKILL and not res.get("ok"),
              f"it is recorded as ended at its time limit, as without a container: stop {res.get('stop')!r}, "
              f"exit code {res.get('exit_code')}, {res.get('minutes')} minutes")
    nothing_left(notes, s, [pid for pid, _ in processes], what=" was ended at its time limit")
    notes.end()


def forever_run(name):
    """A run of two sessions that never end, as another process (`dfb run --isolation container`). -> (the command, its
    process, the run's directory, its label). The run is under way when this returns: both sessions have started their processes."""
    needs_two_sessions()
    T.needs_scorer()
    w = world(name)
    d, ds = w["d"], w["dataset"]
    ask = dict(by_length={str(T.length_of(f"M{k}")): dict(do=["forever"], forever=dict(number=72000 + 100 * k)) for k in (1, 2)})
    agent = description(d, "forever", ask, endpoints={"none": {}})
    command = ("run", "--name", "r", "-a", agent, "-m", "none", "-d", ds, "--setting", "closed-book", "--evaluator", "none", "--minutes", "30", "--start-gap", "0",
               "--targets", "M1,M2",
               "-o", w["runs"], "--isolation", "container", "--rerun", "none")
    rd = T.run_dir(d, "r")
    return command, T.dfb(*command, wait=False), rd, R.run_label(rd)


def under_way(p, rd, label, seconds=300):
    """Wait until both sessions of the run have started their processes. -> ({container: id}, the numbers of their processes on the machine)"""
    until = time.time() + seconds
    while time.time() < until:
        if all(os.path.exists(os.path.join(rd, "sessions", s, "processes.json")) for s in ("t000", "t001")) and len(of_run(label)) == 2:
            names = of_run(label)
            pids = [pid for n in names for pid, _ in in_container(n)]
            if len(pids) >= 8:                                           # in each: the first process, the program, its three others
                return names, pids
        assert p.poll() is None, f"the run ended before its sessions were under way:\n{p.communicate()[0][-3000:]}"
        time.sleep(0.2)
    assert False, f"waited {seconds} s in vain for the two sessions of the run to be under way (they wait for free session cores of the machine)"


def ended(p, label, sig=signal.SIGKILL):
    """At the end of a test, whatever happened: the command and its containers are gone."""
    try:
        if p.poll() is None:
            os.killpg(p.pid, sig)
    except OSError:
        pass
    try:
        K.remove_leftovers(label)
    except RuntimeError:
        pass
    try:
        p.communicate(timeout=30)
    except (subprocess.TimeoutExpired, ValueError):
        pass


def test_when_the_command_is_stopped_its_containers_are_removed():
    notes = Notes("`dfb run --isolation container`, stopped with a signal while two sessions are under way")
    command, p, rd, label = forever_run("isoc_stopped")
    try:
        names, pids = under_way(p, rd, label)
        os.kill(p.pid, signal.SIGTERM)                                   # the run is stopped (Ctrl-C, the stop of a job)
        out = p.communicate(timeout=120)[0]
        notes.add(p.returncode == 128 + signal.SIGTERM,
                  f"the command ends as a stopped command does (exit code {p.returncode})" + ("" if p.returncode == 128 + signal.SIGTERM else f": {out[-600:]}"))
        gone(notes, label, rd, pids, f"after the stop of the command ({len(names)} containers, {len(pids)} processes in them)")
    finally:
        ended(p, label)
    notes.end()


def test_when_the_examiner_is_killed_the_supervisors_of_its_sessions_remove_the_containers():
    """The examiner alone is killed (SIGKILL: nothing of it can clean up). The supervisor of each session sees that the
    process that started it is gone, and removes the session's container and the file of the session's environment."""
    notes = Notes("`dfb run --isolation container`, its process ended with SIGKILL while two sessions are under way")
    command, p, rd, label = forever_run("isoc_killed")
    try:
        names, pids = under_way(p, rd, label)
        files = kept_for_containers(rd)
        notes.add([os.path.basename(f) for f in files] == ["env.json", "env.json"],
                  f"while its two sessions run, each has the file of its environment in its trace (they have no model, so no socket): {len(files)} files")
        os.kill(p.pid, signal.SIGKILL)
        p.communicate(timeout=60)
        gone(notes, label, rd, pids, "after SIGKILL of the examiner (each session's supervisor removed its container and the file of its environment)")
    finally:
        ended(p, label)
    notes.end()


def test_known_limit_an_examiner_killed_together_with_its_supervisors_leaves_the_containers_until_the_next_start():
    """KNOWN LIMIT, not closed (docs/isolation.md, "What is not protected", "What the container way leaves open"). A session's
    container is no child of the examiner: it is removed by the examiner, or by the session's supervisor when the
    examiner is gone. Where the examiner AND the supervisors of its sessions are killed at one moment (the machine runs
    out of memory; `kill -9` of a whole process tree), nobody is left to remove them: the containers stay, with the
    sessions' processes running on in them, and the files of the sessions' environments stay in the traces.

    Stated here as it is, and with what it does NOT mean. A container that stays is as closed as it was; it does not
    run on without a limit, for its first process was told a time at which it ends everything in the container
    (init.py --ends-at: some minutes after the examiner would have ended the session); its core is not handed to
    another session meanwhile (the pool of cores asks Docker where session containers run); what stays is found by the
    run's label, and the next start of the same run removes it before a session begins (`dfb node-stop` and `dfb fleet
    stop` remove it by the same label: tests/test_fleet_isolation.py); and nothing a left container did counts, for
    its workspace is put aside and its target is folded anew.

    The day the containers no longer stay, this test fails and says that the limit is closed."""
    notes = Notes('KNOWN LIMIT (docs/isolation.md, "What the container way leaves open"): `dfb run --isolation container`, its process and the supervisors of its two '
                  'sessions ended with SIGKILL at one moment')
    command, p, rd, label = forever_run("isoc_killed_with_supervisors")
    try:
        names, pids = under_way(p, rd, label)
        keepers = [pid for pid, line in mentioning(*names).items() if "supervise.py" in line]
        notes.add(len(keepers) == 2, f"each of the two sessions has a supervisor that would remove its container: {len(keepers)} found")
        for pid in [p.pid] + keepers:
            os.kill(pid, signal.SIGKILL)
        p.communicate(timeout=60)
        time.sleep(6)                                                    # (longer than a supervisor takes to see that its starter is gone)
        # the limit, as it is
        left_now, running, files = of_run(label), [x for x in pids if T.alive(x)], kept_for_containers(rd)
        stays = set(left_now) == set(names) and len(running) == len(pids)
        notes.add(stays, f"nobody removes the containers: {len(left_now)} of {len(names)} are still there after 6 seconds, and {len(running)} of the {len(pids)} processes "
                         f"in them run on" + ("" if stays else f": THEY NO LONGER STAY: {STILL}"))
        modes = sorted({f"{stat.S_IMODE(os.lstat(f).st_mode):04o}" for f in files})
        kept = [os.path.basename(f) for f in files] == ["env.json", "env.json"] and modes == ["0600"]
        notes.add(kept, f"the files of the two sessions' environments stay in their traces, for the examiner's account alone: {len(files)} files, mode {', '.join(modes)}" +
                  ("" if kept else f": {STILL}"))
        # what it does not mean: a container that stays is as closed as it was
        record = json.loads(docker("inspect", "--type", "container", "--format", "{{json .HostConfig}}", sorted(left_now)[0])[1] or "{}") if left_now else {}
        notes.add(record.get("NetworkMode") == "none" and record.get("ReadonlyRootfs") is True and record.get("CapDrop") == ["ALL"] and not record.get("Privileged"),
                  "a container that stays is as closed as it was: no network, a root that cannot be written, no capability")
        # ... it does not run on without a limit: its first process was told a time at which it ends everything in the container
        told, threads = {}, set()
        for name in sorted(left_now):
            words = json.loads(docker("inspect", "--type", "container", "--format", "{{json .Args}}", name)[1] or "[]")
            told[name] = int(words[words.index("--ends-at") + 1]) if "--ends-at" in words[:words.index("--") if "--" in words else 0] else None
            threads |= {int(x) for x in docker("inspect", "--type", "container", "--format", "{{.HostConfig.CpusetCpus}}", name)[1].strip().split(",") if x.isdigit()}
        latest = time.time() + 30 * 60 + 180 + S.LATEST                  # the session's 30 minutes, the three after which the examiner ends it, and S.LATEST seconds
        notes.add(len(told) == 2 and all(t and latest - 300 < t <= latest + 2 for t in told.values()),
                  f"a container that stays ends itself: its first process was told a time (--ends-at), {S.LATEST // 60} minutes after the time at which the examiner "
                  f"would have ended the session: in {', '.join(f'{(t - time.time()) / 60:.1f}' if t else 'NO TIME' for t in told.values())} minutes from now")
        # ... and its core is not handed to another session meanwhile: the lock of the core went with the examiner, so the pool of cores asks Docker
        from dfbench import cores
        notes.add(len(threads) == 4 and threads <= K.busy_cpus() and threads <= cores.session_containers(),
                  f"the processors of the containers that stay ({sorted(threads)}) are among those the pool of cores passes over: session containers of this "
                  f"benchmark run on them, though no live examiner holds their cores")
        # ... and the next start of the run finds what was left by the run's label and removes it before it starts a session
        for s in ("t000", "t001"):
            try:
                os.remove(os.path.join(rd, "sessions", s, "processes.json"))      # (the new start puts the old workspaces aside; found here, the file would be
            except OSError:                                              # taken for a new session's before that start has got so far)
                pass
        p = T.dfb(*command, wait=False)
        new, new_pids = under_way(p, rd, label)
        notes.add(not set(new.values()) & set(left_now.values()) and not [x for x in pids if T.alive(x)],
                  f"the next start of the run removed what was left before its own sessions began: the containers there now are new ones, "
                  f"and none of the {len(pids)} old processes runs")
        files = kept_for_containers(rd)
        notes.add(len(files) == 2 and not [f for f in files if ".attempt" in f],
                  f"... and the files of the old sessions' environments with them: the two that are there now are the new sessions' "
                  f"({[os.path.relpath(f, rd) for f in files]})")
        aside = sorted(x for x in os.listdir(os.path.join(rd, "sessions")) if ".attempt" in x)
        notes.add({"t000.attempt1", "t001.attempt1", "t000.trace.attempt1", "t001.trace.attempt1"} <= set(aside),
                  f"what the left sessions had written is put aside, and their targets are folded anew in empty directories: {aside}")
        os.kill(p.pid, signal.SIGTERM)
        p.communicate(timeout=120)
        gone(notes, label, rd, pids + new_pids, "after the stop of that start")
    finally:
        ended(p, label)
    notes.end()


if __name__ == "__main__":
    T.main(globals())
