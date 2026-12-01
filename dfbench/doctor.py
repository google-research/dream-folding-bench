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
"""Is this machine ready to run the benchmark?    dfb doctor [--dataset casp16] [--setting open-book] [--agent NAME] [--isolation container]

Goes through everything a run needs and says what is there and what is missing. Nothing is changed. An agent program
that is on the machine is asked for its version twice: as it stands, and inside the sandbox a session of that agent
gets, because a program can be there and still be unable to start in a session. The question is the least a program
answers: one that needs more to start a session than to say its version (it listens on a port, it opens a terminal) is
in order here and ends its first session at once; one short session of a run shows that (agents/README.md). A row that
begins with `note` is neither: something about the machine that whoever administers it should know (what the kernel
does with a process that crashes; that sessions have no memory limit of their own; a number of the kernel that all
sessions share; what a restart of Docker does to session containers), with what to do about it; no run waits for it.

The two ways to isolate a session (docs/isolation.md) need different things, and the rows say which are needed for the
one that is asked about (`--isolation`; default: this machine's setting ISOLATION, which is sandbox unless it says
otherwise). The sandbox way needs the programs of a session on the machine. The container way takes them from the
session image and needs Docker instead: that Docker answers, that the session image is here and was built from this
code's version, and that a session's container starts closed. For the last a container is started as a session's is,
with a small program in place of an agent, and removed again.
"""
import json
import os
import resource
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time

from . import agents
from . import config as C
from . import cores
from . import datasets
from . import providers


def landlock_abi():
    """The Landlock version of the running kernel, asked from the kernel itself (0: none). The sandbox needs 6 or newer.
    Not read from /sys/kernel/security: that is not visible inside a container, where Landlock works all the same."""
    import ctypes
    try:
        return max(0, ctypes.CDLL(None, use_errno=True).syscall(444, None, 0, 1))        # landlock_create_ruleset(NULL, 0, VERSION)
    except OSError:
        return 0


def _can_write(d):
    """Can runs be written under this directory (which may not exist yet: then the nearest directory above it decides)?"""
    d = os.path.abspath(d)
    while not os.path.exists(d) and os.path.dirname(d) != d:
        d = os.path.dirname(d)
    return os.path.isdir(d) and os.access(d, os.W_OK | os.X_OK)


def starts_in_a_session(a, seconds=60):
    """Does the agent program start inside a session? `PROGRAM --version` is started once in the sandbox a session of this
    agent gets (session.plan() with a copy of the description whose command line is the program and `--version` and whose
    endpoint is no model): no model, no gateway, no credential, on the threads the machine keeps for everything else (as
    far as this process may run on them: _probe_threads), in a directory that is removed afterwards. A program that says
    its version outside the sandbox may still be unable to start inside it (one aborted there because a session may not
    read /proc/self/maps), and every session of a run then ends at once: "the agent program never began".
    -> (did it start?, the first line it printed, or what it said when it failed)"""
    from . import session
    asked = dict(a, argv=["{PROGRAM}", "--version"], endpoints={"none": {}})
    line, d = f"`{os.path.basename(a['program'])} --version`", None
    try:
        d = tempfile.mkdtemp(prefix="dfb_doctor_")
        wd = os.path.join(d, "t000")
        for x in (wd, wd + ".private/home", wd + ".private/cfg", wd + ".private/tmp"):
            os.makedirs(x)
        cmd, env, files = session.plan(asked, "none", {}, "none", "", wd, {}, seconds / 60, a.get("effort") or C.EFFORT, C.TURNS, _probe_threads(), "doctor", False, [], {},
                                       "", "", time.time() + seconds)
        for path, text in files.items():                                 # the settings files of the description, as a session finds them (only where
            if path.startswith(d + os.sep):                              # a session has its own: the doctor changes nothing of the machine)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "w") as f:
                    f.write(text)
        p = subprocess.Popen(session._supervised(cmd), cwd=wd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             errors="replace", start_new_session=True)
        try:
            out = p.communicate(timeout=seconds)[0]
        except subprocess.TimeoutExpired:
            session._end(p)                                              # its supervisor ends everything the program started
            session.sweep(wd + ".private")
            p.stdout.close()
            return False, f"{line} did not end within {seconds:g} seconds inside the sandbox of a session"
        said = [x.strip() for x in out.split("\n") if x.strip()]
        if p.returncode == 0:
            return True, (said[0] if said else "it printed nothing")[:120]
        how = f"was ended by signal {-p.returncode}" if p.returncode < 0 else f"ended with exit code {p.returncode}"
        return False, (f"{line} {how} inside the sandbox of a session, where it has what a session has and no more (agents/README.md). It said: "
                       + (" | ".join(said)[-400:] if said else "nothing"))
    except OSError as ex:
        return False, f"{line} could not be started inside the sandbox of a session ({type(ex).__name__}: {ex})"
    finally:
        if d:
            shutil.rmtree(d, ignore_errors=True)


# What the probe of a session's container runs there, as the first process's command: it looks at its own container and
# prints one line. Nothing of the machine is named in it but the port it is told.
PROBE = r"""
import json, os, socket, sys
seen = {}
try:
    seen["interfaces"] = sorted(os.listdir("/sys/class/net"))
except OSError as ex:
    seen["interfaces"] = ["not listed: " + str(ex)]
caps = {}
try:
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith(("Cap", "NoNewPrivs")):
                caps[line.split(":")[0]] = line.split(":")[1].strip()
except OSError as ex:
    caps["error"] = str(ex)
seen["status"] = caps
seen["uid"] = os.getuid()
written = []
for place in ("/", "/etc", "/usr", "/opt/dfb", "/tmp", "/var/tmp", "/home"):
    path = os.path.join(place, "dfb_probe_%d" % os.getpid())
    try:
        with open(path, "w") as f:
            f.write("x")
        os.remove(path)
        written.append(place)
    except OSError:
        pass
seen["root_written"] = written
for name, place in (("work", "/work"), ("private", "/session")):
    try:
        with open(os.path.join(place, "probe.txt"), "w") as f:
            f.write("written by the probe\n")
        seen[name] = True
    except OSError as ex:
        seen[name] = str(ex)
seen["cwd"] = os.getcwd()
seen["docker_socket"] = [p for p in ("/var/run/docker.sock", "/run/docker.sock") if os.path.exists(p)]
try:
    c = socket.create_connection(("127.0.0.1", int(sys.argv[1])), timeout=20)
    c.settimeout(20)
    seen["gateway"] = c.recv(100).decode(errors="replace")
    c.close()
except OSError as ex:
    seen["gateway"] = "error: " + str(ex)
print("DFB-PROBE " + json.dumps(seen), flush=True)
"""
PROBE_PORT = 8399                # the port the probe's way to its socket listens on, inside the container (which has a loopback of its own)
ANSWER = "the socket answers"


def _probe_threads():
    """The hardware threads a probe of the doctor runs on (a program in a session's sandbox, a session's container): those
    the machine keeps for everything but sessions, as far as this process itself may run on them; else its own. A process
    that is held to some threads (an examiner in a container that was given the session cores and no other) cannot bind
    a probe to threads outside them: the sandbox then ended with "Invalid argument", the agent program counted as one
    that does not start in a session, and every run was refused."""
    mine = os.sched_getaffinity(0)
    return sorted(set(C.SHARED_CORES) & mine) or sorted(mine)


# What a child of the doctor does with the session cores: it binds itself to each in turn, as the sandbox binds a session,
# and prints those the kernel refuses.
BIND = "import json, os, sys\nbad = []\nfor threads in json.loads(sys.argv[1]):\n    try:\n        os.sched_setaffinity(0, threads)\n    except OSError:\n        bad.append(threads)\nprint(json.dumps(bad))"


def refused_cores(session_cores=None, seconds=30):
    """The session cores a session cannot be bound to: -> [[hardware threads of one core], ...], those the kernel refuses
    to a child of this process. The cores for sessions are counted from the machine's topology (config.py), whatever CPU
    set this process was given (a container's --cpuset-cpus, a job's control group). A session bound to a core outside
    that set ends in the sandbox with "Invalid argument" before its agent program starts: it is run once more, on
    whatever core is free then, and where that is another such core the target stands with zero. A child process tries
    (this process stays on its own threads). A mere affinity (taskset) refuses nothing: a child may widen it again.
    -> None where the child could not be asked."""
    session_cores = C.SESSION_CORES if session_cores is None else session_cores
    try:
        r = subprocess.run([sys.executable, "-c", BIND, json.dumps([list(c) for c in session_cores])], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=seconds)
        return [list(c) for c in json.loads(r.stdout)]
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


CORE_PATTERN = "/proc/sys/kernel/core_pattern"


def crash_handler(path=None, hard=None):
    """What the kernel does with a process that dies of a signal (kernel.core_pattern, read as the kernel and the sandbox
    read it: by its first character). -> (True, what) where it writes a file or nothing: a session's core limit is 0
    there, so nothing at all is written for a process of a session.
    -> (None, what it means and what to do), a note, where the pattern is a pipe to a program, names a socket, or cannot
    be read. With a pipe the kernel starts that program as root for a process that crashes: outside the sandbox and
    outside every container, with the memory of the dead process on its input. A core limit of 0 does not stop it; a
    limit of exactly 1 does, and that is the limit the sandbox gives a session on such a machine (sandbox/llsandbox.py),
    unless this process has a hard limit of 0, which nothing it starts can raise (hard: the hard core limit to go by;
    default: this process's). With a socket no limit is known to stop it. None stands for a note: no run waits for
    this, and whether that program may be trusted with what crashes is for whoever administers the machine to say."""
    path = path or CORE_PATTERN
    try:
        with open(path) as f:
            raw = f.read()
    except OSError as ex:
        return None, f"kernel.core_pattern cannot be read here ({path}: {ex.strerror or ex}): what the kernel does with a process that crashes is not known"
    pattern = raw.strip()
    off = "No run needs it. To switch it off for the whole machine, as root: `sysctl -w kernel.core_pattern=core`, or switch that program off (docs/isolation.md)"
    if raw[:1] == "@":
        return None, (f"kernel.core_pattern names a socket ({pattern}): the kernel hands a process that crashes, a session's too, to the server that listens there; the "
                      f"sandbox's core limit is 0 on such a machine and no limit is known to stop it. {off}")
    if raw[:1] != "|":
        return True, (("kernel.core_pattern is " + repr(pattern) if pattern else "kernel.core_pattern is empty")
                      + ": no program is started for a process that crashes (and nothing is written for one of a session: its core limit is 0)")
    program = (pattern[1:].split() or ["a program"])[0]
    hard = resource.getrlimit(resource.RLIMIT_CORE)[1] if hard is None else hard
    sessions = ("Not for a process of a session: the sandbox gives a session the core limit 1, at which the kernel starts no such program, and keeps it whatever the "
                "session asks for. " if hard != 0 else
                "ALSO for a process of a session: this process has a hard core limit of 0, which no sandbox it starts can raise to the limit 1 that would stop the kernel "
                "(start dfb where `ulimit -Hc` is not 0). ")
    # (`dfb run` gives itself the limit 1 on such a machine, cli_run.away_from_the_crash_handler(); the note read as if everything of the examiner's side were handed on)
    runs = "" if hard == 0 else "Not for `dfb run` and what it starts for itself (gateways, supervisors, relays): it sets its own core limit to 1 when it starts. "
    return None, (f"kernel.core_pattern pipes the memory of a process that crashes to a program ({program}). The kernel starts it as root, outside the sandbox and outside "
                  f"every container, for a process of the examiner's side that crashes (a core limit of 0 does not stop a pipe). {runs}{sessions}{off}")


MEMORY = "/proc/meminfo"


def memory(sessions, box, limit=None, path=None):
    """The memory of a session, for `sessions` of them at a time. -> (True, what) where every session has a limit of its own
    that the machine can hold for all of them: under container isolation with the setting SESSION_MEMORY_GB (limit; None:
    the setting). -> (None, what it means and what to do), a note, everywhere else. Without a limit a session may use
    all the memory of the machine, and a kernel that runs short ends whichever process it finds largest: a session that
    did nothing wrong, or the examiner, and with it every session of every run it holds. box: the sessions are isolated
    in containers; in the sandbox a session has no limit of this kind, whatever is set."""
    limit = C.SESSION_MEMORY_GB if limit is None else limit
    try:
        with open(path or MEMORY) as f:
            total = next(int(x.split()[1]) for x in f if x.startswith("MemTotal:")) / 1e6
    except (OSError, ValueError, IndexError, StopIteration):
        total = None
    has = f"this machine has {total:.0f} GB" if total else "how much memory this machine has is not known"
    less = "A machine that runs short of memory loses whichever process the kernel finds largest: another session's, or the examiner with every session it holds"
    if not box:
        return None, (f"in the sandbox a session has no memory limit of its own ({has}; {sessions} sessions at a time). {less}. Under container isolation the setting "
                      f"SESSION_MEMORY_GB gives every session a limit" + (f" (it is {limit:g} here, and is not used by this way)" if limit else "") + " (docs/isolation.md)")
    if not limit:
        advice = f", for example {max(1, int((total - 8) / max(1, sessions)))}" if total and total > 8 + sessions else ""
        return None, (f"none (SESSION_MEMORY_GB is not set; {has}; {sessions} sessions at a time): a session's container may use all the memory of the machine. {less}. "
                      f"Set SESSION_MEMORY_GB to the gigabytes one session may use{advice} (machine.example.json)")
    if total and limit * sessions > total:
        return None, (f"SESSION_MEMORY_GB = {limit:g}: {sessions} sessions at a time may use {limit * sessions:g} GB together, and {has}: the limit does not keep the "
                      f"machine from running short. {less}")
    return True, f"SESSION_MEMORY_GB = {limit:g}: a session's container may use {limit:g} GB and no swap beyond it; {sessions} at a time use {limit * sessions:g} GB at most ({has})"


WATCHERS = "/proc/sys/fs/inotify/max_user_instances"
WATCHERS_EACH = 16                                   # inotify instances counted for one session: an agent program holds one or two, and its tools some more


def watchers(sessions, path=None):
    """A number the kernel counts per ACCOUNT, and that every session of the machine draws on: the inotify instances
    (fs.inotify.max_user_instances; watchers of files, which agent programs open). Sessions run under the examiner's
    account, in the sandbox and in a container alike, so they share it. -> (True, what) where it holds enough for
    `sessions` sessions at a time; (None, what it means and what to do), a note, where it does not or cannot be read.
    Whatever the number, one session can use it up, and the programs of the others then get no watcher (docs/isolation.md)."""
    try:
        with open(path or WATCHERS) as f:
            n = int(f.read().strip())
    except (OSError, ValueError):
        return None, f"fs.inotify.max_user_instances cannot be read here ({path or WATCHERS}): how many file watchers the sessions of this machine share is not known"
    shared = "all sessions of this machine draw on that number together (they run under one account), so one session can use it up"
    if n >= WATCHERS_EACH * sessions:
        return True, f"fs.inotify.max_user_instances is {n}: enough for {sessions} sessions at a time; {shared} (docs/isolation.md)"
    return None, (f"fs.inotify.max_user_instances is {n}, and {sessions} sessions may run at a time: {shared}, and with this number their ordinary use comes near it "
                  f"(an agent program holds one or two, its tools more); a program then gets no file watcher (\"too many open files\"). "
                  f"As root: `sysctl -w fs.inotify.max_user_instances={max(1024, 2 * WATCHERS_EACH * sessions)}` (docs/isolation.md)")


def live_restore(seconds=20):
    """What happens to session containers when the Docker daemon is stopped or restarted (an upgrade of its package does
    that): with Docker's `live-restore` they go on; without it every one of them ends at that moment, whatever its
    session was doing. -> (True, what) where it is on; (None, what it means and what to do), a note, where it is off or
    Docker does not say."""
    from . import setup
    code, out, err = setup._ask(["info", "--format", "{{.LiveRestoreEnabled}}"], seconds)
    if code == 0 and out.strip() == "true":
        return True, "live-restore is on: session containers go on while the Docker daemon is restarted"
    if code == 0 and out.strip() == "false":
        return None, ("live-restore is off: when the Docker daemon is stopped or restarted (an upgrade of its package), every session container of this machine ends at "
                      "that moment. To keep them: \"live-restore\": true in /etc/docker/daemon.json, then `systemctl reload docker` (docs/isolation.md)")
    return None, f"Docker does not say whether its containers outlive a restart of its daemon (`docker info`: {err or out.strip() or 'no answer'})"[:300]


def not_closed(seen):
    """What the probe saw in its container (the line PROBE prints) -> what is wrong with it, in words; [] for a container
    that is closed as a session's must be."""
    from . import container
    status, wrong = seen.get("status") or {}, []
    if seen.get("interfaces") != ["lo"]:
        wrong.append(f"network interfaces: {', '.join(seen.get('interfaces') or ['none'])} (only the loopback should be there)")
    caps = {k: v for k, v in status.items() if k.startswith("Cap") and v.strip("0")}
    if not all(k in status for k in ("CapEff", "CapPrm", "CapBnd")):
        wrong.append(f"its capabilities could not be read ({status.get('error') or 'its /proc/self/status names none'})")
    else:
        if caps:
            wrong.append(f"capabilities: {caps} (every set should be empty)")
        if status.get("NoNewPrivs") != "1":
            wrong.append("a program in it could gain privileges (no_new_privs is not set)")
    if seen.get("uid") == 0:
        wrong.append("its processes are root")
    if seen.get("root_written"):
        wrong.append(f"its root file system can be written ({', '.join(seen['root_written'])})")
    for key, what in (("work", "the workspace"), ("private", "the session's private directory")):
        if seen.get(key) is not True:
            wrong.append(f"{what} cannot be written ({seen.get(key)})")
    if seen.get("cwd") != container.WORK:
        wrong.append(f"it starts in {seen.get('cwd')}, not in {container.WORK}")
    if seen.get("docker_socket"):
        wrong.append(f"the Docker socket is in it ({', '.join(seen['docker_socket'])})")
    if seen.get("gateway") != ANSWER:
        wrong.append(f"the gateway's socket did not answer ({seen.get('gateway')})")
    return wrong


def session_container_closed(runs_dir=None, seconds=90):
    """Does a session's container start, and is it closed? One is started as a session's is (container.command(): the
    session image, its first process, no network, a read-only root, no capability, the examiner's account, a workspace
    and a private directory mounted, the directory of a gateway's socket) with a small program in place of the sandbox
    and the agent. The program looks at its container; the socket it is given is one this function listens on. Checked:
    no network interface but the loopback, no capability and none to be gained, not root, a root file system that cannot
    be written, a workspace and a private directory that can, no Docker socket, an answer through the gateway's socket,
    what the program wrote found in the workspace under the examiner's own account, and the container gone afterwards.
    Its directories are made in the system's temporary directory (where the examiner is in a container itself: in the
    runs directory, the one place of it the Docker daemon can see) and removed.
    -> (is it closed?, what was seen, or what is wrong)"""
    from . import container
    d = name = listener = None
    try:
        inside = container.own_mounts() is not None
        d = tempfile.mkdtemp(prefix=".dfb_doctor_", dir=os.path.abspath(runs_dir or C.RUNS) if inside else None)
        work, private, net = (os.path.join(d, x) for x in ("work", "private", "net"))
        for x in (work, private, net):
            os.makedirs(x)
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        place = os.path.join(net, os.path.basename(container.SOCKET))
        if len(os.fsencode(place)) > 100:                                # longer than a socket's address holds: named through its directory, which is opened
            fd = os.open(net, os.O_RDONLY | os.O_DIRECTORY)              # (the descriptor stays open for the moment this function takes)
            listener.bind(f"/proc/self/fd/{fd}/{os.path.basename(place)}")
            os.close(fd)
        else:
            listener.bind(place)
        os.chmod(place, 0o666)
        listener.listen(4)
        listener.settimeout(1.0)
        done = threading.Event()

        def answer():                                                    # what a gateway would be at the other end of the socket: here, one line
            while not done.is_set():
                try:
                    c, _ = listener.accept()
                except socket.timeout:
                    continue
                except OSError:
                    return
                try:
                    c.sendall(ANSWER.encode())
                finally:
                    c.close()

        threading.Thread(target=answer, daemon=True).start()
        name = container.name(None, "doctor")
        cmd = container.command([container.PYTHON, "-I", "-c", PROBE, str(PROBE_PORT)], cpus=_probe_threads(), name=name, mounts=dict(workspace=work, private=private),
                                socket_dir=net, port=PROBE_PORT, labels={"dfb.session": "doctor"})
        try:
            r = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace", timeout=seconds, start_new_session=True)
        except subprocess.TimeoutExpired:
            return False, f"a container of the session image did not end a program of a few lines within {seconds:g} seconds"
        finally:
            done.set()
        line = next((x for x in r.stdout.splitlines() if x.startswith("DFB-PROBE ")), None)
        if r.returncode != 0 or line is None:
            said = " | ".join(x.strip() for x in (r.stderr or r.stdout).splitlines() if x.strip())[-400:] or "nothing"
            return False, f"a container of the session image {C.SESSION_IMAGE} did not run the probe (exit code {r.returncode}); it said: {said}"
        wrong = not_closed(json.loads(line[len("DFB-PROBE "):]))
        try:
            st = os.stat(os.path.join(work, "probe.txt"))
            if st.st_uid != os.getuid():
                wrong.append(f"what it wrote into the workspace belongs to account {st.st_uid}, not to the examiner's ({os.getuid()})")
        except OSError:
            wrong.append("what it wrote into its workspace is not in the directory that was mounted there")
        if not container.remove(name):
            wrong.append(f"its container {name} could not be removed")
        name = None
        if wrong:
            return False, "; ".join(wrong)
        return True, "no network interface but the loopback, no capability, not root, a read-only root, the workspace writable, the gateway's socket answers; removed again"
    except (OSError, ValueError, RuntimeError) as ex:                    # (ValueError: an argument container.py refuses; RuntimeError: Docker does not tell the examiner's own mounts)
        return False, f"a session's container could not be started as a probe ({type(ex).__name__}: {ex})"
    finally:
        if listener:
            listener.close()
        if name:                                                         # the probe did not get to its end: its container must not stay
            try:
                container.remove(name)
            except Exception:
                pass
        if d:
            shutil.rmtree(d, ignore_errors=True)


def starts_in_a_container(a, runs_dir=None, minutes=0.5):
    """Does the agent program start in a session's container? `PROGRAM --version` is run as a session of the container way
    is (session.run with a copy of the description whose command line is the program and `--version` and whose endpoint
    is no model): the program of the session image, in a container of its own, inside the sandbox, with what the
    description asks for beyond the rules and no more. No model, no gateway, no credential, on the threads the machine
    keeps for everything else, in a directory that is removed afterwards. A program that does not answer is ended as a
    session is: three minutes after its time.
    -> (did it start?, the first line it printed, or what a session of this agent is refused for, or what it said when it failed)"""
    from . import container, session
    asked = dict(a, argv=["{PROGRAM}", "--version"], endpoints={"none": {}}, stream="text", stdin=None)
    line, d = f"`{os.path.basename(a['program'])} --version`", None
    try:
        inside = container.own_mounts() is not None                      # (then the runs directory is the place of this process that Docker can see)
        d = tempfile.mkdtemp(prefix=".dfb_doctor_", dir=os.path.abspath(runs_dir or C.RUNS) if inside else None)
        wd = os.path.join(d, "t000")
        res = session.run(asked, "none", "", wd, minutes=minutes, cpus=_probe_threads(), who="doctor", search_tools=False, start_gap=0, isolation="container")
        if res.get("stop") == "not started":                             # the machine refused the start, and the result says what showed it (read as an end, the
            why = " ".join(str(res.get("not_started") or "").split())[:400] or "the session says no more"      # row said `exit code None ... It said: nothing`)
            return False, f"{line} could not be started in a session's container ({why})"
        with open(os.path.join(wd + ".trace", "raw.jsonl")) as f:
            said = [x for x in (str(json.loads(y).get("line") or "").strip() for y in f if y.strip()) if x]
        if res.get("ok") and res.get("exit_code") == 0:
            return True, (said[0] if said else "it printed nothing")[:120]
        how = "did not end in its time" if res.get("stop") == "time limit" else f"ended with exit code {res.get('exit_code')}"
        return False, (f"{line} {how} in a session's container, where it has what a session has and no more (agents/README.md, docs/isolation.md). It said: "
                       + (" | ".join(said)[-400:] if said else "nothing"))
    except SystemExit as ex:                                             # what a session of this agent is refused for, in the words of the refusal
        return False, str(ex)
    except (OSError, RuntimeError, ValueError) as ex:
        return False, f"{line} could not be started in a session's container ({type(ex).__name__}: {ex})"
    finally:
        if d:
            shutil.rmtree(d, ignore_errors=True)


def no_docker_by_design(mark="/.dockerenv", sock=None):
    """Is this the benchmark's own container, started without this machine's Docker socket? `dfb --docker` hands the socket
    to a command with container isolation and to no other (docker.py). There the docker command fails for want of the
    socket, whatever the machine's Docker does.
    Told by: the file Docker puts into every container (mark), the record of its build that the image holds (BUILD in
    DFB_HOME), a docker command that is there (the image's own client), and no socket where that command looks for its
    daemon (sock; DOCKER_HOST names no other way). A docker command that is not there is another matter, and is said
    as on any machine."""
    from . import container, docker
    return bool(os.path.exists(mark) and os.path.isfile(os.path.join(C.HOME, "BUILD")) and shutil.which(container.docker()[0]) and not os.environ.get("DOCKER_HOST")
                and not os.path.exists(sock or docker.SOCKET))


def container_rows(needed=True, runs_dir=None):
    """The rows about the container way: -> [(what, ok, detail, needed)]. Docker is asked first, the session image only if
    Docker answers, and a container is started only if both are in order."""
    from . import container
    probe = "a session container starts closed"
    ok, detail = container.docker_answers()
    silent = "Docker does not answer"
    if not ok and no_docker_by_design():
        # (Asked through `dfb --docker doctor`, the row said to see that the Docker daemon runs and to name the docker
        # command with DFB_DOCKER: the daemon ran, and that very command had started the container the doctor was in.)
        detail, silent = ("not asked here: this container was given no Docker socket (`dfb --docker` hands this machine's to a command with container isolation alone). "
                          "`./dfb --docker doctor --isolation container` asks it"), "Docker is not asked here"
    out = [("docker for session containers", ok, f"`{' '.join(container.docker())}`: {detail}" if ok else detail, needed)]
    if not ok:
        return out + [("session image", False, f"{C.SESSION_IMAGE}: not looked for ({silent})", needed), (probe, False, f"not tried ({silent})", needed)]
    there, which = container.image_ready()
    out.append(("session image", there, which, needed))
    if not there:
        return out + [(probe, False, "not tried (the session image is not in order)", needed)]
    ok, why = container.available()                                      # the rest of what a session's container needs: an examiner that is not root, and
    if not ok:                                                           # one that knows its own mounts where it runs in a container itself
        return out + [(probe, False, f"not tried: {why}", needed)]
    return out + [(probe, *session_container_closed(runs_dir), needed)]


def rows(dataset=None, setting=None, agent=None, evaluators=None, targets=None, runs_dir=None, isolation=None, containers=None):
    """-> [(what, ok, detail, needed)]: needed = a run of this dataset, setting, agent, evaluators and isolation cannot start without it.
    ok is True, False, or None for a note: something to know about the machine that is neither there nor missing (crash_handler).
    targets: the targets of the run, if not all of the dataset (only their dates of the PDB are asked for).
    runs_dir: where the runs are to be written, if not the machine's usual place.
    isolation: how the sessions of the run are isolated (default: the machine's setting ISOLATION). Under `container` the
    programs of a session are the session image's: Docker, the image and a closed container are needed, and the Python
    of the sessions, the search programs and the agent program of this machine are not.
    containers: whether the rows of the container way are made at all (they ask Docker and start a container): None =
    only where the run asks for that way; True = also beside the sandbox way, as rows that are not needed."""
    out = []
    setting, isolation = setting or C.SETTING, isolation or C.ISOLATION
    box = isolation == "container"
    evaluators = C.EVALUATORS_DEFAULT.split(",") if evaluators is None else list(evaluators)

    def add(what, ok, detail="", needed=True):                           # (ok None: a note, neither there nor missing; never needed)
        out.append((what, None if ok is None else bool(ok), detail, needed and ok is not None))

    add("machine file", True, C.MACHINE_FILE or "none (settings come from the environment and the defaults; machine.example.json)", False)
    sc = C.SESSION_CORES
    add("cores", True, f"{len(C.physical_cores())} physical cores; {len(sc)} for sessions (one each), threads {C.SHARED_CORES[:4]}... shared by the rest", False)
    out_of_reach = refused_cores(sc)                                     # (under `container` the Docker daemon gives a session's container its core, whatever set this process has)
    add("session cores this process may use", None if out_of_reach is None else not out_of_reach,
        f"all {len(sc)}" if out_of_reach == [] else "not known: no child process could be started to try them" if out_of_reach is None else
        f"{len(out_of_reach)} of {len(sc)} lie outside the CPU set this process was given (threads {', '.join(str(t) for c in out_of_reach for t in c)}): a session bound to "
        f"one of them ends before its agent program starts. Set SESSION_CORES and SESSION_CORES_FROM to cores of that set (machine.example.json), or give the process those cores",
        not box)
    abi = landlock_abi()
    add("sandbox (Landlock in the kernel)", abi >= 6, f"Landlock version {abi}" + ("" if abi >= 6 else "; needs version 6 or newer (Linux 6.12) and Landlock enabled"))
    add("crash handler of the machine", *crash_handler(), False)
    add("memory of a session", *memory(len(sc), box), False)
    add("file watchers of the sessions", *watchers(len(sc)), False)
    contained = False                                                    # can a session's container be started here (asked only where the rows are made)
    if box or containers:
        out.extend(container_rows(box, runs_dir))
        contained = all(r[1] for r in out[-3:])
        if out[-3][1]:                                                   # (Docker answers: what its daemon does with the containers when it is restarted)
            add("session containers outlive a restart of Docker", *live_restore(), False)
    py = os.path.join(C.RUNTIME, "bin", "python")
    add("Python of the sessions", os.path.isfile(py), C.RUNTIME + ("" if os.path.isfile(py) else " (RUNTIME; docker/README.md says how it is made)")
        + ("; the sessions of this run have the session image's" if box else ""), not box)
    if os.path.isfile(py):
        try:
            r = subprocess.run([py, "-c", "import importlib.util as u, json; print(json.dumps({m: bool(u.find_spec(m)) for m in "
                                          "('numpy','scipy','numba','matplotlib','pyhmmer','torch','tensorflow','jax','esm','transformers','keras','flax','mlx','onnxruntime')}))"],
                               capture_output=True, text=True, timeout=120)
            have = json.loads(r.stdout)
            add("  numpy, scipy, numba, matplotlib there", all(have[m] for m in ("numpy", "scipy", "numba", "matplotlib")), str({m: have[m] for m in ("numpy", "scipy", "numba", "matplotlib", "pyhmmer")}),
                not box)
            nn = [m for m in ("torch", "tensorflow", "jax", "esm", "transformers", "keras", "flax", "mlx", "onnxruntime") if have[m]]
            add("  no neural-network library", not nn, "found: " + ", ".join(nn) if nn else "none found", not box)
        except subprocess.TimeoutExpired:
            add("  libraries", False, "the Python of the sessions did not answer within two minutes", not box)
        except (ValueError, OSError):
            add("  libraries", False, (r.stderr[-200:] if "r" in dir() else "the Python of the sessions does not start"), not box)
    add("scorer (TMscore)", os.path.isfile(os.path.join(C.PACKAGE, "scoring", "bin", "TMscore")), "build with dfbench/scoring/build.sh")
    add("viewer", os.path.isfile(os.path.join(C.VIEW, "view.py")), C.VIEW)
    try:
        import numpy, scipy  # noqa: F401,E401
        add("examiner's Python has numpy and scipy (the scorer)", True, "")
    except ImportError as ex:
        add("examiner's Python has numpy and scipy (the scorer)", False, str(ex))
    data = setting != "closed-book"
    for tool in ("hhblits", "hhsearch", "mmseqs"):
        add(f"search tool {tool}", os.path.isfile(os.path.join(C.SEARCH_TOOLS, tool)), C.SEARCH_TOOLS, data and not box)
    for name in ([dataset] if dataset else datasets.names()):
        mine = name == (dataset or C.DATASET)                            # asked about no dataset: the default one is the one a plain run needs
        try:
            recs = datasets.load(name)
        except SystemExit as ex:
            add(f"dataset {name}", False, str(ex), mine)
            continue
        add(f"dataset {name}", True, f"{len(recs)} targets, {sum(len(r['units']) for r in recs)} evaluation units", False)
        miss = datasets.missing_references(name)
        add(f"  reference structures of {name}", not miss, f"{len(miss)} missing (datasets/{name}/README.md says how to get them)" if miss else "all there", mine)
        for mount, path in datasets.seqdb(name).items():
            add(f"  sequence database {mount}", os.path.isdir(path) and bool(os.listdir(path)), path, data and mine)
        dates = sorted({r["release_date"] for r in recs if not targets or r["target"] in set(targets)}) or datasets.release_dates(name)
        lacking = [d for d in dates if not os.path.isdir(datasets.pdb_view(name, d))]
        add(f"  PDB views for its {len(dates)} release dates", not lacking,
            os.path.dirname(datasets.pdb_view(name, dates[0])) + (f"; missing: {', '.join(lacking[:5])}{' ...' if len(lacking) > 5 else ''} (docs/data.md)" if lacking else ""),
            setting == "open-book" and mine)
    every = providers.load()
    for n in ([agent] if agent else agents.names()):
        ag = agents.load(n)
        bad = agents.check(ag)
        ways = []
        for pn, p in every.items():
            if providers.api_for(ag, p):
                ways.append(f"{pn}{'' if providers.credentials(p)[0] else ' (no credentials)'}")
        told = "; description: " + "; ".join(bad) if bad else ""
        only = ag.get("isolation") if ag.get("isolation") in ("sandbox", "container") else None      # the one way its program runs, where its description names one
        if only and only != isolation:
            add(f"agent {ag['name']}", False, f"runs under `--isolation {only}` only (its description says so): `dfb doctor --isolation {only} -a {n}` asks about it there{told}",
                bool(agent))
            continue
        if box:                                                          # the program is the session image's; the one of this machine, if there is one, is not asked
            from . import session
            try:
                ok, where = not bad, f"{session.program_of(ag, session.layout('container'))[0]} in a session's container"
            except SystemExit as ex:
                ok, where = False, str(ex)
            add(f"agent {ag['name']}", ok, where + told + ("; providers: " + ", ".join(ways) if ways else ""), bool(agent))
            if ok and contained and abi >= 6:                            # (where no session's container can start at all, the rows above say so)
                add(f"agent {ag['name']} starts in a session's container", *starts_in_a_container(ag, runs_dir), bool(agent))
            continue
        here = agents.there(ag)
        version = agents.version(ag) if here else ""
        ok = here and not version.startswith(("DOES NOT START", "unknown")) and not bad
        sought = "no such file" if os.path.sep in ag["program"] else "no program of that name on PATH or in a directory of DFB_AGENT_PROGRAMS"
        absent = f" (not installed: {sought}; the setting HARNESS_{ag['name'].upper().replace('-', '_')} says where it is)"      # (a program that is not found: where it was looked for)
        add(f"agent {ag['name']}", ok, f"{ag['program']}" + (f" ({version})" if here else absent) + ("; description: " + "; ".join(bad) if bad else "")
            + ("; providers: " + ", ".join(ways) if ways else ""), bool(agent))
        if ok and abi >= 6 and os.path.isfile(py) and os.path.isfile("/usr/bin/python3"):      # (where no session can start at all, the rows above say so)
            add(f"agent {ag['name']} starts inside a session", *starts_in_a_session(ag), bool(agent))
    for pn, p in every.items():
        ok, what = providers.credentials(p)
        add(f"provider {pn}", ok, what, False)
    for name, e in C.EVALUATORS.items():
        if box:                                                          # the libraries are the session image's, but for what it has only the place of (run.needed_here)
            from . import run as R
            here = [d for d in e["rx"] if R.needed_here(d, isolation)]
            add(f"evaluator {name}", all(os.path.isdir(d) for d in here), (", ".join(here) + " (given to a session's container from this machine)") if here
                else "needs nothing of this machine" + (": its library is the session image's" if e["rx"] else ""), name in evaluators)
            continue
        add(f"evaluator {name}", all(os.path.isdir(d) for d in e["rx"]), ", ".join(e["rx"]) or "needs nothing", name in evaluators)
    runs = runs_dir or C.RUNS
    add("runs directory", _can_write(runs), runs + ("" if _can_write(runs) else " (cannot be written)"), True)
    try:
        add("session cores free now", True, f"{cores.CorePool(lock_dir=os.path.join(runs, '.locks')).free()} of {len(sc)}", False)
    except (OSError, RuntimeError) as ex:
        add("session cores free now", False, str(ex), True)
    return out


def missing(dataset, setting, agent, evaluators, targets=None, runs_dir=None, isolation=None):
    """What a run of this kind cannot start without and this machine lacks: -> ["what: detail"]. isolation: how its sessions
    are isolated (default: the machine's setting); Docker is asked, and a container started, only for the container way."""
    return [f"{what.strip()}: {detail}" for what, ok, detail, needed in rows(dataset, setting, agent, evaluators, targets, runs_dir, isolation) if needed and not ok]


def data(dataset=None, setting=None):
    """The data of the open-book settings, file by file: complete, the published versions, readable by this account
    (scripts/data/check_data.py, which says more). -> is everything in order?"""
    script = os.path.join(C.ROOT, "scripts", "data", "check_data.py")
    if not os.path.isfile(script):
        print(f"{script} is not here: the data cannot be checked file by file")
        return False
    cmd = [sys.executable, script, "--setting", setting or C.SETTING] + (["--dataset", dataset] if dataset else [])
    return subprocess.run(cmd).returncode == 0


def check(dataset=None, setting=None, agent=None, runs_dir=None, isolation=None):
    isolation = isolation or C.ISOLATION
    r = rows(dataset, setting, agent, runs_dir=runs_dir, isolation=isolation, containers=True)
    width = max(len(x[0]) for x in r)
    for what, ok, detail, needed in r:
        print(f"{'ok     ' if ok else 'note   ' if ok is None else ('MISSING' if needed else 'absent ')} {what.ljust(width)}  {detail}")
    bad = [x[0] for x in r if not x[1] and x[3]]
    absent = [x[0] for x in r if x[1] is False and not x[3]]
    print()
    way = "with every session in a container of its own (`--isolation container`)" if isolation == "container" else "with its sessions in the sandbox (`--isolation sandbox`)"
    if not bad:
        print(f"This machine can run the benchmark {way}."
              + (f" {len(absent)} optional things are absent: other agents, providers, datasets or evaluators, or what the other way to isolate a session needs." if absent else ""))
    else:
        print(f"{len(bad)} things are MISSING for a run" + (f" of {dataset or C.DATASET}, {setting or C.SETTING}" if dataset or setting else "") + f" {way}: " + "; ".join(bad)
              + (".\nWhat an examiner beside session containers needs on this machine: `dfb setup`. The data: docs/data.md. The other way: `dfb doctor --isolation sandbox`."
                 if isolation == "container" else
                 ".\nThe simplest way to have everything but the data: the benchmark's image (`dfb --docker doctor`, docker/README.md). The data: docs/data.md."))
    return not bad


def register(sub):
    p = sub.add_parser("doctor", help="is this machine ready: says what a run needs and what is missing here", description=__doc__)
    p.add_argument("-d", "--dataset", default=None)
    p.add_argument("--setting", default=None, choices=datasets.SETTINGS)
    p.add_argument("-a", "--agent", default=None)
    p.add_argument("-o", "--runs-dir", default=None, help=f"where the runs are to be written (default: {C.RUNS})")
    p.add_argument("--isolation", default=None, choices=("sandbox", "container"), help="the way the sessions of the run are isolated: what that way needs is what counts "
                   f"as missing (default: {C.ISOLATION}; docs/isolation.md)")
    p.add_argument("--data", action="store_true", help="also go through the data file by file: complete, the published versions, readable by this account "
                   "(minutes; the plain check only asks whether each directory is there)")

    def function(a):
        ok = check(a.dataset, a.setting, a.agent, a.runs_dir, a.isolation)
        if a.data:
            print()
            ok = data(a.dataset, a.setting) and ok
        return 0 if ok else 1
    p.set_defaults(function=function)
