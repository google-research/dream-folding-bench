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
"""What runs ON a node: the state of runs there, read from their own files, and the end of a worker.

    dfb node-status [RUN ...] [--all] [--node] [--json] [-o RUNS_DIR]     where each run stands; --node: and the machine itself
    dfb node-stop RUN [-o RUNS_DIR]                                        end the worker of a run and its sessions (under
                                                                           container isolation: and the sessions' containers)

`dfb fleet` calls both through a node's transport; they are as useful by hand on a machine with runs. A run's state is
what its files say (run.py writes them):

    summary.json exists                 the run is finished
    lines of units.jsonl                evaluation units scored (and so targets scored)
    sessions/tNNN.trace/result.json     sessions that have ended (a record of a start at which the agent program could
                                        not be started, `stop` "not started", is of no session: not counted as one)
    sessions/tNNN.trace/models/v001.pdb sessions that have written a model

Whether a worker is alive is not in those files. A worker started by the fleet on a native node holds a lock on
`.fleet.lock` in the run's directory for as long as it lives (the kernel frees it however the worker ends); a worker in a
container is seen by the name of its container, from outside. So `alive` is true, false, or null where this command
cannot tell.
"""
import fcntl
import glob
import json
import math
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time

from .. import __version__
from .. import config as C
from . import place
from .remote import LOCK, PID


def held(path):
    """Does a process hold the lock on this file? None: there is no such file. Only ever asked of the fleet's own lock
    file: to ask is to take the lock for a moment, and a worker that tried its lock in that moment would be refused."""
    try:
        fd = os.open(path, os.O_RDWR)
    except OSError:
        return None
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return True
    else:
        fcntl.flock(fd, fcntl.LOCK_UN)
        return False
    finally:
        os.close(fd)


def _locked_by_someone(path):
    """Is the file locked, by the kernel's own list (nothing is taken)? For the worker's `run.lock`: a run that was started
    by hand has no lock of the fleet. The list names only processes this one can see: inside another container it says nothing."""
    try:
        inode = str(os.stat(path).st_ino)
        with open("/proc/locks") as f:
            return any(x.split()[1:2] == ["FLOCK"] and x.split()[5].rsplit(":", 1)[-1] == inode for x in f if len(x.split()) > 5)
    except (OSError, IndexError):
        return False


def _usd(v):
    """A session's cost as a number that can be added: 0 for what is none. The number comes from what an agent program
    printed, and a record need not hold a number there: a word, a truth value, a number that is not finite, an integer
    of hundreds of digits. Added as it stood, one such record ended this command with a traceback (the integer) or made
    the sum no number (NaN); a node whose command gives no usable answer is taken for silent, and gets no run."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return 0.0
    try:
        v = float(v)
    except OverflowError:
        return 0.0
    return v if math.isfinite(v) and 0 <= v < 1e9 else 0.0


def run_status(runs, name):
    """Where one run stands, from its files. -> dict(exists, summary, alive, targets, units, scored, sessions, ended, with_model, ...)."""
    d = os.path.join(runs, name)
    out = dict(exists=os.path.isfile(os.path.join(d, "run.json")), summary=os.path.isfile(os.path.join(d, "summary.json")), alive=None)
    lock = held(os.path.join(d, LOCK))
    by_hand = _locked_by_someone(os.path.join(d, "run.lock"))
    if lock is not None or by_hand:
        out["alive"] = bool(lock) or by_hand
    try:
        with open(os.path.join(d, "run.json")) as f:
            head = json.load(f)
        # (endpoint_env: the settings its gateways were given. A worker that is started again with others refuses to continue the run.)
        out.update(code=head.get("code"), version=head.get("bench_version"), units_planned=head.get("units_planned"), endpoint_env=head.get("endpoint_env"))
    except (OSError, ValueError):
        pass
    try:
        with open(os.path.join(d, "targets.json")) as f:
            out["targets"] = len(json.load(f))
    except (OSError, ValueError):
        pass
    rows = []
    try:
        with open(os.path.join(d, "units.jsonl")) as f:
            for line in f:
                try:
                    rows.append(json.loads(line)["target"])
                except (ValueError, KeyError, TypeError):                 # a line that is being written right now
                    pass
        out["updated"] = round(os.path.getmtime(os.path.join(d, "units.jsonl")), 1)
    except OSError:
        pass
    traces = [t for t in glob.glob(os.path.join(d, "sessions", "t*.trace")) if re.fullmatch(r"t\d+\.trace", os.path.basename(t))]
    ended, cost, never = 0, 0.0, 0
    for t in traces:
        try:
            with open(os.path.join(t, "result.json")) as f:
                res = json.load(f)
        except (OSError, ValueError):
            continue
        if isinstance(res, dict) and res.get("stop") == "not started":   # a start at which the agent program could not be started: no session began
            never += 1                                                   # (run.never_started; counted, it stood among the sessions that were started and have ended)
        elif isinstance(res, dict):
            ended += 1
            cost += _usd(res.get("cost_usd"))
    out.update(units=len(rows), scored=len(set(rows)), sessions=len(traces) - never, ended=ended, cost_usd=round(cost, 2),
               with_model=sum(1 for t in traces if os.path.isfile(os.path.join(t, "models", "v001.pdb"))),
               attempts=len(glob.glob(os.path.join(d, "sessions", "t*.trace.attempt*"))))
    return out


def container_possible():
    """Can a session of this machine be given a container of its own (`--isolation container`)? -> (True | False, what was
    seen): the docker command answers for this account, and the session image is here and of this code's version
    (container.available, the question a run with that isolation asks before it begins)."""
    try:
        from .. import container
        ok, what = container.available()
        return bool(ok), str(what)
    except Exception as ex:                                              # (asked of a machine as it is: whatever goes wrong there is the answer)
        return False, f"{type(ex).__name__}: {ex}"


def docker_client():
    """Is the docker command of this machine a program that is there at all? Asked in a container of the benchmark's image
    (the worker of a docker node), this says whether the image holds a docker client: one that holds none cannot start
    a session's container, whatever socket it is given."""
    try:
        from .. import container
        return shutil.which(container.docker()[0]) is not None
    except Exception:
        return False


def no_credentials(agent, provider=None):
    """What the provider of a run lacks on this machine: [] or one line. Asked as the worker asks before its first session
    (cli_run.execute): the provider the run names, or the first one its agent can use whose credentials are here; then
    its credentials, then what its gateways take from the environment. (The doctor's list counts no provider as
    needed. A node without them was "ready", its worker ended at once, and the run failed there three times.)"""
    from .. import agents, providers
    try:
        name, p, api = providers.choose(agents.load(agent), provider)
        if api in ("none", "proxy"):                                     # a program without a model, or one that holds its own key
            return []
        ok, what = providers.credentials(p)
        if not ok:
            return [f"credentials of the provider {name}: {what} (docs/models.md)"]
        lack = providers.prepare(p)
        return [f"settings of the provider {name}: {lack} (docs/models.md)"] if lack else []
    except SystemExit as ex:                                             # no such provider, no interface in common, no credentials for any provider the agent can use
        return [str(ex)]
    except Exception as ex:
        return [f"{type(ex).__name__}: {ex}"]


def lacking(dataset, setting, agent, evaluators, isolation=None, runs_dir=None, provider=None):
    """What a run of this kind cannot start without and this machine lacks: the worker's own checks before it starts
    (doctor.missing, then the credentials of its provider), so that the scheduler sends a run only where it would start.
    isolation: "container" for a run with container isolation (a word of its kind: place.kind), which needs Docker and
    the session image besides. provider: the provider the run names (another word of its kind); None: the node chooses.
    runs_dir: where the run would be written (the check looks whether that can be written, and, where this process is in
    a container itself, starts its probe of a session's container there: the one place of it that Docker can see)."""
    from .. import doctor
    try:                                                                 # (a kind without the word is a run in the sandbox, whatever this machine's own setting is)
        out = list(doctor.missing(dataset, setting, agent or None, list(evaluators or []), runs_dir=runs_dir, isolation=isolation or "sandbox"))
    except SystemExit as ex:
        return [str(ex)]
    except Exception as ex:                                              # a broken description, a data directory that cannot be listed: the run would not start here
        return [f"{type(ex).__name__}: {ex}"]
    return out + (no_credentials(agent, provider) if agent else [])     # (a kind without an agent: `dfb fleet check` without a job file)


def sandbox_works():
    """Start the sandbox once: a command that writes into its own directory and tries to read a file beside it.
    -> (True | False | None for not tried, what was seen)."""
    box, sh = os.path.join(C.PACKAGE, "sandbox", "llsandbox.py"), next((p for p in ("/usr/bin/sh", "/usr/bin/bash") if os.path.isfile(p)), None)
    if not sh or not os.path.isfile("/usr/bin/python3"):
        return None, "not tried: the sandbox is started with /usr/bin/python3, the test needs /usr/bin/sh"
    d = tempfile.mkdtemp(prefix="dfb_probe_")
    try:
        inside, outside = os.path.join(d, "inside"), os.path.join(d, "outside")
        os.makedirs(inside)
        with open(outside, "w") as f:
            f.write("not for a session\n")
        r = subprocess.run(["/usr/bin/python3", box, "--rx", "/usr", "--ro", "/etc", "--rwf", "/dev/null", "--rwx", inside, "--chdir", inside, "--",
                            sh, "-c", f"echo written > own_file && if cat {shlex.quote(outside)} 2>/dev/null; then exit 9; fi"],
                           capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL)
        if r.returncode == 0 and os.path.isfile(os.path.join(inside, "own_file")):
            return True, "a session writes its own directory and cannot read beside it"
        if r.returncode == 9:
            return False, "a session could read a file outside its directory"
        return False, (r.stderr or r.stdout).strip()[-200:] or f"the sandbox ended with exit code {r.returncode}"
    except (OSError, subprocess.TimeoutExpired) as ex:
        return False, f"{type(ex).__name__}: {ex}"
    finally:
        shutil.rmtree(d, ignore_errors=True)


def node_facts(runs, can=None, check=False):
    """This machine as a node: the code it has, session cores (all and free), free space where runs go, what is installed.
    can: [[dataset, setting, agent, [evaluators], word ...], ...] (the words of place.kind: "container" for a run with
    container isolation, "provider=NAME" for one that names its provider) -> for each what a run of that kind lacks here
    ([] = it would start).
    check: also start the sandbox once, ask whether sessions can have containers of their own here, and say which
    providers have their credentials here."""
    from .. import agents, cores, doctor, datasets, providers
    from .. import run as R
    there = runs
    while not os.path.isdir(there) and os.path.dirname(there) != there:    # the runs directory need not exist yet: the space of where it will be
        there = os.path.dirname(there)
    try:
        free_gb = round(shutil.disk_usage(there).free / 1e9, 1)
    except OSError:
        free_gb = None
    try:
        free = cores.CorePool(lock_dir=os.path.join(runs, ".locks")).free()   # the pool `dfb run -o RUNS` takes its cores from
    except OSError:
        free = None
    known = {}
    for n in agents.names():
        try:
            known[n] = bool(agents.there(agents.load(n)))
        except (SystemExit, OSError, ValueError):
            known[n] = False
    # (`there`: the runs directory, or the nearest directory above it that exists. Can this account write a run under it? On a
    # docker node this is asked as the account the containers run as, which need not be the one that made the directory.)
    out = dict(version=__version__, code=getattr(R, "code_version", lambda: None)(), time=round(time.time(), 1), runs_dir=runs, cores=len(C.SESSION_CORES), free=free,
               free_gb=free_gb, runs_writable=os.path.isdir(there) and os.access(there, os.W_OK | os.X_OK), landlock=doctor.landlock_abi(), agents=known, datasets=datasets.names(),
               evaluators={n: all(os.path.isdir(d) for d in e["rx"]) for n, e in C.EVALUATORS.items()})
    if can:
        out["can"] = [dict(kind=list(k), lacks=lacking(*k[:4], isolation=place.CONTAINER if place.CONTAINER in k[4:] else None, runs_dir=runs, provider=place.provider_of(k)))
                      for k in can]
    if check:
        ok, what = sandbox_works()
        out["sandbox"] = dict(works=ok, what=what)
        ok, what = container_possible()
        out["container"] = dict(works=ok, what=what, client=docker_client())
        out["providers"] = {n: bool(providers.credentials(p)[0]) for n, p in providers.load().items()}
    return out


# ------------------------------------------------------------------------------------------------ ending a worker
def _processes():
    """(pid, session, command line, HOME of its environment) of every process this account may look at."""
    for x in os.listdir("/proc"):
        if not x.isdigit():
            continue
        try:
            with open(f"/proc/{x}/stat") as f:
                session = int(f.read().rsplit(")", 1)[1].split()[3])
            with open(f"/proc/{x}/cmdline", "rb") as f:
                words = f.read().decode(errors="replace").split("\0")
        except (OSError, IndexError, ValueError):
            continue
        home = ""
        try:
            with open(f"/proc/{x}/environ", "rb") as f:
                for kv in f.read().split(b"\0"):
                    if kv.startswith(b"HOME="):
                        home = kv[5:].decode(errors="replace")
                        break
        except OSError:
            pass
        yield int(x), session, words, home


def _signal(pid, sig):
    try:
        os.kill(pid, sig)
        return True
    except OSError:
        return False


def session_containers(runs, name):
    """Remove the containers of a run's sessions that are still there (container isolation: a session's container is no
    child of its worker, and stays when the worker is killed before it removed it). They are found by the label their
    examiner gave them: the run's name and where its directory is (run.run_label), so the same name under another runs
    directory is another run's. -> (the names that were there, "") or (None, why Docker did not remove them).
    Docker is not asked at all for a run whose own record says that its sessions had no containers, or that has no
    record yet: a machine without Docker ends such a run as it always did."""
    d = os.path.join(os.path.abspath(runs), name)
    try:
        with open(os.path.join(d, "run.json")) as f:
            how = json.load(f).get("isolation") or "sandbox"
    except FileNotFoundError:
        return [], ""
    except (OSError, ValueError, AttributeError):
        how = None                                                       # a record that cannot be read: asked, and no answer is no failure
    if how == "sandbox":
        return [], ""
    try:
        from .. import container
        from .. import run as R
        return list(container.remove_leftovers(R.run_label(d))), ""
    except (RuntimeError, ValueError, OSError, SystemExit) as ex:
        return ([], "") if how is None else (None, str(ex))


def stop(runs, name, leftovers=False, wait=15.0):
    """End the worker of a run on this machine (started by the fleet, natively) and every session it started.
    -> dict(run, alive (after), ended (processes), containers (the session containers removed; None: they could not be,
    and `containers_error` says why)). leftovers: only what a worker that is gone left running.
    The worker is asked first (it then ends its sessions itself, as on Ctrl-C) and killed if it does not go. What is left
    is found by what only a session of this run has: its HOME inside the run's directory, or, for the gateway of a
    session and the relay of its socket, a file there on its command line. Under container isolation a session's own
    processes are in its container, which is removed last, by its label (session_containers)."""
    d = os.path.join(os.path.abspath(runs), name)
    lock, ended = os.path.join(d, LOCK), 0
    if held(lock) and not leftovers:
        try:
            with open(os.path.join(d, PID)) as f:
                session = int(f.read().split()[0])
        except (OSError, ValueError, IndexError):
            session = None
        members = [p for p, s, _, _ in _processes() if s == session and p != os.getpid()] if session else []
        if not members:                                                  # the note of its session is gone: the worker goes by the run's name
            members = [p for p, _, words, _ in _processes() if words[:1] == [f"dfb:{name}"]]
            session = None
        for p in members:
            _signal(p, signal.SIGTERM)
        t0 = time.time()
        while held(lock) and time.time() - t0 < wait:
            time.sleep(0.2)
        for p, s, words, _ in list(_processes()):
            if p != os.getpid() and ((session and s == session) or words[:1] == [f"dfb:{name}"]):
                _signal(p, signal.SIGKILL)
        t0 = time.time()
        while held(lock) and time.time() - t0 < 5:
            time.sleep(0.1)
        ended += len(members)
    out = {}
    if not held(lock):
        roots = {os.path.join(x, "sessions") + os.sep for x in (d, os.path.realpath(d))}
        for p, _, words, home in list(_processes()):
            if p != os.getpid() and (any(home.startswith(r) for r in roots)
                                     or (("--port-file" in words or "--listen-unix" in words) and any(w.startswith(r) for w in words for r in roots))):
                ended += _signal(p, signal.SIGKILL)
        removed, why = session_containers(runs, name)                    # after the supervisors are gone: none of them is in the middle of removing one
        out = dict(containers=removed) if removed is not None else dict(containers=None, containers_error=why)
    return dict(run=name, alive=bool(held(lock)), ended=ended, **out)


# ------------------------------------------------------------------------------------------------ the commands
def cmd_status(a):
    runs = os.path.abspath(a.runs_dir or C.RUNS)
    names = list(a.runs)
    if a.all:
        # Every run that has its record here, and every directory in which a worker is at work that has not written its
        # record yet (it plans, asks its agent program for its version, looks for its credentials: seconds, more on a busy
        # machine). Such a worker holds its lock from its first moment. Listed by the record alone, it was not among what
        # a node holds: a scheduler without its state did not find it, and started the same run on another node.
        def here(n):
            return os.path.isfile(os.path.join(runs, n, "run.json")) or any(_locked_by_someone(os.path.join(runs, n, f)) for f in (LOCK, "run.lock"))
        try:
            names += sorted(n for n in os.listdir(runs) if not n.startswith(".") and n not in names and here(n))
        except OSError:
            pass
    try:
        can = json.loads(a.can) if a.can else None
    except ValueError:
        raise SystemExit("--can takes a JSON list of [dataset, setting, agent, [evaluators]]")
    out = dict(runs={n: run_status(runs, n) for n in names})
    if a.node or a.check or can:
        out["node"] = node_facts(runs, can, a.check)
    if a.json:
        print(json.dumps(out))
        return 0
    if "node" in out:
        n = out["node"]
        print(f"this machine: dfb {n['version']}{' (' + str(n['code']) + ')' if n.get('code') else ''}; {n['cores']} session cores, {n['free']} free; "
              f"{n['free_gb']} GB free for runs in {runs}")
        for c in n.get("can", []):
            print(f"  a run of {', '.join(str(x) for x in c['kind'][:3])}: " + ("would start here" if not c["lacks"] else "lacks " + "; ".join(c["lacks"])))
        if "sandbox" in n:
            print(f"  sandbox: {'works' if n['sandbox']['works'] else 'DOES NOT WORK' if n['sandbox']['works'] is False else 'not tried'} ({n['sandbox']['what']})")
        if "container" in n:
            print(f"  container isolation: {'possible' if n['container']['works'] else 'not possible'} ({n['container']['what']})")
    for name, r in out["runs"].items():
        if not r["exists"]:
            print(f"{name}: " + ("a worker is at work on it, and has written no record yet" if r["alive"] else "not here"))
            continue
        state = "finished" if r["summary"] else {True: "under way", False: "NOT finished and no worker alive", None: "not finished"}[r["alive"]]
        print(f"{name}: {state}; {r['scored']} of {r.get('targets', '?')} targets scored ({r['units']} units), {r['ended']} of {r['sessions']} sessions started have ended, "
              f"{r['with_model']} with a model" + (f"; {r['attempts']} attempts put aside" if r["attempts"] else ""))
    return 0


def cmd_stop(a):
    out = stop(a.runs_dir or C.RUNS, a.run, a.leftovers)
    print(json.dumps(out))
    if "containers_error" in out:                                        # sessions of the run may still be running: not ended, whatever became of the worker
        print(f"{a.run}: the containers of its sessions could not be removed: {out['containers_error']}", file=sys.stderr)
        return 1
    return 1 if out["alive"] and not a.leftovers else 0


def register(sub):
    p = sub.add_parser("node-status", help="on a machine with runs: where each run stands, from its own files (what `dfb fleet` asks of a node)", description=__doc__,
                       formatter_class=__import__("argparse").RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="*", metavar="RUN")
    p.add_argument("--all", action="store_true", help="every run in the runs directory (also one whose worker is at work and has written no record yet)")
    p.add_argument("--node", action="store_true", help="also the machine: the code it has, session cores (all and free), free space, what is installed")
    p.add_argument("--check", action="store_true", help="also start the sandbox once, ask whether sessions can have containers of their own here (Docker and the session "
                   "image), and say which providers have their credentials here")
    p.add_argument("--can", default=None, metavar="JSON", help="[[dataset, setting, agent, [evaluators]], ...]: what a run of each kind lacks on this machine "
                   "(further words: \"container\" for a run with container isolation, \"provider=NAME\" for a run that names its provider)")
    p.add_argument("--json", action="store_true", help="one line of JSON")
    p.add_argument("-o", "--runs-dir", default=None, help=f"where the runs are (default: {C.RUNS})")
    p.set_defaults(function=cmd_status)

    p = sub.add_parser("node-stop", help="on a machine with runs: end the worker of a run that `dfb fleet` started here, and its sessions (the containers of "
                       "its sessions too, under container isolation)")
    p.add_argument("run", metavar="RUN")
    p.add_argument("--leftovers", action="store_true", help="only what a worker that is gone left running")
    p.add_argument("-o", "--runs-dir", default=None, help=f"where the runs are (default: {C.RUNS})")
    p.set_defaults(function=cmd_stop)
