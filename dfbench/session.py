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
"""One agent session of any agent program in a sandboxed workspace, with a complete trace.

    result = run(agent, model, prompt, workdir, ro={name: dir}, minutes=180, effort="max", cpus=[...], provider="vertex")

AGENT. `agents/<name>/agent.json` says how one agent program is started: its command line, its environment, how it is
pointed at a model endpoint, and the format of what it prints. Adding a program is adding a directory (agents/README.md).

SANDBOX. The workspace `workdir` is the session's current directory; every entry of `ro` appears in it read-only under
its name. The sandbox (sandbox/llsandbox.py: Landlock + seccomp) lets the session touch nothing else on the machine. Its
only network path is one local port, behind which a gateway outside the sandbox holds the credentials of the model
provider, serves the model under test only and refuses tools the provider would run (providers.py). So a session cannot
look anything up on the internet. The Python of the session has no neural-network library.

ISOLATION, chosen per run (docs/isolation.md). `isolation="sandbox"`, the way of the published results: the session is a
process of this machine inside that sandbox, and sees the machine's own paths. `isolation="container"`: the session runs
in a container of its own (container.py: no network, a root file system that cannot be written, no capability), and
INSIDE it the same sandbox confines the agent program with the same rules. Its command line, environment and settings
files are the ones plan() gives without a container; only the places differ (layout()): the workspace is /work and the
session's own directory /session in every session, the data of its setting lies under /data, and the session's Python,
the search programs, the libraries of the evaluators and the agent program are those of the session image. Its gateway
stays outside, on this machine: the container has no network, and the one port a session may connect to leads, through
a socket file that is mounted in (sandbox/relay.py), to that gateway. Its environment stands on no command line (the
address of its gateway is in it): it is written to a file beside that socket, for the examiner's account alone, from
which the container's first process starts the session's command (sandbox/init.py --env); the file is removed when
the session is over, however it ended. Everything the examiner does itself (the trace, the versions of the model,
scoring) it does with this machine's paths, as without a container.

WHAT OPENS A GATEWAY is the examiner's alone, under both isolations: the gateway's `port` file (its address with the
session's secret) is written for its owner only, and so are the settings files of a description that names the secret;
in a container the directory of the socket, the socket file and the file of the environment are too. Another account
of the machine that can walk into the runs directory finds nothing there with which to call a session's model. When
the session is over the gateway is gone, and its port file and its log get the mode of the trace's other files.

TIME. The agent is told `minutes`; the session is killed three minutes after that. A program that ends by itself when the
session's time is over, and says so in its closing record (an `end` event with `ended` = "time_limit"), is recorded like a
session that was ended there: `stop` = "time limit".

END. A session is over when its agent program ends. The program is started through sandbox/supervise.py, which stays the
ancestor of every process the session starts, whatever that process does to get away, and ends them all at that moment;
also at the time limit, when the command is stopped, and when the examiner itself is gone. Nothing a session started
outlives it: no process writes into a workspace after its session, runs on the next session's core, or keeps a model
endpoint busy. A session in a container ends with its container, which is removed at each of these moments: when its
first process is gone the kernel ends every process in it. Such a session is never searched for among the processes of
the machine (sweep() says why). A container also ends itself, some minutes after the time at which the examiner would
have ended the session (init.py --ends-at): when the examiner and the session's supervisor were killed in one moment,
nothing else ended it.

ENDED FROM OUTSIDE. A session can end by neither its program's doing nor the examiner's: the machine ran out of memory,
somebody removed its container, the Docker daemon stopped. For a session in a container Docker itself is asked how the
container ended, before anything on this side removes it (container.ended: the signals sent through Docker, the kernel
ending a process for memory; a container that never ran is a session that was not started, below). A session cannot
write that record: what it shows is in result.json as `ended_from_outside`, and the rule for second attempts takes
such a session for a failure of the infrastructure. With a limit on a session's memory (SESSION_MEMORY_GB, a
container's --memory) a program that the kernel ends at that limit has ended by its own doing: `stop` = "memory
limit". Without Docker's word, and for every session of this machine itself, a program that died of a kill the
examiner did not send is marked (`stop` = "killed from outside") and nothing follows from the mark: a program can end
itself in that way.

NOT STARTED. Where the examiner could not start the agent program at all, there was no session, and the result says so
under a name of its own: `stop` = "not started", and `not_started` holds what showed it, in words. It is never
recorded as an ordinary end, and whoever reads the result (run.py) leaves the target undone. Four things show it.
The start of the session's command, or of what reads it, failed on this side, after the session's record was begun
(the kernel refused the examiner a process, a thread or a file): there was no session (a program that had been started
is ended at once, unread), and run() gives this result in place of the error. Or (the
other three: _not_started) Docker has no record that the session's container ran, and its command ended with one of
Docker's own codes. Or the docker command did not reach Docker at all (the daemon was away, or sudo asked for a
password): it ended at once with an error, Docker did not answer when it was asked how the container ended, and the
session's gateway saw no call. Or one of the programs that stand between the examiner and the agent program said in its one line
that it starts nothing, and ended with its code for that: the supervisor (the Python of the sandbox is not there),
the first process of the container (no way to the gateway, no such program in the image, an option it does not know:
the image is older than this code), the sandbox (the program, or a directory the session is given, is not there; a
processor of the session's core is not this process's to use; a kernel without Landlock). Then nothing else was
printed, the session's command ended within SOON seconds, and the session's gateway saw no call. Those last two are
the examiner's own record. The words and the exit code a program can print and choose too, and a process of a session
can write into what its program prints; but the model of a session acts only after its gateway has answered a call,
so no model brings this result about. (A session without a gateway has no model. Behind the proxy, which writes a
connection into its log when the connection ends, the log shows less: there the words and the time decide.)

WHAT A SESSION PRINTS IS BOUNDED on this side. One examiner reads every session of its runs; a program can print without
end, and a process of the session can write into what its program prints. Of a line the first LINE characters are
kept, and the record says how many were cut; the reader holds a few lines at a time and then lets the program wait on
its own output; raw.jsonl and events.jsonl each end, with one note, at the limit a session has for a file of its own
(FILE_LIMIT), and result.json says how much came after (`not_kept`); the numbers of a closing record (cost, turns,
token counts) are taken only where they are numbers. The watch keeps the versions of a session's files within a budget
(KEEPS). No session of the published runs came near any of these bounds: an ordinary session leaves the trace it left.

TRACE, in `<workdir>.trace/` (beside the workspace: the session cannot see or change it):
    raw.jsonl       every line the program printed, with the second it arrived: {"t", "line"} (+ "cut": the characters of a line
                    longer than LINE that were not kept; one last record with a "note" where the file reached its limit)
    events.jsonl    the same as a timeline that does not depend on the program (streams.py): {"t", "kind", ...} with kind =
                    say (text of the agent) | think (its reasoning, as far as the program shows it, with the seconds it took) |
                    tool (a command or file operation it started) | result (what came back) |
                    retry (the model endpoint refused and was asked again) | end (the program's own closing record)
                    (one `other` record of the examiner's own, "examiner": true, where the file reached its limit; a closing
                    record that came after it is still kept, as the last line)
    models/         every version of model.pdb the session wrote: vNNN.pdb, and index.jsonl {"file", "t", "atoms"}
    files/          every version of the text files at the top of the workspace (notes a session keeps of its own accord): NAME.vNNN, index.jsonl
                    (what is a plain file of the session's own: no link is followed, here and in models/ and evaluations/; watch().
                    Within the budget of KEEPS: a version that was passed over is not here, and the line of the next version of
                    that file which is kept says how many were: "passed_over")
    evaluations/    every report an evaluator gave the session (when the run has evaluators): NNN.txt with the file it was
                    about (and its checksum, which tells which version of the model) and when; index.jsonl
    workspace.jsonl once a minute: number of files and bytes in the workspace (+ "whole": false where that is not all of it: what
                    lies more than DEEPEST directories down is not counted)
    network.log     every call the session made to its model, as its gateway saw it: time, seconds, the call, its status and
                    size; `!!` on a call that failed or was refused; `[fallback model]`; `blocked REASON` for a filter's
                    refusal; `finish REASON` for an answer that did not end in the ordinary way (bodies are not logged); the
                    first line, `gateway starts: {...}`, names the gateway and the form of the log. `port` beside it is the
                    gateway's address, for the examiner's account alone while the session runs
    result.json     {"ok", "final", "minutes", "turns", "cost_usd", "tokens", "stop", "harness", "model", "provider", "isolation", ...};
                    `stop`: ended | time limit | no closing record | killed from outside | memory limit | loop check |
                    not started (with "not_started": what showed that the agent program was never started; above);
                    "not_kept": what the bounds above left out, where they left anything out; in a container also
                    "container": {"image", "image_id", "exceptions"}: what the container was made from, and what the agent's
                    description asked for beyond the rules (pseudo-terminals, /proc, a port to listen on) and was given
                    (+ "memory_gb", the limit on its memory, where the machine sets one), and "ended_from_outside" (above);
                    "gateway_gone": true where the session's gateway, or in a container its relay, had ended before the
                    session did. `cost_usd` is the program's own; else, for a model with a list price, it is worked out from
                    a token record that names all four of `input`, `cached`, `input_tokens` and `total_tokens`
"""
import collections
import errno
import glob
import hashlib
import json
import os
import queue
import random
import re
import signal
import socket
import stat
import subprocess
import sys
import threading
import time

from . import agents
from . import config as C
from . import container
from . import providers
from . import streams

HERE = os.path.dirname(os.path.abspath(__file__))
SUPERVISE = os.path.join(HERE, "sandbox", "supervise.py")
RELAY = os.path.join(HERE, "sandbox", "relay.py")
ISOLATIONS = ("sandbox", "container")                # how a session is isolated (the top of this file)
LINE = 1 << 25                                       # characters of one printed line that are kept; the rest is cut (the longest line of a published session has 17.6 million)
WAITING = (1000, 1 << 22)                            # what the reader of a session's output holds for the trace at a time: lines, and characters in them
WORDS = 100_000                                      # characters of a session's last words in its result (the readers of the published programs give 20,000 and a note)
TOKENS = 20_000                                      # characters of a program's token record, as JSON, that a result takes (the longest of the published sessions: 526)
GIVEN_UP = 25                                        # seconds after a session was ended at its time limit for which what it still prints is read
LATEST = 300                                         # seconds after the examiner's own end of a session at which the session's container ends itself (init.py --ends-at)
ENDED = {"time_limit": "time limit", "loop_check": "loop check"}      # what a closing record says of the program's own end (streams.py, `ended`) -> `stop`


def _supervised(cmd, grace=None, on_end=None, remove=()):
    """The command, started through its supervisor (sandbox/supervise.py) by this process, whose number the supervisor is
    told: one that begins when this process is already gone starts nothing (an examiner that was killed in the moment a
    supervisor takes to begin left a session, or a gateway, that nothing ended). on_end: a command line the supervisor
    runs once when the command is over for any reason (it ended, a stop, the examiner is gone): the removal of a
    session's container. remove: files it removes at that moment (the file of a container session's environment).
    -S beside -I: the supervisor starts the command with its own environment, and a Python that reads the files of its
    installation as it starts (site: a .pth file there) may set variables for itself: a session of this machine then
    had variables its plan does not hold (numbers of threads, where the examiner's Python is one with such a file)."""
    return ([sys.executable, "-I", "-S", SUPERVISE, "--starter", str(os.getpid())] + (["--grace", str(grace)] if grace else [])
            + (["--on-end", json.dumps(list(on_end))] if on_end else []) + [w for f in remove for w in ("--remove", f)] + ["--"] + list(cmd))


def _helper(argv, env, where, remove=()):
    """Start the network helper (gateway or proxy) of one session. -> (process, what it wrote into its port file).
    where: the directory of its port file and its log: the session's trace, which the session cannot reach.
    The helper makes its files for its owner alone (a file mode mask of 077): the port file holds the address with the
    session's secret, and with it any account of the machine that could read the file was served the session's model
    on the examiner's credentials, its calls written into the session's log. remove: files the helper's supervisor
    removes when the helper is over, also when the examiner is gone by then (the file of a container session's
    environment, which names this helper's address: the session's own supervisor is told it too, and begins later).
    The helper is told this process's number (GATEWAY_STARTER): a gateway that does not find this process among its
    ancestors when it begins ends at once and serves nothing (sandbox/gateway_api.py, stop_if_starter_gone). Its
    supervisor was killed then, in the hundredths of a second the gateway takes to come to its first statement, and
    the gateway would have watched whatever process it was handed to, for good. The proxy does not read it.
    A helper that does not come up is ended, and the log it leaves gets the mode of the trace's other files
    (_helper_gone): a gateway that refuses to start has written why into it."""
    pf = os.path.join(where, "port")
    if os.path.exists(pf):
        os.remove(pf)
    p = subprocess.Popen(_supervised(argv, grace=3, remove=remove), env=dict(env, GATEWAY_STARTER=str(os.getpid())), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, start_new_session=True, umask=0o077)
    _register(p)                                                         # from its first moment a stop of the command ends it
    words = []
    for _ in range(300):
        try:
            words = open(pf).read().split()                              # (a helper may make the file before it writes into it)
        except OSError:
            words = []
        if words or p.poll() is not None:
            break
        time.sleep(0.1)
    if not words:
        _end(p)
        _live.discard(p)
        _helper_gone(where)
        why = "credentials of the model provider? `dfb doctor` says what is missing"
        try:                                                             # a gateway listens on a port the system chooses: is there one?
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
        except OSError as ex:
            if ex.errno == errno.EADDRINUSE:
                why = ("this machine has no free port left on its loopback, so a gateway has none to listen on: thousands of connections are held open there, "
                       "which one session can do under `--isolation sandbox` (docs/isolation.md); `ss -tan` shows them")
        raise RuntimeError(f"{os.path.basename(argv[1])} did not start ({why})")
    return p, words


def _helper_gone(trace):
    """The helper of a session is over: its port file and its log, which it made for its owner alone, open nothing any
    more, and they get the mode of the trace's other files. (Left as they were, they stopped whoever packs a run under
    another account.) For a session that ran, for one whose start failed after its helper was up, and for a helper that
    did not come up: a run that is started again keeps the trace of that start, with the gateway's word of why."""
    for name in ("port", "network.log"):
        try:
            os.chmod(os.path.join(trace, name), 0o666 & ~int(_mask(), 8))
        except (OSError, ValueError):
            pass


def _net(trace):
    """The one directory of a trace that is mounted into the container of its session (at /run/dfb, read-only), and is
    there only while the session is: it holds the socket file of the session's gateway and the file of its environment."""
    return os.path.join(trace, "net")


def _net_made(trace):
    """Make that directory, for the examiner's account alone: what lies in it opens the session's gateway (the socket file,
    and the file of the environment with the gateway's address). The session's container runs under the same account.
    -> its path"""
    net = _net(trace)
    os.makedirs(net, exist_ok=True)
    os.chmod(net, 0o700)                                                 # (whatever this process's file mode mask is, and whoever made it before)
    return net


def _relay(port, trace):
    """Start the relay of one session that runs in a container: a socket file in <trace>/net (_net), whose connections
    are passed on to the port of the session's gateway on this machine (sandbox/relay.py), and waited for until it
    takes connections. -> the process. It is started by this process itself and told this process's number: it starts
    no process of its own, so a supervisor would have nothing to end, and it ends by itself when its starter is gone
    (behind a supervisor it watched the supervisor: one that was killed as the relay began left a relay for good)."""
    net, ready = _net_made(trace), os.path.join(trace, "relay")
    if os.path.exists(ready):
        os.remove(ready)
    file = os.path.join(net, os.path.basename(container.SOCKET))
    argv = [sys.executable, "-I", "-S", RELAY, "--listen-unix", file, "--connect-tcp", f"127.0.0.1:{port}", "--ready-file", ready, "--starter", str(os.getpid())]
    p = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, errors="replace",
                         start_new_session=True)                         # (it prints nothing while it works: only why it could not begin)
    _register(p)
    for _ in range(600):
        if os.path.exists(ready) or p.poll() is not None:               # its file is there from the moment it takes connections
            break
        time.sleep(0.05)
    if not os.path.exists(ready):
        _end(p)
        _live.discard(p)
        try:
            said = p.stderr.read().strip().splitlines()
            p.stderr.close()
        except (OSError, ValueError):
            said = []
        raise RuntimeError("the relay between the session's container and its gateway did not start (sandbox/relay.py)" + (f": {said[-1][:300]}" if said else ""))
    return p


def _net_gone(trace):
    """What a trace held for the container of its session alone is taken away: the file of the session's environment (its
    supervisor removes it too, also when the examiner is gone), the socket file of its relay (the relay removes it
    itself; one that was ended hard leaves it), the relay's note that it listens, and the directory of the first two.
    The trace then holds what the trace of any session holds. Before a session, for what an earlier one at this place
    left that was cut off with its examiner and its supervisor at once; and after it, however it ended."""
    net = _net(trace)
    for path, remove in ((os.path.join(net, os.path.basename(container.ENV)), os.remove), (os.path.join(net, os.path.basename(container.SOCKET)), os.remove),
                         (os.path.join(trace, "relay"), os.remove), (net, os.rmdir)):
        try:
            remove(path)
        except OSError:
            pass


_gate = threading.Lock()
_reg = threading.Lock()                              # one lock for what follows: a process is put on record, or the stop has begun, never in between
_live = set()                                        # the processes of sessions under way (agent programs and their gateways)
_privates = set()                                    # their private directories (the second way a session's processes are found: sweep())
_containers = {}                                     # the containers of sessions under way {name: the session's trace}: removed, and never searched for (sweep() says why)
_stopping = threading.Event()                        # the command is being stopped: no session starts, and none that was ended counts as having ended


def _halt_if_stopping():
    """Called where a session would start or would be taken for ended. When the whole command is being stopped (kill_all),
    the sessions were ended from outside: a thread that went on here would score a session that was cut off as if it had
    ended by itself, write that into the run's results, and even start the next session. It waits instead; the process
    ends in a moment."""
    while _stopping.is_set():
        time.sleep(3600)


def _end(p, wait=10.0):
    """End a session (or a gateway) with everything it started. Its supervisor is told to; it ends every process the
    command started, wherever that process went, and then itself. A supervisor that does not answer in `wait` seconds
    is ended with its process group."""
    if p.poll() is None:
        try:
            p.send_signal(signal.SIGTERM)
        except OSError:
            pass
        try:
            p.wait(timeout=wait)
            return
        except subprocess.TimeoutExpired:
            pass
    try:
        os.killpg(p.pid, signal.SIGKILL)                                 # (also what an ended supervisor's group may still hold)
    except OSError:
        try:
            p.kill()
        except OSError:
            pass


def _register(p, private=None, held=None, trace=None):
    """Put a process of a session on record, so that a stop of the command ends it. If the stop has begun meanwhile, the
    process is ended here, and this thread goes no further.
    private: the private directory of a session of this machine: its processes are searched for once more by it (sweep).
    held: the name of the container of a session that runs in one: the container is removed instead. Never both.
    trace: the trace of a session in a container, where what was made for its container alone is taken away (_net_gone)."""
    if private and held:
        raise RuntimeError("a session in a container is ended by removing its container, never by a search for its processes (sweep): give its container's name only")
    if private:
        _marked(private)                                                 # (refused here, where the session starts, not when the command is stopped)
    with _reg:
        stopping = _stopping.is_set()
        if not stopping:
            _live.add(p)
            if private:
                _privates.add(private)
            if held:
                _containers[held] = trace
    if stopping:
        _finish(p, private, held, trace)
        _halt_if_stopping()


def _finish(p, private=None, held=None, trace=None):
    """End one session with everything it started: the one place that knows how, for both isolations.
    A session of this machine (private): its supervisor ends every process it started, and what carries the session's mark
    is searched for once more (sweep). A session in a container (held: the container's name): the container is removed,
    which ends every process in it, and nothing is searched for. The container goes first while the session still runs:
    where the docker command is started through `sudo` it belongs to root, and neither its supervisor nor this process
    can end it; it ends by itself when its container is gone. And once more after the supervisor: a docker command that
    was ended while it was still making the container may have left one. Then nothing reads the file of the session's
    environment any more, and it is removed with what else its trace held for the container (_net_gone)."""
    if held:
        if p.poll() is None:
            container.remove(held)
        _end(p)
        container.remove(held)
        if trace:
            _net_gone(trace)
    else:
        _end(p)
        if private:
            sweep(private)


def _marked(private):
    """The mark that the processes of ONE session of this machine carry: the session's own directory as their home.
    Refused: the private directory of a session in a container. It is /session in EVERY container, whatever run or
    examiner the session belongs to, and the kernel shows this process the processes inside every container of its
    account: a search by that mark would end the sessions of every run on the machine. Such a session is ended by
    removing its container."""
    if "/" + "/".join(x for x in os.path.normpath(private).split("/") if x) == container.PRIVATE:
        raise RuntimeError(f"{private} is the private directory of every session that runs in a container: the processes of one session cannot be told by it. "
                           f"A session in a container is ended by removing its container (container.remove), never by sweep()")
    return b"HOME=" + (private + "/home").encode() + b"\0"


def sweep(private):
    """End every process that carries one session's mark. -> how many were found.
    The second line behind the supervisor, for a session whose supervisor is gone (ended from outside, by the machine
    running out of memory): every process of a session has the session's own directory as its home in its environment,
    and is found by that, whatever process group it is in. (A process that also emptied its environment is found only
    by the supervisor.) For sessions of this machine only: a session in a container has no mark of its own (_marked),
    and the search is refused before it looks at any process."""
    mark, me, n = _marked(private), os.getpid(), 0
    for _ in range(5):                                                   # again, for what was being started while the first were ended
        found = []
        try:
            pids = [int(x) for x in os.listdir("/proc") if x.isdigit()]
        except OSError:
            return n
        for pid in pids:
            if pid == me:
                continue
            try:
                with open(f"/proc/{pid}/environ", "rb") as f:
                    if mark in f.read() + b"\0":
                        found.append(pid)
            except OSError:
                pass
        if not found:
            break
        for pid in found:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
        n += len(found)
        time.sleep(0.2)
    return n


def kill_all():
    """End every session of this process at once: the agent programs with everything they started, and their gateways.
    For an interrupted run (Ctrl-C, a stop of the container): no session is left running, and paying, without its examiner."""
    with _reg:
        _stopping.set()
        procs, privates, held = list(_live), list(_privates), dict(_containers)
    removing = _removal(held)                                            # the containers first (_finish says why)
    for p in procs:                                                      # all are told first, so that they end side by side
        try:
            if p.poll() is None:
                p.send_signal(signal.SIGTERM)
        except OSError:
            pass
    until = time.time() + 10
    for p in procs:
        _end(p, wait=max(0.1, until - time.time()))
    for t in removing:
        t.join(40)
    for t in _removal(held):                                             # once more: what a docker command still made while it was ended
        t.join(40)
    for trace in held.values():                                          # (the supervisors and the relays removed their files as they ended:
        if trace:                                                        # this is for one that could not)
            _net_gone(trace)
    for private in privates:                                             # (sessions of this machine only: a container's is never among them, _register)
        sweep(private)


def _removal(names, seconds=30):
    """Remove the containers of sessions, side by side (Docker takes a moment for each). -> the threads that do it."""
    def remove(name):
        try:
            container.remove(name, seconds)
        except Exception:                                                # (a stop goes on to the next container, whatever happened to this one)
            pass
    threads = [threading.Thread(target=remove, args=(name,), daemon=True) for name in names]
    for t in threads:
        t.start()
    return threads


def _wait_for_a_place(gap=None):
    """Sessions start one at a time, a few seconds apart (the model endpoints limit tokens per minute, and a session sends
    most in its first minutes). Whoever runs the experiment may hold back the start of further sessions (a subscription's
    limit is nearly used up): sessions under way go on, no new one starts while the file SESSION_HOLD_FILE names exists."""
    with _gate:
        while True:
            hold = os.environ.get("SESSION_HOLD_FILE")
            if not (hold and os.path.exists(hold)):
                break
            time.sleep(15 + 10 * random.random())
        time.sleep(C.START_GAP if gap is None else gap)


# ------------------------------------------------------------------------------------------------ what happens in the workspace
def _read(fd, most=None):
    """At most `most` bytes of an opened file from where it stands (None: to its end), however the file grows meanwhile."""
    pieces, n = [], 0
    while most is None or n < most:
        piece = os.read(fd, 1 << 20 if most is None else min(1 << 20, most - n))
        if not piece:
            break
        pieces.append(piece)
        n += len(piece)
    return b"".join(pieces)


def _own_file(name, at=None, largest=None, most=None, tail=None):
    """What a session wrote into a plain file of its workspace or of its own directory: -> its bytes; None when the name
    is no plain file (a link, a pipe, a socket, a directory), or a file of more than `largest` bytes. most: at most so
    many bytes are read, from its beginning; tail: at most so many, from its end (the last records of a file that a
    program writes to all the time). Give one of the three: without a bound a file is read whole, and a session may
    write 500 MB into one.
    A link is never followed. It leads where the session chose, and on the examiner's side that is a file of the
    machine: a reference structure, another session's notes, a file of the examiner's account. Nothing it leads to
    may reach a trace. So the file is opened without following a link and without waiting (a pipe under the name
    would hold the examiner until somebody wrote into it), and what was opened is looked at, not what stood under the
    name a moment earlier. at: the directory the name lies in, opened, where a session could turn that directory
    itself into a link meanwhile.
    What was opened is closed whatever it turned out to be (a directory under the name of a note cost the examiner one
    descriptor at every look, for as long as the session lasted), and no more is read than the limit says (the size is
    looked at before the reading: a file that grew in between was read whole)."""
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, dir_fd=at)
    except OSError:
        return None
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or (largest is not None and info.st_size > largest):
            return None
        if tail is not None:
            os.lseek(fd, max(0, info.st_size - tail), os.SEEK_SET)
            most = tail if most is None else min(most, tail)
        if most is not None or largest is None:
            return _read(fd, most)
        data = _read(fd, largest + 1)
        return data if len(data) <= largest else None
    except OSError:
        return None
    finally:
        os.close(fd)


def _kept_as(name, more=""):
    """The name under which a file of a session is kept in the trace: its own name with `more` behind it; where that is
    longer than a file's name can be (255 bytes), the beginning of the name and a checksum of the whole name. (A session
    whose notes had a name of 251 characters or more ended the examiner's watch over its workspace: no version of its
    model was kept after that.)"""
    raw = os.fsencode(name)
    if len(raw) + len(more) > 255:
        raw = raw[:200] + b"~" + hashlib.md5(raw).hexdigest()[:12].encode()
    return os.fsdecode(raw) + more


KEEPS = {"models": 4 << 30, "notes": 200 << 20}      # bytes of the versions the watch keeps of ONE session: of its model; of its notes and its evaluators' reports together
# Levels of directories below a workspace that the pass which measures it goes down. The pass walks by opened directories,
# and every level it is below is an open descriptor of the examiner. A session makes a thousand directories one inside
# another in a second: once a minute the pass then held a thousand descriptors, an examiner with the usual limit of 1024
# on open files had none left, and what its other threads opened meanwhile failed (the start of other sessions, a result
# that was written). Of a hundred published workspaces the deepest directory lies six levels down.
DEEPEST = 64


class _Budget:
    """The bounds within which the watch keeps the versions of one session's files (KEEPS). The watch copies a file whenever
    it has changed, every four seconds: a log of 20 MB that grew all the time cost a trace 27 GB in three hours, and a
    file of that size rewritten whole twice as much, from a workspace of 20 MB; no limit of a session reached the trace.
    When a budget is used up, a version is passed over: it is counted, the line of the next version of that file that
    is kept says how many were (`passed_over`), and the session's result says how many in all. When the session is
    over, the last version of every such file is still kept, out of a second allowance of the same size: a trace always
    shows how the session left its files, and holds twice the budget at most. Of the published sessions the largest
    left 55 MB of versions of its model, and 16 MB of notes and reports: none comes near."""

    def __init__(self, keeps=None):
        self.left, self.late, self.last = dict(KEEPS if keeps is None else keeps), dict(KEEPS if keeps is None else keeps), False
        # {file: the checksum of its version that was passed over last}, {file: how many were since one was kept}; those of earlier gaps
        self.owed, self.passed, self.lost = {}, {}, 0

    def room(self, kind, name, checksum, size):
        """Is there room for this version of a file? Then it is taken off the budget, and the caller keeps the version. Else
        the version is passed over, and counted once however often it is looked at."""
        left = self.late if self.last else self.left
        kind = kind if kind in left else "notes"
        if size <= left[kind]:
            left[kind] -= size
            return True
        if self.owed.get(name) != checksum:
            self.owed[name], self.passed[name] = checksum, self.passed.get(name, 0) + 1
        return False

    def gap(self, name, checksum):
        """For the index line of a version that is kept: how many versions of the file were passed over before it, if any."""
        n = self.passed.pop(name, 0) - (self.owed.pop(name, None) == checksum)      # (not itself, where it was passed over at first and is kept now as the last one)
        self.lost += n
        return {"passed_over": n} if n else {}

    def over(self):
        """How many versions were passed over and are not in the trace."""
        return self.lost + sum(self.passed.values())


def watch(workdir, trace, t0, stop, every=4.0, keeps=None, noted=None):
    """Keep every version of model.pdb and of the text files at the top of the workspace, and every report of an evaluator;
    note the size of the workspace. For the plain files a session writes this is the watch of the published runs: the
    same versions, under the same names, with the same records (a test holds an ordinary workspace to that). It differs
    in what a session can do to the examiner through its workspace:
      * no link is followed (_own_file). A link a session makes leads, on this side, to a file of the machine. The
        published watch took a directory `evaluations` that was a link for the session's reports, and what lay where the
        link led went into the trace. (In a container the workspace's own links name places of the container, which on
        this side lead nowhere or elsewhere.) The pass that measures the workspace walks it by opened directories, each
        looked at after it was opened: the published one asked a name whether it was a link and then entered it, and a
        directory turned into a link in between led the walk through any tree of the machine. Such a walk holds one
        descriptor for every level it is below, so it goes DEEPEST levels down and no further: what lies deeper is
        not counted, and the line of workspace.jsonl says that the count is not whole (`"whole": false`; also where
        the walk itself was refused something).
      * nothing a session leaves ends the watch over the rest. A note whose name was as long as a name can be ended the
        published watch (its version's name is longer still), and a tree of directories deeper than Python's calls go
        ended it too: no version of the model was kept after that.
      * the versions are kept within a budget (_Budget; keeps: {"models": bytes, "notes": bytes}, default KEEPS). The
        published watch copied without a limit. noted: a dictionary of the caller's, in which the watch says how many
        versions it passed over ("versions"), where it passed any over.
    And its last look is the one that begins after the session is over. The published watch took a look that was under
    way at that moment for its last: a file which that look had read before the session wrote it a last time had no
    last version in the trace.
    tests/parity/test_code_parity.py lists these differences from the code of the published runs, with their reasons."""
    seen, last_size, budget = {}, 0.0, _Budget(keeps)
    for d in ("models", "files"):
        os.makedirs(os.path.join(trace, d), exist_ok=True)
    while True:
        budget.last = stop.is_set()                                      # the session is over: this look keeps the last versions (out of the second allowance)
        try:
            names = [n for n in os.listdir(workdir) if n == "model.pdb" or n.endswith((".md", ".txt"))]
        except OSError:
            names = []
        for name in names:
            try:
                data = _own_file(os.path.join(workdir, name), largest=20_000_000)
                if data is None:
                    continue
                h = hashlib.md5(data).hexdigest()
                if seen.get(name, (None, 0))[0] == h or (name == "model.pdb" and data.count(b"ATOM") < 20):
                    continue
                n = seen.get(name, (None, 0))[1] + 1
                sub, out = ("models", f"v{n:03d}.pdb") if name == "model.pdb" else ("files", _kept_as(name, f".v{n:03d}"))
                if not budget.room(sub, name, h, len(data)):
                    continue
                with open(os.path.join(trace, sub, out), "wb") as f:
                    f.write(data)
                with open(os.path.join(trace, sub, "index.jsonl"), "a") as f:
                    f.write(json.dumps(dict(file=out, name=name, t=round(time.time() - t0, 1), bytes=len(data),
                                            atoms=data.count(b"\nATOM") if name == "model.pdb" else None, **budget.gap(name, h))) + "\n")
                seen[name] = (h, n)
            except Exception:                                            # (this one could not be kept; the others are)
                continue
        # reports of the evaluators the session called (evaluations/NNN.txt): written part by part, so kept again whenever
        # one has grown. The directory is opened as a directory and not through a link, and its files are opened in it.
        try:
            reports = os.open(os.path.join(workdir, "evaluations"), os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
        except OSError:
            reports = None
        if reports is not None:
            try:
                for name in sorted(os.listdir(reports)):
                    try:
                        data = _own_file(name, at=reports, most=2_000_000) if name.endswith(".txt") else None
                        if data is None:
                            continue
                        h = hashlib.md5(data).hexdigest()
                        if seen.get("evaluations/" + name) == h:
                            continue
                        first = ("evaluations/" + name) not in seen
                        if not budget.room("evaluations", "evaluations/" + name, h, len(data)):
                            continue
                        os.makedirs(os.path.join(trace, "evaluations"), exist_ok=True)
                        with open(os.path.join(trace, "evaluations", name), "wb") as f:
                            f.write(data)
                        with open(os.path.join(trace, "evaluations", "index.jsonl"), "a") as f:      # one line when a report appears, one more each time it has grown
                            f.write(json.dumps(dict(file=name, t=round(time.time() - t0, 1), bytes=len(data), first=first, complete=b"\n(complete: " in data,
                                                    **budget.gap("evaluations/" + name, h))) + "\n")
                        seen["evaluations/" + name] = h
                    except Exception:
                        continue
            except Exception:
                pass
            finally:
                os.close(reports)
        if time.time() - last_size > 60:
            last_size, files, size = time.time(), 0, 0
            whole = {}
            try:
                for dp, dn, fs, at in os.fwalk(workdir, follow_symlinks=False):
                    if dn and dp.count(os.sep) - workdir.count(os.sep) >= DEEPEST:      # no deeper (DEEPEST says why): what lies below is not counted, and the line says so
                        dn[:], whole = [], {"whole": False}
                    for f in fs:
                        try:
                            info = os.stat(f, dir_fd=at, follow_symlinks=False)
                            if not stat.S_ISLNK(info.st_mode) and not stat.S_ISDIR(info.st_mode):      # (a directory: a name that was none when it was listed)
                                files, size = files + 1, size + info.st_size
                        except OSError:
                            pass
            except Exception:                                            # (the walk itself was refused, a descriptor for one: what was counted stands, and says so)
                whole = {"whole": False}
            try:
                with open(os.path.join(trace, "workspace.jsonl"), "a") as f:
                    f.write(json.dumps(dict(t=round(time.time() - t0, 1), files=files, bytes=size, **whole)) + "\n")
            except OSError:
                pass
        if noted is not None:
            noted["versions"] = budget.over()
        if budget.last:                                                  # (a look under way when the session ended is not the last: the next one begins at once)
            return
        stop.wait(every)


# ------------------------------------------------------------------------------------------------ where the things of a session are
AGENT = "/tools/agent"                               # in a session's container: the directory of the agent's description, for a program that lies in it
_record = {}                                         # the record of the session image's layout, read once (image_record)


def image_record():
    """Where the session image has things: docker/machine.docker.json, the machine file of the image, which is the record of
    its layout (RUNTIME, SEARCH_TOOLS, OPENMM_SITE, HARNESS_<NAME> ...). The places of a session's container are read from
    it; none of them is written a second time in the code."""
    if not _record:
        path = os.path.join(C.ROOT, "docker", "machine.docker.json")
        try:
            with open(path) as f:
                found = {k: v for k, v in json.load(f).items() if not k.startswith("_")}
            lacking = [k for k in ("DFB_HOME", "RUNTIME", "SEARCH_TOOLS") if not isinstance(found.get(k), str)]
            if lacking:
                raise ValueError(f"it does not say where {', '.join(lacking)} is")
        except (OSError, ValueError, AttributeError) as ex:
            raise SystemExit(f"{path}, the record of where the session image has things, cannot be used ({ex}): no session can be planned for a container without it")
        _record.update(found)
    return _record


def layout(isolation="sandbox"):
    """Where the things a session is given are, by the names the session itself knows them by. plan() takes every place
    from this mapping.
        "sandbox"     the places of this machine (config.py): the session is a process of this machine
        "container"   the fixed places of a session's container, the same on every machine: its own directories
                      (container.py) and what the session image holds, read from the image's record (image_record)
    `here` says that the places are of this machine: plan() then follows links and leaves out what is not there, as it
    always did. The places of a container cannot be looked at from here: they are taken as they are, and what a link of
    the image leads to is in `links`, which run() fills in after asking the image."""
    if isolation == "sandbox":
        return dict(isolation=isolation, here=True, sandbox=f"{HERE}/sandbox/llsandbox.py", runtime=C.RUNTIME, search=C.SEARCH_TOOLS, session_tools=C.SESSION_TOOLS,
                    view=C.VIEW)
    if isolation == "container":
        r = image_record()
        return dict(isolation=isolation, here=False, sandbox=f"{container.TOOLS}/llsandbox.py", runtime=r["RUNTIME"], search=r["SEARCH_TOOLS"],
                    session_tools=f"{container.TOOLS}/session_tools", view=f"{container.TOOLS}/view", workdir=container.WORK, private=container.PRIVATE,
                    evaluate=container.EVALUATE, agent=AGENT, image=r, links={})
    raise SystemExit(f"isolation {isolation!r}: a session is isolated as one of {', '.join(ISOLATIONS)}")


def program_of(a, where):
    """-> (the agent's program, the directory of its description), as a session names them. On this machine: as
    agents.load() found them. In a container the program is where the session image has it:
      * the image's record names it for this agent (HARNESS_<NAME>, as a machine file does), or names a program of the same
        file name (a description of one's own of a program that the image holds);
      * or it lies in the description's own directory ({AGENT_DIR}/...), which is then mounted into the container, read-only;
      * or it lies under this machine's DFB_HOME, where the programs of a session are kept in the image's own layout: then
        it is at the same place under the image's;
      * or it is a program of the system: under /usr, or a bare name that the session's PATH finds.
    run() asks the image whether the program is there. A program that is on this machine only cannot run in a container:
    the error says so, and where to read on."""
    if where["here"]:
        return a["program"], a["dir"]
    image, here = where["image"], a["program"]
    named = image.get("HARNESS_" + a["name"].upper().replace("-", "_"))
    if isinstance(named, str) and named:
        return named, where["agent"]
    if here.startswith(a["dir"] + os.sep):
        return where["agent"] + here[len(a["dir"]):], where["agent"]
    same = sorted({v for k, v in image.items() if k.startswith("HARNESS_") and isinstance(v, str) and os.path.basename(v) == os.path.basename(here)})
    if here and len(same) == 1:
        return same[0], where["agent"]
    if here.startswith(C.HOME.rstrip("/") + "/"):
        return image["DFB_HOME"] + here[len(C.HOME.rstrip("/")):], where["agent"]
    if os.path.sep not in here or here.startswith(("/usr/", "/bin/")):
        return here, where["agent"]
    raise SystemExit(f"the agent {a['name']} cannot run under `--isolation container`: the session image holds no program of it. Its program here is {here}, a "
                     f"place of this machine, and the record of what the image holds (docker/machine.docker.json) names none for it "
                     f"(HARNESS_{a['name'].upper().replace('-', '_')}). docker/README.md says how an agent program gets into the image; under `--isolation sandbox` "
                     f"the program of this machine is used.")


def allowed(a, isolation):
    """What a session of this agent is given beyond the rules: -> the names of the exceptions its description asks for
    (its `container` field): "pty", pseudo-terminals; "proc", /proc to read; "listen", binding a TCP socket to the
    port 0 and listening. The sandbox opens them inside a container (llsandbox.py --pty, --proc, --listen), where they
    are the container's own: its terminals, its processes, a port of a loopback that nothing outside reaches. (A
    session connects to the number of its gateway's port alone; a program can get that number for the port it listens
    on, on another loopback address, and then reach itself: docs/isolation.md says what that is and is not.)
    Refused, with the reason: an isolation that is none; a field that asks for anything else; a description whose
    "isolation" names another way than the run's; and under `sandbox` every description that asks for an exception. On
    the machine itself they would open every terminal of the account, show every process of the machine, and listen
    where every program of the machine can connect."""
    if isolation not in ISOLATIONS:
        raise SystemExit(f"isolation {isolation!r}: a session is isolated as one of {', '.join(ISOLATIONS)}")
    try:
        names = container.exceptions(a.get("container"))
    except container.Refused as ex:
        raise SystemExit(f"the description of the agent {a['name']} is not usable: {ex}")
    needs = a.get("isolation")
    if needs not in (None,) + ISOLATIONS:
        raise SystemExit(f"the description of the agent {a['name']} says \"isolation\": {needs!r}; it can name one of {', '.join(ISOLATIONS)}, the one way its program runs")
    if isolation == "sandbox" and names:
        asks = {"pty": "pseudo-terminals", "proc": "/proc to read", "listen": "a TCP port of its own to listen on"}
        means = {"pty": "every terminal of the account that runs the benchmark", "proc": "every process of the machine",
                 "listen": "a port that other programs of the machine can connect to"}
        raise SystemExit(f"the agent {a['name']} cannot run under `--isolation sandbox`: its description asks for {' and '.join(asks[n] for n in names)} "
                         f"(\"container\": {json.dumps(a['container'])}), and on the machine itself that is {' and '.join(means[n] for n in names)}. A session is given "
                         f"them only in a container of its own, where they are the container's: run it with `--isolation container` (docs/isolation.md).")
    if needs and needs != isolation:
        raise SystemExit(f"the agent {a['name']} cannot run under `--isolation {isolation}`: its description says \"isolation\": \"{needs}\". "
                         f"Run it with `--isolation {needs}` (docs/isolation.md).")
    return names


# ------------------------------------------------------------------------------------------------ the session
def _over(base, more):
    """A settings file of an endpoint laid over the description's: objects key by key, everything else replaced."""
    out = dict(base)
    for k, v in more.items():
        out[k] = _over(out[k], v) if isinstance(out.get(k), dict) and isinstance(v, dict) else v
    return out


def plan(a, api, endpoint, model, prompt, workdir, ro, minutes, effort, turns, cpus, who, search_tools, rx, more_env, port, secret, ends_at,
         where=None, private=None, exceptions=()):
    """What starts a session: -> (command line with the sandbox around the program, environment, {path: text} of the settings
    files written first). Nothing is started or written here.
    where: the places of what a session is given (layout(); default: this machine's, as in the published runs). With the
    places of a container, the workspace and every directory in `ro` and `rx` are named as the container has them too,
    and private is the session's own directory there (default: beside the workspace, `<workdir>.private`).
    exceptions: options of the sandbox that an agent's description asks for beyond the rules (--pty, --proc, --listen:
    allowed()), given in a container only."""
    where = layout("sandbox") if where is None else where
    private = private or workdir + ".private"
    started, agent_dir = program_of(a, where)                            # the program as the session names it
    # Of this machine's places the links are followed, and what is not there is left out. A container's places cannot be
    # looked at from here: they are taken as they are, and what a link there leads to was asked of the image (`links`).
    real = os.path.realpath if where["here"] else (lambda path: where["links"].get(path, path))
    there = os.path.isdir if where["here"] else (lambda path: True)
    threads = str(min(C.CORES, len(cpus)))
    fill = dict(PROGRAM=started, PROMPT=prompt, MODEL=model, EFFORT=effort, TURNS=str(turns), PRIVATE=private, WORKDIR=workdir,
                MINUTES=f"{minutes:g}",                                  # (as the session is told its time everywhere else: 180, not the 180.0 a run passes on)
                AGENT_DIR=agent_dir, API=api,
                LINKED_DIRS=",".join(sorted({real(t) for t in (ro or {}).values()})))    # where the links in the working directory lead
    if port:
        fill.update(PORT=port, SECRET=secret)                             # the gateway's address, for the program's command line and settings file

    def sub(s, only=None):                                               # one pass: what is filled in is not searched again
        return re.sub(r"\{([A-Z_]+)\}", lambda m: fill[m.group(1)] if m.group(1) in fill and (only is None or m.group(1) in only) else m.group(0), s)

    tools = [where["session_tools"]] + ([where["search"]] if search_tools else [])     # `time_left`; the search programs
    env = {"PATH": ":".join([f"{where['runtime']}/bin"] + tools + [os.path.dirname(started) or "/usr/bin", "/usr/local/bin", "/usr/bin", "/bin"]), "HHLIB": where["search"] if search_tools else "",
           "HOME": private + "/home", "TMPDIR": private + "/tmp", "USER": "agent", "LOGNAME": "agent", "SHELL": "/bin/bash", "LANG": "C.UTF-8", "TERM": "dumb",
           "OMP_NUM_THREADS": threads, "OPENBLAS_NUM_THREADS": threads, "MKL_NUM_THREADS": threads, "NUMBA_NUM_THREADS": threads,
           "NUMBA_CACHE_DIR": private + "/tmp/numba", "MPLCONFIGDIR": private + "/tmp/mpl", "MPLBACKEND": "Agg", "PYTHONDONTWRITEBYTECODE": "1",
           "GIT_AUTHOR_NAME": who, "GIT_COMMITTER_NAME": who, "GIT_AUTHOR_EMAIL": who + "@bench", "GIT_COMMITTER_EMAIL": who + "@bench"}
    env.update(more_env or {})
    env.update(SESSION_ENDS_AT=str(ends_at), SESSION_MINUTES=f"{minutes:g}")          # for `time_left`
    env.update({k: sub(v) for k, v in a.get("env", {}).items()})
    env.update({k: sub(v) for k, v in endpoint.get("env", {}).items()})
    env.update({k: os.environ[k] for k in list(a.get("pass_env", [])) + list(endpoint.get("pass_env", [])) if k in os.environ})
    if api == "proxy":                                                   # a program that holds its own key: only the hosts of its model provider
        for k in ("HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY", "https_proxy", "http_proxy", "all_proxy"):
            env[k] = f"http://127.0.0.1:{port}"
        env["NO_PROXY"] = env["no_proxy"] = ""
    elif api != "none":                                                  # a gateway holds the credentials, the session none
        for k, v in endpoint.get("gateway_env", {}).items():
            env[k] = sub(v, only=("PORT", "SECRET", "MODEL", "API"))
        if "ANTHROPIC_VERTEX_BASE_URL" in env:                           # Claude Code in its Vertex AI mode
            env.setdefault("ANTHROPIC_VERTEX_PROJECT_ID", "")
            env.setdefault("CLOUD_ML_REGION", "global")
        if "ANTHROPIC_VERTEX_BASE_URL" in env or "ANTHROPIC_BASE_URL" in env:
            env.update({k: v for k, v in os.environ.items() if k.startswith("ANTHROPIC_DEFAULT_")})
    files, given = {}, dict(a.get("files", {}))
    for path, content in endpoint.get("files", {}).items():              # an endpoint's file of the same path: JSON is laid over the description's
        given[path] = _over(given[path], content) if isinstance(given.get(path), dict) and isinstance(content, dict) else content      # (key by key), text replaces it
    for path, content in given.items():                                  # settings a program reads from its own directory (also its limits, where they are settings)
        text = content if isinstance(content, str) else json.dumps(content, indent=1)
        files[sub(path)] = sub(text, only=("MODEL", "EFFORT", "TURNS", "MINUTES", "PORT", "SECRET", "PRIVATE", "WORKDIR", "API"))
    program = real(started) if os.path.sep in started else started
    box = ["/usr/bin/python3", where["sandbox"], "--rx", "/usr", "--ro", "/etc", "--ro", "/sys/devices/system/cpu",
           "--rwf", "/dev/null", "--rof", "/dev/urandom", "--rof", "/dev/random", "--rof", "/dev/zero",
           "--rx", where["runtime"], "--rwx", workdir, "--rw", private]
    for d in tools + [x for x in rx if there(x)]:
        box += ["--rx", real(d)] + (["--rx", d] if real(d) != d else [])
    box += ["--rxf", program] if os.path.sep in program else []
    for d in a.get("program_dirs", []):                                  # where a program keeps its own files
        box += ["--rx", sub(d)]
    if "/lib/node_modules/" in program:                                  # a Node program: its installation (node itself, the packages)
        box += ["--rx", program.split("/lib/node_modules/")[0]]
    for target in (ro or {}).values():
        box += ["--ro", real(target)]
    # No file a session writes may exceed FILE_LIMIT. Sessions have searched a raw 128 GB sequence file with `mmseqs
    # easy-search`, which first writes a database of that size into the working directory in pieces: one such session
    # filled a machine's disk and ended every session of its run. With the limit the first piece fails at once and the
    # session sees the error.
    box += (["--tcp-connect", port] if port else []) + ["--cpus", ",".join(map(str, cpus)), "--fsize", str(C.FILE_LIMIT), "--chdir", workdir] + list(exceptions) + ["--"]
    argv = [sub(x) for x in endpoint.get("argv") or a["argv"]]
    for k in [k for k in range(1, len(argv)) if argv[k] == "" and argv[k - 1].startswith("--")][::-1]:      # an option whose value came out empty is left out
        del argv[k - 1:k + 1]
    return box + argv, env, files


# ------------------------------------------------------------------------------------------------ a session in a container of its own
MOUNTED = ("PYROSETTA_SITE",)                        # what the session image has only the place of (a licence of its own): mounted there from this machine
TOOLS = (("sandbox/llsandbox.py", "llsandbox.py"), ("sandbox/init.py", "init.py"), ("sandbox/relay.py", "relay.py"), ("session_tools", "session_tools"), ("viewer", "view"))
# Two questions to the session image (container.ask): where a program is, links followed ("" when it holds none); and
# the files of one of its directories with their checksums, as _files_of() gives them for a directory of this machine.
FIND = ("import os, shutil, sys\n"
        "p = sys.argv[1] if os.sep in sys.argv[1] else shutil.which(sys.argv[1], path=sys.argv[2])\n"
        "print(os.path.realpath(p) if p and os.path.isfile(p) and os.access(p, os.X_OK) else '')\n")
FILES = ("import hashlib, json, os, sys\n"
         "top, out = sys.argv[1], {}\n"
         "for dp, dn, fs in os.walk(top):\n"
         "    dn[:] = [d for d in dn if d != '__pycache__']\n"
         "    for f in fs:\n"
         "        p = os.path.join(dp, f)\n"
         "        if os.path.isfile(p) and not os.path.islink(p) and not f.endswith('.pyc'):\n"
         "            with open(p, 'rb') as g:\n"
         "                out[os.path.relpath(p, top)] = hashlib.sha256(g.read()).hexdigest()\n"
         "print(json.dumps(out if os.path.isdir(top) else None))\n")
_asked, _asking = {}, threading.Lock()               # what Docker was asked once for this process: {question: answer}


def _mask():
    """This process's file mode mask, as the kernel says it. (Asking os.umask() would set another one for a moment, in
    every thread of the examiner.)"""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("Umask:"):
                    return line.split()[1]
    except (OSError, IndexError):
        pass
    return "0022"


def _session_image(image, run_label=None):
    """The id of the session image, asked once for a run of this process, after Docker answers and the image is on this
    machine and was built from this code's version (container.available). Refused, with what is missing, when not. Every
    session of the run starts from that id: an image that is built again under the same name while the run is under way
    does not change the run. (The next run of the same process asks again: by then the name may stand for another image,
    and the earlier one may be gone.)"""
    with _asking:
        if ("image", image, run_label) not in _asked:
            ok, why = container.available(image)
            if not ok:
                raise SystemExit(f"a session cannot be started in a container of its own on this machine: {why}")
            _asked["image", image, run_label] = container.image_id(image) or image
        return _asked["image", image, run_label]


def _image_says(image, key, words, cpus, what):
    """What the session image answers to one short question (container.ask: a container that has nothing, no network and
    no directory of this machine), asked once in this process: -> the last line it printed. what: the question in
    words, for the error when Docker does not answer it."""
    with _asking:
        if key not in _asked:
            try:
                code, said = container.ask(words, cpus=cpus, seconds=120, image=image)
            except container.Refused as ex:
                raise RuntimeError(f"the session image {image} could not be asked {what}: {ex}")
            if code != 0:
                raise RuntimeError(f"the session image {image} could not be asked {what}: " + ((said or "").strip().splitlines() or ["docker said nothing"])[-1][:300])
            _asked[key] = (said.strip().splitlines() or [""])[-1]
        return _asked[key]


def _in_image(image, program, path, cpus):
    """Where a program is in the session image, links followed; "" when the image holds no such program. plan() needs the
    answer: the sandbox opens the file a link leads to and tells a Node program's installation by that path, while the
    image's record names the link. program: a full path, or a bare name that is looked for along `path`."""
    return _image_says(image, ("program", image, program, path), ["/usr/bin/python3", "-I", "-c", FIND, program, path], cpus, f"where {program} is")


def _files_of(top):
    """The files of a directory with their checksums {path below it: sha256}, links and compiled Python left out: what
    the question FILES asks of the session image, for a directory of this machine."""
    out = {}
    for dp, dn, fs in os.walk(top):
        dn[:] = [d for d in dn if d != "__pycache__"]
        for f in fs:
            path = os.path.join(dp, f)
            if os.path.isfile(path) and not os.path.islink(path) and not f.endswith(".pyc"):
                with open(path, "rb") as g:
                    out[os.path.relpath(path, top)] = hashlib.sha256(g.read()).hexdigest()
    return out


def _description_in_image(a, image, image_id, cpus, why):
    """Where the session image has its own copy of an agent's description, for an examiner that cannot give its container
    the directory itself: the examiner runs in a container, and the directory is part of that container's image, which
    the Docker daemon cannot mount from (`why`). The session image holds the repository's descriptions (agents/) at
    container.DESCRIPTIONS. -> the place of this one there.
    Refused, with the reason: a description that is not one of the repository's (it must lie in a directory that is
    mounted into the examiner's container from the machine); an image that holds no copy; and a copy that is not this
    code's file for file (the session would run another program than the one whose description is recorded)."""
    top, ours = os.path.realpath(a["dir"]), os.path.realpath(C.AGENTS)
    here = f"the agent {a['name']} cannot run under `--isolation container` here"
    if top != ours and not top.startswith(ours + os.sep):
        raise SystemExit(f"{here}: the directory of its description ({a['dir']}), in which its program lies, cannot be given to a session's container: {why}. "
                         f"(Only the repository's own descriptions are in the session image.)")
    place = container.DESCRIPTIONS + top[len(ours):]
    theirs = json.loads(_image_says(image_id, ("description", image_id, place), ["/usr/bin/python3", "-I", "-c", FILES, place], cpus, f"for its copy of {place}") or "null")
    if not isinstance(theirs, dict):
        raise SystemExit(f"{here}: the examiner runs in a container, so the directory of the description ({a['dir']}) cannot be mounted into a session's container, "
                         f"and the session image {image} holds no copy of it at {place} (an image built before the descriptions were put into it). "
                         f"docker/build.sh builds the images again; or mount the checkout into the examiner's container from the machine.")
    mine = _files_of(top)
    differ = sorted(k for k in set(mine) | set(theirs) if mine.get(k) != theirs.get(k))
    if differ:
        raise SystemExit(f"{here}: the session image {image} holds another state of its description at {place} than this code has in {a['dir']} "
                         f"({len(differ)} file(s) differ: {', '.join(differ[:5])}{' ...' if len(differ) > 5 else ''}). The session would run a program that is "
                         f"not the one this run records. docker/build.sh builds the images again from one state of the code.")
    return place


def _tools():
    """The tools of this checkout that a session's container uses, to be laid over the image's own copies, read-only:
    -> {place in the container: file or directory of this checkout}. So a session runs under the sandbox program of the
    code that examines it, also where the image was built from an earlier state of that code.
    {} when this process is itself in a container and the code is part of that container's image, which Docker cannot
    mount from: the session image's own copies are used then, and they are this code's, for the image was built from
    this code's version (_session_image refuses any other)."""
    out = {}
    for here, there in TOOLS:
        try:
            container.host_path(os.path.join(HERE, here))
        except ValueError:
            return {}
        out[f"{container.TOOLS}/{there}"] = os.path.join(HERE, here)
    return out


def _places(pairs):
    """[(directory of this machine, its place in a session's container)] -> a function: a path of this machine -> its place
    there, or None when the path lies in none of the directories. The longest directory that holds the path decides; the
    path is tried as it is written and as its links lead."""
    table = {(os.path.normpath(here), there) for here, there in pairs} | {(os.path.realpath(here), there) for here, there in pairs}

    def place(path):
        found = [(len(here), there + tried[len(here):]) for tried in {os.path.normpath(path), os.path.realpath(path)} for here, there in table
                 if tried == here or tried.startswith(here + "/")]
        return max(found)[1] if found else None
    return place


def _given_on(path, what):
    """A directory of this process that a session's container is to be given besides: -> the directory, if Docker can
    mount from it (container.host_path). Refused, with what it is, when not: the examiner runs in a container itself, and
    the directory is part of that container's image. Asked here, before anything of the session is made."""
    try:
        container.host_path(path)
    except ValueError as ex:
        raise SystemExit(f"{what} cannot be given to a session's container: {ex}")
    return path


def _contained(a, ro, rx, more_env, cpus, who, run_label):
    """What a session in a container of its own is given, worked out and asked before anything of the session is made: a
    session that cannot start then leaves nothing behind. ro, rx and more_env name directories of this machine; the
    session has them at the fixed places of its container.
    -> a dictionary. where: the places, for plan(). ro {name: place}, rx [place], env (more_env with its paths as the
    container has them): for plan(). data {name: directory here}, evaluate (a directory here, or None): for
    container.command(). more {place: file or directory here}: what is laid into the container besides, read-only (the
    tools of this checkout, the agent's description, a library the image has no copy of): for container.command() too.
    image, image_id; name, labels.
    The directory of the agent's description, for a description whose program lies in it or that names {AGENT_DIR}:
    mounted at /tools/agent when the Docker daemon can mount it. When it cannot (the examiner is itself in a container
    and the directory is part of that container's image), the session image's own copy of the description is used in
    its place (_description_in_image), if the description is one of the repository's; else the session is refused."""
    image = C.SESSION_IMAGE
    where = layout("container")
    record, home = where["image"], where["image"]["DFB_HOME"]
    program, _ = program_of(a, where)                                    # (a program the image has no place for is refused before Docker is asked anything)
    image_id = _session_image(image, run_label)
    try:
        # the data of the setting (/data/<name>), the evaluator programs of the run, and the viewer, which the image holds
        ro_in, data, evaluate, known = {}, {}, None, []
        for name, target in (ro or {}).items():
            if name == "evaluate":
                ro_in[name], evaluate = where["evaluate"], os.path.realpath(target)
            elif os.path.realpath(target) == os.path.realpath(C.VIEW):
                ro_in[name] = where["view"]
            else:
                ro_in[name], data[name] = container.data_path(name), os.path.realpath(target)
            known.append((target, ro_in[name]))
        # the libraries: where this machine's settings have them -> where the image's record has them
        known += [(C.HOME, home)] + [(C._p(k), v) for k, v in record.items() if isinstance(v, str) and v.startswith(home + "/") and not k.startswith("HARNESS_") and C._p(k)]
        place = _places(known)
        more, rx_in = _tools(), []
        for d in rx or ():
            there = place(d)
            if there is None:
                raise SystemExit(f"a session's container has no place for {d}, which the session is to read and run: it is not among the data of the setting, not the "
                                 f"evaluator programs of the run, and none of the libraries the session image holds (the image's record, docker/machine.docker.json, "
                                 f"names them: OPENMM_SITE, PYROSETTA_SITE ...; this machine's settings of the same names say where they are here)")
            if any(isinstance(record.get(k), str) and there.startswith(record[k] + "/") for k in MOUNTED):
                if not os.path.isdir(d):
                    continue                                             # not on this machine: left out, as without a container
                more[there] = _given_on(os.path.realpath(d), f"{d} (a library of an evaluator)")
            if there not in rx_in:
                rx_in.append(there)
        env = {k: os.pathsep.join((place(x) or x) if x.startswith("/") else x for x in str(v).split(os.pathsep)) for k, v in (more_env or {}).items()}
        # the directory of the agent's description: given to the container only for a description that names it
        named = json.dumps([a.get("argv"), a.get("env"), a.get("files"), a.get("program_dirs"), a.get("endpoints"), a.get("stdin")])
        top = os.path.realpath(a["dir"])
        if program.startswith(AGENT + "/") or "{AGENT_DIR}" in named:
            try:
                container.host_path(top)
                more[AGENT] = top
            except ValueError as ex:                                     # the examiner is in a container, and the directory is of that container's image
                where["agent"] = _description_in_image(a, image, image_id, cpus, ex)
                program, _ = program_of(a, where)
        # the agent's program: in the directory of its description, which is mounted, or in the image, which is asked
        if AGENT in more and program.startswith(AGENT + "/"):
            real = os.path.realpath(a["program"])
            if not real.startswith(top + os.sep):
                raise SystemExit(f"the program of the agent {a['name']} ({a['program']}) is a link that leads out of the directory of its description, to {real}: a "
                                 f"session's container is given that directory and nothing else of the agent. Put the program itself into the directory.")
            where["links"][program] = AGENT + real[len(top):]
        else:
            leads = _in_image(image_id, program, f"{where['runtime']}/bin:/usr/local/bin:/usr/bin:/bin", cpus)
            if not leads:
                # (a description that brings its own install step says by which command its program gets into the image)
                built = f"`docker/build.sh --agents {a['name']}` builds the images with it (the description brings its install step, install.sh). " \
                    if os.path.isfile(os.path.join(a["dir"], "install.sh")) else ""
                raise SystemExit(f"the agent {a['name']} cannot run under `--isolation container`: the session image {image} holds no program {program}. {built}"
                                 f"docker/README.md says how an agent program gets into the image (a build that could not install one says so at its end); "
                                 f"under `--isolation sandbox` the program of this machine is used.")
            if os.path.sep in program:
                where["links"][program] = leads
    except container.Refused as ex:
        raise SystemExit(f"the session of the agent {a['name']} cannot be started in a container of its own: {ex}")
    return dict(where=where, ro=ro_in, rx=rx_in, env=env, data=data, evaluate=evaluate, more=more, image=image, image_id=image_id,
                name=container.name(run_label, who), labels=container.labels(run_label, who))


def _on_this_side(path, workdir, private):
    """A settings file of a session in a container, which plan() names by the container's path -> where it is written on
    this machine: in the session's private directory or in its workspace, which are mounted there. Refused: any other
    place. The files of a container cannot be written, and a description writes nothing else on this machine."""
    norm = os.path.normpath(path)
    for there, here in ((container.PRIVATE, private), (container.WORK, workdir)):
        if norm.startswith(there + "/"):
            return here + norm[len(there):]
    raise SystemExit(f"the agent's description writes a settings file to {path}: in a container a session's files lie in its own directory ({{PRIVATE}}/...) or in "
                     f"its workspace ({{WORKDIR}}/...), and nowhere else can one be written")


# ------------------------------------------------------------------------------------------------ what a session prints, within bounds
class _Printed:
    """What a session's program printed and the trace has not taken yet, between the thread that reads it and the one that
    writes the trace: at most WAITING lines and characters. Beyond that the reader waits; the pipe fills; the program
    waits on its own output and slows nobody but itself. (Without a bound the backlog of a program that printed faster
    than a trace is written stood in the examiner's memory: 1.5 GB for four million lines of one character, and the
    session's core was held for two minutes after its end.) One line always has room, however long it is."""

    def __init__(self, lines=None, chars=None):
        self.most = (WAITING[0] if lines is None else lines, WAITING[1] if chars is None else chars)
        self.items, self.held, self.closed, self.change = collections.deque(), 0, False, threading.Condition()

    def put(self, item, size=0):
        with self.change:
            while self.items and not self.closed and (len(self.items) >= self.most[0] or self.held + size > self.most[1]):
                self.change.wait(1.0)
            if not self.closed:
                self.items.append((item, size))
                self.held += size
                self.change.notify_all()

    def get(self, timeout):
        """The next item; queue.Empty when none came within `timeout` seconds."""
        with self.change:
            if not self.items:
                self.change.wait(timeout)
            if not self.items:
                raise queue.Empty
            item, size = self.items.popleft()
            self.held -= size
            self.change.notify_all()
            return item

    def close(self):
        """Nobody takes anything any more: a reader that waits for room goes on, and what it brings is dropped."""
        with self.change:
            self.closed = True
            self.items.clear()
            self.held = 0
            self.change.notify_all()


class _Kept:
    """A file of a trace that grows with what a session prints (raw.jsonl, events.jsonl), written up to the limit a session
    has for a file of its own (FILE_LIMIT) and no further: at the limit one note is written, in the form of the file's
    records, and what comes after is counted (left_out). A session's own files stop at that limit; the trace of what
    it prints did not, and each byte a program printed could cost six in raw.jsonl."""
    NOTE = 8192                                      # bytes kept free for the note (and so the limit is never passed)
    PIECE = 1 << 20                                  # characters of a long line that are written at a time

    def __init__(self, path, limit, note):
        self.f, self.size, self.limit, self.note, self.full, self.left_out = open(path, "wb"), 0, max(int(limit), 4 * self.NOTE), note, False, 0

    def _room(self, size, t):
        """Is there room for a record of `size` bytes? At the first one there is none for, the note is written."""
        if not self.full and self.size + size <= self.limit - self.NOTE:
            self.size += size
            return True
        if not self.full:
            self.full = True
            self.f.write((json.dumps(self.note(t), ensure_ascii=False) + "\n").encode("utf-8", "replace")[:self.NOTE])
        self.left_out += 1
        return False

    def write(self, text, t):
        """One record (a line of text with its line break). -> was it written?"""
        data = text.encode("utf-8", "replace")
        if self._room(len(data), t):
            self.f.write(data)
            return True
        return False

    def line(self, t, line, cut):
        """One line a program printed, as a record of raw.jsonl: {"t", "line"}, and "cut" where the line was longer than
        LINE. A long line is written piece by piece: whole, its record would stand a second and a third time in memory."""
        end = len(line) - line.endswith("\n")
        if end <= self.PIECE:
            return self.write(json.dumps(dict(dict(t=t, line=line[:end]), **({"cut": cut} if cut else {}))) + "\n", t)
        head, tail = '{"t": %s, "line": "' % json.dumps(t), ('", "cut": %d}\n' % cut) if cut else '"}\n'
        if not self._room(len(head) + len(tail) + sum(len(json.dumps(line[k:min(k + self.PIECE, end)])) - 2 for k in range(0, end, self.PIECE)), t):
            return False
        self.f.write(head.encode())
        for k in range(0, end, self.PIECE):
            self.f.write(json.dumps(line[k:min(k + self.PIECE, end)])[1:-1].encode())      # (a piece of a text is written as the text is: each character by itself)
        self.f.write(tail.encode())
        return True

    def last(self, text):
        """A record that is written whatever the limit says, once, after everything else (a closing record that came
        when the file was full): at most a megabyte of it."""
        data = text.encode("utf-8", "replace")
        if len(data) <= 1 << 20:
            self.f.write(data)
            self.left_out = max(0, self.left_out - 1)

    def flush(self):
        self.f.flush()

    def close(self):
        try:
            self.f.close()
        except OSError:
            pass


class _Piece:
    """A message that arrives in pieces (an event with "delta"), held until it is complete: the record of its first piece
    and the first 20,000 characters of its text, which is all the timeline keeps of a message. (Joined whole, piece by
    piece, a message of 20,000 pieces cost the examiner three minutes of one processor.)"""
    MOST = 20000

    def __init__(self, t, event):
        self.first, self.parts, self.kept, self.length = dict(t=t, **event), [], 0, 0
        self.add(event["text"])

    def add(self, text):
        self.length += len(text)
        if self.kept < self.MOST:
            self.parts.append(text[:self.MOST - self.kept])
            self.kept += len(self.parts[-1])

    def record(self):
        """The message as one event: what streams._short gives for its whole text."""
        text = "".join(self.parts)
        return dict(self.first, text=text if self.length <= self.MOST else text + f" ... [{self.length - self.MOST} more characters]")


def _count(x):
    """A number of a program's closing record as a session's result takes it: an int or a float that is no truth value, not
    NaN, not infinite, not negative, and of a size that sums of thousands still hold. Anything else: None. The cost, the
    turns and the token counts are the word of the agent program, any JSON, and a process of the session can write a
    closing record into what its program prints. They are checked here, once, where they enter: a cost that was a text
    ended a run before its summary at every start, and token counts that were none ended the session without a result."""
    return x if isinstance(x, (int, float)) and not isinstance(x, bool) and 0 <= x < 1e15 else None


def _checked(x, depth=0):
    """A value of a token record: a number as _count takes it, a text or nothing as it is, an object or a list value by
    value, six deep at most; anything else is None."""
    if isinstance(x, (bool, int, float)):
        return _count(x)
    if x is None or isinstance(x, str):
        return x
    if depth < 6 and isinstance(x, dict):
        return {str(k): _checked(v, depth + 1) for k, v in x.items()}
    if depth < 6 and isinstance(x, (list, tuple)):
        return [_checked(v, depth + 1) for v in x]
    return None


def _counts(usage):
    """A program's token record as a result takes it: the record with every number checked (_checked); None for what is no
    object, and for a record of more than TOKENS characters (it is copied into results and read by every table)."""
    if not isinstance(usage, dict):
        return None
    clean = _checked(usage)
    try:
        return clean if len(json.dumps(clean)) <= TOKENS else None
    except (TypeError, ValueError, RecursionError):
        return None


def _from_outside(code, how, limited):
    """How a session in a container ended that the examiner did not end, by what a session cannot write: the exit of the
    docker command on this machine (code) and Docker's own record of the container's end (how: container.ended; None
    when Docker did not answer). limited: the container had a limit on its memory.
    -> (why the end was neither the session's doing nor the examiner's, or None; did the kernel end the session's
    program at the session's own limit on memory)."""
    if code is not None and code < 0:
        return f"the docker command of the session was ended on this machine by signal {-code}", False
    if how is None:
        return ("Docker did not answer when it was asked how the session's container ended, and its command had ended with Docker's own error (exit code 125)"
                if code == 125 else None), False
    if how.get("killed"):
        sent = how["killed"][0]
        return "the session's container was ended through Docker" + (f" (signal {sent})" if sent is not None else "") + ", not by the examiner and not by the session", False
    if how.get("out_of_memory") and code == 128 + signal.SIGKILL:
        if limited:
            return None, True
        return "the kernel ended the session's program for memory, and the session had no limit of its own: the machine ran out of memory", False
    return None, False


# The one line with which each program between the examiner and an agent program says that it starts nothing, by how the
# line begins, and the exit codes it then ends with (sandbox/supervise.py, sandbox/init.py, sandbox/llsandbox.py). The 2
# of the container's first process: it does not know an option it is given, which is the init.py of an image built from
# an earlier state of this code (every session of such an image ends so, at once).
UNSTARTED = (("supervise: ", (1, 127)), ("init: ", (2, 127)), ("llsandbox: ", (1,)))
FIRST = 30                                           # lines of what a session printed first that are held for that question (_not_started)
# Seconds within which a program that starts nothing has said so and ended: each of them says it at once. Where no gateway
# keeps a record (no endpoint, or the proxy), the words and the exit code are all there is, and a program can print and
# choose both: one that had worked through its session and then said the sandbox's line was read as never started, and
# every start of its run gave it a new session. The time a session took is the examiner's own record: what ended later
# than this ran a program, whatever it printed.
SOON = 60


def _no_call(trace):
    """Did the gateway of a session see no call in the whole session? By its log in the trace, which a session cannot
    reach: the log holds the gateway's own first and last line and no other. (The line of a call has the seconds the
    call took where those two have the word `gateway`, whatever words the session sent.) True where there is no log: a
    session without a gateway, and one behind a proxy that had no connection to write down."""
    try:
        with open(os.path.join(trace, "network.log"), errors="replace") as f:
            return all(re.match(r"\d\d:\d\d:\d\d gateway (starts|stops): ", ln) for ln in f if ln.strip())
    except OSError:
        return True


def _logged_calls(trace):
    """What the gateway's log in a trace says of a session's calls of a model, for its result: {} or some of
    blocked_calls and blocked (the calls the provider's filter refused; its reason, where it refused the last answered
    call), fallback_calls (calls to a fallback model) and also_calls (to a model the agent program needs besides: its
    description names it), with model_calls (every answered call). An answered call is a POST with its status; a refusal
    or a failure (`!!`) is none, whatever words a session put into it. The log is read line by line and only counts are
    held: behind the proxy, which wrote a line for every request, a session made its log grow without a bound (3,000
    lines a second from one process: 5 GB in three hours), and read into a list at the session's end such a log cost
    the examiner more memory than its size. (The proxy's log has a bound of its own now, as the gateways' have for the
    requests they do not answer: sandbox/proxy.py, LINES. This reading holds counts whatever a log holds.)"""
    n, reason, last_blocked = dict(calls=0, blocked=0, fallback=0, also=0), None, False
    try:
        with open(os.path.join(trace, "network.log"), errors="replace") as f:
            for ln in f:
                if " POST " in ln and " -> " in ln and " !! " not in ln:
                    n["calls"] += 1
                    last_blocked = ", blocked " in ln
                    if last_blocked:
                        n["blocked"] += 1
                        reason = ln.rsplit(", blocked ", 1)[1].split(",")[0].strip()
                    n["fallback"] += "[fallback model]" in ln
                    n["also"] += "[also model]" in ln
    except OSError:
        return {}
    out = {}
    if n["blocked"]:
        out.update(blocked_calls=n["blocked"], blocked=reason if last_blocked else None)      # (the mark of the last answered call: the filter refused it, or None)
    if n["fallback"]:
        out.update(fallback_calls=n["fallback"], model_calls=n["calls"])
    if n["also"]:
        out.update(also_calls=n["also"], model_calls=n["calls"])
    return out


def _not_started(code, said, more, sandbox, how=None, quiet=None, silent=False):
    """Was the agent program of a session never started? -> what shows it, in words; None when nothing shows it (the
    program ran, or nobody on this side can tell). The top of this file says what is relied on, and why.
    code: the exit code of the session's command. said: the lines the session printed first (FIRST of them at most);
    more: how many came after them. sandbox: the sandbox program as the session's command line names it (where its own
    Python failed, the lines of the failure name that file and no other). how: in a container, Docker's record of the
    container's end (container.ended); None without a container, and where Docker did not answer. quiet: a function
    that says whether the session's gateway saw no call (_no_call) and the session's command ended at once (SOON): asked
    last, and only where the rest says that nothing was started. silent: in a container, Docker did not answer when it
    was asked how the container ended."""
    if how and not how.get("killed") and how.get("exit_code") is None and code in (125, 126, 127):
        return f"Docker has no record that the session's container ran, and its command ended with exit code {code}: the container did not start"
    lines = [x.rstrip("\n") for x in said if x.strip()]
    # The docker command did not reach Docker at all (the daemon is not there for a while; sudo asks for a password): it
    # ended at once with an error, and the question how the container ended got no answer either. No container was made.
    # (Read as an end, every session of a run whose Docker was away stood at zero for good, the run finished: as ended
    # from outside after one more try of the same kind, or, with sudo's exit code 1, as the agent's own failure.)
    if silent and code is not None and code > 0 and (quiet is None or quiet()):
        return (f"the docker command of the session ended with exit code {code}, and Docker did not answer when it was asked how the session's container ended: "
                + (lines[0][:300] if lines else "it said nothing"))
    if more or not lines:
        return None
    why = None
    for begins, codes in UNSTARTED:
        if len(lines) == 1 and lines[0].startswith(begins) and code in codes:
            why = lines[0]
    named = [x for x in lines if x.startswith('  File "')]
    if code == 1 and lines[0] == "Traceback (most recent call last):" and named and all(x.startswith(f'  File "{sandbox}", line ') for x in named) and lines[-1][:1].strip():
        why = lines[-1]                                                  # the sandbox's own Python failed before it started the program: the last line says of what
    if why is None or not (quiet is None or quiet()):
        return None
    return f"the agent program was not started: {why[:400]}"


def run(agent, model, prompt, workdir, ro=None, minutes=C.MINUTES, effort=None, turns=C.TURNS, cpus=None, who="agent", search_tools=True,
        rx=(), more_env=None, provider=None, fallback=(), start_gap=None, gateway_env=None, isolation="sandbox", run_label=None, memory=None):
    """agent: a name, a path, or a description already loaded (agents.load). provider: the model provider's name (providers.json;
    default: the first usable one), with the interface to use if not the provider's first that the agent has ("vertex:openai-chat").
    fallback: models the gateway serves besides the one under test.
    search_tools: whether the search programs (hhblits, mmseqs ...) are there for the session (not in the closed-book setting).
    rx: more directories the session may read and run programs from (libraries of evaluators). more_env: more environment variables.
    gateway_env: settings of the run for the session's gateway (the endpoint's location, for one); the session does not get them.
    isolation: "sandbox": the session is a process of this machine inside the sandbox; "container": it runs in a container of
    its own, with the sandbox inside it (the top of this file). run_label: under `container`, the label of the run, by which
    the containers of its sessions are named and found (container.name: what ONE examiner process runs); without one the
    container's name is drawn. memory: under `container`, the limit on the memory of the session's container in gigabytes
    (default: the machine's setting SESSION_MEMORY_GB; where that is not set: no limit, as in the published runs)."""
    a = agent if isinstance(agent, dict) else agents.load(agent)
    excepted = allowed(a, isolation)                                     # (refused here, with the reason, before anything is made)
    pname, p, api = providers.choose(a, provider)
    endpoint = a["endpoints"][api]
    # (a parser of the description's own that cannot be loaded is found here: later, the session's gateway was up by then
    # and stayed, with the file of a container session's environment)
    events_of = streams.parser(a.get("stream", "text"), a["dir"])
    cpus, effort = list(cpus or C.SHARED_CORES), agents.effort(a, effort)
    private, trace = workdir + ".private", workdir + ".trace"           # home, config and temp files of the program; the trace
    box = _contained(a, ro, rx, more_env, cpus, who, run_label) if isolation == "container" else None
    held = box["name"] if box else None                                  # the session's container: what is removed when the session is over
    memory = ((getattr(C, "SESSION_MEMORY_GB", None) if memory is None else memory) or None) if box else None
    # what the result of this session says of who ran, however the session ended, and also where it was not started
    whose = dict(harness=a["name"], model=model, effort=effort if "{EFFORT}" in json.dumps([a["argv"], a.get("env", {}), a.get("files", {}), endpoint]) else None,
                 provider=pname, api=api, isolation=isolation)

    def made_from():
        """(In a container) what the container was made from, and what the agent's description was given beyond the rules."""
        return dict(dict(image=box["image"], image_id=box["image_id"], exceptions=excepted), **({"memory_gb": memory} if memory else {}))

    def recorded(res):
        """The result, written into the trace: beside, and then given its name. A kill in this moment leaves no result (a
        session that was under way) or a whole one (a session that stands). Written in place, the file was there and
        empty for a moment, and a run started again took the session that had ended with its model for one that was
        cut off, and began it anew."""
        beside = os.path.join(trace, "result.json.tmp")
        with open(beside, "w") as f:
            json.dump(res, f, indent=1)
        os.replace(beside, os.path.join(trace, "result.json"))
        return res

    def unstarted(what, ex):
        """The result of a start at which the agent program was not started (the top of this file: NOT STARTED), written
        into the trace. Where not even that can be written (the same shortage: no file is left to the examiner), the
        record that was begun is taken away and the error goes on: a run then finds no session here and begins it at
        its next start. Left there, the record made the run take the error for one that came after the program had
        started, and the target stood at zero for good."""
        try:
            return recorded(dict(dict(ok=False, final="", minutes=0.0, turns=0, cost_usd=None, cost_from=None, tokens=None, exit_code=None, stop="not started", **whose),
                                 **({"container": made_from()} if box else {}),
                                 not_started=f"the examiner could not start {what}: {type(ex).__name__}: {' '.join(str(ex).split())[:300]}"))
        except OSError:
            try:
                os.unlink(os.path.join(trace, "raw.jsonl"))
            except OSError:
                pass
            raise

    def inside(cmd, env, port, planned=False, ends_at=None):
        """The command line of the session's container (container.command): the words plan() gives, behind the options of
        the container's first process and nothing else. planned: before anything of the session is made."""
        try:
            return container.command(cmd, cpus=cpus, name=held, image=box["image_id"], socket_dir=_net(trace), port=port or None, env=env, umask=_mask(), one_stream=True,
                                     ends_at=ends_at, memory=memory, labels=box["labels"],
                                     mounts=dict(workspace=workdir, private=private, data=box["data"], evaluate=box["evaluate"], more=box["more"]),
                                     exceptions=a.get("container"), planned=planned)
        except container.Refused as ex:
            raise SystemExit(f"the session of the agent {a['name']} cannot be started in a container of its own: {ex}")

    if box:                                                              # what a container is never started with is refused now, before anything is made
        cmd, env, files = plan(a, api, endpoint, model, prompt, container.WORK, box["ro"], minutes, effort, turns, cpus, who, search_tools, box["rx"], box["env"],
                               "" if api == "none" else "1", "", 0.0, where=box["where"], private=container.PRIVATE, exceptions=["--" + x for x in excepted])
        if container.keys_in(env):
            raise SystemExit(f"the agent {a['name']} cannot run under `--isolation container`: its session's environment would hold {', '.join(container.keys_in(env))}, and "
                             f"a variable of such a name carries a credential. No credential is in a session's container: the gateway holds them, outside. (A program "
                             f"that insists on being given a key is given {container.NO_KEY[0]!r}; an agent program that brings its provider's key itself runs "
                             f"under `--isolation sandbox` only.)")
        for path in files:
            _on_this_side(path, workdir, private)
        inside(cmd, env, "" if api == "none" else "1", planned=True)      # (also a directory of the run whose path no mount can carry: a comma, a colon, a quote)
    for d in (workdir, private + "/home", private + "/cfg", private + "/tmp", trace):
        os.makedirs(d, exist_ok=True)
    for name, target in (ro or {}).items():
        link = os.path.join(workdir, name)
        os.makedirs(os.path.dirname(link), exist_ok=True)
        if not os.path.lexists(link):                                    # (in a container the link names the place there: on this side it leads nowhere, or
            os.symlink(box["ro"][name] if box else os.path.realpath(target), link)      # elsewhere, and nothing of the examiner follows a link of a workspace)
    _wait_for_a_place(start_gap)
    _halt_if_stopping()
    ends_at = time.time() + minutes * 60
    helper, relay, port, secret, raw, ev, proc = None, None, "", "", None, None, None
    halt, killed, noted = threading.Event(), {"at": None}, {}
    watcher = None
    given = os.path.join(_net(trace), os.path.basename(container.ENV))   # (in a container) the file of the session's environment
    # The gateway's port file and its log lie in the trace, not in the session's own directory: the examiner reads the log
    # to decide whether a session is run again (a filter's refusal), and a session must not be able to write a line of it.
    hargv, henv = providers.helper(p, api, model, os.path.join(trace, "port"), os.path.join(trace, "network.log"), endpoint, fallback)
    try:
        if box:
            # In a container the session has the workspace as /work and its own directory as /session, and its gateway's
            # port is the same number inside: a relay passes it on to the gateway, which stays on this machine. What an
            # earlier attempt at this session left is removed first: a container under its name, and in the traces of
            # this place (a run puts the trace of a session that is started again aside as <trace>.attemptK) the files
            # of a session that was cut off with its examiner and its supervisor at once.
            if run_label:
                container.remove(held)
            for earlier in [trace] + glob.glob(glob.escape(trace) + ".attempt*"):
                _net_gone(earlier)
            _net_made(trace)
        if hargv:
            henv.update({k: str(v) for k, v in (gateway_env or {}).items()})
            helper, words = _helper(hargv, henv, trace, remove=[given] if box else ())
            port, secret = words[0], (words[1] if len(words) > 1 else "")
        if box:
            if port:
                relay = _relay(port, trace)
            cmd, env, files = plan(a, api, endpoint, model, prompt, container.WORK, box["ro"], minutes, effort, turns, cpus, who, search_tools, box["rx"], box["env"],
                                   port, secret, ends_at, where=box["where"], private=container.PRIVATE, exceptions=["--" + x for x in excepted])
            files = {_on_this_side(path, workdir, private): text for path, text in files.items()}
            # The session's environment stands on no command line: the container's first process reads it from a file in
            # the directory of the gateway's socket and starts the command the next line names with exactly that; the
            # session's supervisor removes the file when the session is over, also when this process is gone by then.
            # The session is on record before the file is written: a stop of the command in this moment takes the file
            # away with the rest (kill_all); and if the stop began meanwhile, this thread does.
            with _reg:
                if not _stopping.is_set():
                    _containers[held] = trace
            _halt_if_stopping()
            container.write_env(_net(trace), env)
            if _stopping.is_set():
                _net_gone(trace)
                _halt_if_stopping()
            # (the container ends itself LATEST seconds after the examiner would have ended the session: for an examiner
            # that is gone by then with the session's supervisor)
            start = _supervised(inside(cmd, env, port, ends_at=time.time() + minutes * 60 + 180 + LATEST), on_end=container.remove_command(held), remove=[given])
        else:
            cmd, env, files = plan(a, api, endpoint, model, prompt, workdir, ro, minutes, effort, turns, cpus, who, search_tools, rx, more_env, port, secret, ends_at)
            start = _supervised(cmd)
        for path, text in files.items():
            # A settings file may hold the gateway's address with the session's secret: for its owner alone, under whom the
            # session runs. And made anew: what an earlier session left under the name is removed, never written through.
            os.makedirs(os.path.dirname(path), exist_ok=True)
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass
            with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600), "w") as f:
                f.write(text)
        feed = endpoint.get("stdin", a.get("stdin"))                     # a program that takes the task text on its standard input
        if feed is not None:
            for k, v in dict(PROMPT=prompt, MODEL=model, EFFORT=effort, MINUTES=f"{minutes:g}").items():
                feed = feed.replace("{" + k + "}", v)
        t0, last, stop, n_tool, piece = time.time(), {}, "ended", 0, None
        raw = _Kept(os.path.join(trace, "raw.jsonl"), C.FILE_LIMIT, lambda t: dict(t=t, line="", note=(
            f"the trace keeps no more of what the program printed: this file has reached the limit on a file of a session ({C.FILE_LIMIT} bytes). "
            f"result.json says how many lines came after (not_kept)")))
        ev = _Kept(os.path.join(trace, "events.jsonl"), C.FILE_LIMIT, lambda t: dict(t=t, kind="other", examiner=True, record=(
            f"the trace keeps no more events of this session: this file has reached the limit on a file of a session ({C.FILE_LIMIT} bytes). "
            f"result.json says how many came after (not_kept); the program's closing record, if one came, is the line after this one")))
        watcher = threading.Thread(target=watch, args=(workdir, trace, t0, halt), kwargs=dict(noted=noted))
        watcher.start()
        # (In a container the session's directory is the container's /work and its environment is in the file named to the
        # container's first process; the docker command itself runs with the examiner's.)
        began = time.time()
        proc = subprocess.Popen(start, cwd=None if box else workdir, env=None if box else env, stdin=subprocess.DEVNULL if feed is None else subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True, errors="replace")
    except BaseException as ex:                                          # the session does not start: nothing that was started for it is left running
        halt.set()
        if watcher is not None and watcher.is_alive():
            watcher.join()
        for f in (raw, ev):
            if f:
                f.close()
        for h in (relay, helper):
            if h:
                _end(h)
                _live.discard(h)
        if helper:
            _helper_gone(trace)
        if relay:
            relay.stderr.close()
        if box:
            with _reg:
                _containers.pop(held, None)
            _net_gone(trace)                                             # (the file of its environment; what a relay that did not start left)
        if raw is None or not isinstance(ex, Exception):
            raise
        # The record of what the program prints was begun, and the program was not started: the kernel refused the examiner
        # a process, a thread or a file. There was no session, and the result says so in place of the error (the top of
        # this file: NOT STARTED). Raised on, the error left a record that had been begun and no word of its end: a run
        # took the session for one that had begun, and its target stood at zero for good, though no program ever ran.
        _halt_if_stopping()
        return unstarted("the session's command", ex)
    mine = dict(held=held, trace=trace) if box else dict(private=private)      # how this session's processes are ended: its container, or its mark (_finish)
    lines, timer, how, said, owed, n_cut, gone, first, later = _Printed(), None, None, None, None, 0, [], [], 0

    def kill():
        nonlocal stop
        stop = "time limit"
        killed["at"] = time.time()
        _finish(proc, **mine)                                            # the supervisor ends everything the session started; a container is removed

    def give():                                                          # written by a thread of its own: a program that prints before it reads must not block us
        try:
            proc.stdin.write(feed)
            proc.stdin.close()
        except (OSError, ValueError):
            pass

    def pump():
        """What the session prints is read by a thread of its own, so that the session can be given up: once it has been
        ended at its time limit, a process that still held its output (the supervisor did not get to it) is not waited
        for, and nothing it does afterwards is part of the session. Of a line the first LINE characters are taken; the
        rest is read and counted, not kept."""
        try:
            while True:
                line = proc.stdout.readline(LINE)
                if not line:
                    break
                cut = 0
                if len(line) >= LINE and not line.endswith("\n"):
                    while True:
                        more = proc.stdout.readline(1 << 20)
                        cut += len(more) - more.endswith("\n")
                        if not more or more.endswith("\n"):
                            break
                    if not cut and more:                                 # (a line of exactly that length: nothing of it was cut)
                        line += "\n"
                lines.put((line, cut), len(line))
        except (OSError, ValueError):
            pass
        lines.put(None)

    under_way, unread = False, None
    try:
        _register(proc, **mine)
        if feed is not None:
            threading.Thread(target=give, daemon=True).start()
        threading.Thread(target=pump, daemon=True).start()
        timer = threading.Timer(minutes * 60 + 180, kill)
        timer.start()
        under_way = True
        while True:
            if killed["at"] and time.time() - killed["at"] > GIVEN_UP:   # given up (pump): also a session whose output still comes
                break
            try:
                got = lines.get(1.0)
            except queue.Empty:
                continue
            if got is None:
                break
            line, cut = got
            t = round(time.time() - t0, 1)
            n_cut += bool(cut)
            if len(first) < FIRST:                                       # (for the question whether the program was started at all: _not_started)
                first.append(line[:1000])
            else:
                later += 1
            raw.line(t, line, cut)
            raw.flush()
            for e in events_of(line):
                if e.pop("delta", False):                                 # a piece of a message: one record when the message is complete
                    if piece:
                        piece.add(e["text"])
                    else:
                        piece = _Piece(t, e)
                    continue
                if piece:
                    said = piece.record()
                    ev.write(json.dumps(said, ensure_ascii=False) + "\n", t)
                    said, piece = said["text"], None
                n_tool += e["kind"] == "tool"
                text = json.dumps(dict(t=t, **e), ensure_ascii=False) + "\n"
                written = ev.write(text, t)
                if e["kind"] == "end":
                    last, owed = e, (None if written else text)
                elif e["kind"] == "say":
                    said = e.get("text")
            ev.flush()
        if piece:
            said = piece.record()
            ev.write(json.dumps(said, ensure_ascii=False) + "\n", round(time.time() - t0, 1))
            said = said["text"]
        if owed:                                                         # the closing record came when the timeline was full: it is what the rule for second
            ev.last(owed)                                                # attempts reads, so it is kept all the same
        ev.flush()
        if killed["at"]:
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                pass
        else:
            proc.wait()
        took = time.time() - began                                       # how long the session's command ran, by the examiner's own clock (_not_started: SOON)
        # (was the session's way to its model still there when the session ended? A gateway or a relay that died under a
        # session leaves no line in the gateway's log: the program's calls failed, and nothing on record said why)
        gone = [h for h in (helper, relay) if h is not None and h.poll() is not None]
        if box and not killed["at"] and not _stopping.is_set():          # how the container ended, by Docker's own record: asked before anything on this
            try:                                                         # side removes it, and at once (Docker keeps the last few hundred events)
                how = container.ended(held, began)
            except Exception:                                            # (whatever went wrong with the question: no record, and the session's result is written)
                how = None
    except Exception as ex:                                              # what reads the program could not be started (the kernel refused a thread): the program
        if under_way:                                                    # is ended below, unread, and there was no session; an error while it was read goes on
            raise
        unread = ex
    finally:
        if timer:
            timer.cancel()
        lines.close()
        _finish(proc, **mine)                                            # (its supervisor has ended what the session left running; this is the second
        for h in (relay, helper):                                        # line, for a supervisor that is gone: the session's mark, or its container)
            if h:
                _end(h)
        with _reg:
            _live.discard(proc)
            _live.discard(relay)
            _live.discard(helper)
            _privates.discard(private)
            _containers.pop(held, None)
        if relay:
            relay.stderr.close()
        if box:
            _net_gone(trace)                                             # (after the relay has ended: nothing of the container's plumbing stays in the trace)
        if helper:
            _helper_gone(trace)
        halt.set()
        watcher.join()
        raw.close()
        ev.close()
    _halt_if_stopping()
    if unread is not None:
        return unstarted("what reads the session's command", unread)
    code, ours = proc.returncode, bool(killed["at"])
    if box and ours and code == 128 + signal.SIGKILL:                    # Docker's word for a container whose first process was ended by SIGKILL: a session the
        code = -signal.SIGKILL                                           # examiner ended is recorded as without a container (an exit code of the program's own stays)
    closing = bool(last) and not last.get("so_far")                      # the program's own closing record (not the counts so far that a parser may give after every call)
    if closing and isinstance(last.get("ended"), str) and last["ended"] in ENDED:
        stop = ENDED[last["ended"]]                                      # a program that ended by itself and said why in its closing record: at the session's time
    ok = bool(last.get("ok")) if closing else (code == 0 and stop == "ended")   # (like a session the examiner had to end), or by its own check for a loop
    # (`ok` is the word of a closing record. The counts so far say false of a session that is under way: taken for the
    # session's, they left a program that then ended with exit code 0 on record as failed, against docs/results.md)
    stop = stop if (closing or stop != "ended") else ("ended" if code == 0 else "no closing record")
    never = None if ours else _not_started(code, first, later, cmd[1], how, lambda: took <= SOON and _no_call(trace), silent=bool(box) and how is None)
    outside, at_limit = (None, False) if ours or not box or never else _from_outside(code, how, bool(memory))
    if never:
        ok, stop = False, "not started"                                  # there was no session (the top of this file): never an ordinary end, whatever was printed
    elif stop == "no closing record" and not ours:
        if at_limit:
            stop = "memory limit"                                        # the kernel ended the program at the session's own limit on memory: the session's own end
        elif code == -signal.SIGKILL or (box and code == 128 + signal.SIGKILL):
            stop = "killed from outside"                                 # a mark and no more: a program can end itself in this way (the top of this file)
    final = last.get("final")
    if not (isinstance(final, str) and final):                           # a program without a closing record, or one whose record has no words: its last words
        final = said
    final = streams._short(final, WORDS) if isinstance(final, str) else ""
    cost, clean = _count(last.get("cost_usd")), _counts(last.get("usage"))
    usage, paid = clean or {}, cost is not None
    if not usage and a.get("stream") == "codex":                         # ended at the time limit: the counts the CLI had written by then
        usage = _counts(streams._codex_tokens(private)) or {}
    price = C.prices()["prices"].get(model)
    # Gemini CLI: input = not cached; what is neither input nor answer is reasoning, billed as output. Only a record that
    # names all four counts is priced: with a total alone every token was priced as output (the names of the chat interface,
    # `prompt_tokens` and `completion_tokens`, gave 3.7 times the list price), and without `input` the input cost nothing.
    n = {k: _count(usage.get(k)) for k in ("input", "cached", "total_tokens", "input_tokens")}
    if cost is None and price and n["total_tokens"] and None not in n.values():
        try:
            cost = _count(round((n["input"] * price[0] + n["cached"] * price[2] + (n["total_tokens"] - n["input_tokens"]) * price[1]) / 1e6, 4))
        except (TypeError, ValueError, IndexError, OverflowError):
            cost = None
    res = dict(ok=ok, final=final, minutes=round((time.time() - t0) / 60, 1),
               turns=_count(last.get("turns")) or n_tool, cost_usd=cost, cost_from="the program" if paid else "token counts and list prices" if cost is not None else None,
               tokens=usage or clean, exit_code=code,
               stop=stop, **whose)
    left = dict(lines_cut=n_cut, raw=raw.left_out, events=ev.left_out, versions=noted.get("versions", 0), tokens=isinstance(last.get("usage"), dict) and clean is None)
    if any(left.values()):                                               # what the bounds of this file left out of the trace and the result
        res["not_kept"] = {k: v for k, v in left.items() if v}
    if box:
        res["container"] = made_from()
        if how and how.get("out_of_memory"):
            res["container"]["out_of_memory"] = True
    if outside:
        res["ended_from_outside"] = outside
    if never:
        res["not_started"] = never
    if gone:                                                             # the session's gateway (in a container: or its relay) had ended before the session did
        res["gateway_gone"] = True
    res.update(_logged_calls(trace))                                     # did the provider's filter refuse the session's last call? fallback models? (the gateway's log says)
    return recorded(res)
