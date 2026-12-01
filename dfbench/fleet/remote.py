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
"""One shell command on a node, with a time limit; and the command lines of everything the scheduler does on a node.

    a = ask(node, "df -k .")              # -> Answer(ok, code, out, err)
    ok, why = fetch(node, src, dst, 600)  # one file of the node, copied home

HOW A NODE IS REACHED is the node's own line in the nodes file, never a program named here:
    run = "ssh n01"                the script is appended to these words as ONE argument (`ssh n01 'bash -c ...'`);
    run = "local"                  this machine: the script is given to bash directly
    fetch = "scp n01:{src} {dst}"  copies one file home; for "local" the file is copied as it is

THREE ANSWERS. `ok` is True when the script ran on the node and ended well, False when it ran there and ended with an
error (`code` is its exit code), and None when there was NO ANSWER: the transport failed, or the time ran out. A node
that does not answer has said nothing about its runs, so no answer is never taken for "the run is gone". The script's own
exit code comes back in a marked last line; a transport that ends without that line has not delivered an answer,
whatever its own exit code was.

THE LINES (worker, status, stop, last_words, pack, remove; unpack and its pieces for `dfb fleet setup`): what is run on a
node to start a run's worker detached under the run's name, to read its state, to end it, to pack it. A node runs the
worker in the benchmark's image (mode "docker": a `docker run` line as dfbench/docker.py builds it, but from the node's
paths) or from a checkout (mode "native": `./dfb run ...` under nohup).

TWO ACCOUNTS. On a docker node the account that logs in and runs these lines need not be the account the containers run
as (`user` in the nodes file); the runs then belong to the second, and the first reaches them through `sudo` (the node's
key of that name). Every line that touches a run's files is written for that case: what it makes for itself (the
directory of the archives) it makes its own, what it makes for the containers (the runs directory) it hands to them, and
it never takes a file it may not read for a file that is not there.

CONTAINER ISOLATION (`dfb run --isolation container`). A worker then starts a container for every session, through the
Docker of its node. A native worker calls the node's docker command itself. A worker in a container is given the node's
Docker socket, and only then (`docker_socket` in the nodes file; _socket below): the session containers it starts are
containers of the NODE, beside its own, so every directory a session is given must be a directory of the node. The worker
names them through its own mounts (container.host_path), which is why docker_options() mounts everything from a full
path of the node and from nothing else.
"""
import collections
import json
import os
import shlex
import shutil
import signal
import subprocess
import threading

from .. import jobs
from . import place

Answer = collections.namedtuple("Answer", "ok code out err")
MARK = "__dfb_exit="
LOCK, PID, LOG = ".fleet.lock", ".fleet.pid", "worker.log"      # in a run's directory on a native node: the lock its worker holds, the worker's session, what it printed
EARLIER = ".fleet.log"                                           # on a docker node: what the containers of earlier starts of the run printed
OUTBOX = ".outbox"                                               # in a node's runs directory: the archives of runs on their way home
INBOX = ".fleet-setup"                                           # in a native node's checkout: INBOX.<tag>/ the pieces of a checkout on their way in,
                                                                 # INBOX.files what the last one brought, INBOX.lock one at a time
SOCKET = "/var/run/docker.sock"                                  # in a worker's container: where its docker command looks for the Docker of the node
# exit codes of the lines below (what the scheduler tells a person when a start fails)
ALREADY, NO_DIRECTORY, NO_START, NOT_FINISHED, NO_PROGRAM, NO_TOOLS, NO_DOCKER, NO_ARCHIVE, NO_ENV_FILE = 75, 70, 71, 72, 73, 74, 76, 77, 78
NO_SOCKET, SESSIONS_LEFT, UNDER_WAY, OWN_GIT, NOT_WHOLE, NO_UNPACK = 79, 80, 81, 82, 83, 84
WHY = {NO_DIRECTORY: "a directory of the node (its runs directory, or the checkout) cannot be made or entered", NO_START: "docker could not start the container",
       NOT_FINISHED: "the run has no summary.json there: it is not finished", NO_PROGRAM: "there is no ./dfb in the node's checkout",
       NO_TOOLS: "the node lacks flock or setsid (util-linux)", NO_DOCKER: "the docker command of the node failed", NO_ARCHIVE: "packing the run failed",
       NO_ENV_FILE: "the node's env_file cannot be read there",
       NO_SOCKET: "the run asks for container isolation, and the node has no Docker socket to give its worker (`docker_socket` in the nodes file: false, "
                  "or no socket at that path)",
       SESSIONS_LEFT: "session containers of the run are still there, or could not be asked for",
       UNDER_WAY: "a run is under way there: its sessions would go on with other code than the run began with",
       OWN_GIT: "the directory there is a git checkout of its own (it has .git): it is brought up to date with git, there",
       NOT_WHOLE: "the archive did not arrive whole (its checksum there is not the one it was sent with)",
       NO_UNPACK: "the archive could not be unpacked into the directory there",
       124: "the command took longer than its time limit on the node", 127: "a command was not found on the node"}
from .. import docker as IMAGE                                   # where things are in the image (the mount points of dfb --docker)

REPO = IMAGE.REPO

_live, _lock = set(), threading.Lock()                           # the transports under way, so that a scheduler that stops leaves none behind


def _local(argv, limit):
    """A process of this machine with a time limit. -> (exit code or None, out, err); at the limit its whole process group
    is ended (an ssh, and what it started here)."""
    env = {k: v for k, v in os.environ.items() if k != "DFB_REEXEC"}      # this process's own note that it has changed its Python: a `dfb` on a "local" node starts afresh
    try:
        p = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace", start_new_session=True, env=env)
    except OSError as ex:
        return None, "", f"cannot start {argv[0]}: {ex.strerror or ex}"
    with _lock:
        _live.add(p)
    try:
        out, err = p.communicate(timeout=limit)
        return p.returncode, out, err
    except subprocess.TimeoutExpired:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except OSError:
            pass
        try:
            out, err = p.communicate(timeout=5)
        except subprocess.TimeoutExpired:                                # something that left the group still holds the pipe: its words are not waited for
            out, err = "", ""
        return None, out or "", ((err or "").rstrip() + f"\nno answer within {limit:g} s").strip()
    finally:
        with _lock:
            _live.discard(p)


def end_all():
    """End every transport of this process that is still under way."""
    with _lock:
        live = list(_live)
    for p in live:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except OSError:
            pass


def ask(node, script, limit=None):
    """Run a shell script on the node. -> Answer (see the top of this file). limit: seconds the script may take there
    (default: the node's `timeout`); the transport gets a little longer, so that the node's own answer "too long" arrives."""
    limit = float(limit or node["timeout"])
    # The script's own exit code comes back in a marked line of its own (an output need not end with a line break).
    inner = (f"s={shlex.quote(script)}; if command -v timeout >/dev/null 2>&1; then timeout -k 5 {max(1, round(limit))} bash -c \"$s\"; else bash -c \"$s\"; fi; "
             f"c=$?; echo; echo {MARK}$c")
    try:
        argv = ["bash", "-c", inner] if node["run"] == "local" else shlex.split(node["run"]) + ["bash -c " + shlex.quote(inner)]
    except ValueError as ex:
        return Answer(None, None, "", f"the node's `run` line is not a command line: {ex}")
    code, out, err = _local(argv, limit + min(30.0, max(2.0, limit / 4)))
    lines = out.split("\n")
    for k in range(len(lines) - 1, -1, -1):
        if lines[k].startswith(MARK) and lines[k][len(MARK):].strip().isdigit():
            there = int(lines[k][len(MARK):])
            return Answer(there == 0, there, "\n".join(lines[:k]), err)
    return Answer(None, code, out, err)


def fetch(node, src, dst, limit):
    """Copy one file of the node home. -> (True | False | None for no answer, what went wrong)."""
    if node["run"] == "local":
        try:
            shutil.copyfile(os.path.expanduser(src), dst)
            return True, ""
        except OSError as ex:
            return False, str(ex)
    argv = [w.replace("{src}", src).replace("{dst}", dst) for w in shlex.split(node["fetch"])]
    code, out, err = _local(argv, limit)
    if code is None:
        return None, tail(err)
    return (code == 0 and os.path.isfile(dst)), tail(err or out)


def tail(text, n=300):
    """The last words of an output, on one line (for a log)."""
    return " | ".join(x.strip() for x in (text or "").strip().splitlines()[-3:] if x.strip())[-n:]


def why(a):
    """What went wrong with an answer, in words."""
    if a.ok is None:
        return "no answer" + (f" ({tail(a.err)})" if tail(a.err) else "")
    return (WHY.get(a.code) or f"exit code {a.code}") + (f" ({tail(a.err or a.out)})" if tail(a.err or a.out) else "")


def marks(out):
    """The marked lines of an answer: `__dfb_NAME=value` -> {NAME: value}."""
    got = {}
    for line in out.splitlines():
        if line.startswith("__dfb_") and "=" in line:
            k, v = line[6:].split("=", 1)
            got[k] = v.strip()
    return got


# ------------------------------------------------------------------------------------------------ words of a shell line on a node
def q(x):
    return shlex.quote(str(x))


def path(p):
    """A path of the nodes file as a word of a shell line on the node: `~/` is the home of the account there."""
    p = str(p)
    if p == "~" or p.startswith("~/"):
        return '"$HOME"' + ("/" + q(p[2:]) if len(p) > 2 else "")
    return q(p)


def _docker(node, run=False):
    """The node's docker command, as words of a shell line. run: for a `docker run` line. Behind `sudo`, which clears the
    environment, the variables that are passed by name (`pass_env`) are kept (`--preserve-env=NAMES`, as dfbench/docker.py
    does on this machine): without it `-e NAME` gave the container nothing, and said nothing."""
    words = shlex.split(node["docker"])
    if run and node["pass_env"] and words and os.path.basename(words[0]) == "sudo" and not any(x.startswith("--preserve-env") or x == "-E" for x in words):
        words = words[:1] + ["--preserve-env=" + ",".join(node["pass_env"])] + words[1:]      # (first of sudo's own options: one of the others may take a word, `-u NAME`)
    return " ".join(q(w) for w in words)


def _source(node):
    """A native node's file of variables (keys of model providers): read by the shell there, never written on a command line."""
    return [f"set -a; . {path(node['env_file'])} || exit {NO_ENV_FILE}; set +a"] if node["env_file"] else []


def _assign(node, env=None):
    """The environment of a native command, as the words before it. RUNS: the benchmark's own idea of where runs are, there."""
    return " ".join([f"RUNS={path(node['runs'])}"] + [f"{k}={q(v)}" for k, v in dict(node["env"], **(env or {})).items()]) + " "


def _su(node):
    """What stands before a command that touches a run's files, where they belong to another account than the one that
    logs in (the node's `sudo`); nothing where they are its own."""
    return node["sudo"] + " " if node["sudo"] else ""


def _socket(node, worker=None):
    """The words that give a container of the benchmark's image the Docker of its node (a run with container isolation,
    and the question whether such a run could start): the node's socket at the place the docker command looks for it; the
    group the socket belongs to, of which the container's account is no member; and the docker command itself, which is
    plain `docker` in the image whatever it is called on the node. worker: the container's own name, said outright
    (DFB_EXAMINER_CONTAINER), so that the worker in it need not find out which container it is before it asks Docker
    for its own mounts. These words stand last on a line: what a node's `env` says of DFB_DOCKER is for its own account."""
    s = path(node["docker_socket"])
    return ["-v", f"{s}:{SOCKET}", "--group-add", f'"$(stat -c %g {s})"', "-e", "DFB_DOCKER=docker"] + (["-e", q(f"DFB_EXAMINER_CONTAINER={worker}")] if worker else [])


def docker_options(node, env=None, network=True, socket=False, worker=None):
    """The `docker run` options that give a container the node's runs directory, data and credentials (what
    dfbench/docker.py's mounts() gives a container on this machine, from the node's paths). socket: and the node's Docker
    (_socket; only where the nodes file names a socket), for the container `worker` of a run with container isolation.
    Every mount is a directory or file of the node under its full path (nodes.py refuses anything else for the runs
    directory and the data): a session's container can be given what the worker's container has, and nothing else."""
    out = (["--network", "host"] if network else []) + ["--user", q(node["user"]) if node["user"] else '"$(id -u):$(id -g)"', "-v", f"{path(node['runs'])}:{IMAGE.RUNS}",
           "-v", f"{IMAGE.LOCKS}:{IMAGE.LOCKS}"]                           # the node's own locks of its session cores (LOCKS_LINE makes the directory)
    more = {}

    def ro(src, dst):
        out.extend(["-v", f"{path(src)}:{dst}:ro"])

    if node["pdb_views"]:
        ro(node["pdb_views"], IMAGE.PDB_VIEWS)
    if isinstance(node["seqdb"], str):
        ro(node["seqdb"], IMAGE.SEQDB)
    for name, d in (node["seqdb"].items() if isinstance(node["seqdb"], dict) else []):
        ro(d, f"{IMAGE.SEQDB}/{name}")
    for name, d in node["references"].items():
        ro(d, f"{REPO}/datasets/{name}/references")
    if node["adc"]:
        ro(node["adc"], IMAGE.ADC)
        more["GOOGLE_APPLICATION_CREDENTIALS"] = IMAGE.ADC
    if node["codex_login"]:
        ro(os.path.dirname(node["codex_login"]), IMAGE.CODEX)
        more["CODEX_AUTH_FILE"] = IMAGE.CODEX + "/" + os.path.basename(node["codex_login"])
    if node["pyrosetta"]:
        ro(node["pyrosetta"], IMAGE.PYROSETTA)
    for m in node["mounts"]:
        host, rest = m.split(":", 1)
        out.extend(["-v", f"{path(host)}:{rest}"])
    for k, v in dict(more, **dict(node["env"], **(env or {}))).items():
        out.extend(["-e", q(f"{k}={v}")])
    for k in node["pass_env"]:                                           # by name: docker takes the value from the node's environment
        out.extend(["-e", q(k)])
    if node["env_file"]:
        out.extend(["--env-file", path(node["env_file"])])
    return out + [q(x) for x in node["docker_args"]] + (_socket(node, worker) if socket and node["docker_socket"] else [])


# The directory of the node's locks, made by the node's own account before a container mounts it (docker would make it
# as root's, closed to the container's account): every container and every run outside one then share the node's cores.
LOCKS_LINE = f"mkdir -p {IMAGE.LOCKS} 2>/dev/null; chmod 1777 {IMAGE.LOCKS} 2>/dev/null"


def _runs_line(node):
    """The runs directory of a docker node, made if it is not there. Where the containers run as another account than the
    one that logs in (`user`), a directory that is made here is handed to that account: left to the one that made it, no
    container could write a run into it, and every run would be refused there for a reason nobody had given. A directory
    that is there already is left as it is, whoever it belongs to."""
    r, su = path(node["runs"]), _su(node)
    if not node["user"]:
        return f"mkdir -p {r} || exit {NO_DIRECTORY}"
    return (f"[ -d {r} ] || {{ {{ mkdir -p {r} 2>/dev/null || {su}mkdir -p {r}; }} && {{ {su}chown {q(node['user'])} {r} 2>/dev/null; true; }}; }} "
            f"|| exit {NO_DIRECTORY}")


# ------------------------------------------------------------------------------------------------ the lines
def _carries_env():
    """Does `dfb run` take a run's own settings (`env` of a job file) on its command line? Then they travel there, and the
    run records them itself; a `dfb run` without that option is given them as its environment."""
    try:
        return "--env" in jobs.command(dict(jobs.make(agent="a", model="none"), env={"A": "1"}))
    except SystemExit:
        return False


def worker(node, spec, env=None, again=False):
    """Start the worker of one run on the node, detached, under the run's name. -> (the script, the line of it that is the
    start itself: what is recorded with the run). env: the run's own settings (what its job file gave it, and the endpoint
    chosen for it). again: an earlier worker of this run is gone; what it left running is ended first.
    The script ends with ALREADY when a worker of that run is alive there: a second start of one run is refused."""
    name, runs = spec["name"], path(node["runs"])
    if _carries_env():
        spec, env = dict(spec, env=dict(env or {})), None
    d = f"{runs}/{q(name)}"
    if node["mode"] == "native":
        # flock holds a lock for as long as the worker lives, and the kernel frees it however the worker ends: that is how
        # its end is seen. setsid: the worker must not end with the connection that started it.
        line = " ".join([q(w) for w in jobs.command(spec, "./dfb")] + ["-o", runs])
        script = [f"mkdir -p {d} || exit {NO_DIRECTORY}",
                  f"cd {path(node['checkout'])} || exit {NO_DIRECTORY}",
                  f"[ -x ./dfb ] || exit {NO_PROGRAM}",
                  f"command -v flock >/dev/null 2>&1 && command -v setsid >/dev/null 2>&1 || exit {NO_TOOLS}",
                  f"flock -n {d}/{LOCK} true || exit {ALREADY}"]
        if again:
            script.append(f"{_assign(node)}./dfb node-stop {q(name)} -o {runs} --leftovers >/dev/null 2>&1")
        script += _source(node)
        # The worker's session notes its own number (what `dfb node-stop` ends) and goes by the run's name in the process list.
        inner = f"echo $$ > {d}/{PID}; exec -a {q('dfb:' + name)} flock -n {d}/{LOCK} {line}"
        script.append(f"{_assign(node, env)}nohup setsid bash -c {q(inner)} >> {d}/{LOG} 2>&1 < /dev/null &")
        return "\n".join(script), f"cd {path(node['checkout'])} && {_assign(node, env)}{line}"
    dk = _docker(node)
    # A run with container isolation: its worker starts the sessions' containers through the node's Docker, and is given
    # the socket for that. No other worker is. A node whose file names no socket was never to get such a run (the placing
    # passes it over); asked all the same, it starts nothing.
    box = place.isolation(spec) == place.CONTAINER
    if box and not node["docker_socket"]:
        return f"exit {NO_SOCKET}", f"(not started: {WHY[NO_SOCKET]})"
    start = (f"{_docker(node, run=True)} run -d --name {q(name)} {' '.join(docker_options(node, env, socket=box, worker=name))} {q(node['image'])} "
             + " ".join(q(w) for w in jobs.command(spec, "dfb")[1:] + ["-o", "/runs"]))
    su = _su(node)
    # The runs directory is made here; a run's own directory is left to the container, which may run as another account.
    # The container of an earlier start that has ended holds the name, and what the worker printed: that is kept, then it
    # is removed (the name must be free for the new one). Where it cannot be kept (the run's directory belongs to the
    # containers' account, and the node has no `sudo`), the marked line `nolog` says so.
    script = [_runs_line(node), LOCKS_LINE,
              f"up=$({dk} ps --format '{{{{.Names}}}}') || exit {NO_DOCKER}",
              f"if echo \"$up\" | grep -qxF {q(name)}; then exit {ALREADY}; fi",
              f"if {dk} inspect {q(name)} >/dev/null 2>&1; then {dk} logs {q(name)} 2>&1 | {su}tee -a {d}/{EARLIER} >/dev/null || echo __dfb_nolog=1; "
              f"{dk} rm {q(name)} >/dev/null 2>&1; fi"]
    if box:                                                              # (mounted when it is not there, Docker would make a DIRECTORY of that name on the node, as root)
        script.append(f"[ -S {path(node['docker_socket'])} ] || exit {NO_SOCKET}")
    script += [f"{start} >/dev/null || exit {NO_START}",
               f"echo \"__dfb_image=$({dk} image inspect --format '{{{{.Id}}}}' {q(node['image'])} 2>/dev/null)\""]
    return "\n".join(script), start


# What the lines of this file call in a node's OWN shell, besides bash and the docker command: on a docker node these are
# programs of the machine, not of the image. A node without one of them takes a run, makes it, and cannot pack it.
TOOLS = ("mkdir", "chmod", "rm", "mv", "cat", "tee", "grep", "cut", "wc", "id", "find", "tar", "sha256sum")
NATIVE_TOOLS = ("flock", "setsid", "nohup", "tail")                    # and what a worker outside a container is started and watched with


def _tools(node):
    """The line of `dfb fleet check` that names, in the marked line `shell_lacks`, what the node's own shell lacks of
    TOOLS: a program that is not there; a `tar` or a `find` that does not take what pack() gives it (a list of names that
    end with NUL, --no-recursion; -print0, -mmin, -mindepth: GNU's do); neither `pigz` nor `gzip`."""
    names = TOOLS + (NATIVE_TOOLS if node["mode"] == "native" else ())
    return ("lacks=; for p in " + " ".join(names) + "; do command -v $p >/dev/null 2>&1 || lacks=\"$lacks $p\"; done; "
            "command -v pigz >/dev/null 2>&1 || command -v gzip >/dev/null 2>&1 || lacks=\"$lacks gzip\"; "
            "if command -v tar >/dev/null 2>&1 && ! tar --null --no-recursion -T /dev/null -cf /dev/null >/dev/null 2>&1; then lacks=\"$lacks GNU-tar\"; fi; "
            "if command -v find >/dev/null 2>&1 && ! find /dev/null -mindepth 0 -maxdepth 0 -mmin +0 -print0 >/dev/null 2>&1; then lacks=\"$lacks GNU-find\"; fi; "
            "echo \"__dfb_shell_lacks=$lacks\"")


def _accounts(node):
    """The line of `dfb fleet check` that says, in the marked line `two_accounts`, whether the containers of a docker node
    run as another account than the one that logs in. `user` may name either, by its number or by its name: the node is
    asked. A run of such a node is packed through `sudo` (docs/scaling.md, "Two accounts"). Root, which reads what every
    account keeps for itself, packs it without: a node that root logs in to counts as one of one account. Counted as
    one of two, it was said to take no run."""
    first = q(str(node["user"]).split(":")[0])
    return (f"if [ \"$(id -u)\" = 0 ] || [ \"$(id -u)\" = {first} ] || [ \"$(id -un 2>/dev/null)\" = {first} ]; then echo __dfb_two_accounts=0; "
            "else echo __dfb_two_accounts=1; fi")


def status(node, names=(), everything=False, can=None, check=False):
    """Ask the node about itself and about runs: one call of `dfb node-status` there (nodeside.py). On a docker node that is
    a container of the image; two of them, one with the node's Docker socket and one without, when the question is about
    kinds of run with and without container isolation at once (read_status puts the two answers together).
    check (`dfb fleet check`): also which programs the node's own shell lacks (_tools), and on a docker node with `user`
    whether that is another account than the one that logs in (_accounts)."""
    args = ["node-status", "--json", "--node"] + (["--all"] if everything else []) + (["--check"] if check else []) + (["--can", json.dumps(can)] if can else [])
    tools = [_tools(node)] if check else []
    if check and node["mode"] == "docker" and node["user"]:
        tools.append(_accounts(node))
    if node["mode"] == "native":
        return "\n".join([*tools, f"cd {path(node['checkout'])} || exit {NO_DIRECTORY}", f"[ -x ./dfb ] || exit {NO_PROGRAM}", *_source(node),
                          f"{_assign(node)}./dfb {' '.join(q(a) for a in args)} -o {path(node['runs'])} {' '.join(q(n) for n in names)}"])
    dk = _docker(node)
    # Which containers are up says whether a worker lives (its container has the run's name); everything about a run's
    # progress is read from the run's files by node-status, in a container of the same image with the same mounts and user.
    lines = [f"up=$({dk} ps --format '{{{{.Names}}}}') || exit {NO_DOCKER}",
             f"all=$({dk} ps -a --format '{{{{.Names}}}}') || exit {NO_DOCKER}",
             "echo __dfb_up= $up", "echo __dfb_all= $all",
             f"echo \"__dfb_image=$({dk} image inspect --format '{{{{.Id}}}}' {q(node['image'])} 2>/dev/null)\"",
             _runs_line(node), LOCKS_LINE, *tools]

    def asked(words, more=""):
        return f"{_docker(node, run=True)} run --rm {' '.join(docker_options(node, None, network=False))}{more} {q(node['image'])} {' '.join(q(a) for a in words)} -o /runs"

    # Whether a run with container isolation could start is asked as its worker would find it: with the node's Docker
    # socket. Only that question is given the socket (`dfb fleet check`, and what a waiting run of that kind lacks), and
    # only where the socket is there: the answer then says that it is not. What a run in the sandbox lacks is asked in a
    # container of its own, without the socket: that question starts the agent programs of the image (`--version`), and
    # beside the node's Docker nothing runs but the benchmark's own code. Each container answers with one line (read_status).
    plain, boxed = [k for k in can or () if place.CONTAINER not in k[4:]], [k for k in can or () if place.CONTAINER in k[4:]]
    if not (node["docker_socket"] and (check or boxed)):
        lines.append(asked(args) + " " + " ".join(q(n) for n in names))
        return "\n".join(lines)
    s = path(node["docker_socket"])
    lines.append(f"if [ -S {s} ]; then echo __dfb_socket=1; set -- {' '.join(_socket(node))}; else echo __dfb_socket=0; set --; fi")
    if plain:
        lines.append(asked(["node-status", "--json", "--node", "--can", json.dumps(plain)]) + " || exit $?")
        args = args[:args.index("--can")] + (["--can", json.dumps(boxed)] if boxed else [])
    lines.append(asked(args, ' "$@"') + " " + " ".join(q(n) for n in names))
    return "\n".join(lines)


def read_status(node, a):
    """What a node said of itself and of runs -> {"node": {...}, "runs": {name: {...}}}, or None when it gave no usable answer."""
    if a.ok is not True:
        return None
    said = [x for x in a.out.splitlines() if x.startswith("{")]
    try:
        facts = json.loads(said[-1])
    except (IndexError, ValueError):
        return None
    if not isinstance(facts, dict) or not isinstance(facts.get("node"), dict) or not isinstance(facts.get("runs"), dict):
        return None
    for x in said[:-1]:                                                  # a question that was asked in two containers (status): what the first one said of its kinds of run
        try:
            first = json.loads(x)["node"]["can"]
        except (ValueError, KeyError, TypeError):
            continue
        if isinstance(first, list):
            facts["node"]["can"] = first + list(facts["node"].get("can") or [])
    m = marks(a.out)
    if "shell_lacks" in m:                                               # asked by `dfb fleet check` (_tools): the programs the node's own shell lacks
        facts["node"]["shell_lacks"] = m["shell_lacks"].split()
    if "two_accounts" in m:                                              # (_accounts): do its containers run as another account than the one that logs in?
        facts["node"]["two_accounts"] = m["two_accounts"] == "1"
    if node["mode"] == "docker":
        up, every = set(m.get("up", "").split()), set(m.get("all", "").split())
        for name, r in facts["runs"].items():
            r["alive"] = bool(r.get("alive")) or name in up
            r["container"] = name in every
        for name in up:                                                  # a worker that has not written its first file yet
            facts["runs"].setdefault(name, dict(exists=False, summary=False, alive=True, container=True))
        facts["node"]["image_id"] = m.get("image") or None
        if "socket" in m:                                                # asked with the node's Docker socket (status): was it there?
            facts["node"]["docker_socket"] = m["socket"] == "1"
    return facts


def stop(node, name, spec=None):
    """End the worker of a run on the node, and its sessions. Ends well only when no worker of that run is alive afterwards.
    spec: the run's description. With container isolation the sessions are containers of their own, which do not end with
    the worker that started them: they are removed by the label their examiner gave them (`dfb node-stop` does that on a
    native node; on a docker node it is asked in a container of the image that has the node's Docker, as the worker
    had), and the line ends well only when that was done too."""
    if node["mode"] == "native":
        return "\n".join([f"cd {path(node['checkout'])} || exit {NO_DIRECTORY}", f"{_assign(node)}./dfb node-stop {q(name)} -o {path(node['runs'])}"])
    dk = _docker(node)
    lines = [f"{dk} kill {q(name)} >/dev/null 2>&1", f"up=$({dk} ps --format '{{{{.Names}}}}') || exit {NO_DOCKER}",
             f"if echo \"$up\" | grep -qxF {q(name)}; then exit 1; fi"]
    if spec and place.isolation(spec) == place.CONTAINER and node["docker_socket"]:
        # The label is made of the run's name and of where its directory is on the node, as the worker saw it through its
        # own mounts (run.run_label): the code that made it is asked, with the same mounts, instead of making it a second time here.
        lines += [f"[ -S {path(node['docker_socket'])} ] || exit {NO_SOCKET}", LOCKS_LINE,
                  f"{_docker(node, run=True)} run --rm {' '.join(docker_options(node, None, network=False, socket=True))} {q(node['image'])} node-stop {q(name)} -o /runs "
                  f"--leftovers || exit {SESSIONS_LEFT}"]
    return "\n".join(lines)


def last_words(node, name, lines=30):
    """What the worker of a run printed last (to say why it is gone)."""
    if node["mode"] == "native":
        return f"tail -n {lines} {path(node['runs'])}/{q(name)}/{LOG} 2>/dev/null"
    return f"{_docker(node)} logs --tail {lines} {q(name)} 2>&1"


def pack(node, name, full=False):
    """Pack a finished run on its node. The answer's marked lines: sha256, bytes, path (of the archive there); nolog when what
    the worker printed could not be written into the run's directory (the archive is then without worker.log).
    light (the default): everything but the sessions' working directories and the temporary files of the agent programs;
    of a working directory only its final model.pdb. Traces, every version of the models, the scored models, the gateways'
    logs and the agent programs' own records stay. full: all of it. Only files, directories and links are packed (a named
    pipe a session left would stop the archive), and what a session closed to its own account is opened for reading first."""
    n, su, out = q(name), _su(node), f"{OUTBOX}/{q(name)}.{'full' if full else 'light'}.tgz"
    kept, own = "\\( -type f -o -type d -o -type l \\) -print0", f"-name {q('.fleet.*')} -o -name run.lock"       # own: what only the node needs
    if full:
        listing = f"{su}find {n} \\( {own} \\) -prune -o {kept}"
    else:
        work = f"-path {q(name + '/sessions/*')} ! -path {q(name + '/sessions/*/*')} -type d ! -name '*.private*' ! -name '*.trace*'"
        temp = f"-path {q(name + '/sessions/*.private*/tmp')} ! -path {q(name + '/sessions/*/*/*')}"
        listing = (f"{{ {su}find {n} \\( {own} -o \\( {work} \\) -o \\( {temp} \\) \\) -prune -o {kept}; "
                   f"{su}find {n}/sessions -mindepth 2 -maxdepth 2 -type f -name model.pdb ! -path '*.private*' ! -path '*.trace*' -print0 2>/dev/null; }}")
    script = [f"cd {path(node['runs'])} || exit {NO_DIRECTORY}",
              # (asked once more as the account that may read the run: to another one, a run directory that is closed to it looks like a run without its summary)
              f"[ -f {n}/summary.json ]{' || ' + su + 'test -f ' + n + '/summary.json' if su else ''} || exit {NOT_FINISHED}",
              # The archives' directory is this account's own, also where the runs directory belongs to the account of the
              # containers (`user`): there it is made with `sudo` and handed to this account.
              f"{{ [ -d {OUTBOX} ] && [ -w {OUTBOX} ]; }} || {{ mkdir -p {OUTBOX} 2>/dev/null && [ -w {OUTBOX} ]; }} "
              f"|| {{ {su}mkdir -p {OUTBOX} && {su}chown \"$(id -u):$(id -g)\" {OUTBOX}; }} || exit {NO_DIRECTORY}",
              f"find {OUTBOX} -name '*.part.*' -mmin +1440 -delete 2>/dev/null",       # what packers that were cut short left
              # What a session closed to its own account (a file or a directory that nobody may read, in its home or in its
              # working directory) is opened for reading. Tar could not read one such file, and the archive of the whole run
              # failed every time it was tried: the run stayed on its node, finished, and counted as failed. (Files of another
              # account, on a node without `sudo`, stay as they are: tar then names what it could not read.)
              f"{su}chmod -R u+rX -- {n} 2>/dev/null"]
    if node["mode"] == "docker":                                         # what the worker printed is in docker's keeping until the container is removed
        dk = _docker(node)
        # What earlier containers of the run printed is read as the account that may read it, where this one may not (a run
        # directory that is closed to it: read plainly, their words were missing from worker.log without a word). And
        # where worker.log cannot be written into the run's directory at all (no `sudo` on the node), the marked line
        # `nolog` says that the archive is made without it.
        earlier = f"cat {n}/{EARLIER} 2>/dev/null" + (f" || {su}cat {n}/{EARLIER} 2>/dev/null" if su else "")
        script.append(f"if {dk} inspect {n} >/dev/null 2>&1; then {{ {earlier}; {dk} logs {n} 2>&1; }} | {su}tee {n}/{LOG} >/dev/null || echo __dfb_nolog=1; fi")
    # A packer that fails, or is ended at its time limit, leaves no part of an archive on the node (every try left another
    # one, until a later pack found them a day old). `timeout` ends the script with a signal to the shell and then to its
    # whole group, and five seconds later kills what is left. The shell removes the part in the trap of the signal itself,
    # after it has told itself to pass over the second signal (the `rm` it starts then passes it over too: with the EXIT
    # trap alone the `rm` was started between the two signals, and one cut in six left its part behind). And the pipeline
    # is waited for with `wait`, which a signal ends at once. A shell that waits for a pipeline in the foreground runs no
    # trap until the pipeline has ended, and where `sudo` stands before the tar (a node of two accounts) a signal of the
    # account that logs in need not reach what runs behind it: a tar that no signal reached and that wrote nothing for
    # five seconds (a disk that does not answer) outlived the shell, which was killed with its trap not run, and the part
    # stayed. Such a tar ends when it next writes: nothing reads what it writes any more.
    # What a packer of this run left that was ended in a way no trap sees goes first.
    script += [f"part={out}.part.$$",
               "trap 'rm -f \"$part\"' EXIT",
               "trap 'trap \"\" TERM HUP INT; rm -f \"$part\"; exit 143' TERM HUP INT",
               f"for old in {out}.part.*; do [ -e \"$old\" ] && ! kill -0 \"${{old##*.}}\" 2>/dev/null && rm -f \"$old\"; done",
               "set -o pipefail",
               f"if command -v pigz >/dev/null 2>&1; then z='pigz -p {node['pack_threads']}'; else z=gzip; fi",
               f"{{ {listing} | {su}tar --null --no-recursion -T - -cf - | $z > \"$part\"; }} & wait $! || exit {NO_ARCHIVE}",
               f"mv \"$part\" {out} || exit {NO_ARCHIVE}",
               f"echo \"__dfb_sha256=$(sha256sum {out} | cut -c1-64)\"",
               f"echo \"__dfb_bytes=$(wc -c < {out})\"",
               f"echo \"__dfb_path=$PWD/{out}\""]
    return "\n".join(script)


def remove(node, name, archives_only=False):
    """Remove a run from its node (only ever asked for after the run is home and verified), or only its archives there."""
    n, su = q(name), _su(node)
    lines = [f"cd {path(node['runs'])} || exit {NO_DIRECTORY}", f"rm -f -- {OUTBOX}/{n}.light.tgz {OUTBOX}/{n}.full.tgz"]
    if not archives_only:
        # A session may leave a directory that nobody may write. Whether the run is gone is what this line answers, on a
        # docker node too: files of the containers' account that this account could not remove are still there, whatever
        # became of the container.
        lines.append(f"{su}chmod -R u+rwX -- {n} 2>/dev/null; {su}rm -rf -- {n}; gone=$?")
        if node["mode"] == "docker":
            lines.append(f"{_docker(node)} rm {n} >/dev/null 2>&1")
        lines.append("exit $gone")
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------------ a checkout brought to a native node (setup.py)
def _inbox(tag):
    return q(f"{INBOX}.{tag}")


def unpack_begin(node, tag, force=False):
    """The first line of bringing a checkout to a native node: its directory is made, and in it a place for the pieces of
    the archive. A program the node lacks is named in the marked line `lacks`. Without `force` nothing is begun
      - where the directory is a git checkout of its own (OWN_GIT): written over, git and this command would each have
        another idea of which code is there;
      - where a run is under way in the node's runs directory (UNDER_WAY; the marked line `busy` names it): the sessions
        it has yet to start would be started by other code than the run began with. A run under way holds a lock on a
        file of its directory; the kernel's list of locks is read, and no lock is taken (to try a lock is to hold it for
        a moment, in which a worker that starts would be refused)."""
    d, runs = path(node["checkout"]), path(node["runs"])
    lines = [f"mkdir -p {d} && cd {d} && [ -w . ] || exit {NO_DIRECTORY}",
             f"for x in base64 tar gzip sha256sum flock comm sort awk; do command -v $x >/dev/null 2>&1 || {{ echo __dfb_lacks=$x; exit {NO_TOOLS}; }}; done"]
    if not force:
        lines += [f"[ ! -e .git ] || exit {OWN_GIT}",
                  "busy=",
                  f"for f in {runs}/*/{LOCK} {runs}/*/run.lock; do",
                  "  i=$(stat -c %i \"$f\" 2>/dev/null) || continue",
                  "  awk -v i=\"$i\" '$2 == \"FLOCK\" { n = split($6, a, \":\"); if (a[n] == i) hit = 1 } END { exit !hit }' /proc/locks 2>/dev/null "
                  "&& busy=\"$busy $(basename \"$(dirname \"$f\")\")\"",
                  "done",
                  f"[ -z \"$busy\" ] || {{ echo __dfb_busy=$busy; exit {UNDER_WAY}; }}"]
    lines += [f"find . -maxdepth 1 -type d -name {q(INBOX + '.*')} -mmin +1440 -exec rm -rf {{}} + 2>/dev/null",      # what an attempt that was cut short left
              f"mkdir -p {_inbox(tag)} || exit {NO_DIRECTORY}"]
    return "\n".join(lines)


def unpack_piece(node, tag, k, text):
    """One piece of the archive, as base64 text (letters, digits, `+`, `/`, `=`: no quoting is needed, and none adds to
    its length), into a file of its own there: a piece that is sent a second time, because the answer to the first was
    lost, takes the place of the first."""
    return f"cd {path(node['checkout'])}/{_inbox(tag)} || exit {NO_DIRECTORY}\nprintf %s {text} > {k:05d}"


def unpack_drop(node, tag):
    """Remove the pieces of an attempt that is given up."""
    return f"cd {path(node['checkout'])} && rm -rf {_inbox(tag)}"


def ready(node):
    """`./dfb setup --yes` in the node's checkout, with the node's environment: what it prints stands between the marked
    lines `setup_begins` and `setup` (its exit code)."""
    return "\n".join([f"cd {path(node['checkout'])} || exit {NO_DIRECTORY}", f"[ -x ./dfb ] || exit {NO_PROGRAM}", "echo __dfb_setup_begins=",
                      f"{_assign(node)}./dfb setup --yes 2>&1 9>&-; c=$?; echo; echo __dfb_setup=$c"])


def unpack_end(node, tag, sha, pieces):
    """The last line of bringing a checkout: the pieces are put together and compared with the checksum the archive was
    sent with (NOT_WHOLE: nothing is unpacked); the archive is unpacked over what the directory holds; then ready().
    A file that the last archive brought and this one does not hold is removed first (the code no longer has it: a module,
    an agent's description); INBOX.files is the list of what an archive brought. Nothing else is ever removed: what the
    node has of its own (machine.json, the reference structures, the scorer built there, runs) is in no archive, and so
    in no such list. One at a time in a directory (a lock): several nodes may name the same one, on a file system they
    all mount. The marked line `files`: how many files the archive brought."""
    d, t, files = path(node["checkout"]), _inbox(tag), q(INBOX + ".files")
    lines = [f"cd {d} || exit {NO_DIRECTORY}",
             f"exec 9>> {q(INBOX + '.lock')} && flock 9 || exit {NO_TOOLS}",
             f"{{ [ \"$(ls {t} | grep -c '^[0-9]*$')\" = {int(pieces)} ] && cat {t}/[0-9]* | base64 -d > {t}/archive.tgz 2>/dev/null "
             f"&& [ \"$(sha256sum < {t}/archive.tgz | cut -c1-64)\" = {q(sha)} ]; }} || {{ rm -rf {t}; exit {NOT_WHOLE}; }}",
             f"tar -tzf {t}/archive.tgz | grep -v '/$' | LC_ALL=C sort > {t}/files || {{ rm -rf {t}; exit {NOT_WHOLE}; }}",
             f"if [ -f {files} ]; then LC_ALL=C comm -23 <(LC_ALL=C sort {files}) {t}/files | while IFS= read -r f; do",
             "  case \"$f\" in \"\"|/*|*..*) continue;; esac",                      # (the list is this command's own; a line that leads out of the directory is not followed)
             "  rm -f -- \"./$f\"; rmdir -p -- \"$(dirname \"./$f\")\" 2>/dev/null",
             "done; fi",
             f"tar -xzf {t}/archive.tgz --no-same-owner || {{ rm -rf {t}; exit {NO_UNPACK}; }}",
             f"mv {t}/files {files}; rm -rf {t}",
             f"echo \"__dfb_files=$(wc -l < {files})\""]
    return "\n".join(lines + ready(node).split("\n")[1:])
