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
"""The benchmark inside its image.    dfb --docker COMMAND ...    (docker/README.md says how the image is built)

`dfb --docker run -a claude-code -m vertex/claude-fable-5-2` is `dfb run ...` in a container of the benchmark's image:
the examiner's side, the environment of the sessions and the agent programs are those of the image, the same on every
machine. What is not in the image is mounted from this machine, found from its settings (config.py; `dfb doctor`):

    <RUNS>, or the directory -o names -> /runs                      where runs are written
    <PDB_VIEWS>                       -> /data/pdb_views            read-only
    each sequence database            -> /data/seqdb/<name>         read-only
    datasets/<name>/references        -> the same place in the image, read-only (examiner side; no session can read them)
    the credentials of the providers  -> /creds/...                 read-only; a session cannot read /creds
    PyRosetta, if there               -> /opt/dfb/evaluators/pyrosetta   only for `--evaluator rosetta`
    the locks of the session cores    -> /tmp/dfb_locks             (DFB_LOCKS, else /tmp/dfb_locks, of this machine: containers,
                                                                    and runs outside one, then share the machine's cores)
    what the command names            -> under its own path         a job file, a description of your own, run directories to
                                                                    read: read-only; where it writes (--out, --state): writable

The arguments of the command are passed as they are. A path the command names is in the container under the same path,
and the container starts in a directory of the same name as the one the command is given in, so that relative paths
hold too. One option is taken out: `-o DIR`. Where runs are written is /runs in every container, because a session sees
the path of its workspace, and that path should not differ from machine to machine.

Keys of providers are passed by name (`-e NAME`): their values never stand on a command line. The settings of this
machine's machine file that are not paths (how many cores sessions may take, from which core on, the gap between
session starts, the file limit, the turn limit, how sessions are isolated, the memory of a session's container) are
passed by value. The three settings that name a file and directories of this machine (DFB_PROVIDERS, DFB_AGENTS_PATH,
DFB_AGENT_PROGRAMS) are passed by name like the others; one that names a relative path is passed by value instead,
with the path made whole: what it names is mounted under its full path, and a relative path would be looked for from
the directory the container starts in. Inside the container every session is isolated by the benchmark's own sandbox
exactly as outside one; `--network host` only lets the gateways of the sessions, which run in the container, reach the
model providers. No further privileges are needed.

CONTAINER ISOLATION. A command that starts every session in a container of its own (docs/isolation.md) needs more:
`run` or `doctor` with `--isolation container`, or with a job file whose runs say so, or with neither where this
machine's setting ISOLATION is `container`. The examiner in the benchmark's container then asks this machine's
Docker for the sessions' containers. For that, and only then, it is given
    the Docker socket of this machine      /var/run/docker.sock, or the socket file DOCKER_HOST names (unix://PATH)
    the group the socket belongs to        --group-add: the container's account is no member of it
    DFB_DOCKER=docker                      the docker command inside is plain `docker`, whatever it is called here: the client
                                           the benchmark's image holds for this (docker/README.md); a session's image never does
The sessions' containers are containers of this machine beside the examiner's, not inside it; their directories are
named to Docker through the examiner's own mounts (container.host_path), which is why everything above is mounted from
a full path of this machine. None of them is ever given the socket.

What holding that socket means. Whoever can talk to the Docker daemon can ask it for a container with any directory of
the machine in it and with any privilege: that is an administrator of the machine. With the socket the benchmark's
container is no longer a place that keeps the examiner's side away from the machine; everything that runs there (the
benchmark's code, the gateways, an agent description of your own) has that power. A session gains nothing by it: it is
in a container of its own, without the socket, behind the kernel sandbox, and reaches the examiner's side through its
gateway alone. Use it where the account that starts the benchmark may be that administrator; the other place for the
examiner is the machine itself (`dfb run --isolation container` without --docker; `dfb setup` says what that needs),
where the same account calls Docker directly, with the same power. Without container isolation no socket is mounted.

ONE WAY FOR ONE COMMAND. A job file may hold runs of both ways (`isolation` of a table, a list among them). Such a
command is refused here, with the reason: the sessions of its sandbox runs would run inside the benchmark's container,
the one that holds the socket, as an account of the socket's group, with nothing but the sandbox's rule against unix
sockets between a session and the machine's Docker. Two commands instead, each with a job file whose runs are isolated
one way: then the socket is never in a container in which a session runs. The file is read here as it stands; `--only`,
which chooses among its runs by their names, does not change what is refused.

Settings: DFB_IMAGE (default: dream-folding-bench:<version>), and the docker command of this machine (DFB_DOCKER, in the
environment or the machine file, e.g. "sudo -n docker": config.DOCKER, the command the sessions' containers are asked
for with too). Only python3 is needed on this machine: nothing here loads the scorer or a part of the benchmark that
needs more.
"""
import json
import os
import shlex
import stat
import sys

from . import __version__
from . import config as C
from . import cores
from . import datasets
from . import providers

REPO = "/opt/dream-folding-bench"                   # where the benchmark is in the image
RUNS, PDB_VIEWS, SEQDB = "/runs", "/data/pdb_views", "/data/seqdb"       # where a container expects what is mounted (docker/machine.docker.json)
ADC, CODEX, PYROSETTA = "/creds/adc.json", "/creds/codex", "/opt/dfb/evaluators/pyrosetta"
LOCKS = cores.MACHINE                               # the locks of the machine's session cores
SOCKET = "/var/run/docker.sock"                     # where a docker command looks for its daemon: on this machine by default, and in the container
# The settings of this machine that are not places: also from its machine file. (Every setting config.py reads is one of
# these, a place the image has of its own, or the docker command and the session image: tests/test_docker.py holds the
# three lists to the code, so that a new setting is not dropped in silence on its way into the container.)
SETTINGS = ("SESSION_CORES", "SESSION_CORES_FROM", "START_GAP", "FILE_LIMIT", "TURNS", "ISOLATION", "SESSION_MEMORY_GB")
PASS = ("GOOGLE_CLOUD_PROJECT", "ANTHROPIC_VERTEX_PROJECT_ID", "GOOGLE_CLOUD_LOCATION", "CLOUD_ML_REGION", "GATEWAY_GOOGLE_TIER", "GATEWAY_FALLBACK_MODELS",
        "GATEWAY_WHOLE_ANSWERS") + SETTINGS + ("DFB_PROVIDERS", "DFB_AGENTS_PATH", "DFB_AGENT_PROGRAMS")
# (the last three name a file and directories of this machine: mounts() mounts them, and makes a relative path among them whole)
RUNS_OPTION = ("-o", "--runs-dir")                  # the one option that is taken out of the command (see above)
STARTS_SESSIONS = ("run", "doctor")                 # the commands that start sessions, or a session's container as a probe
WRITES = ("--out", "--state")                       # options that name what the command writes
AGENT = ("-a", "--agent")                           # the spellings `dfb run` and `dfb doctor` have for the agent (cli_run.py, doctor.py)


def image():
    return os.environ.get("DFB_IMAGE") or f"dream-folding-bench:{__version__}"


def docker():
    """The docker command of this machine: config.DOCKER, which is DFB_DOCKER of the environment, else of the machine file,
    else `docker`. It is the one command for everything that asks Docker (container.py reads the same setting): read
    from the environment alone here, a machine whose file names `sudo -n docker` started the benchmark's container
    with a command that it may not use. Behind `sudo`, which clears the environment, the variables that are passed by
    name are kept (`--preserve-env=NAMES`), so that a key still never stands on a command line."""
    cmd = list(C.DOCKER) or ["docker"]
    names = passed()
    if cmd and os.path.basename(cmd[0]) == "sudo" and names and not any(x.startswith("--preserve-env") or x == "-E" for x in cmd):
        # The first of sudo's own options. It was put before the first word without a dash, which was taken for the program:
        # after an option of sudo that takes a word (`sudo -u NAME docker`) that word is the option's, and sudo read
        # `--preserve-env=...` as the name of the account.
        cmd = cmd[:1] + ["--preserve-env=" + ",".join(names)] + cmd[1:]
    return cmd


def _same(path, mode="ro"):
    """A file or directory of this machine, in the container under its own path."""
    p = os.path.abspath(path)
    return ["-v", f"{p}:{p}:{mode}"]


def mounts(runs_dir=None):
    """-> the `docker run` options that give a container this machine's data, credentials, runs directory and settings."""
    out = []

    def ro(src, dst):
        if src and os.path.exists(src):
            out.extend(["-v", f"{os.path.realpath(src)}:{dst}:ro"])
            return True
        return False

    runs = os.path.abspath(runs_dir or C.RUNS)
    os.makedirs(runs, exist_ok=True)
    out += ["-v", f"{runs}:{RUNS}"]
    ro(C.PDB_VIEWS, PDB_VIEWS)
    seen = set()
    for name in datasets.names():
        for d in datasets.info(name)["seqdb"]:
            if d["name"] not in seen:
                seen.add(d["name"])
                ro(C.seqdb(d["key"], d["name"]), f"{SEQDB}/{d['name']}")
        ro(os.path.join(datasets.directory(name), "references"), f"{REPO}/datasets/{name}/references")
    adc = os.path.expanduser(os.environ.get("GOOGLE_APPLICATION_CREDENTIALS") or "~/.config/gcloud/application_default_credentials.json")
    if ro(adc, ADC):
        out += ["-e", f"GOOGLE_APPLICATION_CREDENTIALS={ADC}"]
    login = os.path.expanduser(os.environ.get("CODEX_AUTH_FILE") or "~/.codex/auth.json")
    if os.path.isfile(login) and ro(os.path.dirname(login), CODEX):
        out += ["-e", f"CODEX_AUTH_FILE={CODEX}/{os.path.basename(login)}"]
    rosetta = C._ROSETTA
    if os.path.isdir(os.path.join(rosetta, "pyrosetta")):
        ro(os.path.join(rosetta, "pyrosetta"), f"{PYROSETTA}/pyrosetta")
        ro(os.path.join(rosetta, "rosetta"), f"{PYROSETTA}/rosetta")
    # The locks of the session cores: the machine's own place, so that this container, other containers and runs outside
    # one never give one core to two sessions (a container has a /tmp of its own).
    locks = os.environ.get("DFB_LOCKS") or cores.MACHINE
    try:
        if not os.path.isdir(locks):
            os.makedirs(locks, exist_ok=True)
            os.chmod(locks, 0o1777)
        out += ["-v", f"{os.path.realpath(locks)}:{LOCKS}"]
    except OSError:
        pass                                                             # (then the locks in the runs directory hold among the containers that share it)
    # Files and directories that settings name: under their own paths. A setting that names one by a relative path is told
    # to the container with the path made whole (`whole`): told as it stood, it named nothing there, where the command
    # starts in another directory, so a description of one's own was not found and a file of providers not read, although
    # both were mounted.
    whole = {}
    more = os.environ.get("DFB_PROVIDERS")
    if more:
        if os.path.isfile(more):
            out += _same(more)
        if os.path.abspath(more) != more:
            whole["DFB_PROVIDERS"] = os.path.abspath(more)
    for name in ("DFB_AGENTS_PATH", "DFB_AGENT_PROGRAMS"):
        given = [d for d in (os.environ.get(name) or "").split(os.pathsep) if d]
        dirs = [os.path.abspath(d) for d in given]
        for d in dirs:
            if os.path.isdir(d):
                out += _same(d)
        if dirs != given:
            whole[name] = os.pathsep.join(dirs)
    # Settings. From the environment by name (docker takes the value from this process: a key never stands on a command
    # line), but for a place that had to be made whole; from the machine file, which the container cannot see, by value.
    for k in passed():
        out += ["-e", f"{k}={whole[k]}" if k in whole else k]
    for k in SETTINGS:
        if not os.environ.get(k) and C.MACHINE.get(k) not in (None, ""):
            out += ["-e", f"{k}={C.MACHINE[k]}"]
    if C.MACHINE.get("providers"):                                       # providers of your own that the machine file holds (no secret is in them)
        out += ["-e", "DFB_PROVIDERS_JSON=" + json.dumps(C.MACHINE["providers"])]
    hold = os.environ.get("SESSION_HOLD_FILE")                           # the file whose presence holds back session starts: it may appear later,
    if hold:                                                             # so its directory must be the container's too, and the runs directory is
        rel = os.path.relpath(os.path.realpath(hold), os.path.realpath(runs))
        if rel.startswith(os.pardir + os.sep) or rel == os.pardir or os.path.isabs(rel):
            raise SystemExit(f"SESSION_HOLD_FILE ({hold}) must be a file in the runs directory ({runs}) for a run in a container: no other directory "
                             f"of this machine is the container's too")
        out += ["-e", f"SESSION_HOLD_FILE=/runs/{rel}"]
    return out


def passed():
    """The names of the variables of this process that go into the container: settings of a run and the providers' keys."""
    keys = sorted({p["key_env"] for p in providers.load().values() if p.get("key_env")})
    return [k for k in list(PASS) + keys if os.environ.get(k)]


def _attached(x):
    """The value a short option carries in its own word, as the command in the container reads it: -cFILE and -c=FILE name
    FILE. One `=` is taken off and no more, as argparse does: -c==FILE names the file `=FILE`. (With every `=` taken
    off, this side read, mounted and judged FILE, and the command inside read another file.)"""
    return x[3:] if x[2:3] == "=" else x[2:]


def _job_file_ways(path, default):
    """The ways the runs of a job file are isolated: of each table its `isolation` (a word, or a list of words: one run for
    each), else that of [defaults], else the machine's setting. -> the set of those words. A file that cannot be read
    says nothing here (an empty set): the command itself reports it."""
    try:
        import tomllib
        with open(path, "rb") as f:
            doc = tomllib.load(f)
    except (ImportError, OSError, ValueError):
        return set()
    base = doc.get("defaults") if isinstance(doc.get("defaults"), dict) else {}
    out = set()
    for table in doc.get("runs") if isinstance(doc.get("runs"), list) else []:
        said = table.get("isolation", base.get("isolation")) if isinstance(table, dict) else None
        out |= {str(x) for x in (said if isinstance(said, list) else [said or default])}
    return out


def _job_file_asks(path, default):
    """Does a run of this job file ask for container isolation?"""
    return "container" in _job_file_ways(path, default)


def ways(argv):
    """How the sessions that a command starts are isolated: -> the set of the ways its runs ask for (`sandbox`, `container`;
    a word that is neither is passed on as it stands, and the command itself refuses it). Only `run` and `doctor` start
    anything: for every other command the set is empty (`leaderboard --isolation container` reads runs). It is what the
    command says with `--isolation`; else what the runs of its job file say, each for itself; else this machine's
    setting ISOLATION."""
    if not argv or argv[0] not in STARTS_SESSIONS:
        return set()
    said, files, k = None, [], 1
    while k < len(argv):
        x, nxt = argv[k], argv[k + 1] if k + 1 < len(argv) else None
        if x == "--":
            break
        if x == "--isolation" and nxt is not None:
            said, k = nxt, k + 2
            continue
        if x in ("-c", "--config") and nxt is not None:
            files, k = files + [nxt], k + 2
            continue
        if x.startswith("--isolation="):
            said = x.split("=", 1)[1]
        elif x.startswith("--config="):
            files.append(x.split("=", 1)[1])
        elif x.startswith("-c") and not x.startswith("--") and len(x) > 2:
            files.append(_attached(x))                                   # -cFILE, and -c=FILE, which `dfb run` takes too
        k += 1
    if said:
        return {said}
    if files:
        return set().union(*(_job_file_ways(f, C.ISOLATION) for f in files))
    return {C.ISOLATION}


def containers(argv):
    """Does the command start sessions in containers of their own (and so need this machine's Docker)? One that says
    `--isolation container`, one with a job file a run of which says so, and one that says neither where this machine's
    setting ISOLATION is `container` (ways)."""
    return "container" in ways(argv)


def docker_socket():
    """The socket file of this machine's Docker daemon: the one DOCKER_HOST names (unix://PATH), else /var/run/docker.sock."""
    named = os.environ.get("DOCKER_HOST") or ""
    if named.startswith("unix://"):
        return named[len("unix://"):]
    if named:
        raise SystemExit(f"DOCKER_HOST is {named}: that Docker daemon is not reached through a socket file of this machine, so it cannot be handed to the benchmark's "
                         f"container. Run the examiner on the machine itself: the same command without --docker (`dfb setup` says what that needs).")
    return SOCKET


def socket_options(name=None):
    """The `docker run` options that give the benchmark's container this machine's Docker, for a command with container
    isolation (see the top of this file for what that means): the socket, the group it belongs to, and the docker command
    of the image. name: the container's own name, said to it outright (DFB_EXAMINER_CONTAINER), so that the examiner
    need not find out which container it is in before it asks Docker for its own mounts."""
    s = docker_socket()
    try:
        st = os.stat(s)
    except OSError as ex:
        raise SystemExit(f"this command starts sessions in containers of their own, and the Docker socket of this machine is not at {s} ({ex.strerror}): "
                         f"DOCKER_HOST=unix://PATH names another place. Without Docker: `--isolation sandbox`.")
    if not stat.S_ISSOCK(st.st_mode):                                    # (mounted all the same, a session's examiner would talk to whatever that file is)
        raise SystemExit(f"{s} is not a socket: the Docker socket of this machine is expected there (DOCKER_HOST=unix://PATH names another place)")
    out = ["-v", f"{os.path.realpath(s)}:{SOCKET}", "--group-add", str(st.st_gid), "-e", "DFB_DOCKER=docker"]
    if C.SESSION_IMAGE != f"dream-folding-bench-session:{__version__}":   # a session image of your own (DFB_SESSION_IMAGE): the examiner in the container asks for the same
        out += ["-e", f"DFB_SESSION_IMAGE={C.SESSION_IMAGE}"]
    return out + (["-e", f"DFB_EXAMINER_CONTAINER={name}"] if name else [])


def command(argv, name=None, detach=False, runs_dir=None, more=()):
    """The `docker run` command line for `dfb ARGV...` in the image. name: the container's name (a run's name);
    detach: in the background (then the container stays until it is removed, so that its end can be seen).
    A command with container isolation is given this machine's Docker besides (socket_options); no other command is.
    A command whose runs are isolated in both ways is refused (the top of this file, ONE WAY FOR ONE COMMAND)."""
    asked = ways(argv)
    if "container" in asked and len(asked) > 1:
        raise SystemExit(f"`dfb --docker`: the runs of this command are isolated in more than one way ({', '.join(sorted(asked))}: the `isolation` of the tables of "
                         f"its job file). For container isolation the benchmark's container is given this machine's Docker socket, and the sessions of the other "
                         f"runs would run inside that same container, beside the socket. Start two commands, each with a job file whose runs are isolated one way "
                         f"(`--only` does not change this: the file is read as it stands). Or run the examiner on the machine itself: the same command without "
                         f"--docker.")
    mode = ["-d"] if detach else ["--rm"] + (["-i"] if sys.stdin.isatty() else [])
    return (docker() + ["run", *mode] + (["--name", name] if name else []) + ["--network", "host", "--user", f"{os.getuid()}:{os.getgid()}"]
            + mounts(runs_dir) + list(more) + (socket_options(name) if "container" in asked else []) + [image()] + list(argv))


def translate(argv):
    """What a command needs from this machine besides the usual mounts. -> (the arguments for the container, the runs
    directory the command names or None, more `docker run` options).
    The arguments stay as they are, but for `-o DIR` (every spelling of it), which is taken out: DIR is mounted at /runs.
    Every other file or directory the command names is mounted under its own path, read-only unless the command writes
    there; with a relative path among them the container starts in a directory named like this one."""
    out, runs_dir, same, relative = [], None, {}, False

    def see(value, write=False, around=False):
        """A word of the command that may name a file or directory of this machine."""
        nonlocal relative
        if not value:
            return
        p = os.path.abspath(value)
        if os.path.exists(p):
            if around and os.path.isfile(p):                             # a description of your own: with what lies beside it
                p = os.path.dirname(p)
        elif write:                                                      # what the command will make: the directory it is made in
            p = os.path.dirname(p)
            os.makedirs(p, exist_ok=True)
        else:
            return
        if p == os.path.sep:
            raise SystemExit(f"{value}: the whole file system of this machine cannot be given to the container; name a directory")
        same[p] = "rw" if write or same.get(p) == "rw" else "ro"
        relative = relative or not os.path.isabs(value)

    writes_runs = bool(argv) and argv[0] in ("rescore", "merge")         # commands that write into the run directories they are given
    k = 0
    while k < len(argv):
        x = argv[k]
        if x == "--":                                                    # what follows is not this command's own
            out += argv[k:]
            break
        nxt = argv[k + 1] if k + 1 < len(argv) else None
        if x in RUNS_OPTION and nxt is not None:
            runs_dir, k = nxt, k + 2
            continue
        if x.startswith("--runs-dir="):
            runs_dir, k = x.split("=", 1)[1], k + 1
            continue
        if x.startswith("-o") and not x.startswith("--") and len(x) > 2:
            runs_dir, k = _attached(x), k + 1
            continue
        if x == "--isolation" and nxt is not None:                       # its value is a word, never a file of this machine (a directory named `container`)
            out += [x, nxt]
            k += 2
            continue
        if x.startswith("--") and "=" in x and not x.startswith("--isolation="):      # --option=VALUE
            name, value = x.split("=", 1)
            see(value, write=name in WRITES, around=name in AGENT)
        elif x in WRITES and nxt is not None:
            see(nxt, write=True)
            out += [x, nxt]
            k += 2
            continue
        elif x in AGENT and nxt is not None:
            if os.path.sep in nxt or nxt.endswith(".json"):              # a path, not a name (agents.py)
                see(nxt, around=True)
            out += [x, nxt]
            k += 2
            continue
        elif x.startswith("-") and not x.startswith("--") and len(x) > 2:    # -cFILE, -aPATH, and -c=FILE, -a=PATH (argparse takes both)
            see(_attached(x), around=x[:2] == "-a")
        elif not x.startswith("-") and k > 0:                            # (the first word is the command)
            see(x, write=writes_runs and os.path.isdir(x))
        out.append(x)
        k += 1
    more = [o for p, mode in sorted(same.items()) for o in _same(p, mode)]
    if relative:
        more += ["-w", os.getcwd()]
    return out, runs_dir, more


def inside(argv):
    """`dfb --docker ARGV...`: replace this process by the container."""
    argv, runs_dir, more = translate(list(argv))
    cmd = command(argv, runs_dir=runs_dir, more=more)
    try:
        os.execvp(cmd[0], cmd)
    except OSError as ex:
        sys.exit(f"cannot start {cmd[0]}: {ex} (is Docker installed? DFB_DOCKER names the command, in the environment or the machine file, e.g. 'sudo -n docker')")


def _print(a):
    argv, runs_dir, more = translate(list(a.args))
    print(" ".join(shlex.quote(x) for x in command(argv, a.name, a.detach, a.runs_dir or runs_dir, more)))


def register(sub):
    p = sub.add_parser("docker-command", help="print the `docker run` command that `dfb --docker ...` would start (to adapt it for a scheduler)")
    p.add_argument("--name", default=None)
    p.add_argument("--detach", action="store_true")
    p.add_argument("-o", "--runs-dir", default=None)
    p.add_argument("args", nargs="*", help="the dfb command and its options, after `--`")
    p.set_defaults(function=_print)
