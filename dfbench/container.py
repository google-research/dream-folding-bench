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
"""A container of its own for every session: the one place that knows how such a container is started, found and removed.

    ok, why = available()                       # docker answers; the session image is here and was built from this code's version
    n = name(run, who)                          # "dfb-3f9a0c6e12b7": no run and no target in it; labels(run, who) carry them
    write_env(DIR, env)                         # the session's environment, into the directory its container has at /run/dfb: never on a command line
    argv = command(words, cpus=[60, 124], name=n, labels=labels(run, who), env=env, exceptions=description.get("container"),
                   mounts=dict(workspace=DIR, private=DIR, data={"pdb": DIR, "seqdb/x": DIR}, evaluate=DIR or None, more={PLACE: PATH}),
                   socket_dir=DIR, port=PORT or None, umask="0022", one_stream=True, ends_at=EPOCH, memory=GIGABYTES or None)
    how = ended(n, since=EPOCH)                 # what Docker recorded of the container's end: signals sent through Docker, out of memory, its exit code
    remove(n)                                   # when the session is over, however it ended (remove_command(n): the same, as a command line)
    remove_leftovers(run)                       # at the next start of a run: the containers an examiner that died left behind
    busy_cpus()                                 # the processors on which session containers run now, whoever started them
    code, said = ask(["/usr/bin/python3", "-c", "print(1)"])      # one short question to the session image, in a container that has nothing

Under `--isolation container` a session runs in a container of its own, and inside it the kernel sandbox
(sandbox/llsandbox.py) confines the agent program exactly as it does without a container: two layers, both always on.
This module writes the command line of such a container and asks Docker short questions about containers and images.
It starts no session: session.py does, under its supervisor, with the command line it gets here.

WHAT A SESSION'S CONTAINER IS GIVEN. OPTIONS below is the whole list, each option with its reason; command() adds to it
one label and one mount at a time, each of them checked. In short: no network but loopback, a root file system that
cannot be written (the session image), no capability and no way to gain one, the examiner's account and never root,
the hardware threads of one core, a limit on processes, the examiner's own limit on open files, the core limit of the
kernel sandbox (at which the machine's crash handler is started for no process of the container), and a limit on memory
where the machine's settings name one (LIMITS). Mounted in: the
session's workspace and its private directory (writable); the data of its setting, its run's evaluator programs and
the directory with its gateway's socket and the file of its environment (read-only); and, read-only, what the examiner
lays over or beside the image's own files (`more`: the tools of its own checkout, an evaluator's library that the
image has only the place of, the agent's description), at places below /opt/dfb and /tools and nowhere else. No
option of another kind is ever written, whatever the arguments are: no --privileged, no capability, no device, no
other network, no volume, no variable; and no mount of Docker's own (a directory that holds its socket) or of the
kernel's (/dev, /proc, /sys). Arguments that would need one are refused (Refused, a ValueError) with the reason. Two
things Docker adds to every container by itself, and they stay: three variables in the environment of the first
process (HOSTNAME, the container's host name `session`; HOME; PATH), which a session's own command does not get, and
two small memory file systems that can be written (/dev/shm, /dev/mqueue: the container's own, gone with it; the
kernel sandbox inside opens neither to the agent program).

THE ENVIRONMENT of a session is in no command line. A value of it written as `-e NAME=VALUE` could be read by every
account of the machine in the list of processes for as long as the session lasts, and would be written to the log of
`sudo` where the docker command goes through it; the address of the session's gateway, which holds the session's
secret, is such a value. It is written to a file instead (write_env(): env.json, for its owner alone, in the directory
that the container has at /run/dfb, read-only; the kernel sandbox gives the agent program no way to that directory),
and the container's first process starts the session's command with exactly what the file holds (init.py --env),
with the examiner's file mode mask (--umask) and with one output stream (--one-stream). The file is the caller's to
remove when the session is over.

THE EXCEPTIONS of an agent's description (`"container": {"devices": ["pty"], "proc": true, "listen": true}`) add no
option. A container has pseudo-terminals, a /proc and a loopback of its own in any case; what an exception opens is
the kernel sandbox inside it (llsandbox.py --pty, --proc, --listen), and session.py asks for that. Here they are
checked (exceptions()) and written on the container as a label, so that whoever looks at a container sees what its
session was allowed. `listen`: the program may bind a TCP socket to the port 0 and listen on it. The container has
no network, so nothing outside reaches that port. The sandbox lets a session connect to the number of its gateway's
port alone; a program can get that number for the port it listens on, on another loopback address, and then reach
itself there (docs/isolation.md says what that is and is not).

THE END of a session's container, when its examiner is gone together with the session's supervisor, comes from the
container itself: its first process is told a time (init.py --ends-at) some minutes after the examiner would have
ended the session, and ends everything then. How a container ended that the examiner did not end is asked of
Docker's own record (ended()), which a session cannot write.

NO CREDENTIAL is in a session's container: the gateways hold them, outside. A variable whose name says that it carries
one (KEY_NAMES) is refused, unless its value is the words by which the agent descriptions say "a key that is none" to a
program that insists on being given one (NO_KEY). That list is written here by hand and not gathered from the
descriptions: gathered, any value would pass that a description writes down. tests/test_container.py reads every
description in agents/ and fails when one gives such a variable a value that is not on the list. The check is by name:
it catches the usual names of keys, not a secret under a name that does not tell.

PATHS. A mount names a directory of this machine as the Docker daemon sees it. When the examiner runs on the machine
itself, that is the path as it is. When the examiner runs in a container (the benchmark's image, started with the
Docker socket), the daemon knows nothing of that container's file system: host_path() translates a path through the
container's own mounts, which Docker is asked for once. Which container this process is in is read from what the kernel
shows it. Docker mounts three files of its own into every container (/etc/hostname, /etc/hosts, /etc/resolv.conf) from
a directory named by the container's id, and /proc/self/mountinfo shows where a mount comes from: that holds with every
network mode, also with the machine's own network, where the host name is the machine's and not the container's. Where
it does not, /proc/self/cgroup names the container (older set-ups), and last the host name is tried. The variable
DFB_EXAMINER_CONTAINER (a name or an id) says it outright.

DOCKER is asked with a time limit every time (_ask), and never with a terminal: a command that needs a password fails
at once instead of waiting for one. The command is config.DOCKER (DFB_DOCKER, for example "sudo -n docker"). Whoever
may use it is an administrator of the machine, and so is the examiner; a session is not.
"""
import hashlib
import json
import os
import re
import resource
import signal
import socket
import stat
import subprocess
import threading
import time

from . import __version__
from . import config as C

# ---- the paths inside a session's container, the same on every machine (session.py takes them from here)
WORK = "/work"                                   # the workspace: the session's current directory; model.pdb is written here
PRIVATE = "/session"                             # the session's private directory: home, cfg, tmp
DATA = "/data"                                   # the data of the setting, read-only: /data/<name> (data_path)
EVALUATE = "/tools/evaluate"                     # the run's evaluator programs, read-only
SOCKETS = "/run/dfb"                             # the examiner's directory that holds the socket of the session's gateway, read-only
SOCKET = SOCKETS + "/gateway.sock"               # ... and the socket (what init.py connects the session's port to)
ENV = SOCKETS + "/env.json"                      # ... and the session's environment, which init.py reads there and nowhere else is written (write_env)
HOME = "/opt/dfb"                                # what the session image holds: session-python, search, agents, evaluators, tools
TOOLS = HOME + "/tools"                          # llsandbox.py, init.py, relay.py, session_tools/, view/
PYTHON = HOME + "/session-python/bin/python"     # the Python of the sessions; it also runs the container's first process
INIT = TOOLS + "/init.py"                        # the first process of a session's container (sandbox/init.py)
DESCRIPTIONS = HOME + "/descriptions"            # the image's copy of the repository's agent descriptions (agents/), for an examiner that is itself in a container
FURTHER = (HOME, "/tools")                       # below these two, and nowhere else, the examiner may lay further files and directories, read-only (mounts["more"])

# Processes and threads of one session's container. Far more than a session needs (an agent program, its shell commands,
# a search with one thread for every processor the machine shows); a program that starts processes without end stops
# here with an error of its own, and takes no other session down with it. The published runs had no such limit.
PIDS = 4096
CORE_PATTERN = "/proc/sys/kernel/core_pattern"   # what the kernel does with the memory of a process that dies of a signal ("|program ...": pipes it to that program)

# Every option of a session's container, written once: (option, value, why). A value in <...> is filled in for the
# session; None: the option takes no value. command() writes them in this order and adds nothing but REPEATED.
# tests/test_container.py holds the list against the design's table and refuses every option that is not on it.
OPTIONS = (
    # the design's table
    ("--rm", None, "Docker removes the container when its first process ends: nothing of a session stays behind"),
    ("-i", None, "the session's standard input reaches its first process (some agent programs are given the task text there); never a terminal"),
    ("--name", "<name>", "what the session's container is found and removed by; it holds no run and no target"),
    ("--network", "none", "no network interface but loopback; the model is reached through the socket that is mounted in"),
    ("--read-only", None, "the root file system, which is the session image, cannot be written; a session writes into its two mounted directories"),
    ("--cap-drop", "ALL", "no capability: none of root's powers, not even the ones Docker leaves a container by default"),
    ("--security-opt", "no-new-privileges", "and no program gains one when it is started (a set-user-id program, a file with capabilities)"),
    ("--pids-limit", "<pids>", "a session that starts processes without end stops at this number (PIDS)"),
    ("--cpuset-cpus", "<cpus>", "the hardware threads of the session's one core"),
    ("--user", "<user>", "not root: the account of the examiner, which reads and removes what the session wrote"),
    ("--hostname", "session", "the same host name in every session; the machine's is not shown"),
    ("--workdir", WORK, "the first process starts in the workspace"),
    # beyond the table: each of these narrows or pins, and opens nothing
    ("--entrypoint", "<program>", "the first process is the one written here, whatever entry point the image declares"),
    ("--pull", "never", "an image that is not on this machine is an error: a session never runs what a registry holds under that name"),
    ("--log-driver", "none", "what a session prints goes to the examiner alone; by default Docker keeps a second copy on its own disk, without a limit"),
    ("--dns", "127.0.0.1", "no name server of the machine in the container's /etc/resolv.conf, where Docker would copy them; there is no network to reach one"),
    ("--dns-search", ".", "nor the machine's search domains, which Docker would copy too: they can name the site or the cloud project the machine is in"),
    ("--ulimit", "<nofile>", "nofile=SOFT:HARD, the examiner's own limit on open files, which a session of this machine has: Docker's default is another (1024)"),
    ("--ulimit", "<core>", "core=N:N, the core limit by the rule of the kernel sandbox (_core): the container's first process and its relay stand outside that sandbox, "
                           "and the machine's crash handler is started for none of them either"),
)
# Written only where the machine's settings name a limit on a session's memory (SESSION_MEMORY_GB); the published runs
# had none. Without one, a session that takes the machine's memory has the kernel end the largest process of the
# machine, which may be the examiner: every session of the machine ends with it.
LIMITS = (
    ("--memory", "<memory>", "bytes of memory the container may hold: beyond them the kernel ends the largest process in THIS container, and no other session meets it"),
    ("--memory-swap", "<memory>", "the same number, which Docker reads as memory and swap together: no swap beyond the limit"),
)
REPEATED = (
    ("--label", "dfb=1, dfb.run, dfb.session, dfb.exceptions: how the container is found, and what its session was allowed"),
    ("--mount", "type=bind,src=PATH,dst=PLACE[,readonly]: one directory (of `more`: or one file) of this machine. Not -v, which makes a directory that is missing, as root"),
)

NO_KEY = ("none-the-gateway-holds-the-credentials",)                         # "a key that is none", as the agent descriptions write it
KEY_NAMES = ("_KEY", "_TOKEN", "_SECRET", "_PASSWORD", "_CREDENTIALS")       # how the name of a variable that carries a credential ends, in any case of letters
EXCEPTIONS = ("listen", "proc", "pty")                                       # what an agent's description may ask for
KERNEL_PLACES = ("/dev", "/proc", "/sys")                                    # never a mount: a device, or a view of the kernel
RUNTIME_SOCKETS = ("/var/run/docker.sock", "/run/docker.sock", "/var/run/containerd/containerd.sock", "/run/containerd/containerd.sock")
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{1,127}")                      # a container's name or id, as Docker takes it
_IMAGE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/:@-]{0,299}")                  # an image's name or id
_PROGRAM = re.compile(r"/[A-Za-z0-9_./+-]+")                                 # a program by its full path
_VARIABLE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_LABEL = re.compile(r"dfb\.[a-z0-9][a-z0-9._-]*")
_DATA_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]*(/[A-Za-z0-9][A-Za-z0-9._+-]*)*")      # "pdb", "seqdb/UniRef30_2023_02": no "..", no empty part
_FURTHER = re.compile("(?:" + "|".join(re.escape(x) for x in FURTHER) + r")(?:/[A-Za-z0-9][A-Za-z0-9._+-]*)+")      # a place below /opt/dfb or /tools
_WITH_SUDO = 'Name the docker command of this machine with DFB_DOCKER (in the environment or the machine file), for example DFB_DOCKER="sudo -n docker"'


class Refused(ValueError):
    """An argument that a session's container is not started with; the message says which and why."""


def docker():
    """The docker command as a list (DFB_DOCKER; default: docker)."""
    return list(C.DOCKER) or ["docker"]


def _last(text, nothing="it said nothing"):
    """The last line of what a command said went wrong."""
    return (text.strip().splitlines() or [nothing])[-1][:300]


def _ask(words, seconds):
    """One short question to Docker. -> (exit code, what it printed, what it said went wrong); the exit code is None when
    the command could not be started or did not answer within `seconds`, and the third then says which.
    In a session of its own, without a terminal: a `sudo` that wants a password then fails at once instead of asking
    for it at the terminal of whoever started the benchmark. A command that does not answer is told to end, then ended;
    behind `sudo` the docker program belongs to root and may outlive that, so it is not waited for any longer."""
    try:
        p = subprocess.Popen(docker() + list(words), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace",
                             start_new_session=True)
    except OSError as ex:
        return None, "", f"cannot be started ({ex.strerror or ex})"
    try:
        out, err = p.communicate(timeout=seconds)
        return p.returncode, out, err.strip()
    except subprocess.TimeoutExpired:
        pass
    for sig, wait in ((signal.SIGTERM, 3), (signal.SIGKILL, 1)):
        try:
            os.killpg(p.pid, sig)
        except OSError:
            pass
        try:
            p.communicate(timeout=wait)
            break
        except subprocess.TimeoutExpired:
            continue
    else:
        for f in (p.stdout, p.stderr):
            try:
                f.close()
            except OSError:
                pass
    return None, "", f"did not answer within {seconds:g} seconds"


# ------------------------------------------------------------------------------------------------ is there what a session's container needs
def docker_answers(seconds=10):
    """Does Docker answer on this machine? -> (True, its version) or (False, what is wrong and what to do)."""
    cmd = " ".join(docker())
    code, out, err = _ask(["version", "--format", "{{.Client.Version}} {{.Server.Version}}"], seconds)
    if code is None and err.startswith("cannot be started"):
        return False, f"the docker command `{cmd}` {err}: Docker is not installed, or its command has another name. {_WITH_SUDO}"
    if code is None:
        return False, f"`{cmd} version` {err}: see that the Docker daemon runs and answers"
    versions = out.split()
    if code != 0 or len(versions) != 2:
        if "permission denied" in err.lower():
            return False, f"`{cmd}` may not talk to the Docker daemon ({_last(err)}). Put the account into the docker group, or go through sudo. {_WITH_SUDO}"
        if "sudo" in err.lower():
            return False, f"`{cmd}` did not get through sudo ({_last(err)}): sudo must let this account run docker without a password"
        return False, f"`{cmd} version` failed ({_last(err)}): see that the Docker daemon runs. {_WITH_SUDO}"
    client = [int(x) for x in re.findall(r"\d+", versions[0])[:2]]
    if len(client) == 2 and tuple(client) < (20, 10):                    # (`docker run --pull never` came with 20.10)
        return False, f"`{cmd}` is Docker {versions[0]}: a session's container needs Docker 20.10 or newer"
    return True, f"docker {versions[1]}" + ("" if versions[0] == versions[1] else f" (the command: {versions[0]})")


def _image_record(image, seconds=20):
    """What Docker holds about an image of this machine. -> (its record, "") or (None, why there is none; "not there"
    when Docker answered that it has no such image)."""
    code, out, err = _ask(["image", "inspect", "--format", "{{json .}}", image], seconds)
    if code is None:
        return None, f"`{' '.join(docker())} image inspect` {err}"
    if code != 0:
        return None, "not there" if "no such image" in err.lower() else _last(err)
    try:
        record = json.loads(out)
    except ValueError:
        record = None
    if not isinstance(record, dict) or not record.get("Id"):
        return None, "Docker's answer about it could not be read"
    return record, ""


def image_id(image=None):
    """The id of an image of this machine ("sha256:..."), for the record of a run; None when it is not there or Docker
    does not answer. image: default config.SESSION_IMAGE."""
    record, _ = _image_record(_image(image))
    return record["Id"] if record else None


def image_ready(image=None):
    """Is the session image on this machine, and built from this code's version? -> (True, which) or (False, what to do)."""
    image = _image(image)
    record, why = _image_record(image)
    build = "docker/build.sh builds it (docker/README.md); DFB_SESSION_IMAGE names another image"
    if record is None and why == "not there":
        return False, f"the session image {image} is not on this machine: {build}"
    if record is None:
        return False, f"the session image {image} could not be looked at ({why})"
    config = record.get("Config") or {}
    version = (config.get("Labels") or {}).get("org.opencontainers.image.version")
    if version != __version__:
        built = (f"was built from version {version} of the benchmark" if version
                 else "does not say which version of the benchmark it was built from (it has no label org.opencontainers.image.version)")
        return False, f"the session image {image} {built}, and this code is version {__version__}: build it again. {build}"
    if config.get("Volumes"):                                            # Docker gives every container a writable place there, beside the read-only root
        return False, f"the session image {image} declares volumes ({', '.join(sorted(config['Volumes']))}): a session would have a place to write beside its workspace"
    return True, f"{image} ({record['Id'].split(':')[-1][:12]}), built from version {version}"


def available(image=None, seconds=10):
    """Can a session's container be started on this machine? -> (True, what is there) or (False, what is missing and how
    to get it): docker answers within `seconds`; the session image (default: config.SESSION_IMAGE) is here and was built
    from this code's version; the examiner is not root; and, where the examiner runs in a container itself, its own
    mounts are known."""
    try:
        image = _image(image)
        _user(None)
    except Refused as ex:
        return False, str(ex)
    ok, engine = docker_answers(seconds)
    if not ok:
        return False, engine
    ok, which = image_ready(image)
    if not ok:
        return False, which
    try:
        inside = own_mounts() is not None
    except (RuntimeError, ValueError) as ex:
        return False, str(ex)
    return True, f"{engine}; {which}" + ("; the examiner runs in a container, and its mounts are known" if inside else "")


# ------------------------------------------------------------------------------------------------ the paths the Docker daemon knows
_own = {"asked": False, "table": None}                # the mounts of the container this process runs in, found once (None: it runs in none)
_own_lock = threading.Lock()


def _read(path):
    try:
        with open(path, errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def _followed(path):
    """The path with its links followed. ValueError when one of them may not be read (the kernel's /proc/1/root, for one):
    what such a path leads to cannot be looked at, so it is given to no container."""
    try:
        return os.path.realpath(path)
    except OSError as ex:
        raise ValueError(f"{path} cannot be followed to where it leads ({ex.strerror or ex})") from None


def _real(path):
    """The same for a path that is only compared with others: as it is when a link in it may not be read."""
    try:
        return os.path.realpath(path)
    except OSError:
        return path


def container_id(mountinfo, cgroup=""):
    """The id of the container a process runs in, from the text of its /proc/self/mountinfo and /proc/self/cgroup; None
    when neither shows one (the module's first lines say what is relied on)."""
    for line in mountinfo.splitlines():
        f = line.split(" ")
        if len(f) > 4 and f[4] in ("/etc/hostname", "/etc/hosts", "/etc/resolv.conf"):
            m = re.search(r"/containers/([0-9a-f]{64})/(?:hostname|hosts|resolv\.conf)$", f[3])
            if m:
                return m.group(1)
    m = re.search(r"docker[-/]([0-9a-f]{64})", cgroup)
    return m.group(1) if m else None


def own_container():
    """The container this process runs in (its id, or the name DFB_EXAMINER_CONTAINER gives); None when it runs in none."""
    named = os.environ.get("DFB_EXAMINER_CONTAINER")
    if named:
        return _name(named, "DFB_EXAMINER_CONTAINER")
    found = container_id(_read("/proc/self/mountinfo"), _read("/proc/self/cgroup"))
    if found or not os.path.exists("/.dockerenv"):                       # (Docker puts that file into every container)
        return found
    host = socket.gethostname()                                         # the beginning of the id, unless the container was given another host name
    if _NAME.fullmatch(host):
        code, out, _ = _ask(["inspect", "--type", "container", "--format", "{{.Id}} {{.Config.Hostname}}", host], 20)
        if code == 0 and out.split()[1:] == [host]:
            return out.split()[0]
    raise RuntimeError("this process runs in a container, and which one could not be told from /proc/self/mountinfo, /proc/self/cgroup or the host name: "
                       "set DFB_EXAMINER_CONTAINER to the container's name or id, so that the directories of sessions can be named to Docker")


def mount_table(record):
    """What `docker inspect` says of a container -> [(destination in the container, source on the machine or None)]. None:
    a place of the container that the machine has no directory for (a memory file system)."""
    table = [(m.get("Destination") or "", (m.get("Source") or None) if m.get("Type") in ("bind", "volume") else None) for m in record.get("Mounts") or []]
    table += [(d, None) for d in (record.get("HostConfig") or {}).get("Tmpfs") or {}]
    return [(d, s) for d, s in table if d.startswith("/")]


def own_mounts():
    """The mounts of the container this process runs in, as mount_table() gives them; None when it runs in none. Docker is
    asked once. RuntimeError when the process is in a container and Docker does not tell."""
    with _own_lock:
        if not _own["asked"]:
            found = own_container()
            if found:
                code, out, err = _ask(["inspect", "--type", "container", "--format", "{{json .}}", found], 20)
                try:
                    record = json.loads(out) if code == 0 else None
                except ValueError:
                    record = None
                if not isinstance(record, dict):
                    raise RuntimeError(f"this process runs in the container {found[:12]}, and Docker did not tell its mounts ({_last(err, 'no answer')}): the directories of "
                                       f"sessions cannot be named to Docker. The container needs the Docker socket and the docker command (DFB_DOCKER)")
                # as this process sees them: Docker names a destination as it was given, and a link of the image may stand in its path
                _own["table"] = [(_real(d), s) for d, s in mount_table(record)]
            _own["asked"] = True
        return _own["table"]


def translate(path, table):
    """A path inside a container -> the path of the same file on the machine, by the container's mounts (mount_table):
    the longest destination that holds the path decides. ValueError when the machine has no such path."""
    best = None
    for dst, src in table:
        d = dst.rstrip("/")
        if (path == d or path.startswith(d + "/")) and (best is None or len(d) > len(best[0])):
            best = (d, src)
    if best is None or best[1] is None:
        where = "in a memory file system of the examiner's container" if best else "in the examiner container's own file system"
        there = ", ".join(sorted(d for d, s in table if s)) or "none"
        raise ValueError(f"{path} lies {where}, where the Docker daemon cannot see it: a session's container can only be given directories that are mounted into "
                         f"the examiner's container from the machine (mounted: {there}). Put it under one of them")
    return best[1] if path == best[0] else best[1].rstrip("/") + path[len(best[0]):]


def host_path(path, mounts=None):
    """The path the Docker daemon knows for a path of this process. The path itself when this process is in no container;
    otherwise translated through the container's own mounts (translate; links are followed first, as the kernel would).
    ValueError, with the path in it, when the path lies in the container's own file system.
    mounts: a mount table instead of this process's own (the tests)."""
    table = own_mounts() if mounts is None else mounts
    if table is None:
        return os.path.abspath(path)
    return translate(_followed(path), table)


# ------------------------------------------------------------------------------------------------ names and labels
def name(run, who):
    """The name of a session's container: "dfb-" and twelve hexadecimal digits, with no run and no target in it.
    run: the label of the run (what ONE examiner process runs: see remove_leftovers); who: the session ("t007").
    The same for the same run and session, so that a container a dead examiner left can be removed by its name before
    the session starts again (remove). Without a run nothing tells two sessions apart, and the name is drawn."""
    if not run:
        return "dfb-" + os.urandom(6).hex()
    return "dfb-" + hashlib.sha256(f"{run}\0{who}".encode()).hexdigest()[:12]


def labels(run, who):
    """The labels of a session's container that say whose it is: dfb.run and dfb.session. command() adds dfb=1 and the
    session's exceptions. Labels are read through Docker only; a session cannot see its own."""
    out = {}
    if run:
        out["dfb.run"] = str(run)
    if who:
        out["dfb.session"] = str(who)
    return out


def exceptions(spec):
    """The `container` field of an agent's description -> the names of the exceptions it asks for, sorted, of EXCEPTIONS
    ("listen", "proc", "pty"). Refused: anything else in it (another device, another key)."""
    if spec is None or spec == {}:
        return []
    if not isinstance(spec, dict) or set(spec) - {"devices", "proc", "listen"}:
        raise Refused('the exceptions of a session\'s container are {"devices": ["pty"], "proc": true, "listen": true} or a part of it; '
                      f"{spec!r} asks for something else, which no session is given")
    devices, flags = spec.get("devices", []), {key: spec.get(key, False) for key in ("proc", "listen")}
    if not isinstance(devices, (list, tuple)) or any(d != "pty" for d in devices):
        raise Refused(f"the one device an agent's description may ask for is `pty`, the container's own pseudo-terminals; {devices!r} is not given to a session")
    for key, value in flags.items():
        if not isinstance(value, bool):
            raise Refused(f"`{key}` in the exceptions of a session's container is true or false, not {value!r}")
    return sorted((["pty"] if devices else []) + [key for key, value in flags.items() if value])


_excepted = exceptions                                # (command() has a parameter of that name)


# ------------------------------------------------------------------------------------------------ the arguments, each checked
def _name(value, what="the name of the container"):
    if not isinstance(value, str) or not _NAME.fullmatch(value):
        raise Refused(f"{what} must be letters, digits, `_`, `.` and `-`, beginning with a letter or digit; {value!r} is not")
    return value


def _image(value):
    value = C.SESSION_IMAGE if value is None else value
    if not isinstance(value, str) or not _IMAGE.fullmatch(value):
        raise Refused(f"the session image must be the name or the id of an image; {value!r} is not one")
    return value


def _cpus(cpus):
    try:
        cpus = None if isinstance(cpus, (str, bytes, dict)) else list(cpus)
    except TypeError:
        cpus = None
    if not cpus or any(isinstance(c, bool) or not isinstance(c, int) or c < 0 for c in cpus):       # (none at all would mean every processor of the machine)
        raise Refused("the hardware threads of a session's core must be given as a list of numbers, at least one")
    return ",".join(str(c) for c in sorted(set(cpus)))


def _pids(n):
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:           # (0 and -1 mean no limit to Docker)
        raise Refused(f"the limit on a session's processes must be a number from 1 on, not {n!r}")
    return str(n)


def _port(port):
    if isinstance(port, str) and port.isascii() and port.isdigit():
        port = int(port)
    if isinstance(port, bool) or not isinstance(port, int) or not 0 < port < 65536:
        raise Refused(f"the port of the session's gateway must be a number from 1 to 65535, not {port!r}")
    return str(port)


def _nofile(limit):
    """The limit on open files of a session's container, as --ulimit takes it: "nofile=SOFT:HARD". None: this process's
    own, which every process it starts without a container has too. "No limit" (the kernel writes -1) is the largest
    number of files a process can have open at all: Docker does not start a container with a limit beyond that."""
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE) if limit is None else limit
    except (TypeError, ValueError):
        soft = hard = None
    if any(isinstance(x, bool) or not isinstance(x, int) for x in (soft, hard)):
        raise Refused(f"the limit on a session's open files is given as two numbers, (soft, hard), not {limit!r}")
    if soft < 0 or hard < 0:
        try:
            most = int(_read("/proc/sys/fs/nr_open").split()[0])
        except (ValueError, IndexError):
            most = 1048576                                               # (the kernel's own default)
        soft, hard = most if soft < 0 else soft, most if hard < 0 else hard
    if not 1 <= soft <= hard:
        raise Refused(f"the limit on a session's open files must be at least 1, and the soft limit no more than the hard one, not {soft}:{hard}")
    return f"nofile={soft}:{hard}"


def _core(pattern=None):
    """The core limit of a session's container, as --ulimit takes it: "core=N:N", with N by the rule of the kernel sandbox
    (sandbox/llsandbox.py, core_limit): 1 where the machine pipes the memory of a process that dies of a signal to a
    program (kernel.core_pattern begins with a bar: the crash reporter of a distribution), and where the pattern cannot
    be read; else 0, and no core file is written. The kernel starts such a program as root, outside every sandbox and
    container, for any process that dies so, whatever its core limit is, but for a limit of exactly 1, at which it
    starts nothing. The sandbox sets that limit for the agent program and everything it starts. The container's first
    process and the relay in it (sandbox/init.py) run before the sandbox and outside it: without the limit on the
    container itself, one of them that died of a signal was handed to the machine's crash handler. Docker sets the
    limit, so the examiner's own hard limit does not bound it (the sandbox of a session of this machine cannot raise
    a hard limit of 0; a container's can be 1 there too).
    pattern: a file that stands for the kernel's (the tests); default: CORE_PATTERN."""
    try:
        with open(CORE_PATTERN if pattern is None else pattern, "rb") as f:
            limit = 1 if f.read(1) == b"|" else 0                        # (as the kernel reads it: by the first character)
    except OSError:
        limit = 1
    return f"core={limit}:{limit}"


def _ends_at(when):
    """The time at which a session's container ends itself, as init.py takes it (--ends-at): whole seconds since 1970,
    rounded up."""
    if isinstance(when, bool) or not isinstance(when, (int, float)) or not 0 < when < 1e11:      # (also what is no number at all: NaN, infinity)
        raise Refused(f"the time at which a session's container ends itself is given in seconds since 1970, not {when!r}")
    return str(int(when) + (when > int(when)))


def _memory(gigabytes):
    """The limit on a container's memory as Docker takes it: bytes. Given in gigabytes of 1024 * 1024 * 1024 bytes
    (SESSION_MEMORY_GB), a number or its digits; at least the 6 MB below which Docker starts no container."""
    if isinstance(gigabytes, str):
        try:
            gigabytes = float(gigabytes)
        except ValueError:
            pass
    if isinstance(gigabytes, bool) or not isinstance(gigabytes, (int, float)) or not 0 < gigabytes < 1e6 or int(gigabytes * 2 ** 30) < 6 * 2 ** 20:
        raise Refused(f"the limit on a session's memory is given in gigabytes, a number above 0 (SESSION_MEMORY_GB), not {gigabytes!r}")
    return str(int(gigabytes * 2 ** 30))


def _mask(mask):
    """A file mode mask as init.py takes it (--umask): four octal digits. Given as a number, or as digits ("0022": what
    the kernel says of a process in /proc/PID/status)."""
    if isinstance(mask, str) and re.fullmatch(r"[0-7]{1,4}", mask):
        mask = int(mask, 8)
    if isinstance(mask, bool) or not isinstance(mask, int) or not 0 <= mask <= 0o777:
        raise Refused(f"the file mode mask of a session is a number from 0 to 0777 (or its octal digits), not {mask!r}")
    return f"{mask:04o}"


def _user(user):
    if user is None:
        user = f"{os.getuid()}:{os.getgid()}"
    if not isinstance(user, str) or not re.fullmatch(r"[0-9]+:[0-9]+", user):
        raise Refused(f"the account of a session's container is given as UID:GID in numbers, not {user!r}")
    if int(user.split(":")[0]) == 0:
        raise Refused("a session's container runs under the examiner's account, and a session must not be root: start the benchmark under an ordinary account "
                      'that may use Docker (a member of the docker group, or with DFB_DOCKER="sudo -n docker")')
    return user


def _words(words, what):
    if not isinstance(words, (list, tuple)) or any(not isinstance(w, str) or "\0" in w for w in words):
        raise Refused(f"{what} must be a list of words")
    return list(words)


def _text(value, what):
    """A value that is written into a label: one line of text."""
    if not isinstance(value, str) or not value or len(value) > 1000 or any(ord(c) < 32 or ord(c) == 127 for c in value):
        raise Refused(f"{what} must be one line of text, not {value!r:.80}")
    return value


def _labels(given, excepted):
    out = {"dfb": "1"}
    if not isinstance(given or {}, dict):
        raise Refused("the labels of a session's container are given as a dictionary (labels(run, who))")
    for k, v in (given or {}).items():
        if not isinstance(k, str) or not _LABEL.fullmatch(k) or k == "dfb.exceptions":       # (dfb.exceptions is written here, from what was really asked for)
            raise Refused(f"the labels of a session's container are dfb.run, dfb.session and others that begin with `dfb.`; {k!r} is not one")
        out[k] = _text(v, f"the label {k}")
    if excepted:
        out["dfb.exceptions"] = ",".join(excepted)
    return out


def keys_in(env):
    """The variables of an environment that would carry a credential into a session: a name of that kind (KEY_NAMES) with a
    value that is not "a key that is none" (NO_KEY). -> their names, sorted."""
    return sorted(k for k, v in env.items() if isinstance(k, str) and k.upper().endswith(KEY_NAMES) and v not in NO_KEY)


def _env(env):
    if not isinstance(env or {}, dict):
        raise Refused("the session's environment is given as a dictionary of names and values")
    env = dict(env or {})
    for k, v in env.items():
        if not isinstance(k, str) or not _VARIABLE.fullmatch(k):
            raise Refused(f"the name of a variable of the session's environment must be letters, digits and `_`; {k!r} is not")
        if not isinstance(v, str) or "\0" in v:
            raise Refused(f"the variable {k} of the session's environment must be a text")
    found = keys_in(env)
    if found:                                                            # (the names only: a value may be a key)
        raise Refused(f"the session's environment holds {', '.join(found)}: a variable of such a name carries a credential, and no credential is in a session's "
                      f"container (the gateway holds them, outside). A program that insists on a key is given {NO_KEY[0]!r}; an agent that brings its own key "
                      f"cannot run under container isolation")
    return env


def write_env(socket_dir, env):
    """Write the environment of a session where its container's first process reads it (init.py --env): the file env.json
    in `socket_dir`, the directory that the container has at /run/dfb. -> the path of the file, which is the caller's to
    remove when the session is over.
    The file is the examiner's alone (mode 0600): it holds the address of the session's gateway with the session's
    secret. The container's first process runs under the examiner's account and reads it; the agent program cannot (the
    kernel sandbox opens nothing of /run/dfb). Every variable is checked as before it was written on a command line:
    a name of letters, digits and `_`, a text as its value, and no credential (keys_in). A file an earlier session left
    there is removed first, never written through."""
    env = _env(env)
    if isinstance(socket_dir, os.PathLike):
        socket_dir = os.fspath(socket_dir)
    if not isinstance(socket_dir, str) or not os.path.isdir(socket_dir):
        raise Refused(f"the environment of a session is written into the directory of its gateway's socket, which must be there; {socket_dir!r} is no directory")
    path = os.path.join(socket_dir, os.path.basename(ENV))
    try:
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    except OSError as ex:
        raise Refused(f"the file of a session's environment cannot be made at {path} ({ex.strerror or ex}): the directory must be the examiner's own, with no "
                      f"directory of that name in it") from None
    with os.fdopen(fd, "w") as f:
        os.fchmod(fd, 0o600)                                             # (whatever this process's file mode mask is)
        json.dump(env, f)                                                # (plain ASCII: a value that is no text of any encoding comes back byte for byte)
    return path


def _written(socket_dir, env):
    """Is the file of a session's environment in this directory (write_env), for its owner alone, and does it hold `env`?"""
    try:
        fd = os.open(os.path.join(socket_dir, os.path.basename(ENV)), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    except (OSError, TypeError, ValueError):
        return False
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077:
            return False
        with os.fdopen(os.dup(fd), "rb") as f:
            return json.loads(f.read()) == env
    except (OSError, ValueError):
        return False
    finally:
        os.close(fd)


def data_path(name):
    """Where the data `name` of a setting ("pdb", "seqdb/UniRef30_2023_02") is in a session's container: /data/<name>."""
    if not isinstance(name, str) or not _DATA_NAME.fullmatch(name):
        raise Refused(f"the name of a session's data must be plain names with `/` between them (pdb, seqdb/NAME); {name!r} is not")
    return f"{DATA}/{name}"


def further_place(place):
    """A place in a session's container at which the examiner may lay a further file or directory, read-only (mounts["more"]):
    below /opt/dfb, over or beside what the image holds there, or below /tools. Refused: any other place, and the place
    of the run's evaluator programs, which has its own argument."""
    if not isinstance(place, str) or not _FURTHER.fullmatch(place) or _inside(place, EVALUATE):
        raise Refused(f"a further file or directory can be laid into a session's container below {' or '.join(FURTHER)} and nowhere else (not at {EVALUATE} either, which "
                      f"`evaluate` names); {place!r} is no such place")
    return place


def _inside(path, directory):
    return path == directory or path.startswith(directory.rstrip("/") + "/")


def _plain(path, what):
    bad = sorted({c for c in path if c in ',:"' or ord(c) < 32 or ord(c) == 127})
    if bad:
        raise Refused(f"{what} ({path!r}) has {' and '.join(repr(c) for c in bad)} in its path. Docker reads a mount as fields with commas between them, and such a "
                      f"path would begin another field or end the line: give the directory a path without them")
    return path


def _not_the_machines_own(path, what):
    """Refuse a directory that is the whole machine, the kernel's, or one that holds the socket of the container runtime.
    By its path alone: the path may be one of the machine, which a process in a container cannot look at."""
    if path == "/":
        raise Refused(f"{what} is the whole file system of the machine: a session's container is given the directories of its session and no more")
    for place in KERNEL_PLACES:
        if _inside(path, place):
            raise Refused(f"{what} ({path}) lies in {place}: devices and the kernel's own files are never mounted into a session's container")
    named = os.environ.get("DOCKER_HOST") or ""
    sockets = RUNTIME_SOCKETS + ((named[len("unix://"):],) if named.startswith("unix:///") else ())
    for s in sorted(set(sockets) | {_real(os.path.dirname(s)).rstrip("/") + "/" + os.path.basename(s) for s in sockets}):      # (/var/run is a link to /run)
        if _inside(s, path):
            raise Refused(f"{what} ({path}) holds the socket of the container runtime ({s}): a session that reached it would rule the machine. No session is given it")


def _source(path, what, files=False, missing=False):
    """A directory of this process that a session's container is to be given (files: or a plain file) -> the path the
    Docker daemon knows it by. Links are followed first: what is checked is what would be mounted.
    missing: the directory need not be there yet (a session that is being planned: its own directories are made when it
    starts). Its path is looked at all the same, so that a path no mount can carry is refused before anything is made."""
    if isinstance(path, os.PathLike):
        path = os.fspath(path)
    if not isinstance(path, str) or not path or "\0" in path:
        raise Refused(f"{what} must be the path of a directory, not {path!r}")
    try:
        real = _plain(_followed(_plain(path, what)), what)
    except Refused:
        raise
    except ValueError as ex:
        raise Refused(f"{what}: {ex}") from None
    if not os.path.isdir(real) and not (files and os.path.isfile(real)) and not (missing and not os.path.lexists(real)):
        try:
            mode = os.stat(real).st_mode
            kind = "a socket" if stat.S_ISSOCK(mode) else "a device" if stat.S_ISCHR(mode) or stat.S_ISBLK(mode) else "a file" if stat.S_ISREG(mode) else "no directory"
        except OSError:
            kind = "not there"
        raise Refused(f"{what} ({path}) is {kind}: a session's container is given directories only{' and plain files' if files else ''}, and they must be there before it starts")
    _not_the_machines_own(real, what)
    try:
        host = host_path(real)
    except ValueError as ex:                                             # the examiner is in a container, and the directory is not one of the machine's
        raise Refused(f"{what}: {ex}") from None
    if host != real:                                                     # ... or it is: the same questions about the machine's path
        _not_the_machines_own(_plain(host, what), what)
    return host


def _mounts(mounts, socket_dir, planned=False):
    """-> [(directory as the Docker daemon knows it, place in the container, writable)], in the order they are written.
    planned: the session's own directories (workspace, private directory, the socket's directory) need not be there yet."""
    form = 'mounts = {"workspace": DIR, "private": DIR, "data": {name: DIR}, "evaluate": DIR or None, "more": {place: PATH}}'
    if not isinstance(mounts, dict) or set(mounts) - {"workspace", "private", "data", "evaluate", "more"} or not mounts.get("workspace") or not mounts.get("private"):
        raise Refused(f"the directories of a session are given as {form}: a workspace and a private directory, and nothing that is not named there")
    data, more = mounts.get("data") or {}, mounts.get("more") or {}
    if not isinstance(data, dict) or not isinstance(more, dict):
        raise Refused(f"the data of a session, and what is laid into its container besides, are given as dictionaries ({form})")
    places, further = {n: data_path(n) for n in data}, {p: further_place(p) for p in more}
    out = [(_source(mounts["workspace"], "the workspace", missing=planned), WORK, True),
           (_source(mounts["private"], "the session's private directory", missing=planned), PRIVATE, True)]
    if out[0][0] == out[1][0]:
        raise Refused(f"the workspace and the session's private directory are one directory ({out[0][0]}); they must be two")
    out += [(_source(data[n], f"the data {n}"), places[n], False) for n in sorted(data)]
    if mounts.get("evaluate"):
        out.append((_source(mounts["evaluate"], "the directory of the evaluator programs"), EVALUATE, False))
    if socket_dir:                                                       # read-only: a socket in it can still be connected to, and nothing can be put beside it
        out.append((_source(socket_dir, "the directory of the gateway's socket", missing=planned), SOCKETS, False))
    out += [(_source(more[p], f"what is laid at {p}", files=True), further[p], False) for p in sorted(more)]
    return out


# ------------------------------------------------------------------------------------------------ the command line of a session's container
def command(plan, *, cpus, name, mounts, image=None, socket_dir=None, port=None, env=None, umask=None, one_stream=False, ends_at=None, exceptions=None, labels=None,
            first=None, pids=PIDS, user=None, nofile=None, memory=None, planned=False):
    """The command line that runs one session in a container of its own. Nothing is started and nothing is written.

    plan        the words of the session's own command line, as session.plan() gives them for the container's paths
    cpus        the hardware threads of the session's core
    name        the container's name (name())
    mounts      {"workspace": DIR, "private": DIR, "data": {name: DIR}, "evaluate": DIR or None, "more": {PLACE: PATH}}:
                directories of this machine (of this process: host_path() names them to Docker). They appear at /work and
                /session (writable), at /data/<name> and /tools/evaluate (read-only). more: further files and directories,
                read-only, at places below /opt/dfb and /tools (further_place): what the examiner lays over or beside the
                image's own files. No other place can be asked for
    image       the session image (default: config.SESSION_IMAGE); a name or an id (image_id)
    socket_dir  the directory that holds the socket of the session's gateway and the file of its environment (it appears
                at /run/dfb, read-only); None for a session that has neither
    port        the gateway's port: init.py connects 127.0.0.1:PORT inside the container to the socket in socket_dir.
                None for a session without a model
    env         the session's environment. No variable is written on the command line: write_env(socket_dir, env) has
                written them to the file that init.py is named here (--env), and the session's command starts with
                exactly these. The file must be there and hold this environment (a session never starts with another's,
                or with none where one was meant); none of the variables may carry a credential (keys_in). None: the
                command gets the environment of the container's first process, which is Docker's (a probe)
    umask       the file mode mask the session's command starts with (init.py --umask): a number, or octal digits. None:
                the container's own
    one_stream  the command's standard error is its standard output (init.py --one-stream)
    ends_at     the time, in seconds since 1970, at which the container ends itself if nobody has ended it by then
                (init.py --ends-at): some minutes after the time at which the examiner ends the session. None: never
    exceptions  the `container` field of the agent's description, or None (see the module's first lines)
    labels      labels(run, who), and further ones that begin with `dfb.`
    first       the words of the container's first process that stand before `plan` (default: the session Python of the
                image with /opt/dfb/tools/init.py, its options and `--`); its first word is a program's full path. When it
                is given, `port` is not used, and an environment, a mask, one stream or an end are refused: they are
                init.py's
    pids        the limit on the container's processes and threads (PIDS)
    user        UID:GID (default: this process's own); never root
    nofile      the limit on open files, (soft, hard) (default: this process's own, as a session of this machine has it)
    memory      the limit on the container's memory in gigabytes (LIMITS: --memory, and --memory-swap of the same
                size); None: no limit, as in the published runs
    planned     the session is being planned: its own directories (workspace, private directory, socket_dir) need not be
                there yet, nor the file of its environment. Everything else is checked as for a session that starts, so
                that what would be refused then is refused before anything of the session is made

    Refused (a ValueError) says which argument a session's container is not started with, and why.
    """
    plan = _words(plan, "the session's command line")
    socket_dir, port, env = socket_dir or None, None if port in (None, "") else port, _env(env) or None      # (session.py writes "no port" as an empty text)
    if not isinstance(one_stream, bool) or not isinstance(planned, bool):
        raise Refused("`one_stream` and `planned` are True or False")
    written = first is None and env is not None                          # the file of the environment is looked at below, when its directory has been
    if first is None:
        if socket_dir is None and (port is not None or env is not None):
            raise Refused("a session with a model, or with an environment of its own, has a directory for its gateway's socket and the file of its environment "
                          "(socket_dir): the port alone leads nowhere, and no variable is written on a command line (write_env(socket_dir, env) writes them there)")
        if not plan:
            raise Refused("the session's command line is empty: there is nothing to run in the container")
        first = [PYTHON, "-I", INIT] + (["--env", ENV] if env is not None else []) + (["--umask", _mask(umask)] if umask is not None else [])
        first += (["--one-stream"] if one_stream else []) + (["--ends-at", _ends_at(ends_at)] if ends_at is not None else [])
        first += (["--port", _port(port)] if port is not None else []) + ["--"]
    elif env is not None or umask is not None or one_stream or ends_at is not None:
        raise Refused("the environment, the file mode mask, the one output stream and the end of a session's command are set by init.py, the first process of its "
                      "container: with another first process (`first`) nobody sets them")
    first = _words(first, "the first process of the container")
    if not first or not _PROGRAM.fullmatch(first[0]):
        raise Refused(f"the first process of the container must be named by the full path of its program, not {first[:1]!r}")
    fill = {"<name>": _name(name), "<pids>": _pids(pids), "<cpus>": _cpus(cpus), "<user>": _user(user), "<program>": first[0], "<nofile>": _nofile(nofile), "<core>": _core()}
    pairs = [(option, None if value is None else fill.get(value, value)) for option, value, _ in OPTIONS]
    if memory is not None:
        fill["<memory>"] = _memory(memory)
        pairs += [(option, fill[value]) for option, value, _ in LIMITS]
    pairs += [("--label", f"{k}={v}") for k, v in _labels(labels, _excepted(exceptions)).items()]
    pairs += [("--mount", f"type=bind,src={src},dst={dst}" + ("" if writable else ",readonly")) for src, dst, writable in _mounts(mounts, socket_dir, planned)]
    if written and not planned and not _written(socket_dir, env):
        raise Refused(f"the file of the session's environment ({os.path.basename(ENV)} in the directory of the gateway's socket) is not there, is not its owner's alone, "
                      f"or holds another environment than the one given: write_env(socket_dir, env) writes it, before the command line is made")
    words = docker() + ["run"]
    for option, value in pairs:
        if value is not None and (value.startswith("-") or "\0" in value):       # the last line of defence: every value above begins with a checked word, so
            raise Refused(f"the value of {option} would be read as an option")   # this cannot be; if it ever is, no container starts
        words += [option] if value is None else [option, value]
    return words + [_image(image)] + first[1:] + plan


def ask(words, cpus=None, seconds=30, image=None):
    """One short question to the session image: `words`, a program of the image by its full path and its arguments, run
    in a container of its own that has nothing (no network, no directory of this machine, a root that cannot be
    written, no capability, the examiner's account) and is removed. -> (exit code, what it printed). When it did not
    end with 0: what it or Docker said went wrong instead; the exit code is None when Docker could not be asked or the
    answer did not come within `seconds` (the container is removed then).
    cpus: the hardware threads it runs on (default: those the machine keeps for everything that is no session).
    image: default config.SESSION_IMAGE; a name or an id. The options are those of a session's container (OPTIONS) but
    for the standard input and the workspace, which a question has not."""
    words = _words(words, "the question to the session image")
    if not words or not _PROGRAM.fullmatch(words[0]):
        raise Refused(f"a question to the session image names a program of the image by its full path, not {words[:1]!r}")
    fill = {"<name>": name(None, None), "<pids>": _pids(PIDS), "<cpus>": _cpus(C.SHARED_CORES if cpus is None else cpus), "<user>": _user(None), "<program>": words[0],
            "<nofile>": _nofile(None), "<core>": _core()}
    argv = ["run"]
    for option, value, _ in OPTIONS:
        if option not in ("-i", "--workdir"):
            argv += [option] if value is None else [option, fill.get(value, value)]
    code, out, err = _ask(argv + ["--label", "dfb=1", _image(image)] + words[1:], seconds)
    if code is None:                                                     # (what may have been made is removed, and with it a docker command behind `sudo`,
        remove(fill["<name>"], 30)                                       # which this account cannot end)
        return None, err
    return code, out if code == 0 else (err or out)


# ------------------------------------------------------------------------------------------------ finding and removing
def remove_command(name):
    """The command line that removes a session's container, running or not (for the supervisor, which runs it when a
    session ends for any reason). -v: with the nameless volumes an image may have declared; never a named one."""
    return docker() + ["rm", "-f", "-v", _name(name)]


def remove(name, seconds=60):
    """Remove a session's container, running or not; quiet when it is not there. -> is it gone?
    A container whose first process has ended is being removed by Docker itself (--rm): that is waited for."""
    words = remove_command(name)[len(docker()):]
    until = time.monotonic() + seconds
    while True:
        code, _, err = _ask(words, max(1.0, until - time.monotonic()))
        if code == 0 or "no such container" in err.lower():
            return True
        if "already in progress" not in err or time.monotonic() >= until:
            return False
        time.sleep(0.2)


def ended(name, since, seconds=20):
    """How a session's container ended, by Docker's own record: its events since `since` (seconds since 1970: when the
    session's command was started), asked when that command has ended. The container is gone by then (--rm); the
    daemon keeps the last few hundred events of the machine's containers, so this is asked at once.
    -> None when Docker does not answer. Else a dictionary: "exit_code": what the container's first process ended with
    (None: Docker has no record that the container ended); "killed": the signals it was sent through Docker before it
    ended (`docker kill`, `docker stop`, `docker rm -f`, a daemon that stops its containers), in order; "out_of_memory":
    the kernel ended a process of it for memory in the ten seconds before it ended.
    A session can write none of this. What its program prints and the exit code it ends with are its own choice: a
    program that ends itself with SIGKILL looks, by its exit code alone, like one that was killed."""
    words = ["events", "--since", f"{since:.3f}", "--until", f"{time.time() + 0.2:.3f}", "--filter", "type=container", "--filter", f"container={_name(name)}",
             "--format", "{{json .}}"]
    code, out, _ = _ask(words, seconds)
    if code != 0:
        return None
    events = []
    for line in out.splitlines():
        try:
            e = json.loads(line)
            events.append((str(e["Action"]), dict(e["Actor"]["Attributes"]), int(e.get("timeNano") or 0)))
        except (ValueError, KeyError, TypeError):
            continue
    made = [k for k, e in enumerate(events) if e[0] == "create"]
    events = events[made[-1]:] if made else events                        # the last container of this name (an earlier attempt's was removed before this one began)

    def number(text):
        return int(text) if isinstance(text, str) and text.lstrip("-").isdigit() else None

    died = [k for k, e in enumerate(events) if e[0] == "die"]
    before = events[:died[-1]] if died else events
    at = events[died[-1]][2] if died else max([e[2] for e in events], default=0)
    return dict(exit_code=number(events[died[-1]][1].get("exitCode")) if died else None, killed=[number(e[1].get("signal")) for e in before if e[0] == "kill"],
                out_of_memory=any(e[0] == "oom" and at - 10_000_000_000 <= e[2] <= at for e in before))


def _numbers(text):
    """"16,80" or "0-3,8", as Docker writes the processors of a container -> the set of their numbers."""
    out = set()
    for part in text.replace(" ", "").split(","):
        a, dash, b = part.partition("-")
        if a.isdigit() and (b.isdigit() if dash else True) and 0 <= int(b or a) - int(a) < 65536:
            out.update(range(int(a), int(b or a) + 1))
    return out


def busy_cpus(seconds=20):
    """The processors on which containers of this benchmark's sessions run at this moment: every container that is up
    and carries the label dfb=1, whatever run or examiner started it. -> the set of their numbers; empty when there is
    none, and when Docker does not answer (a machine without Docker has no such container).
    For whoever hands out the cores of sessions (cores.py). A container whose examiner was killed with the session's
    supervisor computes on until it ends itself (init.py --ends-at), on a core whose lock went with the examiner: the
    next session that was given that core shared it."""
    code, out, _ = _ask(["ps", "-q", "--no-trunc", "--filter", "label=dfb=1"], seconds)
    ids = [x for x in out.split() if _NAME.fullmatch(x)] if code == 0 else []
    if not ids:
        return set()
    _, out, _ = _ask(["inspect", "--type", "container", "--format", "{{.State.Running}} {{.HostConfig.CpusetCpus}}"] + ids, seconds)
    busy = set()
    for line in out.splitlines():                                        # (one that ended meanwhile gives no line; the others do)
        running, _, cpus = line.partition(" ")
        if running == "true":
            busy |= _numbers(cpus)
    return busy


def leftovers(run, seconds=30):
    """The session containers of a run that are there, running or not -> their names, sorted. RuntimeError when Docker
    does not answer: no answer must not read as "none"."""
    run = _text(run, "the label of a run")
    code, out, err = _ask(["ps", "-a", "--filter", "label=dfb=1", "--filter", f"label=dfb.run={run}", "--format", "{{.Names}}"], seconds)
    if code != 0:
        said = err if code is None else f"failed ({_last(err)})"
        raise RuntimeError(f"the session containers of the run could not be listed: `{' '.join(docker())} ps` {said}")
    return sorted(out.split())


def remove_leftovers(run, seconds=60):
    """Remove every session container of a run: what an examiner that died left behind, at the next start of the run.
    -> the names that were there. The label must stand for what ONE examiner process runs: a second process that used
    the same label would remove the containers of the first. RuntimeError when one could not be removed."""
    names = leftovers(run)
    left = [n for n in names if not remove(n, seconds)]
    if left:
        raise RuntimeError(f"session containers of an earlier start of the run could not be removed: {', '.join(left)} (`{' '.join(docker())} rm -f NAME`)")
    return names
