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
"""A container of its own for every session (dfbench/container.py): its command line option by option, and what Docker
makes of it.

    python -m pytest tests/test_container.py        or        python tests/test_container.py [WORD ...]

Without Docker: the command line of representative sessions against the table of the design, written out here by hand
(TABLE); that no argument, however hostile, makes a command line with an option that is not in the table, a mount of
the Docker socket or of the kernel's files, a device, a capability or another network; that no variable of a session's
environment is on the command line (they are in a file, for the examiner's account alone, which the container's first
process is named) and none carries a credential; that a session is refused before any of its directories is made; the
paths the Docker daemon is given when the examiner itself runs in a container, by made-up mount tables; that Docker
is always asked with a time limit, and what is said when something is missing (a stand-in for the docker command);
the limit on a session's memory and the time at which a container ends itself; the core limit of a container, which
is the kernel sandbox's (by made-up core patterns); how Docker's record of a container's end is read, and on which
processors containers run (made-up answers).

With Docker (skipped, with the reason, where neither DFB_DOCKER nor `docker` nor `sudo -n docker` answers, or no image of
the benchmark is on the machine): a container started from the command line is looked at from inside (no interface but
loopback, no route, a root that cannot be written, no capability, the cores, the account, the core limit of its first
process, what can be written and what
cannot, the socket of the gateway, its environment as the file holds it and nothing of it in what Docker or the list of
processes shows) and from outside (what Docker itself says the container is); the session's port reaches its
gateway's socket through the container's first process (sandbox/init.py); a question to the image; removing leaves
nothing; what Docker records of a container that ended by itself, was killed from outside or ran out of its memory;
an examiner that runs in a container itself names the machine's directories to Docker. The session image is
used when it is on the machine, else the benchmark's own image, which holds the same and more; the first process and
its relay are this checkout's, laid over the image's own as the examiner lays them.

Every container these tests start carries one label of this process (dfb.test) and is removed by it, whatever happens.
"""
import atexit
import contextlib
import csv
import glob
import json
import os
import re
import resource
import shutil
import socket
import stat
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import support as T  # noqa: E402

from dfbench import __version__  # noqa: E402
from dfbench import config as C  # noqa: E402
from dfbench import container as K  # noqa: E402

# ------------------------------------------------------------------------------------------------ the design's table, by hand
# What every session's container is started with: (option, value). A value in <...> differs from session to session.
DESIGN = (("--rm", None), ("-i", None), ("--name", "<name>"), ("--network", "none"), ("--read-only", None), ("--cap-drop", "ALL"),
          ("--security-opt", "no-new-privileges"), ("--pids-limit", "<pids>"), ("--cpuset-cpus", "<cpus>"), ("--user", "<user>"), ("--hostname", "session"),
          ("--workdir", "/work"))
# What container.py adds to the design's line. Each narrows or pins: the first process whatever the image declares, no
# image from a registry, no second copy of the output, nothing of the machine's resolver, the examiner's own limit on open
# files, and the core limit of the kernel sandbox (--ulimit twice: once for each).
MORE = (("--entrypoint", "<program>"), ("--pull", "never"), ("--log-driver", "none"), ("--dns", "127.0.0.1"), ("--dns-search", "."), ("--ulimit", "<nofile>"),
        ("--ulimit", "<core>"))
REPEATED = ("--label", "--mount")                    # once per label and directory. No variable: a session's environment is never on a command line
LIMITS = (("--memory", "<memory>"), ("--memory-swap", "<memory>"))      # only where the machine names a limit on a session's memory: both, with the same number of bytes
TABLE = {o: v for o, v in DESIGN + MORE}
TIMES = {o: [x for x, _ in DESIGN + MORE].count(o) for o in TABLE}      # how often an option of the table stands on a command line: once, the limits once each
PLACES = {"/work": True, "/session": True, "/tools/evaluate": False, "/run/dfb": False}     # where a directory can appear, and whether it can be written
ELSEWHERE = r"(/data|/opt/dfb|/tools)(/[A-Za-z0-9][A-Za-z0-9._+-]*)+"                       # ... and, read-only: data, and what is laid over or beside the image's files
SOCKETS = ("/var/run/docker.sock", "/run/docker.sock", "/var/run/containerd/containerd.sock", "/run/containerd/containerd.sock")
NO_KEY = "none-the-gateway-holds-the-credentials"
INIT = ["-I", "/opt/dfb/tools/init.py"]              # the words of the first process after its program: init.py, loading nothing of the account's
ENV = "/run/dfb/env.json"                            # where the first process reads the session's environment
TOKEN = f"{os.getpid()}-{os.urandom(4).hex()}"       # the label of the containers this process starts


def split(argv):
    """A `docker run` command line -> ({option: [values]}, image, the words after the image), read as Docker reads it: an
    option of the table with its value or without one, then the first word that is no option is the image. An option
    that is not in the table fails here."""
    n = len(K.docker())
    assert argv[:n] == K.docker() and argv[n] == "run", argv[:n + 1]
    options, k = {}, n + 1
    while k < len(argv) and argv[k].startswith("-"):
        o = argv[k]
        assert o in TABLE or o in REPEATED or o in dict(LIMITS), f"an option that the design's table does not have: {o!r}"
        takes = o in REPEATED or o in dict(LIMITS) or TABLE[o] is not None
        assert not takes or k + 1 < len(argv), f"{o} has no value"
        options.setdefault(o, []).append(argv[k + 1] if takes else None)
        k += 2 if takes else 1
    assert k < len(argv), "the command line names no image"
    return options, argv[k], argv[k + 1:]


def holds(directory, path):
    return path == directory or path.startswith(directory.rstrip("/") + "/")


def safe(argv):
    """Fails unless the command line gives a container what the design's table gives, and nothing else: no option that is
    not in the table, and so no variable (-e, --env, --env-file) either.
    -> dict(argv, options, image, rest, labels={key: value}, mounts={place: (directory, writable)})"""
    assert all(isinstance(w, str) and "\0" not in w for w in argv)
    options, image, rest = split(argv)
    for o, v in TABLE.items():                                           # every option of the table once (--ulimit: once for each of its two limits), the fixed ones with the table's value
        assert len(options.get(o, [])) == TIMES[o], f"{o}: {options.get(o)}"
        assert v is None or v.startswith("<") or options[o] == [v], f"{o} {options[o]}"
    for o, values in options.items():
        assert all(v is None or not v.startswith("-") for v in values), f"a value of {o} that Docker could read as an option: {values}"
    assert re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]+", options["--name"][0])
    assert re.fullmatch(r"[1-9][0-9]*", options["--pids-limit"][0])
    assert re.fullmatch(r"[0-9]+(,[0-9]+)*", options["--cpuset-cpus"][0])
    assert re.fullmatch(r"[1-9][0-9]*:[0-9]+", options["--user"][0]), f"root, or no account: {options['--user']}"
    assert options["--entrypoint"][0].startswith("/")
    limit = re.fullmatch(r"nofile=([1-9][0-9]*):([1-9][0-9]*)", options["--ulimit"][0])
    assert limit and int(limit.group(1)) <= int(limit.group(2)), f"a limit that is not the one on open files, or none at all: {options['--ulimit']}"
    # the core limit: 0 (no core file) or 1 (at which a machine that pipes such memory to a program starts none), soft and hard alike; never more, never none
    assert options["--ulimit"][1] in ("core=0:0", "core=1:1"), f"a second limit that is not the core limit of the kernel sandbox: {options['--ulimit']}"
    assert re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._/:@-]*", image), image
    memory = [options.get(o, []) for o, _ in LIMITS]                      # a limit on memory: none, or both options once with one number of bytes (no swap beyond it)
    assert memory == [[], []] or (memory[0] == memory[1] and len(memory[0]) == 1 and re.fullmatch(r"[1-9][0-9]{6,}", memory[0][0])), f"a limit on memory that is none, or half of one: {memory}"
    labels = dict(x.split("=", 1) for x in options.get("--label", []))
    assert labels.get("dfb") == "1" and all(k == "dfb" or k.startswith("dfb.") for k in labels) and all("\n" not in v for v in labels.values()), labels
    mounts = {}
    for value in options.get("--mount", []):
        assert "\n" not in value and "\r" not in value
        fields = next(csv.reader([value]))                               # (Docker reads the value as one line of fields with commas between them)
        assert len(fields) in (3, 4) and fields[0] == "type=bind" and fields[1].startswith("src=") and fields[2].startswith("dst=") and fields[3:] in ([], ["readonly"]), value
        src, dst, writable = fields[1][4:], fields[2][4:], not fields[3:]
        assert src.startswith("/") and src != "/" and os.path.normpath(src) == src, src
        assert not any(holds(place, src) for place in ("/dev", "/proc", "/sys")), f"a device or a file of the kernel: {src}"
        assert not any(holds(src, s) for s in SOCKETS), f"the socket of the container runtime is in {src}"
        assert dst in PLACES or (re.fullmatch(ELSEWHERE, dst) and not holds("/tools/evaluate", dst)), dst
        assert writable == PLACES.get(dst, False), f"{dst} writable: {writable}"
        assert dst not in mounts, f"{dst} twice"
        mounts[dst] = (src, writable)
    assert "/work" in mounts and "/session" in mounts
    return dict(argv=argv, options=options, image=image, rest=rest, labels=labels, mounts=mounts)


def written(directory):
    """The environment of a session as the file in the directory of its gateway's socket holds it; fails unless the file
    is a plain one of this account, for this account alone."""
    path = os.path.join(directory, "env.json")
    st = os.lstat(path)
    assert stat.S_ISREG(st.st_mode) and stat.S_IMODE(st.st_mode) == 0o600 and st.st_uid == os.getuid(), f"{path}: mode {stat.S_IMODE(st.st_mode):o}, a file: {stat.S_ISREG(st.st_mode)}"
    with open(path) as f:
        return json.load(f)


def places(name):
    """The directories of a made-up session, in a fresh directory of the test. -> (that directory, the arguments of command())"""
    d = T.scratch(name)
    for x in ("ws", "private/home", "private/cfg", "private/tmp", "pdb", "db", "evaluate", "net"):
        os.makedirs(os.path.join(d, x))
    return d, dict(plan=["/usr/bin/python3", "/opt/dfb/tools/llsandbox.py", "--rwx", "/work", "--", "/opt/dfb/agents/claude", "-p", "the task, with --words and\ntwo lines"],
                   cpus=[60, 124], name="dfb-0123456789ab", image="dream-folding-bench-session:1.0.0", user="1000:1000", labels=K.labels("the run", "t007"),
                   mounts=dict(workspace=d + "/ws", private=d + "/private", data={"pdb": d + "/pdb", "seqdb/UniRef30_2023_02": d + "/db"}, evaluate=d + "/evaluate"),
                   socket_dir=d + "/net", port=41234, env={"PATH": "/opt/dfb/session-python/bin:/usr/bin:/bin", "HOME": "/session/home"})


def command(kw, **more):
    """The command line of the made-up session. Its environment is written first where the container's first process
    reads it, as session.py does (what cannot be written is refused by command() in the same words)."""
    kw = dict(kw, **more)
    if isinstance(kw.get("env"), dict) and kw["env"] and isinstance(kw.get("socket_dir"), str) and os.path.isdir(kw["socket_dir"]) and kw.get("planned") is not True:
        try:
            K.write_env(kw["socket_dir"], kw["env"])
        except K.Refused:
            pass
    return K.command(kw.pop("plan"), **kw)


def core_here():
    """The core limit a session's container is given on this machine, as --ulimit takes it, worked out here from the
    kernel's own file: 1 where the machine pipes the memory of a process that dies of a signal to a program (and where
    the file cannot be read), else 0."""
    try:
        with open("/proc/sys/kernel/core_pattern", "rb") as f:
            n = 1 if f.read(1) == b"|" else 0
    except OSError:
        n = 1
    return f"core={n}:{n}"


def without_env(kw):
    """The made-up session without an environment of its own, for a command line that has no directory at /run/dfb."""
    return dict(kw, env=None)


def refused(kw, *words, **more):
    """The refusal of a command line that must not be made: its message, which holds every one of `words`."""
    try:
        argv = command(kw, **more)
    except K.Refused as ex:
        assert len(str(ex)) > 40 and all(w in str(ex) for w in words), f"the refusal does not say what is wrong ({words}): {ex}"
        return str(ex)
    raise AssertionError(f"a command line was made of {more}: {argv}")


@contextlib.contextmanager
def docker_is(cmd):
    """The docker command of this process, for the time of a test."""
    old = list(C.DOCKER)
    C.DOCKER[:] = list(cmd)
    try:
        yield
    finally:
        C.DOCKER[:] = old


@contextlib.contextmanager
def mounted(table):
    """As if this process ran in a container with these mounts (None: in none)."""
    old = dict(K._own)
    K._own.update(asked=True, table=table)
    try:
        yield
    finally:
        K._own.update(old)


# ------------------------------------------------------------------------------------------------ without Docker: the settings
def test_the_three_settings_and_where_they_come_from():
    d = T.scratch("container_settings")
    ask = "import json; from dfbench import config as C; print('SETTINGS ' + json.dumps([C.ISOLATION, C.DOCKER, C.SESSION_IMAGE]))"

    def settings(env=None, machine=None):
        with open(os.path.join(d, "machine.json"), "w") as f:
            json.dump(machine or {}, f)
        e = dict({"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PYTHONPATH": T.REPO, "PYTHONDONTWRITEBYTECODE": "1", "DFB_MACHINE": os.path.join(d, "machine.json")}, **(env or {}))
        r = subprocess.run([sys.executable, "-c", ask], cwd=d, env=e, capture_output=True, text=True, timeout=120)
        assert r.returncode == 0 and r.stdout.startswith("SETTINGS "), r.stderr[-800:]
        return json.loads(r.stdout[9:])

    assert settings() == ["sandbox", ["docker"], f"dream-folding-bench-session:{__version__}"], "the way of the published results, plain docker, the image of this version"
    assert settings(env=dict(ISOLATION="container", DFB_DOCKER="sudo -n docker", DFB_SESSION_IMAGE="registry.example.org/dfb-session:7")) \
        == ["container", ["sudo", "-n", "docker"], "registry.example.org/dfb-session:7"]
    assert settings(machine=dict(ISOLATION="container", DFB_DOCKER="sudo -n docker", DFB_SESSION_IMAGE="mine:1")) == ["container", ["sudo", "-n", "docker"], "mine:1"], "the machine file"
    assert settings(env=dict(DFB_DOCKER="docker"), machine=dict(DFB_DOCKER="sudo -n docker"))[1] == ["docker"], "the environment wins over the machine file"
    assert settings(env=dict(DFB_DOCKER='"/opt/a place/docker" --host unix:///x'))[1] == ["/opt/a place/docker", "--host", "unix:///x"], "words as a shell would split them"
    with docker_is(["sudo", "-n", "docker"]):
        assert K.docker() == ["sudo", "-n", "docker"] and K.docker() is not C.DOCKER


# ------------------------------------------------------------------------------------------------ without Docker: the command line
def test_the_list_of_options_is_the_designs_table_each_with_its_reason():
    assert [(o, v) for o, v, _ in K.OPTIONS] == list(DESIGN + MORE), "container.py's list of options against the table written out in this file, in order"
    assert all(isinstance(why, str) and len(why) > 30 for _, _, why in K.OPTIONS), "every option has its reason beside it"
    assert [o for o, _ in K.REPEATED] == list(REPEATED) and all(len(why) > 30 for _, why in K.REPEATED)
    never = ("--privileged", "--cap-add", "--device", "-v", "--volume", "--volumes-from", "--pid", "--ipc", "--uts", "--userns", "--net", "--publish", "-p", "-P", "--gpus",
             "--group-add", "--cgroupns", "--device-cgroup-rule", "--add-host", "--link", "--sysctl", "--tmpfs", "--runtime", "-t", "--tty", "-d", "--detach",
             "-e", "--env", "--env-file")
    assert not {o for o, _, _ in K.OPTIONS} & set(never) and not {o for o, _ in K.REPEATED} & set(never)
    assert [v for o, v, _ in K.OPTIONS if o == "--ulimit"] == ["<nofile>", "<core>"], \
        "two limits are set: the one on open files, the examiner's own, and the core limit of the kernel sandbox (no other limit of a container is touched)"
    assert K.PIDS >= 1024, "a limit that no honest session meets"
    assert [(o, v) for o, v, _ in K.LIMITS] == list(LIMITS) and all(len(why) > 30 for _, _, why in K.LIMITS), "the two options of a limit on memory, written only where one is set"
    assert not {o for o, _, _ in K.LIMITS} & (set(never) | {o for o, _, _ in K.OPTIONS}) and K.EXCEPTIONS == ("listen", "proc", "pty")
    assert (K.WORK, K.PRIVATE, K.EVALUATE, K.SOCKETS, K.SOCKET, K.DATA) == ("/work", "/session", "/tools/evaluate", "/run/dfb", "/run/dfb/gateway.sock", "/data")
    assert (K.PYTHON, K.INIT, K.ENV) == ("/opt/dfb/session-python/bin/python", "/opt/dfb/tools/init.py", ENV) and K.DESCRIPTIONS == "/opt/dfb/descriptions"


def test_the_check_of_these_tests_fails_on_what_no_container_may_have():
    """safe() is what every command line of these tests is held against: it must fail on each thing a session's container is never given."""
    d, kw = places("container_check")
    good = command(kw)
    safe(good)
    at = good.index("--label")                                           # (the repeated options begin here)

    def changed(old, new):
        k = good.index(old[0])
        assert good[k:k + len(old)] == old
        return good[:k] + new + good[k + len(old):]

    def core(new):                                                       # the command line with other words where its core limit stands
        k = good.index(core_here()) - 1
        assert good[k] == "--ulimit"
        return good[:k] + new + good[k + 2:]

    bad = {"--privileged": good[:at] + ["--privileged"] + good[at:], "a capability": good[:at] + ["--cap-add", "SYS_ADMIN"] + good[at:],
           "a device": good[:at] + ["--device", "/dev/kvm"] + good[at:], "the machine's network": changed(["--network", "none"], ["--network", "host"]),
           "no network option": changed(["--network", "none"], []), "a root that can be written": changed(["--read-only"], []),
           "capabilities kept": changed(["--cap-drop", "ALL"], []), "root": changed(["--user", "1000:1000"], ["--user", "0:0"]),
           "root by name": changed(["--user", "1000:1000"], ["--user", "root"]),
           "privileges to gain": changed(["--security-opt", "no-new-privileges"], ["--security-opt", "seccomp=unconfined"]),
           "a second security option": good[:at] + ["--security-opt", "apparmor=unconfined"] + good[at:],
           "the socket by -v": good[:at] + ["-v", "/var/run/docker.sock:/var/run/docker.sock"] + good[at:],
           "the socket": good[:at] + ["--mount", "type=bind,src=/var/run/docker.sock,dst=/data/x,readonly"] + good[at:],
           "the socket's directory": good[:at] + ["--mount", "type=bind,src=/var/run,dst=/data/x,readonly"] + good[at:],
           "the whole machine": good[:at] + ["--mount", "type=bind,src=/,dst=/data/x,readonly"] + good[at:],
           "devices as data": good[:at] + ["--mount", "type=bind,src=/dev,dst=/data/x,readonly"] + good[at:],
           "data that can be written": good[:at] + ["--mount", f"type=bind,src={d}/pdb,dst=/data/x"] + good[at:],
           "a place of its own": good[:at] + ["--mount", f"type=bind,src={d}/pdb,dst=/etc,readonly"] + good[at:],
           "a place above /data": good[:at] + ["--mount", f"type=bind,src={d}/pdb,dst=/data/../work/x,readonly"] + good[at:],
           "a place in the evaluator programs": good[:at] + ["--mount", f"type=bind,src={d}/pdb,dst=/tools/evaluate/evaluate.py,readonly"] + good[at:],
           "a tool that can be written": good[:at] + ["--mount", f"type=bind,src={d}/pdb,dst=/opt/dfb/tools/view"] + good[at:],
           "a file of the system": good[:at] + ["--mount", f"type=bind,src={d}/pdb,dst=/usr/bin,readonly"] + good[at:],
           "a volume": good[:at] + ["--mount", "type=volume,src=v,dst=/data/x"] + good[at:], "a memory file system": good[:at] + ["--tmpfs", "/tmp"] + good[at:],
           "a mount that spreads": good[:at] + ["--mount", f"type=bind,src={d}/pdb,dst=/data/x,readonly,bind-propagation=rshared"] + good[at:],
           "a key": good[:at] + ["-e", "OPENAI_API_KEY=sk-0123456789"] + good[at:], "a group": good[:at] + ["--group-add", "docker"] + good[at:],
           "a variable": good[:at] + ["-e", "PATH=/usr/bin"] + good[at:], "a variable by its name": good[:at] + ["-e", "PATH"] + good[at:],
           "a variable in one word": good[:at] + ["--env=PATH=/usr/bin"] + good[at:], "a file of variables": good[:at] + ["--env-file", d + "/net/env.json"] + good[at:],
           "memory without its bound on swap": good[:at] + ["--memory", "1073741824"] + good[at:],
           "swap beyond the limit on memory": good[:at] + ["--memory", "1073741824", "--memory-swap", "2147483648"] + good[at:],
           "swap without a limit": good[:at] + ["--memory", "1073741824", "--memory-swap", "-1"] + good[at:],
           "a limit on memory twice": good[:at] + ["--memory", "1073741824", "--memory-swap", "1073741824"] * 2 + good[at:],
           "no limit on open files": changed(["--ulimit", good[good.index("--ulimit") + 1]], ["--ulimit", "nofile=-1:-1"]),
           "another limit": changed(["--ulimit", good[good.index("--ulimit") + 1]], ["--ulimit", "nproc=100000:100000"]),
           "a third limit": good[:at] + ["--ulimit", "core=-1"] + good[at:], "no limit named": changed(["--ulimit", good[good.index("--ulimit") + 1]], []),
           "a core limit without a bound": core(["--ulimit", "core=-1:-1"]), "a core limit of a size at which a core file is written": core(["--ulimit", "core=1073741824:1073741824"]),
           "a core limit that can be raised": core(["--ulimit", "core=0:1"]), "no core limit": core([]), "a limit on processes in its place": core(["--ulimit", "nproc=100:100"]),
           "the machine's processes": good[:at] + ["--pid", "host"] + good[at:], "a terminal": good[:at] + ["-t"] + good[at:],
           "an option in one word": good[:at] + ["--network=host"] + good[at:],
           "no limit on processes": changed(["--pids-limit", "4096"], ["--pids-limit", "-1"]), "every processor": changed(["--cpuset-cpus", "60,124"], ["--cpuset-cpus", ""]),
           "an image from a registry": changed(["--pull", "never"], ["--pull", "always"]), "no workspace": changed(["--mount", f"type=bind,src={d}/ws,dst=/work"], []),
           "an option as the image": good[:good.index("dream-folding-bench-session:1.0.0")] + ["--privileged"] + good[good.index("dream-folding-bench-session:1.0.0"):]}
    for what, argv in bad.items():
        try:
            safe(argv)
        except AssertionError:
            continue
        raise AssertionError(f"the check of these tests lets through: {what}")


def test_an_open_book_session_with_a_model_option_by_option():
    d, kw = places("container_open_book")
    kw["env"].update(ANTHROPIC_VERTEX_BASE_URL="http://127.0.0.1:41234/SECRETSECRET/v1", ANTHROPIC_API_KEY=NO_KEY, HHLIB="/opt/dfb/search", OMP_NUM_THREADS="2",
                     GIT_AUTHOR_EMAIL="t007@bench", ODD='two words, a comma: a colon = "quotes"\nand a second line')
    argv = command(kw)
    c = safe(argv)
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    expected = {"--rm": None, "-i": None, "--name": "dfb-0123456789ab", "--network": "none", "--read-only": None, "--cap-drop": "ALL", "--security-opt": "no-new-privileges",
                "--pids-limit": "4096", "--cpuset-cpus": "60,124", "--user": "1000:1000", "--hostname": "session", "--workdir": "/work",
                "--entrypoint": "/opt/dfb/session-python/bin/python", "--pull": "never", "--log-driver": "none", "--dns": "127.0.0.1", "--dns-search": ".",
                "--ulimit": [f"nofile={soft}:{hard}", core_here()]}       # (the limit of this process: what a session of this machine has; the core limit by this machine's kernel)
    assert set(expected) == set(TABLE)
    for option, value in expected.items():                               # the design's table, option by option
        assert c["options"][option] == (value if isinstance(value, list) else [value]), f"{option}: {c['options'][option]}, not {value}"
    assert set(c["options"]) == set(TABLE) | set(REPEATED), "and no option besides"
    assert c["labels"] == {"dfb": "1", "dfb.run": "the run", "dfb.session": "t007"}
    assert c["mounts"] == {"/work": (d + "/ws", True), "/session": (d + "/private", True), "/data/pdb": (d + "/pdb", False), "/data/seqdb/UniRef30_2023_02": (d + "/db", False),
                           "/tools/evaluate": (d + "/evaluate", False), "/run/dfb": (d + "/net", False)}, c["mounts"]
    assert c["options"]["--mount"][0] == f"type=bind,src={d}/ws,dst=/work" and c["options"]["--mount"][2] == f"type=bind,src={d}/pdb,dst=/data/pdb,readonly"
    assert written(d + "/net") == kw["env"], "every variable of the session is in the file the container's first process reads, as it is"
    words = " ".join(argv)
    assert not [k for k, v in kw["env"].items() if f"{k}={v}" in argv or (len(v) > 7 and v in words)], "no value of the session's environment is in a word of the command line"
    assert "SECRETSECRET" not in words and "second line" not in words and NO_KEY not in words
    assert c["image"] == "dream-folding-bench-session:1.0.0"
    assert c["rest"] == INIT + ["--env", ENV, "--port", "41234", "--"] + kw["plan"], \
        "init.py with the file of the environment and the gateway's port, then the session's own command line, word for word"
    assert argv[:len(K.docker()) + 3] == K.docker() + ["run", "--rm", "-i"]
    assert command(kw) == argv, "the same arguments give the same command line"
    assert safe(command(kw, port="41234"))["rest"] == c["rest"], "the port as the gateway's port file gives it: a text"
    # as session.py starts a session: the examiner's file mode mask, and one stream out of the container
    for mask, word in (("0002", "0002"), ("22", "0022"), (0o27, "0027"), (0, "0000"), ("0777", "0777")):
        assert safe(command(kw, umask=mask, one_stream=True))["rest"] == INIT + ["--env", ENV, "--umask", word, "--one-stream", "--port", "41234", "--"] + kw["plan"], mask
    assert safe(command(kw, one_stream=True))["rest"] == INIT + ["--env", ENV, "--one-stream", "--port", "41234", "--"] + kw["plan"]
    for mask in ("8", "0o22", "00022", "", "-1", 0o1000, -1, 1.5, True, [2], "rw"):
        refused(kw, "file mode mask", umask=mask)
    for one in ("yes", 1, None, []):
        refused(kw, "one_stream", one_stream=one)
    # the limit on open files: this process's own unless another is named; "no limit" is the most the kernel lets a process have
    assert safe(command(kw, nofile=(1024, 4096)))["options"]["--ulimit"] == ["nofile=1024:4096", core_here()]
    assert safe(command(kw, nofile=[7, 7]))["options"]["--ulimit"] == ["nofile=7:7", core_here()]
    with open("/proc/sys/fs/nr_open") as f:
        most = int(f.read())
    assert safe(command(kw, nofile=(1024, -1)))["options"]["--ulimit"] == [f"nofile=1024:{most}", core_here()]
    assert safe(command(kw, nofile=(-1, -1)))["options"]["--ulimit"] == [f"nofile={most}:{most}", core_here()]
    for limit in ((0, 0), (10, 5), (1024,), (1, 2, 3), "1024:4096", 1024, (1.5, 2), (True, True), ("1024", "4096"), [None, None]):
        refused(kw, "open files", nofile=limit)
    # the defaults: the image of this code, the examiner's account
    kw2 = {k: v for k, v in kw.items() if k not in ("image", "user")}
    if os.getuid() == 0:
        refused(kw2, "must not be root")
    else:
        c = safe(command(kw2))
        assert c["image"] == C.SESSION_IMAGE and c["options"]["--user"] == [f"{os.getuid()}:{os.getgid()}"]
    assert safe(command(kw, image="sha256:" + "ab" * 32))["image"] == "sha256:" + "ab" * 32, "an image by its id"
    assert safe(command(kw, cpus=(124, 60, 60)))["options"]["--cpuset-cpus"] == ["60,124"] and safe(command(kw, pids=512))["options"]["--pids-limit"] == ["512"]


def test_a_closed_book_session_without_a_model():
    d, kw = places("container_closed_book")
    env = kw["env"]
    kw.update(mounts=dict(workspace=d + "/ws", private=d + "/private"), socket_dir=None, port=None, labels=None, env=None)
    c = safe(command(kw))
    assert c["mounts"] == {"/work": (d + "/ws", True), "/session": (d + "/private", True)}, "no data, no evaluator programs, no socket: its two directories and nothing else"
    assert c["rest"] == INIT + ["--"] + kw["plan"], "no port: init.py opens no way to a gateway; no environment of its own: the command gets the first process's"
    assert c["labels"] == {"dfb": "1"}
    for o, v in DESIGN:
        assert len(c["options"][o]) == 1 and (v is None or v.startswith("<") or c["options"][o] == [v]), o
    assert safe(command(kw, mounts=dict(workspace=d + "/ws", private=d + "/private", data={}, evaluate=None), socket_dir="", port=""))["mounts"] == c["mounts"]
    # an evaluator without data
    assert set(safe(command(kw, mounts=dict(workspace=d + "/ws", private=d + "/private", evaluate=d + "/evaluate")))["mounts"]) == {"/work", "/session", "/tools/evaluate"}
    # a session without a model as session.py starts it: its environment in a file, in the directory that a gateway's socket would lie in, and no port
    c = safe(command(kw, socket_dir=d + "/net", env=env, umask="0022", one_stream=True))
    assert c["rest"] == INIT + ["--env", ENV, "--umask", "0022", "--one-stream", "--"] + kw["plan"] and c["mounts"]["/run/dfb"] == (d + "/net", False) and written(d + "/net") == env
    assert safe(command(kw, socket_dir=d + "/net"))["rest"] == INIT + ["--"] + kw["plan"], "(the directory alone: nothing is read from it)"
    # a port, or an environment, without that directory: the port would lead nowhere, and no variable is written anywhere else
    refused(kw, "socket_dir", "port", port=41234)
    said = refused(kw, "socket_dir", "write_env", env=env)
    assert not [v for v in env.values() if len(v) > 7 and v in said], "a refusal says nothing of what the environment holds"
    refused(kw, "empty", plan=[])
    # another first process (the tests with Docker use it): its words stand where init.py's would, the session's words follow
    c = safe(command(kw, first=["/bin/sh", "-c", "echo 1; exec \"$@\"", "--"], socket_dir=d + "/net"))
    assert c["options"]["--entrypoint"] == ["/bin/sh"] and c["rest"] == ["-c", "echo 1; exec \"$@\"", "--"] + kw["plan"] and "/run/dfb" in c["mounts"]
    assert safe(command(kw, first=["/bin/true"], plan=[]))["rest"] == []
    # ... but what init.py does for a session's command, nobody does then: asked for all the same, it is refused and not dropped
    for more in (dict(env=env, socket_dir=d + "/net"), dict(umask="0022"), dict(one_stream=True)):
        refused(kw, "init.py", "first", first=["/bin/sh", "-c", "exec \"$@\"", "--"], **more)


def test_the_environment_of_a_session_is_in_a_file_of_its_owner_and_in_no_command_line():
    """A value written as `-e NAME=VALUE` stands in the list of processes for as long as the session lasts, where every
    account of the machine reads it, and in the log of `sudo`: the address of the session's gateway, with the session's
    secret in it, is such a value. write_env() writes the environment to a file instead, for this account alone, and
    command() names that file to the container's first process, after seeing that it holds what was given."""
    d, kw = places("container_env")
    net = d + "/net"
    env = {"PATH": "/opt/dfb/session-python/bin:/usr/bin:/bin", "ANTHROPIC_VERTEX_BASE_URL": "http://127.0.0.1:41234/THE-SECRET-OF-THE-SESSION/v1", "ANTHROPIC_API_KEY": NO_KEY,
           "TASK": "Predict the structure of this chain.\nMKVLA ...\n", "EMPTY": "", "NOT_ASCII": "caf\u00e9 \u4e2d\u6587", "NO_TEXT": os.fsdecode(b"\xff\xfe raw"),
           "ODD": 'two words, a comma: a colon = "quotes" $HOME `id` --privileged'}
    for mask in (0o022, 0o002, 0, 0o777):                                # for its owner alone, whatever the mask of this process is
        old = os.umask(mask)
        try:
            path = K.write_env(net, env)
        finally:
            os.umask(old)
        assert path == net + "/env.json" and written(net) == env, f"with the mask {mask:o}"
    with open(path, "rb") as f:
        text = f.read()
    assert text.isascii() and json.loads(text) == env and os.fsencode(json.loads(text)["NO_TEXT"]) == b"\xff\xfe raw", "every value comes back as it was, byte for byte"
    argv = command(kw, env=env)
    c = safe(argv)
    assert c["rest"][:4] == INIT + ["--env", ENV] and c["mounts"]["/run/dfb"] == (net, False), "the first process is named the file, in a directory that is mounted read-only"
    for value in ("THE-SECRET-OF-THE-SESSION", "41234/", "Predict", "MKVLA", "caf", "quotes", NO_KEY, "raw"):
        assert not [w for w in argv if value in w], f"a value of the session's environment is on the command line: {value}"
    assert not [w for w in argv if w.split("=", 1)[0] in env and "=" in w], "nor a variable by its name"
    # the command line is made only when the file is there, is this account's alone, and holds what was given
    other = dict(env, TASK="another task")
    for what, change in (("another environment", lambda: K.write_env(net, other)), ("one variable less", lambda: K.write_env(net, {k: v for k, v in env.items() if k != "EMPTY"})),
                         ("readable by the group", lambda: (K.write_env(net, env), os.chmod(path, 0o640))), ("readable by all", lambda: (K.write_env(net, env), os.chmod(path, 0o604))),
                         ("no file", lambda: os.remove(path)), ("no JSON", lambda: open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w").write("PATH=/usr/bin")),
                         ("a directory", lambda: (os.path.lexists(path) and os.remove(path), os.mkdir(path)))):
        change()
        try:
            K.command(kw["plan"], **{k: v for k, v in dict(kw, env=env).items() if k != "plan"})
            raise AssertionError(f"a command line was made with {what} in the file of the environment")
        except K.Refused as ex:
            assert "env.json" in str(ex) and "write_env" in str(ex) and "THE-SECRET" not in str(ex) and "Predict" not in str(ex), f"{what}: {ex}"
        if os.path.isdir(path):
            os.rmdir(path)
    # a file an earlier session left is replaced, never written through: a link there leads to a file that stays as it was
    kept = os.path.join(d, "kept.txt")
    with open(kept, "w") as f:
        f.write("a file of the examiner")
    os.symlink(kept, path)
    K.write_env(net, env)
    assert open(kept).read() == "a file of the examiner" and not os.path.islink(path) and written(net) == env
    # what is checked before anything is written: names, values, credentials, the directory
    for bad, word in (({"A B": "x"}, "letters"), ({"1A": "x"}, "letters"), ({"": "x"}, "letters"), ({"A=B": "x"}, "letters"), ({"A": 1}, "text"), ({"A": None}, "text"),
                      ({"A": "x\0y"}, "text"), ({"A": b"x"}, "text"), ({7: "x"}, "letters"), ("PATH=/usr/bin", "dictionary"), (["PATH=/usr/bin"], "dictionary"),
                      ({"OPENAI_API_KEY": "sk-0123456789"}, "credential")):
        K.write_env(net, env)
        try:
            K.write_env(net, bad)
            raise AssertionError(f"{bad!r} was written as the environment of a session")
        except K.Refused as ex:
            assert word in str(ex) and "sk-0123456789" not in str(ex), ex
        assert written(net) == env, "what is refused changes nothing"
    for nowhere in (d + "/missing", d + "/a_file_not_a_directory", "", None, 7):
        try:
            K.write_env(nowhere, env)
            raise AssertionError(f"the environment was written into {nowhere!r}")
        except K.Refused as ex:
            assert "directory" in str(ex)
    assert K.write_env(net, {}) == path and written(net) == {}, "(an environment without a variable is one)"
    assert ENV not in safe(command(kw, env={}))["rest"] and ENV not in safe(command(kw, env=None))["rest"], "none given: the command gets what the container's first process has"


def test_a_session_is_refused_before_its_directories_are_made():
    """session.py asks for the command line once before it makes anything of a session (planned=True): the session's own
    directories are not there yet, and what would be refused when the session starts is refused then. A run directory
    whose path Docker's mount syntax cannot carry was found only when the first session's directories had been made."""
    d, kw = places("container_planned")
    for name in ("a,b", "a:b", 'a"b', "plain"):
        os.makedirs(os.path.join(d, name))
    env = kw["env"]

    def session_in(run, **more):                                         # the directories of a session of the run `run`, none of them made yet
        wd = os.path.join(d, run, "sessions", "t000")
        return dict(kw, mounts=dict(kw["mounts"], workspace=wd, private=wd + ".private"), socket_dir=wd + ".trace/net", env=env, **more)

    c = safe(command(session_in("plain", planned=True)))
    wd = os.path.join(d, "plain", "sessions", "t000")
    assert c["mounts"]["/work"] == (wd, True) and c["mounts"]["/session"] == (wd + ".private", True) and c["mounts"]["/run/dfb"] == (wd + ".trace/net", False)
    assert c["rest"][:4] == INIT + ["--env", ENV] and not os.path.exists(os.path.join(d, "plain", "sessions")), "planned: the command line of the session to come; nothing is made"
    assert command(session_in("plain", planned=True)) == command(dict(session_in("plain", planned=True), env=dict(env, MORE="x"))), "(the values are in no word of it)"
    refused(session_in("plain"), "not there")                            # a session that starts: its directories must be there
    for run, sign in (("a,b", "','"), ("a:b", "':'"), ('a"b', "'\"'")):
        said = refused(session_in(run, planned=True), sign, "path", "the workspace")
        assert not os.path.exists(os.path.join(d, run, "sessions")), f"{run}: refused, and nothing made"
    os.symlink(os.path.join(d, "a,b"), os.path.join(d, "link"))          # a plain name that leads there: what counts is what would be mounted
    refused(session_in("link", planned=True), "','")
    # only the session's own directories may be missing: its data, its evaluator programs and what is laid in besides are given, and must be there
    plain = session_in("plain", planned=True)
    refused(dict(plain, mounts=dict(plain["mounts"], data={"pdb": d + "/missing"})), "not there")
    refused(dict(plain, mounts=dict(plain["mounts"], evaluate=d + "/missing")), "not there")
    refused(dict(plain, mounts=dict(plain["mounts"], more={"/tools/agent": d + "/missing"})), "not there")
    # ... and everything else is refused as for a session that starts
    refused(plain, "credential", env=dict(env, OPENAI_API_KEY="sk-0123456789"))
    refused(plain, "container runtime", mounts=dict(plain["mounts"], workspace="/var/run"))
    refused(dict(plain, mounts=dict(plain["mounts"], private=plain["mounts"]["workspace"])), "one directory")
    refused(plain, "name", name="--privileged")
    with open(os.path.join(d, "a_file"), "w") as f:
        f.write("x")
    assert "a file" in refused(dict(plain, mounts=dict(plain["mounts"], workspace=os.path.join(d, "a_file"))), "directories only"), "what is there in its place must be a directory"
    for value in ("yes", 1, None):
        refused(plain, "planned", planned=value)


def test_each_exception_is_a_label_and_no_option():
    d, kw = places("container_exceptions")
    plain = command(kw)
    for asked, names in (({"devices": ["pty"]}, "pty"), ({"proc": True}, "proc"), ({"devices": ["pty"], "proc": True}, "proc,pty"),
                         ({"proc": True, "devices": ["pty", "pty"]}, "proc,pty"), ({"listen": True}, "listen"), ({"devices": ["pty"], "listen": True}, "listen,pty"),
                         ({"listen": True, "proc": True, "devices": ["pty"]}, "listen,proc,pty"), ({"listen": True, "proc": False}, "listen")):
        argv = command(kw, exceptions=asked)
        c = safe(argv)
        assert c["labels"]["dfb.exceptions"] == names and K.exceptions(asked) == names.split(",")
        rest = [w for k, w in enumerate(argv) if not (w == f"dfb.exceptions={names}" or (w == "--label" and argv[k + 1] == f"dfb.exceptions={names}"))]
        assert rest == plain, ("an exception changes nothing of the container but one label: what it opens is the kernel sandbox inside, in the container's own "
                               "/dev/pts, /proc and loopback")
    for nothing in (None, {}, {"devices": []}, {"proc": False}, {"devices": [], "proc": False}, {"listen": False}, {"devices": [], "proc": False, "listen": False}):
        assert command(kw, exceptions=nothing) == plain and K.exceptions(nothing) == []
    for asked in ({"devices": ["/dev/kvm"]}, {"devices": ["pty", "gpu"]}, {"devices": "pty"}, {"devices": ["--privileged"]}, {"privileged": True}, {"network": "host"},
                  {"caps": ["SYS_ADMIN"]}, {"proc": "yes"}, {"proc": 1}, {"devices": ["pty"], "docker": True}, ["pty"], "pty", True, 1,
                  {"listen": "yes"}, {"listen": 1}, {"listen": 8080}, {"listen": [0]}, {"listen": True, "ports": [8080]}, {"devices": ["listen"]}):
        refused(kw, exceptions=asked)
        try:
            K.exceptions(asked)
            raise AssertionError(f"{asked!r} was taken for an exception a session may have")
        except ValueError:
            pass
    refused(kw, "dfb.exceptions", labels={"dfb.exceptions": "pty"})          # what a session was allowed is written from what was asked, never from a label given
    # what the top of container.py says of `listen` is what the sandbox does (docs/isolation.md, "The exceptions"): it said that the kernel chooses the
    # port and that nothing of the session connects to it, and a session can listen on its gateway's number on another address and reach itself there
    said = " ".join(K.__doc__.split())
    assert "the kernel chooses" not in said and "so nothing of the session does" not in said and "bind a TCP socket to the port 0 and listen on it" in said \
        and "on another loopback address, and then reach itself there" in said, said[said.index("`listen`: "):][:500]


def test_a_limit_on_memory_and_the_time_at_which_a_container_ends_itself():
    """Two things a session's container is given since the published runs. A limit on its memory, where the machine's
    settings name one (SESSION_MEMORY_GB): --memory and --memory-swap with the same number of bytes, so that a session
    which takes more is ended by the kernel in its own container, and no other session or the examiner in its place.
    And the time at which the container ends itself (init.py --ends-at), for one whose examiner is gone."""
    d, kw = places("container_limits")
    plain = command(kw)
    for given, size in ((8, 8 << 30), (0.5, 1 << 29), ("2", 2 << 30), (12.0, 12 << 30)):
        argv = command(kw, memory=given)
        c = safe(argv)
        assert c["options"]["--memory"] == c["options"]["--memory-swap"] == [str(size)], f"{given} gigabytes: {c['options'].get('--memory')}, and no swap beyond them"
        at = argv.index("--memory")
        assert argv[at:at + 4] == ["--memory", str(size), "--memory-swap", str(size)] and argv[:at] + argv[at + 4:] == plain, "a limit on memory adds its two options and changes nothing else"
    assert "--memory" not in plain and "--memory-swap" not in plain and command(kw, memory=None) == plain, "no limit set: none, as in the published runs"
    for bad in (0, -1, True, "much", float("nan"), float("inf"), 0.001, [8], {"gb": 8}, 10 ** 7):
        refused(kw, "memory", "gigabytes", memory=bad)
    # the time at which it ends itself: one more option of its first process, whole seconds, rounded up
    for given, said in ((1795898832, "1795898832"), (1795898832.2, "1795898833"), (1795898832.0, "1795898832")):
        argv = command(kw, umask="0022", one_stream=True, ends_at=given)
        rest = safe(argv)["rest"]
        assert rest[:11] == INIT + ["--env", ENV, "--umask", "0022", "--one-stream", "--ends-at", said, "--port", "41234"] and rest[11] == "--", rest[:12]
        assert [w for k, w in enumerate(argv) if w != "--ends-at" and argv[k - 1] != "--ends-at"] == command(kw, umask="0022", one_stream=True), "and nothing else changes"
    assert "--ends-at" not in plain, "none named: the container has no end of its own (a probe, a question)"
    for bad in (0, -5, True, "soon", float("nan"), float("inf"), 1e12, [1795898832]):
        refused(kw, "seconds since 1970", ends_at=bad)
    refused(without_env(kw), "first process", first=["/usr/bin/python3", "-c", "pass"], ends_at=1795898832)


def test_the_core_limit_of_a_container_is_the_one_of_the_kernel_sandbox():
    """Where a machine pipes the memory of a process that dies of a signal to a program (kernel.core_pattern begins with a
    bar: the crash reporter of a distribution), the kernel starts that program as root, outside every sandbox and
    container, unless the core limit of the process is exactly 1. The kernel sandbox sets that limit for the agent
    program. The first process of a session's container and its relay run outside that sandbox, with the container's
    own limit, which was Docker's (none at all): one of them that died of a signal was handed to the machine's crash
    handler. A container is started with the sandbox's limit: 1 where the pattern is a pipe or cannot be read, else 0,
    whatever the examiner's own hard limit is (Docker sets a container's limits)."""
    from dfbench.sandbox import llsandbox                                # the sandbox's own rule, by its own function
    d, kw = places("container_core")
    patterns = {"|/usr/share/apport/apport -p%p -s%s -c%c -d%d -P%P -u%u -g%g -- %E\n": 1, "|/usr/lib/systemd/systemd-coredump %P %u %g %s %t %c %h\n": 1, "core\n": 0,
                "/var/crash/core.%e.%p\n": 0, "@/run/crash-handler.sock\n": 0, "": 0, " |after a blank\n": 0}
    hard = resource.getrlimit(resource.RLIMIT_CORE)[1]
    for k, (text, n) in enumerate(patterns.items()):
        with open(os.path.join(d, f"pattern{k}"), "w") as f:
            f.write(text)
        assert K._core(os.path.join(d, f"pattern{k}")) == f"core={n}:{n}", f"where kernel.core_pattern is {text!r}: {K._core(os.path.join(d, f'pattern{k}'))}"
        assert llsandbox.core_limit(os.path.join(d, f"pattern{k}")) == (hard if 0 <= hard < n else n), f"the sandbox's own limit where kernel.core_pattern is {text!r}"
    assert K._core(os.path.join(d, "no such file")) == "core=1:1", "where the pattern cannot be read"
    assert K.CORE_PATTERN == llsandbox.CORE_PATTERN == "/proc/sys/kernel/core_pattern" and K._core() == core_here(), "on this machine, from the kernel's own file"
    # the command line of a session's container carries it, behind the limit on open files, and so does a question to the image
    keep = K.CORE_PATTERN
    try:
        for k, (text, n) in enumerate(patterns.items()):
            K.CORE_PATTERN = os.path.join(d, f"pattern{k}")
            argv = command(kw)
            at = [i for i, w in enumerate(argv) if w == "--ulimit"]
            assert len(at) == 2 and argv[at[0] + 1].startswith("nofile=") and argv[at[1] + 1] == f"core={n}:{n}", f"{text!r}: {[argv[i + 1] for i in at]}"
            assert safe(argv)["options"]["--ulimit"][1] == f"core={n}:{n}"
            if os.getuid() != 0:
                with docker_is(stand_in(d, {"run": [dict(out="an answer\n")]})):
                    assert K.ask(["/usr/bin/python3", "-c", "print(1)"], cpus=[5, 69], image="mine:1") == (0, "an answer\n")
                    (asked,) = calls(d)
                    assert [asked[i + 1] for i, w in enumerate(asked) if w == "--ulimit"][1:] == [f"core={n}:{n}"], f"{text!r}: {asked}"
    finally:
        K.CORE_PATTERN = keep


HOSTILE = ["--privileged", "-v", "--volume=/var/run/docker.sock:/var/run/docker.sock", "-v=/:/host", "--network=host", "--net=host", "host", "--cap-add=ALL", "--cap-add", "ALL",
           "--device=/dev/kvm", "--pid=host", "--security-opt=seccomp=unconfined", "seccomp=unconfined", "x --privileged", "x\n--privileged", "x\t--privileged", "x\r--privileged",
           "a,b", "a:b", "a=b", "a,readonly=false", "x,src=/var/run/docker.sock,dst=/var/run/docker.sock", "..", "../..", "../../../../../../var/run", "/var/run/docker.sock",
           "/var/run", "/", "/dev", "/proc/1/root", "", " ", "\0", "a\0b", "$(id)", "`id`", "x;id", "'", '"', "a\"b", "\\", "é", "-", "--", "1000:0 --privileged", "0", "0:0",
           "root", "-1", "4096 --privileged", "dfb", "dfb.exceptions", "PATH=x", "A B", "1A"]


def test_no_argument_makes_an_option_a_device_a_network_or_the_docker_socket():
    d, kw = places("container_hostile")
    os.makedirs(d + "/empty/here")
    made = {}                                                            # what was not refused, by argument: looked at below

    def attempt(slot, value, **more):
        try:
            argv = command(kw, **more)
        except K.Refused as ex:
            assert len(str(ex)) > 30, f"{slot} = {value!r}: a refusal that says nothing ({ex})"
            return None
        except Exception as ex:                                          # whatever is given, the answer is a command line or a refusal with its reason
            raise AssertionError(f"{slot} = {value!r}: {type(ex).__name__}: {ex}")
        made.setdefault(slot, []).append(value)
        return safe(argv)                                                # every command line that is made is one of the table

    def mount(**change):
        return dict(mounts=dict(kw["mounts"], **change))

    values = HOSTILE + [None, 0, 1, -1, 1.5, True, [], {}, ["--privileged"], {"--privileged": "x"}, b"--privileged", ("-v", "/:/host")]
    plain = command(kw, env={"X": "x"})                                  # (the command line with one variable, whatever its value)
    old = os.getcwd()
    os.chdir(d + "/empty/here")                                          # (a path that is not absolute is read from here: nothing is here)
    try:
        for h in values:
            text = isinstance(h, str)
            # words that stand after the image: any text is one
            c = attempt("a word of the session's command line", h, plan=kw["plan"] + [h])
            assert (c is not None) == (text and "\0" not in h) and (c is None or c["rest"][-1] == h)
            c = attempt("a word of the first process", h, first=["/bin/sh", "-c", h], env=None)
            assert (c is not None) == (text and "\0" not in h) and (c is None or c["rest"][1] == h)
            c = attempt("the value of a variable", h, env={"X": h})
            assert (c is not None) == (text and "\0" not in h) and (c is None or (written(d + "/net") == {"X": h} and c["argv"] == plain)), \
                "the value of a variable is in the file of the environment as it is, and changes no word of the command line"
            # everything else
            attempt("the session's command line", h, plan=h), attempt("the first process", h, first=h, env=None), attempt("the program of the first process", h, first=[h, "x"], env=None)
            attempt("cpus", h, cpus=h), attempt("one of cpus", h, cpus=[60, h])
            attempt("name", h, name=h), attempt("image", h, image=h), attempt("port", h, port=h), attempt("pids", h, pids=h), attempt("user", h, user=h)
            attempt("umask", h, umask=h), attempt("nofile", h, nofile=h), attempt("one of nofile", h, nofile=(1024, h)), attempt("one_stream", h, one_stream=h)
            attempt("planned", h, planned=h)
            attempt("mounts", h, mounts=h), attempt("data", h, **mount(data=h)), attempt("more", h, **mount(more=h)), attempt("env", h, env=h), attempt("labels", h, labels=h)
            attempt("the value of a label", h, labels={"dfb.run": h})
            attempt("exceptions", h, exceptions=h), attempt("a device of the exceptions", h, exceptions={"devices": [h]}), attempt("proc of the exceptions", h, exceptions={"proc": h})
            if text or isinstance(h, (int, float, bytes, tuple, type(None))):   # (what can be a key at all)
                attempt("a name of data", h, **mount(data={h: d + "/pdb"})), attempt("a key of mounts", h, **mount(**{h: d + "/pdb"}) if text else dict(mounts={h: d + "/pdb"}))
                attempt("the name of a variable", h, env={h: "x"}), attempt("the name of a label", h, labels={h: "x"}), attempt("a key of the exceptions", h, exceptions={h: True})
                attempt("a place of more", h, **mount(more={h: d + "/pdb"}))
            # directories: what is made names the directory the value leads to, by its full path, and that directory is none of the machine's own
            for slot, more, place in (("workspace", mount(workspace=h), "/work"), ("private", mount(private=h), "/session"), ("evaluate", mount(evaluate=h), "/tools/evaluate"),
                                      ("a directory of data", mount(data={"pdb": h}), "/data/pdb"), ("socket_dir", dict(socket_dir=h), "/run/dfb"),
                                      ("a path of more", mount(more={"/tools/agent": h}), "/tools/agent")):
                c = attempt(slot, h, **more)
                if c is not None and place in c["mounts"]:
                    assert text and c["mounts"][place][0] == os.path.realpath(h) and os.path.isdir(os.path.realpath(h)), f"{slot} = {h!r}: {c['mounts'][place]}"
    finally:
        os.chdir(old)
    # what was made from these values: only where the value is harmless
    texts = [h for h in HOSTILE if "\0" not in h]
    assert made.pop("a word of the session's command line") == texts and made.pop("a word of the first process") == texts and made.pop("the value of a variable") == texts
    assert made.pop("the value of a label") == [h for h in HOSTILE if h and not re.search(r"[\x00-\x1f\x7f]", h)], "a label takes one line of text"
    assert made.pop("the session's command line") == [["--privileged"], ("-v", "/:/host")], "(words after the image)"
    assert made.pop("the first process") == [None], "(none given: init.py)"
    assert made.pop("the program of the first process") == ["/var/run/docker.sock", "/var/run", "/dev", "/proc/1/root"], "(a path inside the container, where no such program is)"
    names = ["host", "ALL", "root", "dfb", "dfb.exceptions", "1A"]
    assert made.pop("name") == names, "names that are names"
    assert made.pop("image") == ["host", "ALL", "a:b", "0", "0:0", "root", "dfb", "dfb.exceptions", "1A", None], "names of images (none given: the session image)"
    assert made.pop("a name of data") == ["host", "ALL", "0", "root", "dfb", "dfb.exceptions", "1A"], "(they appear under /data, read-only)"
    assert made.pop("the name of a variable") == ["host", "ALL", "root", "dfb"]
    assert made.pop("pids") == [1] and made.pop("one of cpus") == [0, 1] and made.pop("proc of the exceptions") == [True]
    assert made.pop("port") == ["", None, 1], "(none given: a session without a model, whose environment lies in the directory all the same)"
    assert made.pop("umask") == ["0", None, 0, 1], "a file mode mask: octal digits or a number (none given: the container's own)"
    assert made.pop("nofile") == [None] and made.pop("one of nofile") == [-1], "(none given: this process's own limit; -1: no limit, which is the kernel's most)"
    assert made.pop("one_stream") == [True] and made.pop("planned") == [True]
    assert made.pop("user", []) == ([None] if os.getuid() else []), "(none given: the examiner's own account, unless that is root)"
    nothing = ["", None, 0, [], {}]
    assert made.pop("data") == nothing and made.pop("env") == nothing and made.pop("labels") == nothing and made.pop("exceptions") == [None, {}], "(no data, no variable, no label)"
    assert made.pop("more") == nothing, "(nothing laid into the container besides)"
    for slot in ("workspace", "private", "a directory of data", "socket_dir", "a path of more"):
        assert made.pop(slot) == ["..", "../.."], f"{slot}: {made}"       # two directories of the tests, and nothing that begins with a dash or holds a comma
    assert made.pop("evaluate") == ["..", "../.."] + nothing, "(no evaluator programs)"
    assert not made, f"made from a hostile value, and not expected: {made}"


def test_directories_that_would_break_a_mount_or_reach_the_machine_are_refused():
    d, kw = places("container_paths")

    def workspace(path):
        return dict(mounts=dict(kw["mounts"], workspace=path))

    # names that only look hostile: one directory each, and the whole path is one field of one --mount
    for name in ("--privileged", "a=b", "two words", "x --privileged", "$(id)", "x;id", "it's", "été", "a\\b", "-v", ".hidden", "..x"):
        os.makedirs(os.path.join(d, "odd", name))
        c = safe(command(kw, **workspace(os.path.join(d, "odd", name))))
        assert c["mounts"]["/work"] == (os.path.join(d, "odd", name), True), name
    # characters that would begin another field of the mount, or end it
    for k, (name, sign) in enumerate((("a,b", "','"), ("a:b", "':'"), ('a"b', "'\"'"), ("a\nb", "'\\n'"), ("a\tb", "'\\t'"), ("x,readonly=false", "','"), ("x,src=,dst=", "','"))):
        os.makedirs(os.path.join(d, "odd", name))
        for key in ("workspace", "private", "evaluate"):
            refused(kw, sign, "path", mounts=dict(kw["mounts"], **{key: os.path.join(d, "odd", name)}))
        refused(kw, sign, mounts=dict(kw["mounts"], data={"pdb": os.path.join(d, "odd", name)}))
        refused(kw, sign, socket_dir=os.path.join(d, "odd", name))
        os.symlink(os.path.join(d, "odd", name), os.path.join(d, "odd", "link_%d" % k))      # a plain name that leads there: what counts is what would be mounted
        refused(kw, sign, **workspace(os.path.join(d, "odd", "link_%d" % k)))
    # `..` is followed before anything is looked at: what is written is where it leads
    assert safe(command(kw, **workspace(d + "/pdb/../ws/./")))["mounts"]["/work"] == (d + "/ws", True)
    refused(kw, "container runtime", **workspace(d + "/" + "../" * 12 + "var/run"))
    refused(kw, "whole file system", **workspace(d + "/" + "../" * 12))
    # the socket of the container runtime: itself, a link to it, a directory that holds it, a link to such a directory
    os.symlink("/var/run/docker.sock", d + "/link_to_the_socket")
    os.symlink("/var/run", d + "/link_to_its_directory")
    for path in ("/var/run/docker.sock", "/run/docker.sock", d + "/link_to_the_socket"):
        for key in ("workspace", "private", "evaluate"):
            refused(kw, "directories only", mounts=dict(kw["mounts"], **{key: path}))
        refused(kw, "directories only", mounts=dict(kw["mounts"], data={"pdb": path}))
        refused(kw, "directories only", socket_dir=path)
    for path in ("/var/run", "/run", "/var", d + "/link_to_its_directory"):
        if os.path.isdir(path):
            for key in ("workspace", "private", "evaluate"):
                refused(kw, "container runtime", mounts=dict(kw["mounts"], **{key: path}))
            refused(kw, "container runtime", mounts=dict(kw["mounts"], data={"pdb": path}))
            refused(kw, "container runtime", socket_dir=path)
    for key in ("workspace", "private", "evaluate"):
        refused(kw, "whole file system", mounts=dict(kw["mounts"], **{key: "/"}))
    old = os.environ.get("DOCKER_HOST")
    os.makedirs(d + "/elsewhere/docker")
    try:                                                                 # ... and where DOCKER_HOST says the socket is
        os.environ["DOCKER_HOST"] = f"unix://{d}/elsewhere/docker/docker.sock"
        refused(kw, "container runtime", **workspace(d + "/elsewhere"))
        refused(kw, "container runtime", **workspace(d + "/elsewhere/docker"))
    finally:
        os.environ.pop("DOCKER_HOST") if old is None else os.environ.update(DOCKER_HOST=old)
    safe(command(kw, **workspace(d + "/elsewhere")))
    # devices and the kernel's files, also through a link
    os.symlink("/dev", d + "/link_to_dev")
    os.symlink("/proc/self", d + "/link_to_proc")
    for path in ("/dev", "/dev/shm", "/dev/pts", "/proc", "/proc/self", "/proc/1/root", "/sys", "/sys/fs/cgroup", d + "/link_to_dev", d + "/link_to_proc"):
        if path == "/proc/1/root":                                       # a link that only root may follow: where it leads cannot be looked at
            refused(kw, *(["/proc/1/root", "cannot be followed"] if os.getuid() else ["whole file system"]), **workspace(path))
        elif os.path.isdir(os.path.realpath(path)):
            assert re.search(r"lies in /(dev|proc|sys)", refused(kw, **workspace(path))), path
            assert re.search(r"lies in /(dev|proc|sys)", refused(kw, mounts=dict(kw["mounts"], data={"pdb": path}))), path
    for path in ("/dev/null", "/dev/kvm", "/dev/sda"):
        refused(kw, "directories only", **workspace(path))
    # a file, nothing, a path that is not absolute
    with open(d + "/a_file", "w") as f:
        f.write("x")
    assert "a file" in refused(kw, "directories only", **workspace(d + "/a_file")) and "not there" in refused(kw, "directories only", **workspace(d + "/missing"))
    assert "not there" in refused(kw, **workspace("no/such/place")) and "not there" in refused(kw, **workspace("--privileged"))
    old = os.getcwd()
    os.chdir(d)
    try:
        assert safe(command(kw, **workspace("ws")))["mounts"]["/work"] == (d + "/ws", True), "a path that is not absolute is written as the full one"
    finally:
        os.chdir(old)
    refused(kw, "one directory", mounts=dict(kw["mounts"], private=d + "/ws"))
    refused(kw, "one directory", mounts=dict(kw["mounts"], private=d + "/pdb/../ws"))
    # the names of data: places under /data and nowhere else
    for name in ("pdb", "seqdb/UniRef30_2023_02", "seqdb/bfd", "evaluators/pyrosetta", "a.b-c_d+e/f"):
        assert safe(command(kw, mounts=dict(kw["mounts"], data={name: d + "/pdb"})))["mounts"]["/data/" + name] == (d + "/pdb", False) and K.data_path(name) == "/data/" + name
    for name in ("..", "../work", "seqdb/../../work", "/work", "/etc", "seqdb/", "/seqdb", "seqdb//x", ".", "./pdb", ".hidden", "a b", "a,b", "a:b", "pdb,readonly=false",
                 "-v", "", "a\nb"):
        refused(kw, "name", mounts=dict(kw["mounts"], data={name: d + "/pdb"}))
    for more in ({"docker": "/var/run/docker.sock"}, {"volumes": [d]}, {"devices": ["/dev/kvm"]}, {"/var/run/docker.sock": "/var/run/docker.sock"}, {"socket": d + "/net"}):
        refused(kw, "workspace", mounts=dict(kw["mounts"], **more))
    refused(kw, "workspace", mounts={"private": d + "/private"})
    refused(kw, "workspace", mounts={"workspace": d + "/ws"})


def test_what_the_examiner_lays_over_or_beside_the_images_files():
    d, kw = places("container_more")
    for x in ("tools/view", "agent", "pyrosetta/pyrosetta"):
        os.makedirs(os.path.join(d, x))
    with open(d + "/tools/llsandbox.py", "w") as f:
        f.write("# a tool\n")
    more = {"/opt/dfb/tools/llsandbox.py": d + "/tools/llsandbox.py", "/opt/dfb/tools/view": d + "/tools/view", "/tools/agent": d + "/agent",
            "/opt/dfb/evaluators/pyrosetta/pyrosetta": d + "/pyrosetta/pyrosetta"}
    c = safe(command(kw, mounts=dict(kw["mounts"], more=more)))
    plain = safe(command(kw))
    assert {k: v for k, v in c["mounts"].items() if k not in plain["mounts"]} == {place: (path, False) for place, path in more.items()}, "each at its place, read-only"
    assert {k: v for k, v in c["mounts"].items() if k in plain["mounts"]} == plain["mounts"] and c["options"]["--mount"][-1] == f"type=bind,src={d}/agent,dst=/tools/agent,readonly"
    assert {k: v for k, v in c["options"].items() if k != "--mount"} == {k: v for k, v in plain["options"].items() if k != "--mount"}, "and no other option changes"
    for nothing in ({}, None):
        assert command(kw, mounts=dict(kw["mounts"], more=nothing)) == command(kw)
    for place in ("/opt/dfb/tools/init.py", "/opt/dfb/session-python/lib/x", "/tools/agent", "/tools/a.b-c_d+e"):
        assert K.further_place(place) == place
    # no other place: not the session's own directories, not its data, not the system, not the evaluator programs of the run
    for place in ("/work/x", "/session/home/.bashrc", "/data/pdb", "/run/dfb/gateway.sock", "/etc/passwd", "/usr/bin/python3", "/bin/sh", "/", "/opt", "/opt/dfb", "/tools",
                  "/opt/dfb/", "/tools/evaluate", "/tools/evaluate/evaluate.py", "/opt/dfb/../etc/passwd", "/opt/dfb/./x", "/opt/dfb//x", "/opt/dfbx/y", "/toolsx/y", "opt/dfb/x",
                  "/opt/dfb/a,b", "/opt/dfb/a:b", "/opt/dfb/a b", "/opt/dfb/x,readonly=false", "/opt/dfb/.hidden", "/tools/-v", "/var/run/docker.sock", "", None, 7):
        refused(kw, "below /opt/dfb or /tools", mounts=dict(kw["mounts"], more={place: d + "/agent"}))
        try:
            K.further_place(place)
            raise AssertionError(f"{place!r} was taken for a place of the image")
        except ValueError:
            pass
    # what is laid there: a directory or a plain file of this machine, under the same rules as every other mount
    os.symlink("/var/run/docker.sock", d + "/link_to_the_socket")
    os.makedirs(d + "/a,b")
    for path, word in (("/var/run/docker.sock", "directories only and plain files"), (d + "/link_to_the_socket", "directories only and plain files"), ("/dev/null", "directories only"),
                       (d + "/missing", "not there"), ("/var/run", "container runtime"), ("/", "whole file system"), ("/dev", "lies in /dev"), ("/proc/self", "lies in /proc"),
                       (d + "/a,b", "','"), ("", "/tools/agent"), (None, "/tools/agent"), (7, "/tools/agent")):
        refused(kw, word, mounts=dict(kw["mounts"], more={"/tools/agent": path}))
    for bad in ([("/tools/agent", d + "/agent")], "x", 7):
        refused(kw, "dictionaries", mounts=dict(kw["mounts"], more=bad))
    # from an examiner that runs in a container itself: named to Docker as the machine has them
    with mounted([(d, "/srv/there")]):
        c = safe(command(kw, mounts=dict(kw["mounts"], more=more)))
        assert c["mounts"]["/opt/dfb/tools/llsandbox.py"] == ("/srv/there/tools/llsandbox.py", False) and c["mounts"]["/tools/agent"] == ("/srv/there/agent", False)
    with mounted([(d + "/ws", "/srv/ws"), (d + "/private", "/srv/private"), (d + "/pdb", "/srv/pdb"), (d + "/db", "/srv/db"), (d + "/evaluate", "/srv/e"), (d + "/net", "/srv/n")]):
        refused(kw, "what is laid at /tools/agent", "own file system", mounts=dict(kw["mounts"], more={"/tools/agent": d + "/agent"}))


def test_no_variable_carries_a_credential():
    d, kw = places("container_keys")
    secret = "sk-ant-a-value-that-must-not-be-seen-0123456789"
    for name in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "XAI_API_KEY", "MINI_API_KEY", "BENCH_GATEWAY_KEY", "GH_TOKEN", "HF_TOKEN",
                 "ANTHROPIC_AUTH_TOKEN", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "CLIENT_SECRET", "GOOGLE_APPLICATION_CREDENTIALS", "DB_PASSWORD", "anthropic_api_key",
                 "Some_Token", "_KEY"):
        for value in (secret, "", "none", "dummy", "/creds/adc.json", NO_KEY + " ", NO_KEY.upper()):
            said = refused(kw, name, "credential", env=dict(kw["env"], **{name: value}))
            assert secret not in said and "/creds" not in said, "a refusal names the variable and never its value"
        safe(command(kw, env=dict(kw["env"], **{name: NO_KEY})))
        assert written(d + "/net")[name] == NO_KEY, "the words for a key that is none are no key"
    both = refused(kw, "OPENAI_API_KEY", "XAI_API_KEY", env={"XAI_API_KEY": secret, "PATH": "/usr/bin", "OPENAI_API_KEY": secret})
    assert "PATH" not in both
    for name in ("MINI_MAX_TOKENS", "MINI_CONTEXT_TOKENS", "KEYBOARD", "TOKENIZERS_PARALLELISM", "SESSION_ENDS_AT", "ANTHROPIC_VERTEX_BASE_URL", "GOOGLE_GENAI_USE_VERTEXAI", "MONKEY"):
        argv = command(kw, env={name: secret})
        assert safe(argv) and written(d + "/net") == {name: secret}, "(a name that does not say so is not looked at: the check is by name)"
        assert secret not in " ".join(argv), "... and whatever a variable holds, its value is in no word of the command line"
    assert K.keys_in({"A_KEY": "x", "B": "y", "C_TOKEN": NO_KEY, "D_SECRET": ""}) == ["A_KEY", "D_SECRET"] and K.NO_KEY == (NO_KEY,)
    # the descriptions of the agents: what each gives a variable of such a name is the words for no key; one that passes its own key on cannot run in a container
    files = sorted(glob.glob(os.path.join(C.AGENTS, "*", "agent.json"))) + [os.path.join(T.PROBE, "agent.json")]
    assert len(files) >= 5
    given, passed = {}, {}
    for path in files:
        with open(path) as f:
            a = json.load(f)
        parts = [a] + [e for e in (a.get("endpoints") or {}).values() if isinstance(e, dict)]
        for part in parts:
            for field in ("env", "gateway_env"):
                for name, value in (part.get(field) or {}).items():
                    if name.upper().endswith(K.KEY_NAMES):
                        given[(os.path.basename(os.path.dirname(path)), name)] = value
            for name in part.get("pass_env") or []:
                if name.upper().endswith(K.KEY_NAMES):
                    passed[(os.path.basename(os.path.dirname(path)), name)] = True
    assert len(given) >= 5 and set(given.values()) == set(K.NO_KEY), f"a description writes a key that is none in other words than container.NO_KEY: {given}"
    for (agent, name) in passed:                                         # (an agent program that holds its own key: endpoint `proxy`)
        refused(kw, name, "container isolation", env={name: secret})


def test_the_paths_the_docker_daemon_is_given_by_made_up_mounts():
    record = {"Mounts": [{"Type": "bind", "Source": "/srv/bench/runs", "Destination": "/runs", "RW": True},
                         {"Type": "bind", "Source": "/mnt/disk/pdb/views", "Destination": "/data/pdb_views/", "RW": False},
                         {"Type": "bind", "Source": "/mnt/disk", "Destination": "/data", "RW": False},
                         {"Type": "bind", "Source": "/mnt/other/bfd", "Destination": "/data/seqdb/bfd", "RW": False},
                         {"Type": "volume", "Name": "cache", "Source": "/var/lib/docker/volumes/cache/_data", "Destination": "/cache", "Driver": "local"},
                         {"Type": "tmpfs", "Source": "", "Destination": "/runs/tmp"},
                         {"Type": "bind", "Source": "/var/run/docker.sock", "Destination": "/var/run/docker.sock"},
                         {"Type": "bind", "Source": "/", "Destination": "/host"}],
              "HostConfig": {"Tmpfs": {"/scratch": "rw,size=1g"}}}
    table = K.mount_table(record)
    assert ("/runs", "/srv/bench/runs") in table and ("/runs/tmp", None) in table and ("/scratch", None) in table and len(table) == 9
    for path, there in (("/runs/r1/sessions/t000", "/srv/bench/runs/r1/sessions/t000"), ("/runs", "/srv/bench/runs"), ("/runs/a b/=c", "/srv/bench/runs/a b/=c"),
                        ("/data/pdb_views/2024-05-01", "/mnt/disk/pdb/views/2024-05-01"), ("/data/pdb_views", "/mnt/disk/pdb/views"),       # the longest destination that
                        ("/data/seqdb/bfd/x.ffdata", "/mnt/other/bfd/x.ffdata"), ("/data/seqdb/mgnify", "/mnt/disk/seqdb/mgnify"),         # holds the path decides
                        ("/data/pdb_views2/x", "/mnt/disk/pdb_views2/x"), ("/cache/x", "/var/lib/docker/volumes/cache/_data/x"), ("/host/etc/x", "/etc/x"), ("/host", "/")):
        assert K.translate(path, table) == there and K.host_path(path, mounts=table) == there, path
    for path, where in (("/opt/dfb/tools", "own file system"), ("/runs2/r1", "own file system"), ("/run", "own file system"), ("/tmp/x", "own file system"),
                        ("/runs/tmp/x", "memory file system"), ("/runs/tmp", "memory file system"), ("/scratch/y", "memory file system")):
        for f in (K.translate, lambda p, t: K.host_path(p, mounts=t)):
            try:
                f(path, table)
                raise AssertionError(f"{path} was named to Docker, which cannot see it")
            except ValueError as ex:
                assert path in str(ex) and where in str(ex) and "the Docker daemon cannot see it" in str(ex) and "/runs" in str(ex), ex
    try:
        K.host_path("/anywhere", mounts=[])
        raise AssertionError("a container without mounts has nothing the daemon can see")
    except ValueError as ex:
        assert "mounted: none" in str(ex)
    # links are followed first, as the kernel follows them; a path that is not absolute is made one
    d, kw = places("container_host_paths")
    os.makedirs(d + "/in/runs/r1/t000")
    os.makedirs(d + "/in/runs/r1/t000.private")
    os.symlink(d + "/in/runs/r1", d + "/shortcut")
    made_up = [(d + "/in/runs", "/srv/runs"), (d + "/pdb", "/mnt/pdb/2020-01-01"), (d + "/evaluate", "/srv/runs/r1/evaluate"), (d + "/net", "/srv/runs/r1/t000.trace/net")]
    assert K.host_path(d + "/shortcut/t000", mounts=made_up) == "/srv/runs/r1/t000"
    with mounted(None):                                                  # not in a container: the path itself
        assert K.host_path("/a/b c") == "/a/b c" and K.host_path(d + "/shortcut/t000") == d + "/shortcut/t000" and K.host_path("x") == os.path.abspath("x")
        assert safe(command(kw))["mounts"]["/work"] == (d + "/ws", True)
    # the command line of a session, made by an examiner that runs in a container itself: every directory as the machine names it
    with mounted(made_up):
        inside = dict(mounts=dict(workspace=d + "/shortcut/t000", private=d + "/in/runs/r1/t000.private", data={"pdb": d + "/pdb"}, evaluate=d + "/evaluate"), socket_dir=d + "/net")
        c = safe(command(kw, **inside))
        assert c["mounts"] == {"/work": ("/srv/runs/r1/t000", True), "/session": ("/srv/runs/r1/t000.private", True), "/data/pdb": ("/mnt/pdb/2020-01-01", False),
                               "/tools/evaluate": ("/srv/runs/r1/evaluate", False), "/run/dfb": ("/srv/runs/r1/t000.trace/net", False)}, c["mounts"]
        said = refused(kw, d + "/ws", "the workspace", "own file system", "the Docker daemon cannot see it")       # a directory that is in the examiner's container only
        assert d + "/in/runs" in said, "the refusal names what is mounted"
    for there, word in (("/var/run", "container runtime"), ("/", "whole file system"), ("/dev/shm", "lies in /dev"), ("/srv/a,b", "','"), ("/srv/a:b", "':'")):
        with mounted([(d + "/in/runs/r1/t000", there), (d + "/in/runs/r1/t000.private", "/srv/private")]):       # ... and what the machine's path is counts as well
            refused(without_env(kw), word, mounts=dict(workspace=d + "/in/runs/r1/t000", private=d + "/in/runs/r1/t000.private"), socket_dir=None, port=None)
    with mounted([(d + "/in/runs/r1/t000", "/var/run/x"), (d + "/in/runs/r1/t000.private", "/srv/private")]):
        safe(command(without_env(kw), mounts=dict(workspace=d + "/in/runs/r1/t000", private=d + "/in/runs/r1/t000.private"), socket_dir=None, port=None))


def test_which_container_this_process_runs_in():
    one, two = "0123456789abcdef" * 4, "fedcba9876543210" * 4
    inside = ("2417 2385 0:412 / / rw,relatime master:1105 - overlay overlay rw,lowerdir=/var/lib/docker/overlay2/l/ABC,upperdir=/var/lib/docker/overlay2/x/diff\n"
              "2418 2417 0:415 / /proc rw,nosuid,nodev,noexec,relatime - proc proc rw\n"
              "2440 2417 8:1 /srv/bench/runs /runs rw,relatime - ext4 /dev/root rw,discard\n"
              "2441 2417 8:1 /var/lib/docker/containers/%s/resolv.conf /etc/resolv.conf rw,relatime - ext4 /dev/root rw,discard\n"
              "2442 2417 8:1 /var/lib/docker/containers/%s/hostname /etc/hostname rw,relatime - ext4 /dev/root rw,discard\n"
              "2443 2417 8:1 /var/lib/docker/containers/%s/hosts /etc/hosts rw,relatime - ext4 /dev/root rw,discard\n") % (one, one, one)
    assert K.container_id(inside, "0::/\n") == one, "what Docker mounts into every container names it, whatever the network and the host name are"
    assert K.container_id(inside.replace("/var/lib/docker/containers", "/docker/containers"), "0::/\n") == one, "Docker's directory on a disk of its own"
    assert K.container_id("", "12:pids:/docker/%s\n11:memory:/docker/%s\n0::/docker/%s\n" % (two, two, two)) == two, "an older set-up: the control groups name it"
    assert K.container_id("", "0::/system.slice/docker-%s.scope\n" % two) == two
    assert K.container_id(inside, "0::/system.slice/docker-%s.scope\n" % two) == one, "the mounts first"
    on_the_machine = ("26 1 8:1 / / rw,relatime shared:1 - ext4 /dev/root rw,discard\n27 26 0:5 / /dev rw,nosuid,relatime shared:2 - devtmpfs devtmpfs rw\n"
                      "400 26 8:1 /var/lib/docker/containers/%s/hosts /mnt/somewhere/hosts rw - ext4 /dev/root rw\n" % one)
    assert K.container_id(on_the_machine, "0::/user.slice/user-1000.slice/session-3.scope\n") is None and K.container_id("", "") is None
    assert K.container_id("2441 2417 8:1 /home/someone/hosts /etc/hosts rw,relatime - ext4 /dev/root rw\n", "0::/\n") is None, "a file of that name from anywhere else is not Docker's"
    old = os.environ.get("DFB_EXAMINER_CONTAINER")
    try:
        os.environ["DFB_EXAMINER_CONTAINER"] = "the-examiner"
        assert K.own_container() == "the-examiner", "said outright"
        os.environ["DFB_EXAMINER_CONTAINER"] = "--privileged"
        try:
            K.own_container()
            raise AssertionError("an option was taken for the name of a container")
        except ValueError:
            pass
        # ... and Docker is asked for that container's mounts, once
        d = T.scratch("container_own")
        os.environ["DFB_EXAMINER_CONTAINER"] = "the-examiner"
        with mounted(None):
            K._own["asked"] = False
            with docker_is(stand_in(d, {"inspect": [dict(out=json.dumps({"Mounts": [{"Type": "bind", "Source": "/srv/runs", "Destination": d + "/runs"}], "HostConfig": {}}))]})):
                assert K.own_mounts() == [(d + "/runs", "/srv/runs")] and K.host_path(d + "/runs/r1") == "/srv/runs/r1" and K.own_mounts() == [(d + "/runs", "/srv/runs")]
            assert calls(d) == [["inspect", "--type", "container", "--format", "{{json .}}", "the-examiner"]], "asked once"
            K._own["asked"] = False
            with docker_is(stand_in(d, {"inspect": [dict(err="Error response from daemon: No such container: the-examiner", code=1)], "version": [dict(out="29.1.3 29.1.3\n")],
                                        "image inspect": [dict(out=image_record())]})):
                try:
                    K.host_path(d + "/runs/r1")
                    raise AssertionError("a path was named to Docker without the mounts of the examiner's container")
                except RuntimeError as ex:
                    assert "No such container" in str(ex) and "Docker socket" in str(ex), ex
                if os.getuid():
                    ok, why = K.available("some-image:1")
                    assert not ok and "did not tell its mounts" in why, "without the mounts of its own container an examiner starts no session container, and says why"
                    assert len([c for c in calls(d) if c[0] == "inspect"]) == 2, "what failed is asked again"
    finally:
        os.environ.pop("DFB_EXAMINER_CONTAINER") if old is None else os.environ.update(DFB_EXAMINER_CONTAINER=old)


def test_names_and_labels():
    a, b = K.name("run-1.0123456789ab", "t007"), K.name("run-1.0123456789ab", "t008")
    assert re.fullmatch(r"dfb-[0-9a-f]{12}", a) and a != b and a == K.name("run-1.0123456789ab", "t007"), "the same for the same run and session"
    assert a != K.name("run-2.0123456789ab", "t007")
    assert "run" not in a and "t007" not in a, "no run and no session in the name"
    drawn = {K.name(None, "t000") for _ in range(50)}
    assert len(drawn) == 50 and all(re.fullmatch(r"dfb-[0-9a-f]{12}", x) for x in drawn), "without a run: drawn, so that two sessions never share a name"
    assert K.labels("run-1", "t007") == {"dfb.run": "run-1", "dfb.session": "t007"} and K.labels(None, "t007") == {"dfb.session": "t007"} and K.labels(None, None) == {}
    assert K.remove_command(a) == K.docker() + ["rm", "-f", "-v", a]
    for bad in ("--all", "-f", "a b", "", "x\ny", "a/b", None, 7):
        for f in (K.remove_command, K.remove):
            try:
                f(bad)
                raise AssertionError(f"{bad!r} was taken for the name of a container")
            except ValueError:
                pass
    for bad in ("", "a\nb", None, 7, "x" * 2000):
        for f in (K.leftovers, K.remove_leftovers):
            try:
                f(bad)
                raise AssertionError(f"{bad!r} was taken for the label of a run")
            except ValueError:
                pass


# ------------------------------------------------------------------------------------------------ without Docker: a stand-in for the docker command
STAND_IN = r'''#!%s
"""A stand-in for the docker command (tests/test_container.py): it notes its arguments and answers from the file beside it."""
import json, os, sys, time
here = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(here, "calls.jsonl"), "a") as f:
    f.write(json.dumps(sys.argv[1:]) + "\n")
with open(os.path.join(here, "answers.json")) as f:
    answers = json.load(f)
key = next((k for k in (" ".join(sys.argv[1:3]), sys.argv[1]) if k in answers), None)
if key is None:
    sys.exit("the stand-in was not told what to answer to: " + " ".join(sys.argv[1:]))
n = sum(1 for line in open(os.path.join(here, "calls.jsonl")) if " ".join(json.loads(line)[:len(key.split())]) == key)
a = answers[key][min(n, len(answers[key])) - 1]
time.sleep(a.get("sleep", 0))
sys.stdout.write(a.get("out", ""))
sys.stderr.write(a.get("err", ""))
sys.exit(a.get("code", 0))
''' % sys.executable


def stand_in(directory, answers):
    """Write a stand-in for the docker command that answers {"SUBCOMMAND": [answer of the first call, of the second ...]}
    (the last one from then on; an answer: out, err, code, sleep). -> the command, as a list."""
    path = os.path.join(directory, "docker")
    with open(path, "w") as f:
        f.write(STAND_IN)
    os.chmod(path, 0o755)
    with open(os.path.join(directory, "answers.json"), "w") as f:
        json.dump(answers, f)
    if os.path.exists(os.path.join(directory, "calls.jsonl")):
        os.remove(os.path.join(directory, "calls.jsonl"))
    return [path]


def calls(directory):
    """What the stand-in was asked, in order."""
    return T.read_jsonl(os.path.join(directory, "calls.jsonl")) if os.path.exists(os.path.join(directory, "calls.jsonl")) else []


def image_record(**config):
    return json.dumps({"Id": "sha256:" + "0123456789abcdef" * 4, "Config": dict({"Labels": {"org.opencontainers.image.version": __version__}}, **config)})


def test_docker_is_asked_with_a_time_limit_and_what_is_wrong_is_said():
    d = T.scratch("container_time_limit")
    with mounted(None):
        # a docker that never answers: every question comes back within its time
        with docker_is(stand_in(d, {k: [dict(sleep=600)] for k in ("version", "image", "ps", "rm", "inspect")})):
            for what, ask in (("docker_answers", lambda: K.docker_answers(seconds=1)), ("available", lambda: K.available("x:1", seconds=1))):
                t0 = time.time()
                ok, why = ask()
                assert not ok and ("did not answer within 1 seconds" in why or not os.getuid()) and time.time() - t0 < 9, (what, why, time.time() - t0)
            for ask, limit in ((lambda: K._ask(["version"], 1), 1), (lambda: K._image_record("x:1", seconds=1), 1), (lambda: K.remove("dfb-0123456789ab", seconds=1), 1)):
                t0 = time.time()
                answer = ask()
                assert not answer or answer[0] is None, answer
                assert time.time() - t0 < limit + 8
            t0 = time.time()
            try:
                K.leftovers("a run", seconds=1)
                raise AssertionError("no answer was read as no container")
            except RuntimeError as ex:
                assert "did not answer within 1 seconds" in str(ex) and time.time() - t0 < 9
        # no docker at all; a docker that may not be used; one that sudo does not let through; an old one
        with docker_is([d + "/no-such-docker"]):
            ok, why = K.docker_answers()
            assert not ok and "cannot be started" in why and "DFB_DOCKER" in why and "sudo -n docker" in why, why
            assert K.available("x:1")[0] is False
            assert K.image_id("x:1") is None and not K.remove("dfb-0123456789ab", seconds=2)
        denied = ("permission denied while trying to connect to the Docker daemon socket at unix:///var/run/docker.sock: "
                  "Get \"http://%2Fvar%2Frun%2Fdocker.sock/v1.52/version\": dial unix: connect: permission denied\n")
        with docker_is(stand_in(d, {"version": [dict(out="29.1.3 \n", err=denied, code=1)]})):
            ok, why = K.docker_answers()
            assert not ok and "may not talk to the Docker daemon" in why and "docker group" in why and "DFB_DOCKER" in why, why
        with docker_is(stand_in(d, {"version": [dict(err="sudo: a password is required\n", code=1)]})):
            ok, why = K.docker_answers()
            assert not ok and "sudo" in why and "without a password" in why, why
        with docker_is(stand_in(d, {"version": [dict(err="Cannot connect to the Docker daemon at unix:///var/run/docker.sock. Is the docker daemon running?\n", code=1)]})):
            ok, why = K.docker_answers()
            assert not ok and "Is the docker daemon running?" in why, why
        with docker_is(stand_in(d, {"version": [dict(out="19.03.5 19.03.5\n")]})):
            ok, why = K.docker_answers()
            assert not ok and "19.03.5" in why and "20.10" in why, why
        with docker_is(stand_in(d, {"version": [dict(out="29.1.3 28.0.1\n")]})):
            assert K.docker_answers() == (True, "docker 28.0.1 (the command: 29.1.3)") and calls(d) == [["version", "--format", "{{.Client.Version}} {{.Server.Version}}"]]


def test_what_is_missing_of_the_session_image_is_said():
    d = T.scratch("container_image")
    version = dict(out="29.1.3 29.1.3\n")

    def available(*image):
        """available(); under root, whose every answer is the refusal of root, the two questions it asks."""
        return K.available(*image) if os.getuid() else (K.image_ready(*image) if K.docker_answers()[0] else K.docker_answers())

    with mounted(None):
        missing = dict(err="Error response from daemon: No such image: dream-folding-bench-session:%s\n" % __version__, code=1)
        with docker_is(stand_in(d, {"version": [version], "image inspect": [missing]})):
            ok, why = available()
            assert not ok and f"the session image {C.SESSION_IMAGE} is not on this machine" in why and "docker/build.sh" in why and "DFB_SESSION_IMAGE" in why, why
            assert K.image_id() is None and calls(d)[1] == ["image", "inspect", "--format", "{{json .}}", C.SESSION_IMAGE]
        other = json.dumps({"Id": "sha256:" + "ab" * 32, "Config": {"Labels": {"org.opencontainers.image.version": "0.9.0"}}})
        with docker_is(stand_in(d, {"version": [version], "image inspect": [dict(out=other)]})):
            ok, why = available("mine:1")
            assert not ok and "mine:1 was built from version 0.9.0" in why and f"this code is version {__version__}" in why and "docker/build.sh" in why, why
            assert K.image_id("mine:1") == "sha256:" + "ab" * 32, "(the image is there; it is another version's)"
        for labels in (None, {}, {"org.opencontainers.image.title": "something"}):
            with docker_is(stand_in(d, {"version": [version], "image inspect": [dict(out=json.dumps({"Id": "sha256:" + "ab" * 32, "Config": {"Labels": labels}}))]})):
                ok, why = K.image_ready("mine:1")
                assert not ok and "does not say which version" in why and "org.opencontainers.image.version" in why, why
        with docker_is(stand_in(d, {"version": [version], "image inspect": [dict(out=image_record(Volumes={"/scratch": {}}))]})):
            ok, why = available("mine:1")
            assert not ok and "declares volumes (/scratch)" in why, why
        with docker_is(stand_in(d, {"version": [version], "image inspect": [dict(out="not what was asked for")]})):
            ok, why = K.image_ready("mine:1")
            assert not ok and "could not be read" in why and K.image_id("mine:1") is None
        with docker_is(stand_in(d, {"version": [version], "image inspect": [dict(out=image_record())]})):
            ok, why = K.available("mine:1")
            if os.getuid() == 0:
                assert not ok and "must not be root" in why
            else:
                assert ok and why == f"docker 29.1.3; mine:1 (0123456789ab), built from version {__version__}", why
        with docker_is(stand_in(d, {})):                                 # a name that is no image's is not asked about at all
            for bad in ("--privileged", "a b", "", "x\ny"):
                ok, why = K.available(bad)
                assert not ok and "image" in why and not calls(d), why


def test_removing_and_listing_with_a_stand_in():
    d = T.scratch("container_remove")
    name = "dfb-0123456789ab"
    gone = dict(err="Error response from daemon: No such container: %s\n" % name, code=1)
    with docker_is(stand_in(d, {"rm": [dict(out=name + "\n")]})):
        assert K.remove(name) and calls(d) == [["rm", "-f", "-v", name]], "the command line that the supervisor is given, and no other"
    with docker_is(stand_in(d, {"rm": [gone]})):
        assert K.remove(name), "quiet when the container is not there"
    with docker_is(stand_in(d, {"rm": [dict(err="Error response from daemon: No such container: %s\n" % name)]})):
        assert K.remove(name), "(newer versions say so and report success)"
    busy = dict(err="Error response from daemon: removal of container %s is already in progress\n" % name, code=1)
    with docker_is(stand_in(d, {"rm": [busy, busy, gone]})):
        assert K.remove(name) and len(calls(d)) == 3, "a container that Docker is removing itself is waited for"
    with docker_is(stand_in(d, {"rm": [busy]})):
        t0 = time.time()
        assert not K.remove(name, seconds=2) and time.time() - t0 < 8, "... but not for ever"
    with docker_is(stand_in(d, {"rm": [dict(err="Error response from daemon: cannot remove container: something else\n", code=1)]})):
        assert not K.remove(name) and len(calls(d)) == 1
    with docker_is(stand_in(d, {"ps": [dict(out="dfb-bbbbbbbbbbbb\ndfb-aaaaaaaaaaaa\n")], "rm": [gone]})):
        assert K.leftovers("run 1.0123") == ["dfb-aaaaaaaaaaaa", "dfb-bbbbbbbbbbbb"]
        assert calls(d) == [["ps", "-a", "--filter", "label=dfb=1", "--filter", "label=dfb.run=run 1.0123", "--format", "{{.Names}}"]], "by both labels: the benchmark's and the run's"
        assert K.remove_leftovers("run 1.0123") == ["dfb-aaaaaaaaaaaa", "dfb-bbbbbbbbbbbb"]
        assert [c for c in calls(d) if c[0] == "rm"] == [["rm", "-f", "-v", "dfb-aaaaaaaaaaaa"], ["rm", "-f", "-v", "dfb-bbbbbbbbbbbb"]]
    with docker_is(stand_in(d, {"ps": [dict(out="")]})):
        assert K.leftovers("run 1") == [] and K.remove_leftovers("run 1") == [] and all(c[0] == "ps" for c in calls(d))
    with docker_is(stand_in(d, {"ps": [dict(err="Cannot connect to the Docker daemon\n", code=1)]})):
        for f in (K.leftovers, K.remove_leftovers):
            try:
                f("run 1")
                raise AssertionError("a docker that failed was read as no container")
            except RuntimeError as ex:
                assert "Cannot connect to the Docker daemon" in str(ex)
    with docker_is(stand_in(d, {"ps": [dict(out="dfb-aaaaaaaaaaaa\n")], "rm": [dict(err="Error response from daemon: permission denied\n", code=1)]})):
        try:
            K.remove_leftovers("run 1")
            raise AssertionError("a container that stayed was reported as removed")
        except RuntimeError as ex:
            assert "dfb-aaaaaaaaaaaa" in str(ex)


def event(action, at, **more):
    """One line of `docker events --format '{{json .}}'` about a container: what happened, at which second, with what."""
    return json.dumps({"Type": "container", "Action": action, "Actor": {"ID": "0" * 64, "Attributes": dict({"name": "dfb-0123456789ab", "dfb": "1"}, **more)},
                       "time": int(at), "timeNano": int(at * 1e9)}) + "\n"


def test_how_a_container_ended_and_where_containers_run_with_a_stand_in():
    """ended(): Docker's own record of how a session's container ended, which a session cannot write (its exit code and
    what it prints it can). busy_cpus(): the processors on which session containers run now, for whoever hands out
    cores. Here: how Docker's answers are read, with a stand-in for the docker command."""
    d = T.scratch("container_ended")
    name, t = "dfb-0123456789ab", 1700000000.0
    begin = event("create", t) + event("attach", t) + event("start", t + 0.3)
    cases = {
        "it ended by itself": (begin + event("die", t + 50, exitCode="3") + event("destroy", t + 50.2), dict(exit_code=3, killed=[], out_of_memory=False)),
        "killed through Docker": (begin + event("kill", t + 50, signal="9") + event("die", t + 50.1, exitCode="137") + event("destroy", t + 50.3),
                                  dict(exit_code=137, killed=[9], out_of_memory=False)),
        "stopped by a daemon that stops": (begin + event("kill", t + 50, signal="15") + event("kill", t + 60, signal="9") + event("die", t + 60.1, exitCode="137"),
                                           dict(exit_code=137, killed=[15, 9], out_of_memory=False)),
        "its program ended for memory": (begin + event("oom", t + 49.8) + event("die", t + 50, exitCode="137") + event("destroy", t + 50.2), dict(exit_code=137, killed=[], out_of_memory=True)),
        "a command of it ended for memory long before, and the session went on": (begin + event("oom", t + 20) + event("die", t + 50, exitCode="0"),
                                                                                    dict(exit_code=0, killed=[], out_of_memory=False)),
        "removed after it had ended (the supervisor's own closing command)": (begin + event("die", t + 50, exitCode="0") + event("kill", t + 50.1, signal="9") + event("destroy", t + 50.2),
                                                                                dict(exit_code=0, killed=[], out_of_memory=False)),
        "an earlier container of the same name was removed first": (event("kill", t - 5, signal="9") + event("die", t - 4.9, exitCode="137") + event("destroy", t - 4.8)
                                                                      + begin + event("die", t + 50, exitCode="0"), dict(exit_code=0, killed=[], out_of_memory=False)),
        "no record of it": ("", dict(exit_code=None, killed=[], out_of_memory=False)),
        "made and never run": (event("create", t) + event("destroy", t + 0.4), dict(exit_code=None, killed=[], out_of_memory=False)),
        "lines that are no events": ("not json\n[1, 2]\n{}\n" + begin + event("die", t + 50, exitCode="x") + "\n", dict(exit_code=None, killed=[], out_of_memory=False)),
        "a signal that is no number": (begin + event("kill", t + 50, signal="KILL") + event("die", t + 50.1, exitCode="137"), dict(exit_code=137, killed=[None], out_of_memory=False)),
    }
    with mounted(None):
        for what, (out, expected) in cases.items():
            with docker_is(stand_in(d, {"events": [dict(out=out)]})):
                assert K.ended(name, t - 1) == expected, f"{what}: {K.ended(name, t - 1)}"
        with docker_is(stand_in(d, {"events": [dict(out="")]})):
            before = time.time()
            K.ended(name, 1700000000.25)
            (asked,) = calls(d)
            assert asked[:2] == ["events", "--since"] and asked[2] == "1700000000.250" and asked[3] == "--until" and before <= float(asked[4]) <= time.time() + 1, asked
            assert asked[5:] == ["--filter", "type=container", "--filter", f"container={name}", "--format", "{{json .}}"], "this container's events, and until now: the command comes back"
        with docker_is(stand_in(d, {"events": [dict(err="Cannot connect to the Docker daemon\n", code=1)]})):
            assert K.ended(name, t) is None, "a Docker that fails gives no record, which is not the record of an ordinary end"
        with docker_is(stand_in(d, {"events": [dict(sleep=600)]})):
            t0 = time.time()
            assert K.ended(name, t, seconds=1) is None and time.time() - t0 < 9, "a Docker that does not answer is not waited for"
        with docker_is([d + "/no-such-docker"]):
            assert K.ended(name, t) is None and K.busy_cpus() == set()
        with docker_is(stand_in(d, {})):
            for bad in ("--privileged", "a b", ""):
                try:
                    K.ended(bad, t)
                    raise AssertionError(f"Docker was asked about a container named {bad!r}")
                except K.Refused:
                    pass
            assert not calls(d)
        # the processors on which session containers run
        ids = ["a" * 64, "b" * 64, "c" * 64]
        with docker_is(stand_in(d, {"ps": [dict(out="\n".join(ids) + "\n")], "inspect": [dict(out="true 16,80\ntrue 0-3\nfalse 5\n")]})):
            assert K.busy_cpus() == {16, 80, 0, 1, 2, 3}, "the processors of the containers that run; one that has ended holds none"
            assert calls(d) == [["ps", "-q", "--no-trunc", "--filter", "label=dfb=1"],
                                ["inspect", "--type", "container", "--format", "{{.State.Running}} {{.HostConfig.CpusetCpus}}"] + ids], "every container of the benchmark, whoever started it"
        with docker_is(stand_in(d, {"ps": [dict(out="\n".join(ids) + "\n")], "inspect": [dict(out="true 17,81\n", err="Error: No such container: " + "b" * 64 + "\n", code=1)]})):
            assert K.busy_cpus() == {17, 81}, "a container that ended between the two questions: the others still count"
        with docker_is(stand_in(d, {"ps": [dict(out="\n".join(ids) + "\n")], "inspect": [dict(out="true \ntrue x,7,9-8,2-\n")]})):
            assert K.busy_cpus() == {7}, "a container without processors of its own (every one of the machine) is no session's; what is no number is none"
        with docker_is(stand_in(d, {"ps": [dict(out="")]})):
            assert K.busy_cpus() == set() and [c[0] for c in calls(d)] == ["ps"], "no container: nothing more is asked"
        with docker_is(stand_in(d, {"ps": [dict(err="Cannot connect to the Docker daemon\n", code=1)]})):
            assert K.busy_cpus() == set(), "a Docker that does not answer: no container is known (the locks of the cores decide alone)"
        with docker_is(stand_in(d, {"ps": [dict(sleep=600)]})):
            t0 = time.time()
            assert K.busy_cpus(seconds=1) == set() and time.time() - t0 < 9


def test_a_question_to_the_image_with_a_stand_in():
    """ask(): what Docker is asked for one short question to the session image. The container of a question has the options
    of a session's container but for the standard input and the workspace, and nothing of this machine is mounted."""
    d = T.scratch("container_ask")
    if os.getuid() == 0:
        T.skip("a question is asked under the examiner's account, and root is never a session's account")
    with docker_is(stand_in(d, {"run": [dict(out="a line\nthe answer\n", err="a warning of Docker's own\n")]})):
        assert K.ask(["/usr/bin/python3", "-c", "print(1)", "a word"], cpus=[69, 5], image="mine:1") == (0, "a line\nthe answer\n"), "what the program printed, and no warning"
        (asked,) = calls(d)
        k = asked.index("mine:1")
        assert asked[0] == "run" and asked[k + 1:] == ["-c", "print(1)", "a word"], "the image, then the words after the program"
        options, at = {}, 1
        while at < k:
            takes = asked[at] == "--label" or dict(DESIGN + MORE)[asked[at]] is not None      # (an option that is not in the table fails here)
            options.setdefault(asked[at], []).append(asked[at + 1] if takes else None)
            at += 2 if takes else 1
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        name = options.pop("--name")
        assert re.fullmatch(r"dfb-[0-9a-f]{12}", name[0])
        assert options == {"--rm": [None], "--network": ["none"], "--read-only": [None], "--cap-drop": ["ALL"], "--security-opt": ["no-new-privileges"], "--pids-limit": [str(K.PIDS)],
                           "--cpuset-cpus": ["5,69"], "--user": [f"{os.getuid()}:{os.getgid()}"], "--hostname": ["session"], "--entrypoint": ["/usr/bin/python3"],
                           "--pull": ["never"], "--log-driver": ["none"], "--dns": ["127.0.0.1"], "--dns-search": ["."], "--ulimit": [f"nofile={soft}:{hard}", core_here()],
                           "--label": ["dfb=1"]}, f"a session's options without -i and --workdir, and no mount: {options}"
    with docker_is(stand_in(d, {"run": [dict(out="said first\n", err="what went wrong\n", code=3)]})):
        assert K.ask(["/usr/bin/python3", "-c", "x"]) == (3, "what went wrong"), "a question that fails: what was said went wrong"
        assert calls(d)[0][calls(d)[0].index("--cpuset-cpus") + 1] == ",".join(map(str, sorted(C.SHARED_CORES))), "no threads named: those the machine keeps for what is no session"
        assert C.SESSION_IMAGE in calls(d)[0], "no image named: the session image"
    with docker_is(stand_in(d, {"run": [dict(sleep=600)], "rm": [dict(out="x\n")]})):
        t0 = time.time()
        code, said = K.ask(["/usr/bin/python3", "-c", "x"], seconds=1)
        assert code is None and "did not answer within 1 seconds" in said and time.time() - t0 < 12, (code, said)
        asked, removed = calls(d)
        assert removed == ["rm", "-f", "-v", asked[asked.index("--name") + 1]], "a question that was given up: its container is removed by the name it was given"
    with docker_is([d + "/no-such-docker"]):
        code, said = K.ask(["/usr/bin/python3", "-c", "x"], seconds=2)
        assert code is None and "cannot be started" in said
    with docker_is(stand_in(d, {})):
        for bad in (dict(words=["python3"]), dict(words=[]), dict(words=["/usr/bin/python3"], cpus=[]), dict(words=["/usr/bin/python3"], cpus=["--privileged"]),
                    dict(words=["/usr/bin/python3"], image="--privileged"), dict(words=["/usr/bin/python3", None])):
            try:
                K.ask(bad.pop("words"), **bad)
                raise AssertionError(f"a question was asked with {bad}")
            except K.Refused:
                pass
        assert not calls(d), "what is refused is not asked"


# ------------------------------------------------------------------------------------------------ with Docker
_here = {}


def _sweep():
    """Remove every container this process started, by its label. Called after each test with Docker, at the end of the
    file under pytest, and when the process ends."""
    cmd = _here.get("docker")
    if not cmd:
        return
    try:
        ids = subprocess.run(cmd + ["ps", "-aq", "--filter", f"label=dfb.test={TOKEN}"], capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL).stdout.split()
        if ids:
            subprocess.run(cmd + ["rm", "-f", "-v"] + ids, capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired):
        pass


atexit.register(_sweep)
if "pytest" in sys.modules:                           # (the one fixture of this file: the net under the tests when pytest runs them; each test removes its own as well)
    import pytest

    @pytest.fixture(scope="module", autouse=True)
    def no_container_stays():
        yield
        _sweep()


@contextlib.contextmanager
def docker_here():
    """For a test that starts containers: the docker command that answers here is this process's, and the image to start
    them from is given. Skips, with the reason, where there is none. Afterwards every container of this process is removed."""
    if "docker" not in _here:
        tried, _here["docker"] = [], None
        for cmd in ([list(C.DOCKER)] if os.environ.get("DFB_DOCKER") or C.MACHINE.get("DFB_DOCKER") else [["docker"], ["sudo", "-n", "docker"]]):
            with docker_is(cmd):
                ok, why = K.docker_answers()
            if ok:
                _here["docker"] = cmd
                break
            tried.append(why)
        _here["why"] = "docker does not answer on this machine: " + "; ".join(tried)
        if _here["docker"]:
            with docker_is(_here["docker"]):
                images = [C.SESSION_IMAGE, os.environ.get("DFB_IMAGE") or f"dream-folding-bench:{__version__}"]
                _here["image"] = next((i for i in images if K.image_id(i)), None)
            _here["why"] = f"no image of the benchmark is on this machine (neither {images[0]} nor {images[1]}): docker/build.sh builds them"
    if not _here["docker"] or not _here["image"]:
        T.skip(_here["why"])
    if os.getuid() == 0:
        T.skip("these tests start a session's container under their own account, and root is never a session's account")
    with docker_is(_here["docker"]):
        try:
            yield _here["image"]
        finally:
            _sweep()


def line_of(p, mark, seconds=120):
    """The line a started program prints that begins with `mark`, as JSON; fails with what it printed instead."""
    got = []

    def read():
        for line in p.stdout:
            got.append(line)
            if line.startswith(mark + " "):
                return

    t = threading.Thread(target=read, daemon=True)
    t.start()
    t.join(seconds)
    found = [x for x in got if x.startswith(mark + " ")]
    if not found:
        p.kill()
        raise AssertionError(f"no line that begins with {mark} within {seconds} s; printed: {''.join(got)[-2000:]} {p.stderr.read()[-2000:] if p.poll() is not None else ''}")
    return json.loads(found[-1][len(mark) + 1:])


def inspect(name):
    code, out, err = K._ask(["inspect", "--type", "container", "--format", "{{json .}}", name], 30)
    assert code == 0, err
    return json.loads(out)


PROBE = r'''
import ctypes, json, os, resource, socket, sys
def attempt(f):
    try:
        return f()
    except Exception as ex:
        return "no (%s: %s)" % (type(ex).__name__, ex)
def write(path):
    with open(path, "w") as f:
        f.write("x")
    return "WRITTEN"
def read(path):
    with open(path) as f:
        return f.read()
def raw(path):
    with open(path, "rb") as f:
        return f.read()
def gateway():
    s = socket.socket(socket.AF_UNIX)
    s.settimeout(20)
    s.connect("/run/dfb/gateway.sock")
    s.sendall(b"ping")
    return s.recv(100).decode()
def reach():
    socket.create_connection(("1.1.1.1", 443), timeout=5).close()
    return "CONNECTED"
def pty():
    a, b = os.openpty()
    return "OPENED " + os.ttyname(b)
def dies():                                          # a process of the container, outside any kernel sandbox, reads the address 0
    pid = os.fork()
    if pid == 0:
        ctypes.string_at(0)
        os._exit(0)
    status = os.waitpid(pid, 0)[1]
    return [os.WTERMSIG(status) if os.WIFSIGNALED(status) else None, os.WCOREDUMP(status)]
ask = json.loads(os.environ["PROBE_ASK"])
status = dict(line.split(":", 1) for line in read("/proc/self/status").splitlines())
sys.stderr.write('PROBE-NOTICE {"written to": "the standard error"}\n')
sys.stderr.flush()
out = dict(
    argv=sys.argv[1:], cwd=os.getcwd(), host=socket.gethostname(), pid=os.getpid(), parent=os.getppid(), uid=os.getuid(), gid=os.getgid(), groups=os.getgroups(),
    first=[os.fsdecode(w) for w in raw("/proc/1/cmdline").split(b"\0")[:-1]],
    env={os.fsdecode(k): v.hex() for k, v in (x.split(b"=", 1) for x in raw("/proc/self/environ").split(b"\0") if x)},      # as this process was given it, byte for byte
    cpus=sorted(os.sched_getaffinity(0)), status={k: v.strip() for k, v in status.items() if k.startswith("Cap") or k in ("NoNewPrivs", "Seccomp", "Cpus_allowed_list", "Umask")},
    nofile=list(resource.getrlimit(resource.RLIMIT_NOFILE)), env_file=attempt(lambda: json.loads(read("/run/dfb/env.json"))), socket_dir=attempt(lambda: sorted(os.listdir("/run/dfb"))),
    core=list(resource.getrlimit(resource.RLIMIT_CORE)), first_limits=attempt(lambda: read("/proc/1/limits")), died=attempt(dies),
    interfaces=sorted(os.listdir("/sys/class/net")), routes=read("/proc/net/route").splitlines()[1:], internet=attempt(reach),
    lookup=attempt(lambda: str(socket.getaddrinfo("www.rcsb.org", 443))), resolv=read("/etc/resolv.conf"), hosts=read("/etc/hosts"),
    write={p: attempt(lambda: write(p + "/written.txt")) for p in ask["write"]}, read={p: attempt(lambda: read(p)) for p in ask["read"]},
    there={p: os.path.lexists(p) for p in ask["absent"]}, gateway=attempt(gateway), pty=attempt(pty), processes=sorted(int(x) for x in os.listdir("/proc") if x.isdigit()),
    pids_max=attempt(lambda: read("/sys/fs/cgroup/pids.max").strip()), landlock=ctypes.CDLL(None, use_errno=True).syscall(444, None, 0, 1), stdin=sys.stdin.isatty())
print("PROBE " + json.dumps(out), flush=True)
sys.stdin.readline()                                 # the test looks at the container from outside, then lets it end
sys.exit(7)
'''
# A word that only the environment of this test's session holds: drawn when the test runs, so that no command line of the
# machine (a shell that searches these files, the same test of somebody else) can hold it by chance.
ONLY_IN_THE_FILE = "only-the-file-holds-" + os.urandom(8).hex()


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


def test_a_container_started_from_the_command_line_is_what_the_design_says():
    with docker_here() as image, T.core() as cpus:
        d = T.scratch("container_live")
        ws, private, pdb, db, evaluate, net = (os.path.join(d, x) for x in ("a work=space/ws", "private", "pdb", "db", "evaluate", "net"))      # (a space and a `=` in a path)
        for x in (ws, private + "/home", private + "/tmp", pdb, db, evaluate, net):
            os.makedirs(x)
        os.makedirs(d + "/agent")
        for path, text in ((pdb + "/entry.txt", "an entry"), (db + "/db.txt", "a database"), (evaluate + "/evaluate.py", "an evaluator"), (d + "/agent/program.py", "a program"),
                           (d + "/tool.py", "a tool")):
            with open(path, "w") as f:
                f.write(text)
        listener = socket.socket(socket.AF_UNIX)                         # the socket of a gateway, on the examiner's side (bound through the directory: a path may be long)
        fd = os.open(net, os.O_RDONLY)
        listener.bind(f"/proc/self/fd/{fd}/gateway.sock")
        listener.listen(1)
        listener.settimeout(120)

        def answer():
            try:
                c, _ = listener.accept()
                c.sendall(b"pong:" + c.recv(100))
                c.close()
            except OSError:
                pass

        threading.Thread(target=answer, daemon=True).start()
        run, name = f"test-{TOKEN}-live", K.name(f"test-{TOKEN}-live", "t007")
        asked = dict(write=["/work", "/session", "/session/tmp", "/", "/tmp", "/var/tmp", "/etc", "/usr", "/opt/dfb", "/home", "/run", "/data", "/data/pdb", "/data/seqdb/made_up",
                            "/tools", "/tools/evaluate", "/tools/agent", "/opt/dfb/tools", "/run/dfb", "/dev", "/dev/shm", "/dev/mqueue", "/proc", "/sys"],
                     read=["/data/pdb/entry.txt", "/data/seqdb/made_up/db.txt", "/tools/evaluate/evaluate.py", "/tools/agent/program.py", "/opt/dfb/tools/made_up_tool.py"],
                     absent=["/var/run/docker.sock", "/run/docker.sock", "/run/containerd/containerd.sock", "/opt/dream-folding-bench/datasets/casp16/references/T1201.pdb", d, C.ROOT,
                             os.path.expanduser("~")], word=ONLY_IN_THE_FILE)
        env = {"PATH": "/opt/dfb/session-python/bin:/usr/bin:/bin", "HOME": "/session/home", "TMPDIR": "/session/tmp", "ANTHROPIC_API_KEY": NO_KEY, "PROBE_ASK": json.dumps(asked),
               "ANTHROPIC_VERTEX_BASE_URL": f"http://127.0.0.1:41234/{ONLY_IN_THE_FILE}/v1",
               "ODD": f'two words, a comma: a colon = "quotes" $HOME `id`\nand a second line with {ONLY_IN_THE_FILE}',
               "EMPTY": "", "NOT_ASCII": f"caf\u00e9 \u4e2d\u6587 {ONLY_IN_THE_FILE}", "NO_TEXT": os.fsdecode(b"\xff\xfe raw " + ONLY_IN_THE_FILE.encode())}
        words = ["one", "two words", "--three", "a,b:c=d", "line\nline"]
        mine = os.umask(0o027)                                           # (another mask than Docker's own, 0022: the session's command must get this one)
        os.umask(mine)
        # The first process and its relay are this checkout's, laid over the image's own as the examiner lays them (session.py):
        # an image built from an earlier state of the code has another init.py.
        tools = {K.INIT: os.path.join(C.PACKAGE, "sandbox", "init.py"), K.TOOLS + "/relay.py": os.path.join(C.PACKAGE, "sandbox", "relay.py")}
        K.write_env(net, env)
        argv = K.command([K.PYTHON, "-c", PROBE] + words, cpus=cpus, name=name, image=image, env=env, umask=0o027, one_stream=True, exceptions={"devices": ["pty"], "proc": True},
                         labels=dict(K.labels(run, "t007"), **{"dfb.test": TOKEN}), socket_dir=net,
                         mounts=dict(workspace=ws, private=private, data={"pdb": pdb, "seqdb/made_up": db}, evaluate=evaluate,
                                     more=dict(tools, **{"/tools/agent": d + "/agent", "/opt/dfb/tools/made_up_tool.py": d + "/tool.py"})))
        safe(argv)
        p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            assert line_of(p, "PROBE-NOTICE") == {"written to": "the standard error"}, "what the command writes to its standard error leaves the container on the one stream"
            seen = line_of(p, "PROBE")
            # ---- from inside
            assert seen["interfaces"] == ["lo"], f"a network interface besides loopback: {seen['interfaces']}"
            assert seen["routes"] == [] and "unreachable" in seen["internet"], f"a route: {seen['routes']}, {seen['internet']}"
            assert seen["lookup"].startswith("no (") and "nameserver 127.0.0.1" in seen["resolv"] and "search" not in re.sub(r"(?m)^#.*$", "", seen["resolv"]), seen["resolv"]
            theirs = {w for line in open("/etc/resolv.conf") if line.split()[:1] == ["search"] for w in line.split()[1:]} if os.path.exists("/etc/resolv.conf") else set()
            assert not [w for w in theirs if w != "." and w in seen["resolv"]], "a search domain of this machine is in the container"
            assert socket.gethostname() not in seen["resolv"] + seen["hosts"], "the name of this machine is in the container"
            assert seen["host"] == "session" and seen["cwd"] == "/work" and seen["argv"] == words, (seen["host"], seen["cwd"], seen["argv"])
            assert all(seen["status"][k] == "0000000000000000" for k in ("CapInh", "CapPrm", "CapEff", "CapBnd", "CapAmb")), f"a capability: {seen['status']}"
            assert seen["status"]["NoNewPrivs"] == "1" and seen["status"]["Seccomp"] == "2", "no new privileges; Docker's own filter of system calls is on"
            assert seen["cpus"] == sorted(cpus), f"the hardware threads of the session's core are {sorted(cpus)}, the container has {seen['cpus']}"
            assert (seen["uid"], seen["gid"], seen["groups"]) == (os.getuid(), os.getgid(), [os.getgid()]) and seen["uid"] != 0, "the examiner's account, and no group besides"
            wrote = sorted(k for k, v in seen["write"].items() if v == "WRITTEN")
            assert {"/work", "/session", "/session/tmp"} <= set(wrote), f"the session cannot write into its own directories: {seen['write']}"
            # Besides its two directories a container can write into the two memory file systems Docker gives every container, its
            # own and gone with it. The kernel sandbox inside opens neither to the agent program (tests/test_isolation.py: /dev/shm).
            assert set(wrote) <= {"/work", "/session", "/session/tmp", "/dev/shm", "/dev/mqueue"}, f"written where a session has nothing to write: {wrote}"
            for path in ("/", "/tmp", "/var/tmp", "/etc", "/usr", "/opt/dfb", "/home", "/run", "/data/pdb", "/data/seqdb/made_up", "/tools/evaluate", "/tools/agent", "/opt/dfb/tools",
                         "/run/dfb"):
                assert "Read-only file system" in seen["write"][path], f"{path}: {seen['write'][path]}"
            assert seen["read"] == {"/data/pdb/entry.txt": "an entry", "/data/seqdb/made_up/db.txt": "a database", "/tools/evaluate/evaluate.py": "an evaluator",
                                    "/tools/agent/program.py": "a program", "/opt/dfb/tools/made_up_tool.py": "a tool"}, seen["read"]
            assert not any(seen["there"].values()), f"in the container, and it must not be: {[k for k, v in seen['there'].items() if v]}"
            assert seen["gateway"] == "pong:ping", f"the socket of the gateway, in a directory that cannot be written: {seen['gateway']}"
            # its first process is init.py with its options, then the command, word for word; the command is its child
            assert seen["first"] == [K.PYTHON] + INIT + ["--env", ENV, "--umask", "0027", "--one-stream", "--", K.PYTHON, "-c", PROBE] + words, seen["first"][:9]
            assert seen["pid"] != 1 and seen["parent"] == 1 and len(seen["processes"]) <= 4 and seen["stdin"] is False, "a child of the container's first process, without a terminal"
            # its environment: what the file holds, every value as it is, and nothing of the container's own (Docker gives the first process HOSTNAME, HOME and a PATH)
            assert {k: bytes.fromhex(v) for k, v in seen["env"].items()} == {k: os.fsencode(v) for k, v in env.items()}, \
                f"the command's environment is not the session's, name by name and byte by byte: {sorted(set(seen['env']) ^ set(env))}"
            assert "HOSTNAME" not in seen["env"] and seen["env_file"] == {k: v for k, v in env.items()} and seen["socket_dir"] == ["env.json", "gateway.sock"], \
                "(without the kernel sandbox, which closes /run/dfb to the agent program, the first process's account reads the file: it is the examiner's own)"
            assert seen["status"]["Umask"] == "0027", f"the file mode mask of the command is the one given, not the container's: {seen['status']['Umask']}"
            assert seen["nofile"] == list(resource.getrlimit(resource.RLIMIT_NOFILE)), f"the limit on open files is the examiner's own: {seen['nofile']}"
            # The core limit of the container's first process, which stands outside the kernel sandbox with its relay, and of
            # what it starts: 1 where this machine pipes the memory of a process that dies of a signal to a program (the
            # kernel then starts no such program for them), else 0. Without the option it was Docker's own (no limit at all).
            n = int(core_here()[-1])
            assert re.search(rf"(?m)^Max core file size +{n} +{n} ", seen["first_limits"]), f"the core limit of the container's first process is not {n}: {seen['first_limits']}"
            assert seen["core"] == [n, n], f"the core limit of the command is {seen['core']}, not {n}"
            # ... and what that limit is for: a process that dies of a signal there (11: it read the address 0) ends without the
            # mark of a dump, which the kernel sets when it writes a core file or hands the memory to the machine's crash handler
            assert seen["died"] == [11, False], f"a process of the container that died of a signal, outside the kernel sandbox: {seen['died']}"
            assert seen["pty"].startswith("OPENED /dev/pts/"), f"the container's own pseudo-terminals, for the agent that needs them: {seen['pty']}"
            assert seen["pids_max"] in (str(K.PIDS),) or seen["pids_max"].startswith("no ("), seen["pids_max"]
            assert seen["landlock"] == T.landlock_abi(), "the kernel sandbox can be set up inside: Docker's filter lets Landlock through"
            # ---- on this machine
            assert os.stat(os.path.join(ws, "written.txt")).st_uid == os.getuid() and os.path.exists(os.path.join(private, "tmp", "written.txt"))
            assert os.stat(os.path.join(ws, "written.txt")).st_mode & 0o777 == 0o640, "what the command writes has the modes of the mask it was given"
            assert sorted(os.listdir(pdb)) == ["entry.txt"] and sorted(os.listdir(evaluate)) == ["evaluate.py"] and sorted(os.listdir(net)) == ["env.json", "gateway.sock"]
            assert sorted(os.listdir(d + "/agent")) == ["program.py"]
            # No process of this machine has a value of the session's environment on its command line, where every account
            # reads it: not the docker command, not `sudo` before it, not a process of the container. (The container's own
            # name is in several of them: the search finds what is there.)
            lines = command_lines()
            assert len([1 for w in lines.values() if name.encode() in w]) >= 1, "the docker command of this container was not among the processes that were looked at"
            assert len([1 for w in lines.values() if PROBE.encode() in w]) >= 1, "the session's own command, a process of the container, was not among them either"
            found = {pid: b" ".join(w)[:200] for pid, w in lines.items() if any(ONLY_IN_THE_FILE.encode() in x for x in w)}
            assert not found, f"a value of the session's environment is on the command line of {len(found)} processes: {found}"
            # ---- from outside: what Docker says the container is
            rec = inspect(name)
            host, config = rec["HostConfig"], rec["Config"]
            assert host["NetworkMode"] == "none" and host["ReadonlyRootfs"] is True and host["Privileged"] is False and host["CapDrop"] == ["ALL"] and not host.get("CapAdd")
            assert host["SecurityOpt"] == ["no-new-privileges"] and host["PidsLimit"] == K.PIDS and host["CpusetCpus"] == ",".join(map(str, sorted(cpus)))
            soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
            assert sorted(host["Ulimits"], key=lambda u: u["Name"]) == [{"Name": "core", "Hard": n, "Soft": n}, {"Name": "nofile", "Hard": hard, "Soft": soft}], host["Ulimits"]
            code, out, _ = K._ask(["info", "--format", "{{json .SecurityOptions}}"], 30)      # Docker's own profiles are left as they are: where the daemon has AppArmor,
            if code == 0 and "name=apparmor" in out:                                          # the container is under Docker's profile
                assert rec.get("AppArmorProfile") == "docker-default", rec.get("AppArmorProfile")
            assert not host.get("Devices") and not host.get("DeviceRequests") and not host.get("DeviceCgroupRules") and not host.get("GroupAdd")
            assert host["AutoRemove"] is True and host["LogConfig"]["Type"] == "none" and host["Dns"] == ["127.0.0.1"] and host["DnsSearch"] == ["."]
            assert not host.get("Binds") and not host.get("VolumesFrom") and not host.get("PortBindings") and not host.get("PublishAllPorts") and not host.get("Tmpfs")
            assert host.get("PidMode", "") == "" and host.get("UTSMode", "") == "" and host.get("UsernsMode", "") == "" and host.get("IpcMode", "") in ("", "private", "shareable")
            assert {m["Destination"]: (m["Source"], m["RW"], m["Type"]) for m in rec["Mounts"]} == {
                "/work": (ws, True, "bind"), "/session": (private, True, "bind"), "/data/pdb": (pdb, False, "bind"), "/data/seqdb/made_up": (db, False, "bind"),
                "/tools/evaluate": (evaluate, False, "bind"), "/run/dfb": (net, False, "bind"), "/tools/agent": (d + "/agent", False, "bind"),
                "/opt/dfb/tools/made_up_tool.py": (d + "/tool.py", False, "bind"), K.INIT: (tools[K.INIT], False, "bind"),
                K.TOOLS + "/relay.py": (tools[K.TOOLS + "/relay.py"], False, "bind")}, rec["Mounts"]
            assert config["User"] == f"{os.getuid()}:{os.getgid()}" and config["Hostname"] == "session" and config["WorkingDir"] == "/work" and config["Tty"] is False
            assert config["Entrypoint"] == [K.PYTHON] and config["OpenStdin"] is True and rec["Name"] == "/" + name and rec["State"]["Running"] is True
            # ... and what Docker keeps about the container holds no variable of the session and no value of one
            record, _ = K._image_record(image)
            assert sorted(config.get("Env") or []) == sorted(record["Config"].get("Env") or []), f"Docker was given a variable for the container: {config.get('Env')}"
            assert ONLY_IN_THE_FILE not in json.dumps(rec) and NO_KEY not in json.dumps(rec), "a value of the session's environment is in what Docker keeps about the container"
            labels = config["Labels"]
            image_labels = record["Config"].get("Labels") or {}                  # (a container carries its image's labels too: `dfb.agents`, the agents whose programs the image holds)
            assert {k: v for k, v in labels.items() if k.startswith("dfb") and k not in image_labels} == {"dfb": "1", "dfb.run": run, "dfb.session": "t007", "dfb.exceptions": "proc,pty", "dfb.test": TOKEN}
            assert K.leftovers(run) == [name] and K.leftovers(run + "-another") == []
            # ---- its end: the exit code of the first process is the command's; nothing stays
            p.stdin.write("\n")
            p.stdin.flush()
            assert p.wait(timeout=120) == 7, p.stderr.read()[-800:]
            assert p.stderr.read() == "", "nothing came on the docker command's second stream: the command's two were one"
            assert K.remove(name) and K.leftovers(run) == [], "removed by Docker when its first process ended"
        finally:
            if p.poll() is None:
                K.remove(name)
                p.wait(timeout=60)
            listener.close()
            os.close(fd)


CLIENT = r'''
import os, sys, urllib.request
answer = urllib.request.urlopen("http://127.0.0.1:%s/SECRET/v1/models" % sys.argv[1], timeout=30).read().decode()
print("CLIENT %s | pid %d of %d | %s" % (answer, os.getpid(), os.getppid(), ",".join(sorted(os.environ))), flush=True)
sys.exit(5)
'''


def test_the_sessions_port_reaches_its_gateway_through_the_first_process():
    with docker_here() as image, T.core() as cpus:
        d = T.scratch("container_gateway")
        for x in ("ws", "private/home", "private/tmp", "net"):
            os.makedirs(os.path.join(d, x))
        listener = socket.socket(socket.AF_UNIX)                         # a gateway's socket on the examiner's side, as the examiner's relay makes it
        fd = os.open(d + "/net", os.O_RDONLY)
        listener.bind(f"/proc/self/fd/{fd}/gateway.sock")
        listener.listen(1)
        listener.settimeout(120)
        heard = []

        def answer():
            try:
                c, _ = listener.accept()
                heard.append(c.recv(4096).split(b"\r\n")[0].decode())
                c.sendall(b"HTTP/1.0 200 OK\r\nContent-Length: 16\r\n\r\nfrom the outside")
                c.close()
            except OSError:
                pass

        threading.Thread(target=answer, daemon=True).start()
        # (the first process and its relay are this checkout's, laid over the image's own as the examiner lays them)
        tools = {K.INIT: os.path.join(C.PACKAGE, "sandbox", "init.py"), K.TOOLS + "/relay.py": os.path.join(C.PACKAGE, "sandbox", "relay.py")}
        env = {"PATH": "/usr/bin:/bin", "HOME": "/session/home", "TMPDIR": "/session/tmp", "LANG": "C.UTF-8"}
        kw = dict(cpus=cpus, name=K.name(None, "t000"), image=image, labels={"dfb.test": TOKEN}, socket_dir=d + "/net", port="41877", env=env, umask="0022", one_stream=True,
                  mounts=dict(workspace=d + "/ws", private=d + "/private", more=tools))
        try:
            K.write_env(d + "/net", env)
            argv = K.command([K.PYTHON, "-c", CLIENT, "41877"], **kw)
            c = safe(argv)
            assert c["rest"] == INIT + ["--env", ENV, "--umask", "0022", "--one-stream", "--port", "41877", "--", K.PYTHON, "-c", CLIENT, "41877"] and "/run/dfb" in c["mounts"], \
                "the command line of every session with a model: init.py's options, then the session's own words"
            r = subprocess.run(argv, capture_output=True, text=True, timeout=300, stdin=subprocess.DEVNULL)
            assert r.returncode == 5, f"the container ends as the session's command ended (5), not with {r.returncode}: {r.stderr[-800:]}"
            assert r.stdout.startswith("CLIENT from the outside | pid ") and " of 1 | " in r.stdout and r.stderr == "", f"{r.stdout!r} {r.stderr[-500:]}"
            assert r.stdout.strip().rsplit(" | ", 1)[1] == ",".join(sorted(env)), "the command has the variables of the file, and no other"
            assert heard == ["GET /SECRET/v1/models HTTP/1.1"], "the session's call to its own port arrived at the gateway's socket outside, word for word"
            assert sorted(os.listdir(d + "/net")) == ["env.json", "gateway.sock"] and K.remove(kw["name"])
        finally:
            listener.close()
            os.close(fd)


ASKED = r'''
import json, os, resource
def attempt(f):
    try:
        return f()
    except Exception as ex:
        return "no (%s)" % type(ex).__name__
with open("/proc/self/status") as f:
    status = dict(line.split(":", 1) for line in f.read().splitlines())
with open("/proc/self/mountinfo") as f:
    mounted = [line.split()[4] for line in f]
print("ASKED " + json.dumps(dict(uid=os.getuid(), gid=os.getgid(), interfaces=sorted(os.listdir("/sys/class/net")), caps=status["CapEff"].strip(), new=status["NoNewPrivs"].strip(),
                                 cpus=sorted(os.sched_getaffinity(0)), nofile=list(resource.getrlimit(resource.RLIMIT_NOFILE)), host=os.uname().nodename,
                                 core=list(resource.getrlimit(resource.RLIMIT_CORE)),
                                 write={p: attempt(lambda: open(p + "/x", "w").close() or "WRITTEN") for p in ("/", "/tmp", "/opt/dfb")},
                                 mounted=[m for m in mounted if m.startswith(("/work", "/session", "/data", "/tools", "/run/dfb", "/opt/dfb"))])))
'''


def test_a_question_to_the_session_image_is_asked_in_a_container_that_has_nothing():
    with docker_here() as image, T.core() as cpus:
        code, said = K.ask([K.PYTHON, "-c", ASKED], cpus=cpus, image=image)
        assert code == 0 and said.startswith("ASKED "), (code, said)
        seen = json.loads(said[6:])
        assert seen["interfaces"] == ["lo"] and seen["caps"] == "0000000000000000" and seen["new"] == "1" and seen["host"] == "session", seen
        assert (seen["uid"], seen["gid"]) == (os.getuid(), os.getgid()) and seen["cpus"] == sorted(cpus) and seen["nofile"] == list(resource.getrlimit(resource.RLIMIT_NOFILE)), seen
        assert seen["core"] == [int(core_here()[-1])] * 2, f"the core limit of a question's container is a session's: {seen['core']}"
        assert all(v.startswith("no (") for v in seen["write"].values()) and seen["mounted"] == [], f"a root that cannot be written, and no directory of this machine: {seen}"
        assert K.ask(["/usr/bin/python3", "-c", "import sys; print('said first'); sys.exit('what went wrong')"], cpus=cpus, image=image) == (1, "what went wrong"), \
            "a question that fails: its exit code, and what it said went wrong"
        code, said = K.ask(["/usr/bin/no-such-program"], cpus=cpus, image=image)
        assert code not in (0, None) and "no-such-program" in said, (code, said)
        # a question that is not answered in its time: given up, and its container is removed with what ran in it
        mark, t0 = str(60000000 + os.getpid() % 1000000), time.time()
        code, said = K.ask(["/usr/bin/sleep", mark], cpus=cpus, seconds=4, image=image)
        assert code is None and "did not answer within 4 seconds" in said and time.time() - t0 < 60, (code, said, time.time() - t0)
        until = time.time() + 20
        while time.time() < until and [1 for w in command_lines().values() if mark.encode() in w and b"sleep" in w[0]]:
            time.sleep(0.2)
        assert not [1 for w in command_lines().values() if mark.encode() in w and b"sleep" in w[0]], "the question was given up, and its container runs on"
        code, said = K.ask(["/usr/bin/true"], image=f"dream-folding-bench-session:0.0.0-not-there-{TOKEN}", cpus=cpus)
        assert code not in (0, None) and "No such image" in said, "an image that is not on the machine is never fetched for a question either"
        for words in ([], ["python3", "-c", "print(1)"], ["--privileged"], "python3", None, [K.PYTHON, 7]):
            try:
                K.ask(words, cpus=cpus, image=image)
                raise AssertionError(f"{words!r} was taken for a question to the image")
            except K.Refused:
                pass


def test_removing_containers_leaves_nothing():
    with docker_here() as image, T.core() as cpus:
        d = T.scratch("container_removal")
        run_a, run_b, started = f"test-{TOKEN}-a", f"test-{TOKEN}-b", []
        try:
            for run, who in ((run_a, "t000"), (run_a, "t001"), (run_b, "t000")):
                ws = os.path.join(d, run[-1] + who)
                os.makedirs(ws + "/ws")
                os.makedirs(ws + "/private")
                name = K.name(run, who)
                argv = K.command(["300"], cpus=cpus, name=name, image=image, labels=dict(K.labels(run, who), **{"dfb.test": TOKEN}), first=["/bin/sleep"],
                                 mounts=dict(workspace=ws + "/ws", private=ws + "/private"))
                safe(argv)
                started.append((name, subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)))
            (a0, p0), (a1, p1), (b0, p2) = started
            until = time.time() + 120
            while time.time() < until and (len(K.leftovers(run_a)) < 2 or len(K.leftovers(run_b)) < 1):
                assert all(p.poll() is None for _, p in started), [p.stderr.read()[-500:] for _, p in started if p.poll() is not None]
                time.sleep(0.3)
            assert K.leftovers(run_a) == sorted([a0, a1]) and K.leftovers(run_b) == [b0], "found by the label of their run"
            assert all(inspect(n)["State"]["Running"] for n in (a0, a1, b0))
            # one by its name: a running container is ended and removed; a second time there is nothing, and that is no error
            assert K.remove(a0) and K.leftovers(run_a) == [a1] and p0.wait(timeout=60) != 0
            assert K.remove(a0) and K.remove("dfb-" + "0" * 12), "quiet when it is not there"
            # the same through the command line the supervisor is given
            r = subprocess.run(K.remove_command(a0), capture_output=True, text=True, timeout=60)
            assert r.returncode in (0, 1) and K.leftovers(run_a) == [a1]
            # what an examiner that died left behind, by the run's label: all of that run, none of another
            assert K.remove_leftovers(run_a) == [a1] and K.leftovers(run_a) == [] and K.leftovers(run_b) == [b0], "another run's container is not touched"
            assert p1.wait(timeout=60) != 0 and p2.poll() is None
            assert K.remove_leftovers(run_a) == [], "nothing left: nothing to do"
            assert K.remove_leftovers(run_b) == [b0] and K.leftovers(run_b) == [] and p2.wait(timeout=60) != 0
            code, out, _ = K._ask(["ps", "-aq", "--filter", f"label=dfb.test={TOKEN}"], 30)
            assert code == 0 and out.split() == [], "no container of this test is left"
        finally:
            for name, p in started:
                if p.poll() is None:
                    K.remove(name)
                    p.wait(timeout=60)


def test_docker_itself_says_how_a_container_ended_and_where_containers_run():
    """ended() and busy_cpus() against Docker itself. Four containers started from the command line of a session, with
    another first process: one that ends by itself, one whose program ends itself with exit code 137 (what a kill
    looks like from its exit code alone), one that somebody kills through Docker, and one that takes more memory than
    its limit. A session can write its exit code; what is asked here it cannot write."""
    with docker_here() as image, T.core() as cpus:
        d = T.scratch("container_how_ended")
        run, started = f"test-{TOKEN}-ended", []

        def begin(who, code, **more):
            ws = os.path.join(d, who)
            os.makedirs(ws + "/ws")
            os.makedirs(ws + "/private")
            name, t0 = K.name(run, who), time.time()
            argv = K.command(["-c", code], cpus=cpus, name=name, image=image, labels=dict(K.labels(run, who), **{"dfb.test": TOKEN}), first=["/usr/bin/python3"],
                             mounts=dict(workspace=ws + "/ws", private=ws + "/private"), **more)
            safe(argv)
            p = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            started.append((name, p))
            return name, t0, p
        try:
            name, t0, p = begin("t000", "raise SystemExit(3)")
            assert p.wait(timeout=120) == 3 and K.ended(name, t0) == dict(exit_code=3, killed=[], out_of_memory=False), f"it ended by itself: {K.ended(name, t0)}"
            name, t0, p = begin("t001", "import os; os._exit(137)")
            assert p.wait(timeout=120) == 137 and K.ended(name, t0) == dict(exit_code=137, killed=[], out_of_memory=False), \
                f"a program that ends with the exit code of a kill: Docker has no kill and no shortage of memory on record: {K.ended(name, t0)}"
            name, t0, p = begin("t002", "import time; print('up', flush=True); time.sleep(300)")
            assert p.stdout.readline() == "up\n"
            busy = K.busy_cpus()
            assert set(cpus) <= busy, f"a session container runs on the threads {sorted(cpus)}, and busy_cpus() gives {sorted(busy)}"
            assert K._ask(["kill", name], 60)[0] == 0                    # somebody else: not the examiner, not the session
            assert p.wait(timeout=120) == 137 and K.ended(name, t0) == dict(exit_code=137, killed=[9], out_of_memory=False), f"killed through Docker: {K.ended(name, t0)}"
            name, t0, p = begin("t003", "x = bytearray(400 << 20); print(len(x))", memory=0.125)
            code = p.wait(timeout=120)
            how = K.ended(name, t0)
            assert code == 137 and how == dict(exit_code=137, killed=[], out_of_memory=True), f"400 MB under a limit of 128 MB: exit code {code}, and Docker says {how}"
            # a child that the kernel ends at the limit, and a program that goes on: the session did not end by it
            name, t0, p = begin("t004", "import subprocess, sys, time; r = subprocess.run([sys.executable, '-c', 'x = bytearray(400 << 20)']).returncode; time.sleep(12); "
                                        "print('the command ended with', r)", memory=0.125)
            out = p.communicate(timeout=120)[0]
            assert p.returncode == 0 and out == "the command ended with -9\n" and K.ended(name, t0) == dict(exit_code=0, killed=[], out_of_memory=False), \
                f"a command of the session ended for memory twelve seconds before the session ended well: {out!r} {K.ended(name, t0)}"
            assert K.ended("dfb-" + "0" * 12, t0) == dict(exit_code=None, killed=[], out_of_memory=False), "a name that never was: no record"
            assert not set(cpus) & K.busy_cpus(), "all of them have ended: none runs on these threads"
        finally:
            for name, p in started:
                if p.poll() is None:
                    K.remove(name)
                    p.wait(timeout=60)
                for stream in (p.stdout, p.stderr):
                    stream.close()


def test_what_this_machine_has_for_session_containers():
    with docker_here() as image:
        assert re.fullmatch(r"sha256:[0-9a-f]{64}", K.image_id(image)) and K.image_id(f"dream-folding-bench-session:0.0.0-not-there-{TOKEN}") is None
        ok, why = K.image_ready(image)
        record, _ = K._image_record(image)
        if (record["Config"].get("Labels") or {}).get("org.opencontainers.image.version") == __version__:
            assert ok and image in why and K.available(image) == (True, f"{K.docker_answers()[1]}; {why}"), why
        else:
            assert not ok and "docker/build.sh" in why, why
        ok, why = K.available(f"dream-folding-bench-session:0.0.0-not-there-{TOKEN}")
        assert not ok and "is not on this machine" in why and "docker/build.sh" in why, why
        ok, why = K.docker_answers()
        assert ok and re.match(r"docker \d+\.\d+", why), why
        # an image that is not on the machine is never fetched: the container does not start, and says so at once
        d = T.scratch("container_no_image")
        os.makedirs(d + "/ws")
        os.makedirs(d + "/private")
        with T.core() as cpus:
            argv = K.command(["x"], cpus=cpus, name=K.name(None, "t000"), image=f"dream-folding-bench-session:0.0.0-not-there-{TOKEN}", labels={"dfb.test": TOKEN},
                             mounts=dict(workspace=d + "/ws", private=d + "/private"), first=["/bin/true"])
            t0 = time.time()
            r = subprocess.run(argv, capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL)
        assert r.returncode == 125 and "No such image" in r.stderr and time.time() - t0 < 30, (r.returncode, r.stderr[-300:])


EXAMINER = r'''
import json, os, subprocess
from dfbench import container as K
ask = json.loads(os.environ["EXAMINER_ASK"])
out = dict(id=K.own_container(), table=K.own_mounts(), host={}, refused={}, available=K.available(ask["image"]))
for path in ask["paths"]:
    try:
        out["host"][path] = K.host_path(path)
    except ValueError as ex:
        out["refused"][path] = str(ex)
ws = "/runs/r/sessions/t000"
for d in (ws, ws + ".private", "/tmp/elsewhere"):
    os.makedirs(d)
with open(ws + "/from_the_examiner.txt", "w") as f:
    f.write("written by the examiner. ")
kw = dict(cpus=ask["cpus"], name=ask["name"], image=ask["image"], labels={"dfb.test": ask["token"], "dfb.run": ask["run"]},
          first=["/bin/sh", "-c", "cat /work/from_the_examiner.txt /data/pdb/entry.txt && echo written by the session > /work/from_the_session.txt"])
argv = K.command([], mounts=dict(workspace=ws, private=ws + ".private", data={"pdb": "/data/pdb_views/2020-01-01"}), **kw)
r = subprocess.run(argv, capture_output=True, text=True, timeout=300, stdin=subprocess.DEVNULL)
out.update(argv=argv, code=r.returncode, said=r.stdout, err=r.stderr[-800:], back=open(ws + "/from_the_session.txt").read() if os.path.exists(ws + "/from_the_session.txt") else None)
try:
    K.command([], mounts=dict(workspace="/tmp/elsewhere", private=ws + ".private"), **kw)
    out["elsewhere"] = "a command line was made"
except ValueError as ex:
    out["elsewhere"] = str(ex)
out["left"] = K.leftovers(ask["run"])
print("EXAMINER " + json.dumps(out), flush=True)
'''


def test_an_examiner_in_a_container_names_the_machines_directories():
    with docker_here() as image, T.core() as cpus:
        client, sock = shutil.which(K.docker()[-1]), "/var/run/docker.sock"
        if not client or not os.path.exists(sock) or not stat.S_ISSOCK(os.stat(sock).st_mode):
            T.skip(f"needs the docker command as a file of this machine and Docker's socket at {sock}, to give both to a container that plays the examiner")
        d = T.scratch("container_examiner")
        for x in ("runs", "views/2020-01-01"):
            os.makedirs(os.path.join(d, x))
        with open(os.path.join(d, "views/2020-01-01/entry.txt"), "w") as f:
            f.write("an entry of the data.")
        with open(os.path.join(d, "runs/machine.json"), "w") as f:
            f.write("{}")
        run = f"test-{TOKEN}-examiner"
        ask = dict(image=image, cpus=cpus, name=K.name(run, "t000"), token=TOKEN, run=run,
                   paths=["/runs/r/sessions/t000", "/runs", "/data/pdb_views/2020-01-01", "/repo/dfbench", "/opt/dfb", "/tmp/elsewhere", "/scratch/x", "/etc/hosts"])
        # A container that plays the examiner, as `dfb --docker` would start one for container isolation: the runs and the data
        # mounted, Docker's socket with its group, the docker command. It gets the name of no container, and a host name that
        # is not its id: it must find itself by what the kernel shows it. (This checkout is mounted for the code under test.)
        argv = K.docker() + ["run", "--rm", "-i", "--label", f"dfb.test={TOKEN}", "--cpuset-cpus", ",".join(map(str, cpus)), "--pull", "never", "--network", "none",
                             "--hostname", "examiner", "--user", f"{os.getuid()}:{os.getgid()}", "--group-add", str(os.stat(sock).st_gid), "--tmpfs", "/scratch",
                             "--cidfile", os.path.join(d, "cid"), "-v", f"{sock}:{sock}", "-v", f"{os.path.realpath(client)}:/usr/local/bin/docker:ro", "-v", f"{T.REPO}:/repo:ro",
                             "-v", f"{d}/runs:/runs", "-v", f"{d}/views:/data/pdb_views:ro", "-e", "HOME=/tmp", "-e", "PYTHONPATH=/repo", "-e", "PYTHONDONTWRITEBYTECODE=1",
                             "-e", "DFB_DOCKER=docker", "-e", "DFB_MACHINE=/runs/machine.json", "-e", "EXAMINER_ASK=" + json.dumps(ask), "--entrypoint", K.PYTHON, image, "-c", EXAMINER]
        r = subprocess.run(argv, capture_output=True, text=True, timeout=600, stdin=subprocess.DEVNULL)
        found = [x for x in r.stdout.splitlines() if x.startswith("EXAMINER ")]
        if not found and ("docker" in r.stderr and ("not found" in r.stderr or "cannot be started" in r.stderr or "GLIBC" in r.stderr)):
            T.skip(f"the docker command of this machine does not run inside the image: {r.stderr.strip()[-300:]}")
        assert found, f"the examiner's container said: {r.stdout[-1500:]} {r.stderr[-1500:]}"
        seen = json.loads(found[-1][9:])
        with open(os.path.join(d, "cid")) as f:
            assert seen["id"] == f.read().strip(), "the container it runs in, found from /proc/self/mountinfo (its host name is not its id, and no variable names it)"
        assert [d + "/runs", "/runs"] in [[s, t] for t, s in seen["table"]] and ["/scratch", None] in seen["table"], seen["table"]
        assert seen["host"] == {"/runs/r/sessions/t000": d + "/runs/r/sessions/t000", "/runs": d + "/runs", "/data/pdb_views/2020-01-01": d + "/views/2020-01-01",
                                "/repo/dfbench": T.REPO + "/dfbench"}, seen["host"]
        for path, where in (("/opt/dfb", "own file system"), ("/tmp/elsewhere", "own file system"), ("/scratch/x", "memory file system"), ("/etc/hosts", "own file system")):
            assert path in seen["refused"][path] and where in seen["refused"][path] and "the Docker daemon cannot see it" in seen["refused"][path], seen["refused"]
        assert seen["available"][0] is True and "the examiner runs in a container, and its mounts are known" in seen["available"][1], seen["available"]
        # the session's container it started was given the machine's directories, and the two saw each other's files
        c = safe(["docker" if w == "docker" and k == 0 else w for k, w in enumerate(seen["argv"])] if K.docker() == ["docker"] else K.docker() + seen["argv"][1:])
        assert c["mounts"] == {"/work": (d + "/runs/r/sessions/t000", True), "/session": (d + "/runs/r/sessions/t000.private", True), "/data/pdb": (d + "/views/2020-01-01", False)}
        assert seen["code"] == 0 and seen["said"] == "written by the examiner. an entry of the data.", (seen["code"], seen["said"], seen["err"])
        assert seen["back"] == "written by the session\n" and open(os.path.join(d, "runs/r/sessions/t000/from_the_session.txt")).read() == "written by the session\n"
        assert "the workspace" in seen["elsewhere"] and "/tmp/elsewhere" in seen["elsewhere"] and "own file system" in seen["elsewhere"], seen["elsewhere"]
        assert seen["left"] == [] and K.leftovers(run) == [], "and nothing of it is left"


if __name__ == "__main__":
    try:
        T.main(globals())
    finally:
        _sweep()
