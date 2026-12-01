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
"""The fleet and container isolation, on one machine: "nodes" that are directories, no network, no model.

    python -m pytest tests/test_fleet_isolation.py        or        python tests/test_fleet_isolation.py [WORD ...]

A run with `--isolation container` gives every session a container of its own, which the run's worker starts through the
Docker of its node. Here the fleet's part of that is checked, with made-up nodes as tests/test_fleet.py makes them (its
helpers are used):

    the option reaches the worker's command line on a native and on a docker node, and a run is asked about, placed and
    verified as the run it is; a docker node gives its Docker socket to the worker of such a run and to no other, and
    none at all when its file says `docker_socket = false`; what a worker's container mounts are directories of the
    node under their full paths; the placing passes over a node that cannot make containers, with the reason;
    `dfb fleet check` says for every node whether container isolation is possible there; `dfb fleet setup` brings this
    checkout to a native node, through a transport that takes one argument, and leaves what the node has of its own;
    `dfb node-stop` and the stop of a docker node remove the containers of a run's sessions by their label, and those of
    no other run; the lines the fleet gives a node where the containers run under another account than the one that
    logs in.

DOCKER. Every test that asks Docker is made with a program that stands in for it (DOCKER below), which every machine
can run: a "container" is a directory with its labels and, at most, a process of this machine. Where the docker command
of this machine answers (DFB_DOCKER) and the images are there, the same is done once more with real containers. Each of
those carries a label of its test, is bound to the session cores the tests were given, and is removed at the end of its
test, whatever happened in between. No test starts a session, and none calls a model.
"""
import hashlib
import json
import os
import shlex
import shutil
import socket
import subprocess
import sys
import tarfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import support as T  # noqa: E402
import test_fleet as F  # noqa: E402    (the made-up nodes of the fleet's tests: stand-ins for ssh and scp, cores of their own, waiting, cleaning up)

from dfbench import __version__, container, jobs  # noqa: E402
from dfbench import docker as D  # noqa: E402
from dfbench import run as R  # noqa: E402
from dfbench.fleet import cli as fleet_cli, export, nodes, place, remote, scheduler, setup  # noqa: E402
from dfbench.fleet.state import State  # noqa: E402

C = T.C


# ------------------------------------------------------------------------------------------------ what the tests share
DOCKER = r'''#!/usr/bin/env python3
"""A stand-in for docker, for the tests of the fleet with container isolation (no Docker is needed). A "container" is a
directory with its labels and options and, when something runs in it, a process of this machine; the image's `dfb` is
the checkout's; what is mounted at /runs is where `-o /runs` writes. A container that was given the Docker socket finds
this program as its docker command; one that was not finds none. Every call is written to calls.jsonl beside it.
Files beside it change what it does: `broken` (it does not answer), `no_image` (it holds no image), `keeps` (it cannot
remove a container), `no_client` (the image holds no docker command: a container finds none, with the socket too)."""
import json
import os
import shutil
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BOX, REPO, VERSION, args = os.path.join(HERE, "containers"), "__REPO__", "__VERSION__", sys.argv[1:]
with open(os.path.join(HERE, "calls.jsonl"), "a") as f:
    f.write(json.dumps(args) + "\n")
there = lambda what: os.path.exists(os.path.join(HERE, what))
if there("broken"):
    sys.exit("Cannot connect to the Docker daemon at unix:///var/run/docker.sock. Is the docker daemon running?")


def noted(name, what):
    try:
        with open(os.path.join(BOX, name, what)) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def up(name):
    try:
        with open(f"/proc/{noted(name, 'pid')}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] not in ("Z", "X", "x")      # (one that has ended: Z, and X while it is taken off the table)
    except OSError:
        return False


def names():
    return sorted(os.listdir(BOX)) if os.path.isdir(BOX) else []


def end(name, sig):
    try:
        os.killpg(noted(name, "pid"), sig)
    except (OSError, TypeError):
        pass


if args[:1] == ["version"]:
    print("29.0.0 29.0.0")
elif args[:2] == ["image", "inspect"]:
    if there("no_image"):
        sys.exit(f"Error response from daemon: No such image: {args[-1]}")
    print(json.dumps({"Id": "sha256:" + "5" * 64, "Config": {"Labels": {"org.opencontainers.image.version": VERSION}}}) if "{{json .}}" in args else "sha256:stand-in-for-" + args[-1])
elif args[:1] == ["ps"]:
    every = any(a in ("-a", "-aq", "-qa") for a in args)
    want = [b[len("label="):].split("=", 1) for a, b in zip(args, args[1:]) if a == "--filter" and b.startswith("label=")]
    print("\n".join(n for n in names() if (every or up(n)) and all((noted(n, "labels") or {}).get(k) == v for k, v in want)))
elif args[:1] == ["inspect"]:
    sys.exit(0 if args[-1] in names() else 1)
elif args[:1] == ["logs"]:
    sys.stdout.write(open(os.path.join(BOX, args[-1], "log")).read() if args[-1] in names() else "")
    sys.exit(0 if args[-1] in names() else 1)
elif args[:1] == ["rm"]:
    name = args[-1]
    if name not in names():
        sys.exit(f"Error response from daemon: No such container: {name}")
    if there("keeps") or (up(name) and "-f" not in args):
        sys.exit(f"Error response from daemon: cannot remove container {name}: it is running, or the stand-in was told to keep it")
    end(name, signal.SIGKILL)
    shutil.rmtree(os.path.join(BOX, name))
elif args[:1] == ["kill"]:
    if not up(args[-1]):
        sys.exit(f"Error response from daemon: container {args[-1]} is not running")
    end(args[-1], signal.SIGTERM)                      # everything in a container ends with it: the worker is asked, as its first process would be
    for _ in range(100):
        if not up(args[-1]):
            break
        time.sleep(0.1)
    else:
        end(args[-1], signal.SIGKILL)
elif args[:1] == ["run"]:
    flags, given, k = [], {}, 1
    while k < len(args) and args[k].startswith("-"):
        if args[k] in ("-d", "--rm", "-i"):
            flags.append(args[k])
            k += 1
            continue
        if args[k] not in ("--name", "--network", "--user", "-v", "-e", "--label", "--group-add", "--cpuset-cpus", "--entrypoint", "--env-file"):
            sys.exit(f"the stand-in for docker does not know {args[k]}")
        given.setdefault(args[k], []).append(args[k + 1])
        k += 2
    image, rest = args[k], args[k + 1:]
    mounts = {v.split(":")[1]: v.split(":")[0] for v in given.get("-v", [])}
    env = dict(os.environ)
    env.update(e.split("=", 1) for e in given.get("-e", []) if "=" in e)
    # The Docker of the node is reached through its socket: a container that was given it finds this program, any other none.
    given_docker = "/var/run/docker.sock" in mounts and env.get("DFB_DOCKER") == "docker" and not there("no_client")
    env["DFB_DOCKER"] = os.path.abspath(__file__) if given_docker else "/no/docker/in/this/container"
    env.pop("DFB_EXAMINER_CONTAINER", None)            # (a process of this machine has no mounts of its own to translate)
    command = given["--entrypoint"][-1:] + rest if given.get("--entrypoint") else [os.path.join(REPO, "dfb")] + [mounts.get(x, x) for x in rest]
    if "-d" not in flags:
        sys.exit(subprocess.run(command, env=env).returncode)
    name = (given.get("--name") or ["anon-" + os.urandom(4).hex()])[-1]
    if name in names():
        print(f'docker: Error response from daemon: Conflict. The container name "/{name}" is already in use.', file=sys.stderr)
        sys.exit(125)
    os.makedirs(os.path.join(BOX, name))
    p = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL, stdout=open(os.path.join(BOX, name, "log"), "w"), stderr=subprocess.STDOUT, start_new_session=True)
    for what, value in (("pid", p.pid), ("labels", dict(x.split("=", 1) for x in given.get("--label", []))), ("options", given)):
        with open(os.path.join(BOX, name, what), "w") as f:
            json.dump(value, f)
    print("0123456789ab")
else:
    sys.exit(f"the stand-in for docker does not know: {args}")
'''


def stand_in(d):
    """The program that stands in for docker, in `d`/bin. -> its path."""
    path = F.write(os.path.join(d, "bin", "docker"), DOCKER.replace("__REPO__", T.REPO).replace("__VERSION__", __version__))
    os.chmod(path, 0o755)
    return path


def calls(docker):
    """What the stand-in was asked, in order: [[word, ...]]."""
    try:
        return T.read_jsonl(os.path.join(os.path.dirname(docker), "calls.jsonl"))
    except OSError:
        return []


def told(docker, what, on=True):
    """Change what the stand-in does (the files beside it)."""
    path = os.path.join(os.path.dirname(docker), what)
    if on:
        F.write(path, "")
    elif os.path.exists(path):
        os.remove(path)


def a_socket(path):
    """A unix socket at `path`, as the Docker socket of a made-up node (the lines of the fleet look whether it is one)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    s = socket.socket(socket.AF_UNIX)
    s.bind(path)
    s.close()
    return path


def threads():
    """The hardware threads the tests' containers are bound to: the session cores the tests were given."""
    return ",".join(str(t) for core in C.SESSION_CORES for t in core)


def real_docker():
    """The docker command of this machine and an image for containers that only wait, where Docker answers; else (None, None)."""
    try:
        if not container.docker_answers()[0]:
            return None, None
    except Exception:
        return None, None
    for image in (C.SESSION_IMAGE, D.image()):
        if container.image_id(image):
            return container.docker(), image
    return None, None


def a_container(docker, image, mark, labels=(), name=None, seconds=600):
    """Start a container that only waits, with the labels of a session's container and the label of its test. -> its name."""
    name = name or "dfb-test-" + os.urandom(5).hex()
    words = ["run", "-d", "--name", name, "--label", f"dfb.test={mark}", "--cpuset-cpus", threads(), "--network", "none"]
    for kv in labels:
        words += ["--label", kv]
    r = subprocess.run(list(docker) + words + ["--entrypoint", "sleep", image, str(seconds)], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    return name


def containers(docker, mark, running=False):
    """The names of the containers of a test that are there (running: that are up)."""
    words = ["ps", "--filter", f"label=dfb.test={mark}", "--format", "{{.Names}}"] + ([] if running else ["-a"])
    r = subprocess.run(list(docker) + words, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    return sorted(r.stdout.split())


def remove_all(docker, mark):
    """Remove every container of a test (also where the test failed in the middle)."""
    try:
        for name in containers(docker, mark):
            subprocess.run(list(docker) + ["rm", "-f", "-v", name], capture_output=True, text=True, timeout=120)
    except (AssertionError, OSError, subprocess.TimeoutExpired):
        pass


def image_node(d, docker, mark, **more):
    """A docker node of this machine with real Docker, as a table of a nodes file: the benchmark's image with the code of
    this checkout laid over the image's (the node's own code is then the code under test), and this machine's docker
    command lent to an image that holds none. Its containers carry the label of the test and are bound to the tests' cores."""
    image = D.image()
    has = subprocess.run(list(docker) + ["run", "--rm", "--label", f"dfb.test={mark}", "--cpuset-cpus", threads(), "--network", "none", "--entrypoint", "/bin/sh", image, "-c",
                                         "command -v docker"], capture_output=True, text=True, timeout=120)
    mounts = [f"{T.REPO}:{remote.REPO}:ro"] + ([] if has.returncode == 0 else [f"{shutil.which(docker[-1]) or '/usr/bin/docker'}:/usr/local/bin/docker:ro"])
    return dict(dict(name="real", run="local", mode="docker", image=image, docker=" ".join(shlex.quote(w) for w in docker), runs=os.path.join(d, "runs"), min_free_gb=0.01,
                     mounts=mounts, docker_args=["--cpuset-cpus", threads(), "--label", f"dfb.test={mark}"],
                     env=dict(DFB_MACHINE=f"{remote.REPO}/docker/machine.docker.json", SESSION_CORES="2")), **more)


def a_run(runs, name, isolation="container"):
    """The directory of a run with the record that says how its sessions are isolated. -> its label (run.run_label)."""
    F.write(os.path.join(runs, name, "run.json"), json.dumps(dict(isolation=isolation) if isolation else {}))
    return R.run_label(os.path.join(runs, name))


def spec(name="r1", isolation="container", **more):
    return json.loads(json.dumps(jobs.make(**dict(dict(agent="claude-code", model="vertex/claude-fable-5-2", name=name, isolation=isolation), **more))))


def two_nodes(**docker):
    """A native and a docker node as a nodes file gives them (text only: no node is asked)."""
    cfg = nodes.parse(dict(nodes=[
        dict(name="nat", run="ssh nat", fetch="scp nat:{src} {dst}", mode="native", checkout="~/dream folding", runs="~/dfb/runs", env=dict(DFB_DOCKER="sudo -n docker")),
        dict(dict(name="doc", run="ssh doc", fetch="scp doc:{src} {dst}", mode="docker", image="bench:1.0", docker="sudo -n docker", runs="/scratch/runs",
                  pdb_views="/data/pdb_views", seqdb=dict(bfd="/disk2/bfd"), references=dict(casp16="~/refs/casp16"), env=dict(DFB_DOCKER="sudo -n docker")), **docker)]))
    return cfg["nodes"]


def local(d, name="doc", **more):
    """A docker node of this machine whose docker command is the stand-in, with a Docker socket of its own."""
    docker = stand_in(d)
    sock = a_socket(os.path.join(d, name, "docker.sock"))
    node = dict(dict(name=name, run="local", mode="docker", image="bench:test", docker=docker, docker_socket=sock, runs=os.path.join(d, name, "runs"), min_free_gb=0.01,
                     env=F.cores_of(d, "d1")), **more)
    return nodes.parse(dict(nodes=[node]))["nodes"][0], docker


def toml(node):
    """A node as a [[nodes]] table of a nodes file."""
    def value(v):
        return "false" if v is False else "true" if v is True else json.dumps(v) if isinstance(v, (str, int, float, list)) else "{" + ", ".join(f"{k} = {value(x)}" for k, x in v.items()) + "}"
    return "\n[[nodes]]\n" + "".join(f"{k} = {value(v)}\n" for k, v in node.items())


def nodes_file(d, *tables):
    return F.write(os.path.join(d, "nodes.toml"), "[fleet]\nround = 0.5\ntimeout = 60\ngrace = 1.5\n" + "".join(toml(t) for t in tables))


# ------------------------------------------------------------------------------------------------ the option travels
def test_the_isolation_of_a_run_reaches_its_worker():
    """`--isolation` is an option of `dfb run` that the fleet carries: on the worker's command line of a native and of a
    docker node, in the export, in what a node is asked about and in what a run that comes home must say of itself."""
    from dfbench import cli
    box, plain = spec(), spec(isolation="sandbox")
    nat, doc = two_nodes()
    for node in (nat, doc):
        for s, word in ((box, "container"), (plain, "sandbox")):
            script, line = remote.worker(node, s, {})
            assert f" --isolation {word} " in line and f"--isolation {word}" in script, line
    assert remote.worker(nat, box, {})[1].startswith("cd \"$HOME\"/'dream folding' && RUNS=\"$HOME\"/dfb/runs DFB_DOCKER='sudo -n docker' ./dfb run --name r1 ")
    assert export.lines([box])[0]["line"].endswith(" --isolation container") and export.lines([plain])[0]["line"].endswith(" --isolation sandbox")
    # the options of `dfb run` are those of `dfb fleet run`: the same description, and the option is one the fleet knows
    ap = cli.parser()
    line = ["-a", "claude-code", "-m", "vertex/claude-fable-5-2", "--name", "r1", "--isolation", "container"]
    mine = fleet_cli.specs_of(ap.parse_args(["fleet", "run"] + line + ["--nodes", "x.toml"]))
    assert mine == [jobs.make(agent="claude-code", model="vertex/claude-fable-5-2", name="r1", isolation="container")] and mine[0]["isolation"] == "container"
    assert "isolation" in fleet_cli.RUN_OPTIONS and "isolation" in {x.dest for x in fleet_cli._run_parser()._actions}
    d = T.scratch("fleet_iso_option")
    jf = F.write(os.path.join(d, "jobs.toml"), '[defaults]\nagent = "claude-code"\nmodel = "vertex/claude-fable-5-2"\n\n[[runs]]\nname = "x_{isolation}"\nisolation = ["sandbox", "container"]\n')
    both = fleet_cli.read_jobs(jf)
    assert [(s["name"], s["isolation"]) for s in both] == [("x_sandbox", "sandbox"), ("x_container", "container")]
    # what a node is asked about: a kind of its own for a run with container isolation (the fifth word, as it was), the kind as it was for every other run
    assert place.kind(plain) == ["casp16", "open-book", "claude-code", ["geometry", "physics"], "provider=vertex"]
    assert place.kind(box) == ["casp16", "open-book", "claude-code", ["geometry", "physics"], "container", "provider=vertex"]
    assert place.kind({k: v for k, v in plain.items() if k != "isolation"}) == place.kind(plain) and place.isolation({}) == "sandbox"
    assert place.kind_key(place.kind(box)) != place.kind_key(place.kind(plain))
    # the parts of a split run are runs under the same isolation
    assert {p["isolation"] for p in place.part_specs(box, 3, 6)} == {"container"} and all("--isolation container" in " ".join(jobs.command(p)) for p in place.part_specs(box, 3, 6))
    # what a run that comes home must say of itself
    assert scheduler.expected(box)["head"]["isolation"] == "container" and scheduler.expected(plain)["head"]["isolation"] == "sandbox"
    assert "isolation" not in scheduler.expected({k: v for k, v in plain.items() if k != "isolation"})["head"]
    from dfbench.fleet import collect
    run_dir = os.path.join(d, "home", "r1")
    units = scheduler.expected(box)["units"]
    F.write(os.path.join(run_dir, "run.json"), json.dumps(dict(harness="claude-code", model="claude-fable-5-2", dataset="casp16", setting="open-book", isolation="sandbox")))
    ok, why, _ = collect.verify(run_dir, scheduler.expected(box))
    assert not ok and "another test under the same name (isolation: 'sandbox' there, 'container' asked for)" in why, why
    F.write(os.path.join(run_dir, "run.json"), json.dumps(dict(harness="claude-code", model="claude-fable-5-2", dataset="casp16", setting="open-book")))      # a run made before there was a choice
    assert "summary.json" in collect.verify(run_dir, scheduler.expected(plain))[1] and units


def test_a_state_made_before_there_was_a_choice_goes_on():
    """A scheduler's state whose descriptions name no isolation (made by the code before) takes the same job file again:
    its runs are the same runs, made in the sandbox; under the other isolation they are other runs and are refused."""
    d = T.scratch("fleet_iso_state")
    nf = nodes_file(d, dict(name="n1", run="local", mode="native", checkout=T.REPO, runs=os.path.join(d, "n1", "runs")))
    now = spec("old", isolation="sandbox", agent="baseline-extended", model="none")
    before = {k: v for k, v in now.items() if k != "isolation"}
    st = State(os.path.join(d, "state"))
    s = scheduler.Scheduler(st, nf, os.path.join(d, "home"), say=lambda text: None)
    s.add([before])
    assert "isolation" not in s.runs["old"]["spec"]
    assert s.add([now]) == 0 and len(s.runs) == 1                                                        # the same run: not added twice, and not refused
    try:
        s.add([dict(now, isolation="container")])
    except SystemExit as ex:
        assert "with another isolation" in str(ex), ex
    else:
        raise AssertionError("the run of a state was taken again under another isolation")
    line = remote.worker(nodes.load(nf)["nodes"][0], before, {})[1]
    assert "--isolation" not in line                                                                     # such a description is started as it was: the node decides


# ------------------------------------------------------------------------------------------------ a docker node: the socket
def test_a_docker_node_gives_its_socket_only_to_the_worker_of_a_run_with_container_isolation():
    box, plain = spec(), spec(isolation="sandbox")
    nat, doc = two_nodes()
    script, line = remote.worker(doc, box, {})
    words = '-v /var/run/docker.sock:/var/run/docker.sock --group-add "$(stat -c %g /var/run/docker.sock)" -e DFB_DOCKER=docker -e DFB_EXAMINER_CONTAINER=r1'
    assert f" {words} bench:1.0 run --name r1 " in line, line                                            # the socket, its group, the docker command inside, the container's own name
    assert line.index("-e DFB_DOCKER=docker") > line.index("-e 'DFB_DOCKER=sudo -n docker'")             # last, so that it holds whatever the node's `env` says for its own account
    assert f"[ -S /var/run/docker.sock ] || exit {remote.NO_SOCKET}" in script and script.index("[ -S ") < script.index(" run -d ")      # never mounted when it is not there
    other, without = remote.worker(doc, plain, {})
    assert "docker.sock" not in other and "--group-add" not in other and "DFB_EXAMINER_CONTAINER" not in other and "DFB_DOCKER=docker" not in other
    assert without == line.replace(" " + words, "").replace("--isolation container", "--isolation sandbox")      # the two lines differ in nothing else
    assert "docker.sock" not in remote.worker(nat, box, {})[0]                                           # a native worker calls the node's docker command itself
    # another place of the socket; a path with a blank in it
    _, elsewhere = two_nodes(docker_socket="/run/user/1000/my docker.sock")
    line = remote.worker(elsewhere, box, {})[1]
    assert "-v '/run/user/1000/my docker.sock':/var/run/docker.sock --group-add \"$(stat -c %g '/run/user/1000/my docker.sock')\"" in line, line
    # docker_socket = false: no worker of the node is given the socket; a run with container isolation is not started there
    _, closed = two_nodes(docker_socket=False)
    script, line = remote.worker(closed, box, {})
    assert script == f"exit {remote.NO_SOCKET}" and "not started" in line and "docker_socket" in remote.WHY[remote.NO_SOCKET]
    assert remote.worker(closed, plain, {})[1] == without                                                # every other run as on any node
    assert scheduler.no_container(closed) and "docker_socket = false" in scheduler.no_container(closed) and scheduler.no_container(doc) is None and scheduler.no_container(nat) is None
    for bad in ("docker.sock", "~/docker.sock", 7):
        try:
            two_nodes(docker_socket=bad)
        except SystemExit as ex:
            assert "`docker_socket` is the full path of the Docker socket on the node" in str(ex), ex
        else:
            raise AssertionError(f"docker_socket = {bad!r} was taken")
    assert two_nodes(docker_socket=True)[1]["docker_socket"] == "/var/run/docker.sock"
    # the questions: only the one whether such a run could start is asked with the socket, and only where the socket is
    kinds = [place.kind(plain), place.kind(box)]
    for st in (remote.status(doc, (), check=True), remote.status(doc, (), can=kinds)):
        assert 'if [ -S /var/run/docker.sock ]; then echo __dfb_socket=1; set -- -v /var/run/docker.sock:/var/run/docker.sock --group-add "$(stat -c %g /var/run/docker.sock)" -e DFB_DOCKER=docker; ' \
               'else echo __dfb_socket=0; set --; fi' in st and ' "$@" bench:1.0 node-status ' in st, st
    plainly = (remote.status(doc, ["r1"]), remote.status(doc, (), can=kinds[:1]), remote.status(doc, (), everything=True), remote.status(closed, (), check=True),
               remote.status(closed, (), can=kinds))
    for st in plainly:
        assert "docker.sock" not in st and '"$@"' not in st and "--group-add" not in st, st
    # two kinds at once are two questions: what a run in the sandbox lacks is asked in a container without the socket (that
    # question starts the agent programs of the image), what a run with container isolation lacks in one with it
    first, second = remote.status(doc, (), can=kinds).splitlines()[-2:]
    assert '"$@"' not in first and first.endswith(f"node-status --json --node --can {shlex.quote(json.dumps(kinds[:1]))} -o /runs || exit $?"), first
    assert ' "$@" bench:1.0 node-status --json --node --can ' in second and shlex.quote(json.dumps(kinds[1:])) in second, second
    assert remote.status(doc, (), can=kinds[1:]).count(" run --rm ") == 1 and remote.status(doc, ["r1"], check=True).count(" run --rm ") == 1
    answered = lambda *can: json.dumps(dict(node=dict(cores=8, can=[dict(kind=k, lacks=[]) for k in can]), runs={}))
    both = remote.read_status(doc, remote.Answer(True, 0, f"__dfb_up=\n__dfb_all=\n__dfb_socket=1\n{answered(kinds[0])}\n{answered(kinds[1])}\n", ""))
    assert [c["kind"] for c in both["node"]["can"]] == kinds and both["node"]["docker_socket"] is True and both["node"]["cores"] == 8, both
    # the end of a worker: the containers of its sessions are removed by the node's own code, in a container that has the socket
    stop = remote.stop(doc, "r1", box)
    assert stop.startswith("sudo -n docker kill r1 ") and f"[ -S /var/run/docker.sock ] || exit {remote.NO_SOCKET}" in stop
    assert stop.rstrip().endswith(f"bench:1.0 node-stop r1 -o /runs --leftovers || exit {remote.SESSIONS_LEFT}") and "-e DFB_DOCKER=docker" in stop and "--network" not in stop.splitlines()[-1]
    assert remote.stop(doc, "r1", plain) == remote.stop(doc, "r1") == "\n".join(stop.splitlines()[:3]) and "docker.sock" not in remote.stop(doc, "r1")
    assert remote.stop(nat, "r1", box) == remote.stop(nat, "r1") and "./dfb node-stop r1" in remote.stop(nat, "r1", box)


def test_what_a_workers_container_mounts_are_directories_of_the_node():
    """A session's container is a container of the node: it can be given only what its worker's container was given from a
    full path of the node. Every mount of docker_options() is one, and a nodes file that names the data otherwise is refused."""
    _, doc = two_nodes(pyrosetta="/opt/pyrosetta", adc="~/creds/adc.json", mounts=["/a b:/c:ro"])
    options = remote.docker_options(doc, {}, socket=True, worker="r1")
    mounts = {}
    for k, word in enumerate(options[:-1]):
        if word == "-v":
            src, dst = shlex.split(options[k + 1].replace('"$HOME"', "/HOME"))[0].split(":")[:2]
            mounts[dst] = src
    needed = {D.RUNS: "/scratch/runs", D.LOCKS: D.LOCKS, D.PDB_VIEWS: "/data/pdb_views", f"{D.SEQDB}/bfd": "/disk2/bfd", remote.SOCKET: "/var/run/docker.sock"}
    assert {k: mounts.get(k) for k in needed} == needed, mounts                                          # the runs directory, the locks, the data, the socket
    assert all(src.startswith("/") for src in mounts.values()) and "--mount" not in options and "--volume" not in options and "--tmpfs" not in options, mounts
    assert mounts[f"{remote.REPO}/datasets/casp16/references"] == "/HOME/refs/casp16" and mounts["/c"] == "/a b"
    # as the worker reads them: its own mounts, as Docker tells them, give the node's path of everything a session is given
    table = [(dst, src) for dst, src in mounts.items()]
    for inside, there in ((f"{D.RUNS}/r1/sessions/t003", "/scratch/runs/r1/sessions/t003"), (f"{D.RUNS}/r1/sessions/t003.private", "/scratch/runs/r1/sessions/t003.private"),
                          (f"{D.RUNS}/r1/evaluate", "/scratch/runs/r1/evaluate"), (f"{D.RUNS}/r1/sessions/t003.trace/net", "/scratch/runs/r1/sessions/t003.trace/net"),
                          (f"{D.PDB_VIEWS}/2024-05-01", "/data/pdb_views/2024-05-01"), (f"{D.SEQDB}/bfd", "/disk2/bfd")):
        assert container.translate(inside, table) == there
    try:
        container.translate("/opt/dfb/elsewhere", table)                                                 # what is the image's own has no path of the node
    except ValueError as ex:
        assert "/opt/dfb/elsewhere" in str(ex)
    else:
        raise AssertionError("a path of the worker's own file system was given a path of the node")
    for change, word in ((dict(seqdb="seqdb"), "`seqdb`"), (dict(seqdb=dict(bfd="bfd")), "`seqdb.bfd`"), (dict(references=dict(casp16="refs/casp16")), "`references.casp16`"),
                         (dict(pdb_views="pdb_views"), "`pdb_views`"), (dict(runs="runs"), "`runs`")):
        try:                                                                                             # (Docker takes a word that is no path for a volume of its own: an empty one)
            two_nodes(**change)
        except SystemExit as ex:
            assert f"{word} must be a full path on the node" in str(ex), ex
        else:
            raise AssertionError(f"a nodes file was taken whose {word} is no full path")
    assert two_nodes(seqdb="~/seqdb")[1]["seqdb"] == "~/seqdb" and two_nodes(seqdb=None)[1]["seqdb"] is None
    for bad in ("extra-data:/data/extra:ro", "extra/dir:/data/extra", "$HOME/extra:/data/extra"):       # the further mounts too: a Docker volume named there has no path of the node
        try:
            two_nodes(mounts=[bad])
        except SystemExit as ex:
            assert f"the mount {bad!r} must begin with a full path on the node, or with ~/" in str(ex) and "volume" in str(ex), ex
        else:
            raise AssertionError(f"a nodes file was taken whose mount {bad!r} is no directory of the node")
    assert two_nodes(mounts=["~/extra:/data/extra:ro", "/opt/extra:/opt/extra"])[1]["mounts"] == ["~/extra:/data/extra:ro", "/opt/extra:/opt/extra"]


# ------------------------------------------------------------------------------------------------ two accounts
def test_the_lines_of_a_node_whose_containers_run_under_another_account():
    """The account that logs in is not the account of the containers (`user`): what the fleet makes on the node for the
    containers it hands to them, what it cannot read of a run it reads through `sudo`, and it says whether a run is gone.
    Here a program stands in for sudo: it notes what it is asked and runs it where the runs of "the other account" are,
    a directory the lines themselves do not look into. So a line that reads a run without `sudo` finds nothing."""
    d = T.scratch("fleet_iso_accounts")
    said, theirs = os.path.join(d, "sudo.log"), os.path.join(d, "theirs")
    sudo = F.write(os.path.join(d, "bin", "sudo"), f"#!/bin/bash\necho \"$*\" >> {said}\n[ \"$1\" = chown ] && exit 0\ncd {theirs} && exec \"$@\"\n")
    os.chmod(sudo, 0o755)
    asked = lambda: open(said).read().splitlines() if os.path.exists(said) else []
    node, docker = local(d, user="1005:1005", sudo=sudo)
    runs, here = node["runs"], dict(run="local", timeout=30)
    # the runs directory: made, and handed to the containers' account; one that is there is left as it is
    line = remote._runs_line(node)
    assert remote.status(node, ()).splitlines()[5] == line and remote.worker(node, spec(isolation="sandbox"), {})[0].splitlines()[0] == line
    assert remote.ask(here, line).ok is True and os.path.isdir(runs) and asked() == [f"chown 1005:1005 {runs}"], asked()
    assert remote.ask(here, line).ok is True and len(asked()) == 1                                       # there already: nobody's owner is changed
    same, _ = local(os.path.join(d, "same"))
    assert remote._runs_line(same) == f"mkdir -p {same['runs']} || exit {remote.NO_DIRECTORY}" and "chown" not in remote.status(same, ())      # one account: as it always was
    # packing: a run that this account cannot read has its summary all the same, and is packed through sudo
    F.write(os.path.join(theirs, "r1", "summary.json"), "{}")
    F.write(os.path.join(theirs, "r1", "sessions", "t000", "model.pdb"), "END\n")
    light = remote.pack(node, "r1")
    assert f"[ -f r1/summary.json ] || {sudo} test -f r1/summary.json || exit {remote.NOT_FINISHED}" in light and f"{sudo} tar --null" in light and f"{sudo} find r1" in light
    assert f"[ -f r1/summary.json ] || exit {remote.NOT_FINISHED}" in remote.pack(same, "r1")             # one account: asked as it always was
    packed = remote.ask(here, light)
    assert packed.ok is True and len(remote.marks(packed.out)["sha256"]) == 64 and "test -f r1/summary.json" in asked(), packed
    with tarfile.open(remote.marks(packed.out)["path"]) as t:
        assert sorted(x for x in t.getnames() if not x.endswith(("sessions", "r1"))) == ["r1/sessions/t000/model.pdb", "r1/summary.json"], t.getnames()
    assert os.path.dirname(remote.marks(packed.out)["path"]) == os.path.join(runs, remote.OUTBOX)       # the archive is this account's, in a directory of its own
    assert remote.ask(here, remote.pack(node, "r2")).code == remote.NOT_FINISHED
    # what the worker printed: the words of the earlier containers of a run lie in the run's directory, which this account cannot
    # read; they are read through sudo, and come home in worker.log before the words of the last container
    started = lambda name, words: subprocess.run([docker, "run", "-d", "--name", name, "--entrypoint", "echo", "bench:test", words], capture_output=True, text=True, timeout=60)
    F.write(os.path.join(theirs, "r1", remote.EARLIER), "what the first container printed\n")
    assert started("r1", "what the last container printed").returncode == 0
    F.until(lambda: os.path.getsize(os.path.join(os.path.dirname(docker), "containers", "r1", "log")) > 0, 30, why="the words of the stand-in container")
    packed = remote.ask(here, remote.pack(node, "r1"))
    assert packed.ok is True and "nolog" not in remote.marks(packed.out) and f"cat r1/{remote.EARLIER}" in asked(), (packed, asked())
    assert open(os.path.join(theirs, "r1", remote.LOG)).read() == "what the first container printed\nwhat the last container printed\n"
    with tarfile.open(remote.marks(packed.out)["path"]) as t:
        assert "r1/worker.log" in t.getnames() and not any(x.endswith(remote.EARLIER) for x in t.getnames()), t.getnames()
    # a node whose file names no `sudo`: where this account may not write into the run's directory, the archive is made without
    # worker.log, and the answer says so (a marked line) instead of passing over it
    if os.geteuid() != 0:
        F.write(os.path.join(runs, "r3", "summary.json"), "{}")
        F.write(os.path.join(runs, "r3", "sessions", "t000", "model.pdb"), "END\n")
        os.chmod(os.path.join(runs, "r3"), 0o555)
        try:
            assert started("r3", "words that cannot be kept").returncode == 0
            third = remote.ask(here, remote.pack(dict(node, sudo=""), "r3"))
            assert third.ok is True and remote.marks(third.out).get("nolog") == "1", third
            with tarfile.open(remote.marks(third.out)["path"]) as t:
                assert "r3/summary.json" in t.getnames() and "r3/worker.log" not in t.getnames(), t.getnames()
            # the same at a restart: the container of the earlier start is removed for the new one, and what it printed could not be kept
            script = remote.worker(dict(node, sudo="", user=None), spec("r3", "sandbox", agent="baseline-extended", model="none"), {})[0].splitlines()
            assert " run -d --name r3 " in script[5] and " run -d " not in "\n".join(script[:5])
            again = remote.ask(here, "\n".join(script[:5]))                                              # (the lines before the start itself)
            assert again.ok is True and remote.marks(again.out).get("nolog") == "1" and not os.path.exists(os.path.join(os.path.dirname(docker), "containers", "r3")), again
        finally:
            os.chmod(os.path.join(runs, "r3"), 0o755)
    # removing: on a docker node too the answer is whether the run's directory is gone
    cannot = dict(node, sudo="false")                                                                    # a `sudo` that refuses
    a = remote.ask(here, remote.remove(cannot, "r1"))
    assert a.ok is False and os.path.isdir(os.path.join(theirs, "r1")), a                                # not removed, and not said to be
    a = remote.ask(here, remote.remove(node, "r1"))
    assert a.ok is True and not os.path.exists(os.path.join(theirs, "r1")) and not os.path.exists(remote.marks(packed.out)["path"]), a
    assert remote.ask(here, remote.remove(node, "r1")).ok is True                                        # a run that is not there is gone
    assert remote.remove(node, "r1", archives_only=True).count("\n") == 1 and "exit" not in remote.remove(node, "r1", archives_only=True).splitlines()[-1]


# ------------------------------------------------------------------------------------------------ where a run goes
class _Nothing(dict):
    """What a made-up node lacks for any kind of run: nothing."""
    def get(self, key, default=None):
        return []


def a_node(name, capacity, **more):
    """A made-up node as the placing rules take it (place.py): all its session cores free, room on its disk."""
    return dict(dict(name=name, capacity=capacity, free=capacity, free_gb=100.0, min_free_gb=10.0, can=_Nothing()), **more)


def a_part(name, targets, isolation):
    """A made-up part that waits to be placed: `targets` sessions at once."""
    return dict(name=name, targets=targets, avoid=[], prefer=None, spec=spec(name, isolation))


def test_the_placing_passes_over_a_node_that_cannot_make_containers():
    box, plain = a_part("box", 8, "container"), a_part("plain", 8, "sandbox")
    why = "a Docker socket for the worker of a run with container isolation (docker_socket = false in the nodes file)"
    closed, able = a_node("closed", 8, no_container=why), a_node("able", 8, no_container=None)
    decisions, waits = place.place([box, plain], [closed, able], [], [])
    assert [(x["part"], x["node"]) for x in decisions] == [("box", "able"), ("plain", "closed")] and not waits       # each on a node that can take it
    decisions, waits = place.place([box, plain], [closed], [], [])
    assert [(x["part"], x["node"]) for x in decisions] == [("plain", "closed")] and waits == {"box": f"closed lacks {why}"}, waits
    # what a node itself says it lacks for such a run is under the kind of such a run, and holds for no other
    kind = place.kind_key(place.kind(box["spec"]))
    sandboxed = place.kind_key(place.kind(plain["spec"]))
    asked = a_node("asked", 16, can={kind: ["docker for session containers: the docker command `docker` cannot be started"], sandboxed: []})
    decisions, waits = place.place([box, plain], [asked], [], [])
    assert [(x["part"], x["node"]) for x in decisions] == [("plain", "asked")] and waits["box"].startswith("asked lacks docker for session containers"), waits
    unasked = a_node("unasked", 16, can={sandboxed: []})
    assert place.place([box], [unasked], [], [])[1] == {"box": "unasked: not asked yet whether it has what the run needs"}
    # a run that needs no container goes where none can be made, when such a node has room: placed first, it does not take the
    # one node that can make them while the run that needs them waits
    decisions, waits = place.place([plain, box], [able, closed], [], [])
    assert [(x["part"], x["node"]) for x in decisions] == [("plain", "closed"), ("box", "able")] and not waits, (decisions, waits)
    refuses, takes = a_node("refuses", 8, can={kind: ["session image: it is not on this machine"], sandboxed: []}), a_node("able", 8, can={kind: [], sandboxed: []})
    decisions, waits = place.place([plain, box], [takes, refuses], [], [])                                # ... known also by what a node said when it was asked about such runs
    assert [(x["part"], x["node"]) for x in decisions] == [("plain", "refuses"), ("box", "able")] and not waits, (decisions, waits)
    assert place.closed(closed) and place.closed(refuses) and not place.closed(able) and not place.closed(takes) and not place.closed(unasked)
    decisions, _ = place.place([plain], [a_node("large", 8), a_node("small", 4, no_container=why)], [], [])
    assert [(x["node"], x["sessions"]) for x in decisions] == [("large", 8)]                             # more sessions at a time come first: it is not made slower for it
    decisions, _ = place.place([box, plain], [able, a_node("other", 8)], [], [])
    assert [(x["part"], x["node"]) for x in decisions] == [("box", "able"), ("plain", "other")]          # (where no node is known to make none, as before: by room, then by name)
    # the scheduler: what the nodes file rules out is known without asking, and is said in the dry run
    F.needs_node()                                                                                       # (from here on this machine is the nodes: they are asked whether a run in the sandbox would start)
    d = T.scratch("fleet_iso_placing")
    try:
        docker = stand_in(d)
        sock = a_socket(os.path.join(d, "docker.sock"))
        base = dict(run="local", mode="docker", image="bench:test", docker=docker, min_free_gb=0.01)
        nf = nodes_file(d, dict(base, name="d1", runs=os.path.join(d, "d1", "runs"), docker_socket=False, env=F.cores_of(d, "d1")),
                        dict(base, name="d2", runs=os.path.join(d, "d2", "runs"), docker_socket=sock, env=F.cores_of(d, "d2")))
        ds, ag = T.dataset(d), T.agent(d, "model")
        common = ["-a", ag, "-m", "none", "-d", ds, "--setting", "closed-book", "--evaluator", "none", "--targets", "M1", "--nodes", nf, "--dry-run"]
        told(docker, "no_image")                                                                         # d2 has the socket, and its Docker holds no session image
        r = F.fleet(d, "run", *common, "--name", "box", "--isolation", "container")
        assert r.returncode == 0 and "would wait  box: d1 lacks a Docker socket for the worker of a run with container isolation (docker_socket = false in the nodes file); " \
                                     "d2 lacks session image: " in r.stdout and "would start" not in r.stdout, r.stdout + r.stderr
        r = F.fleet(d, "run", *common, "--name", "plain", "--isolation", "sandbox")                      # every other run is placed as before, and its worker is given no socket
        assert r.returncode == 0 and "would start plain on d" in r.stdout and " --isolation sandbox " in r.stdout and "docker.sock" not in r.stdout, r.stdout + r.stderr
        asked = [c for c in calls(docker) if c[:1] == ["run"] and "node-status" in c and "--can" in c]
        with_socket = [c for c in asked if f"{sock}:{remote.SOCKET}" in c]
        assert len(with_socket) == 1 and '"container"]' in with_socket[0][with_socket[0].index("--can") + 1] and str(os.stat(sock).st_gid) == with_socket[0][with_socket[0].index("--group-add") + 1]
        assert all('"container"]' not in c[c.index("--can") + 1] for c in asked if c not in with_socket) and len(asked) == 3      # d2 about each kind, d1 never about what its file rules out
        # a node that takes no such run has no cores for it: a run that asks for more than the nodes that can take it have is made with what they have
        s = scheduler.Scheduler(State(os.path.join(d, "state")), nf, os.path.join(d, "home"), say=lambda text: None, dry=True)
        wide = spec("wide", agent=ag, model="none", dataset=ds, setting="closed-book", evaluator="none", targets="M1,M2", n_concurrent=2)
        s.data["nodes"] = {"d1": dict(cores=2), "d2": dict(cores=1, can={place.kind_key(place.kind(wide)): dict(lacks=[], t=0)})}
        assert s.sizes() == [2, 1] and s.sizes(dict(wide, isolation="sandbox")) == [2, 1] and s.sizes(wide) == [1]
        s.add([wide])
        s.decide()
        said = {n: dict(node=dict(cores=c, free=c, free_gb=100.0), runs={}) for n, c in (("d1", 2), ("d2", 1))}
        decisions, waits = s.placing(said)
        assert [(x["part"], x["node"], x["sessions"]) for x in decisions] == [("wide", "d2", 1)] and not waits, (decisions, waits)
    finally:
        F.clean(d)


# ------------------------------------------------------------------------------------------------ dfb fleet check
def test_fleet_check_says_whether_container_isolation_is_possible():
    F.needs_node()                                                                                       # this machine is the nodes: each is asked whether its sandbox works and a run in it would start
    d = T.scratch("fleet_iso_check")
    try:
        docker = stand_in(d)
        sock = a_socket(os.path.join(d, "docker.sock"))
        base = dict(run="local", mode="docker", image="bench:test", docker=docker, min_free_gb=0.01)
        native = dict(name="nat", run="local", mode="native", checkout=T.REPO, runs=os.path.join(d, "nat", "runs"), min_free_gb=0.01, env=dict(F.cores_of(d, "n1"), DFB_DOCKER=docker))
        nf = nodes_file(d, dict(base, name="open", runs=os.path.join(d, "open", "runs"), docker_socket=sock, env=F.cores_of(d, "d1")),
                        dict(base, name="closed", runs=os.path.join(d, "closed", "runs"), docker_socket=False, env=F.cores_of(d, "d1")),
                        dict(base, name="absent", runs=os.path.join(d, "absent", "runs"), docker_socket=os.path.join(d, "none", "docker.sock"), env=F.cores_of(d, "d1")), native)
        ds, ag = T.dataset(d), T.agent(d, "model")
        jf = F.write(os.path.join(d, "jobs.toml"), f'[defaults]\nagent = "{ag}"\nmodel = "none"\ndataset = "{ds}"\nsetting = "closed-book"\nevaluator = "none"\ntargets = ["M1"]\n\n'
                     '[[runs]]\nname = "x_{isolation}"\nisolation = ["sandbox", "container"]\n')
        told(docker, "no_image")                                                                         # Docker answers everywhere it is reached, and holds no session image
        r = F.fleet(d, "check", "--nodes", nf, "-c", jf, "--json")
        out = _blocks(r.stdout, ("open", "closed", "absent", "nat"))
        assert "container isolation: not possible (the session image " in out["open"] and "is not on this machine" in out["open"], r.stdout + r.stderr
        assert "container isolation: not possible (docker_socket = false in the nodes file: its workers are given no Docker)" in out["closed"], out["closed"]
        assert f"container isolation: not possible (there is no Docker socket at {d}/none/docker.sock on the node" in out["absent"], out["absent"]
        assert "container isolation: not possible (the session image " in out["nat"], out["nat"]
        assert all("sandbox: works" in out[n] and "madeup closed-book, model: ready" in out[n] for n in out), r.stdout       # a run in the sandbox starts on all of them
        assert "madeup closed-book, model, container isolation: lacks a Docker socket for the worker of a run with container isolation (docker_socket = false in the nodes file)" in out["closed"]
        assert all("madeup closed-book, model, container isolation: lacks " in out[n] for n in out) and f"no node can start: {ds} closed-book with model under container isolation" in r.stdout
        assert r.returncode == 1 and not os.path.exists(os.path.join(d, "none"))                         # no node takes one kind of the job file; and no directory was made where a socket was to be
        said = json.loads(next(x for x in r.stdout.splitlines() if x.startswith("{")))
        assert [said[n]["container_isolation"]["possible"] for n in ("open", "closed", "absent", "nat")] == [False] * 4
        assert said["open"]["docker_socket"] is True and said["absent"]["docker_socket"] is False
        told(docker, "no_image", False)                                                                  # now the image is there, of this version
        plain = F.write(os.path.join(d, "plain.toml"), open(jf).read().replace('["sandbox", "container"]', '"sandbox"'))
        r = F.fleet(d, "check", "--nodes", nf, "-c", plain)
        out = _blocks(r.stdout, ("open", "closed", "absent", "nat"))
        for n in ("open", "nat"):
            assert f"container isolation: possible (docker 29.0.0; {C.SESSION_IMAGE} (555555555555), built from version {__version__}" in out[n], out[n]
        assert "container isolation: not possible (docker_socket = false" in out["closed"] and "container isolation: not possible (there is no Docker socket" in out["absent"]
        assert r.returncode == 0, r.stdout + r.stderr                                                    # whether containers are possible does not decide whether a node takes runs
        # how each node was asked: the socket and its group for the node that has one, and for no other
        asked = [c for c in calls(docker) if c[:1] == ["run"] and "--check" in c]
        given = [c for c in asked if f"{sock}:{remote.SOCKET}" in c]
        assert len(asked) == 6 and len(given) == 2 and all(c[c.index("--group-add") + 1] == str(os.stat(sock).st_gid) and "DFB_DOCKER=docker" in c for c in given)
        assert all("--group-add" not in c and "DFB_DOCKER=docker" not in c and not any("docker.sock" in w for w in c) for c in asked if c not in given)
        told(docker, "no_client")                                                                        # an image that holds no docker command: the node has Docker, a worker in the image cannot use it
        r = F.fleet(d, "check", "--nodes", nf, "-c", plain)
        out = _blocks(r.stdout, ("open", "nat"))
        assert "container isolation: not possible (the image bench:test holds no docker command" in out["open"] and "docker/README.md" in out["open"], out["open"]
        assert "cannot be started" not in out["open"].split("container isolation:")[1].splitlines()[0]       # not the words of a machine that has no Docker
        assert "container isolation: possible (docker 29.0.0" in out["nat"] and r.returncode == 0, r.stdout + r.stderr       # a native worker calls the machine's own command
        told(docker, "no_client", False)
        told(docker, "broken")                                                                           # a Docker that does not answer: said by the native node, which alone can still be asked
        r = F.fleet(d, "check", "--nodes", nf, "-c", plain)
        out = _blocks(r.stdout, ("nat",))
        assert "container isolation: not possible (" in out["nat"] and "Cannot connect to the Docker daemon" in out["nat"] and "sandbox: works" in out["nat"], r.stdout + r.stderr
        assert r.returncode == 1 and r.stdout.count("NOT USABLE (the docker command of the node failed") == 3, r.stdout
    finally:
        F.clean(d)


def _blocks(text, names):
    """What `dfb fleet check` printed, by node: {name: its lines}."""
    out, name = {}, None
    for line in text.splitlines():
        head = next((n for n in names if line.startswith(n + ": ")), None)
        if head:
            name = head
        elif not line.startswith("    "):
            name = None
        if name:
            out[name] = out.get(name, "") + line + "\n"
    return out


def test_a_docker_node_with_real_docker_is_asked_with_its_socket():
    """With Docker: a container of the benchmark's image, started as the fleet starts it on a docker node (the account of
    the tests, the node's socket and its group), reaches the node's Docker; without the socket it reaches none. The code
    in the container is this checkout's, mounted over the image's."""
    docker, _ = real_docker()
    image = D.image()
    if not docker or not container.image_id(image):
        T.skip(f"needs Docker and the benchmark's image {image} on this machine (DFB_DOCKER names the docker command)")
    d = T.scratch("fleet_iso_real")
    mark = "check-" + os.urandom(4).hex()
    try:
        base = image_node(d, docker, mark)
        node = nodes.parse(dict(nodes=[base]))["nodes"][0]
        a = remote.ask(node, remote.status(node, (), check=True), 300)
        f = remote.read_status(node, a)
        assert f is not None, a
        ok, what = fleet_cli.container_isolation(node, f["node"])
        assert f["node"]["docker_socket"] is True and f["node"]["version"] == __version__ and f["node"]["sandbox"]["works"] is True, f["node"]
        # Docker answered the account in the container: what is said there is what this machine itself would say
        assert ok is container.available()[0] and ("the examiner runs in a container, and its mounts are known" in what if ok else "session image" in what), what
        closed = nodes.parse(dict(nodes=[dict(base, docker_socket=False)]))["nodes"][0]
        f = remote.read_status(closed, remote.ask(closed, remote.status(closed, (), check=True), 300))
        assert f["node"]["container"]["works"] is False and "docker" in f["node"]["container"]["what"] and "docker_socket" not in f["node"]      # asked without the socket: no Docker in the container
        assert fleet_cli.container_isolation(closed, f["node"]) == (False, "docker_socket = false in the nodes file: its workers are given no Docker")
        absent = nodes.parse(dict(nodes=[dict(base, docker_socket=os.path.join(d, "none", "docker.sock"))]))["nodes"][0]
        f = remote.read_status(absent, remote.ask(absent, remote.status(absent, (), check=True), 300))
        assert f["node"]["docker_socket"] is False and not os.path.exists(os.path.join(d, "none")) and "there is no Docker socket" in fleet_cli.container_isolation(absent, f["node"])[1]
        # the label of a run is the same for the worker in its container and for the node itself: the run's directory as the node names it
        there = remote.ask(node, remote._docker(node) + " run --rm " + " ".join(remote.docker_options(node, None, network=False, socket=True)) + " --entrypoint /opt/dfb/session-python/bin/python "
                           + shlex.quote(image) + " -c " + shlex.quote(f"import sys; sys.path.insert(0, {remote.REPO!r}); from dfbench import run; print(run.run_label('/runs/r1'))"), 300)
        os.makedirs(os.path.join(d, "runs", "r1"), exist_ok=True)
        assert there.ok is True and there.out.split()[-1] == R.run_label(os.path.join(d, "runs", "r1")), there
        assert containers(docker, mark) == []                                                            # every container of these questions is gone
    finally:
        remove_all(docker, mark)


# ------------------------------------------------------------------------------------------------ dfb fleet setup
def held_here():
    """The files of this checkout that `dfb fleet setup` sends, as paths from its top: what git holds and the new files it
    would add, without results/. (Asked of git here once more, not of the code under test.)"""
    try:
        r = subprocess.run(["git", "-C", T.REPO, "ls-files", "-z", "--cached", "--others", "--exclude-standard"], capture_output=True, timeout=120)
    except OSError:
        T.skip("there is no git on this machine: `dfb fleet setup` packs what git holds")
    if r.returncode != 0:
        T.skip("this checkout is no git checkout: `dfb fleet setup` packs what git holds")
    return sorted({x for x in r.stdout.decode().split("\0") if x and not x.startswith("results/") and os.path.lexists(os.path.join(T.REPO, x))})


def digest(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def test_fleet_setup_brings_this_checkout_to_a_native_node():
    """Two native nodes of this machine in a scratch directory, one reached as this machine, one through a transport that
    takes a command as ONE argument: this checkout is there afterwards, `./dfb` works there, and what the node had of its
    own is as it was."""
    held = held_here()
    d = T.scratch("fleet_iso_setup")
    try:
        b = F.stand_ins(d)
        own = {"machine.json": json.dumps(dict(_about="this node's own settings", SESSION_CORES=2)), "datasets/casp16/references/own.pdb": "ATOM  the node's own data\n",
               "runs/kept/units.jsonl": "{}\n", "dfbench/a note of the node.txt": "not in any archive\n"}
        nodes_ = {}
        for name, how in (("near", dict(run="local")), ("far", dict(run=f"{b}/via far", fetch=f"{b}/copy far {{src}} {{dst}}"))):
            nodes_[name] = dict(dict(name=name, mode="native", checkout=os.path.join(d, name, "dream folding"), runs=os.path.join(d, name, "runs"),
                                     env=dict(DFB_PYTHON=sys.executable)), **how)
            for rel, text in own.items():
                F.write(os.path.join(nodes_[name]["checkout"], rel), text)
        scorer = os.path.join(T.REPO, "dfbench", "scoring", "bin", "TMscore")
        if os.path.isfile(scorer):                                                                       # the scorer built on a node is the node's own too (git does not hold it)
            os.makedirs(os.path.join(nodes_["near"]["checkout"], "dfbench", "scoring", "bin"))
            shutil.copy2(scorer, os.path.join(nodes_["near"]["checkout"], "dfbench", "scoring", "bin", "TMscore"))
        nf = nodes_file(d, *nodes_.values(), dict(name="img", run="local", mode="docker", image="bench:test", runs=os.path.join(d, "img", "runs")))
        r = F.fleet(d, "setup", "--nodes", nf, "--dry-run")
        assert r.returncode == 0 and f"this checkout: {len(held) + 1} files, " in r.stdout and "would be brought" in r.stdout, r.stdout + r.stderr
        assert not os.path.exists(os.path.join(nodes_["near"]["checkout"], "dfb"))
        r = F.fleet(d, "setup", "--nodes", nf, timeout=900)
        text = r.stdout + r.stderr
        assert "files of results/ are not sent (--all sends them)" in r.stdout and "img" not in r.stdout, text       # a docker node has the image, and is not asked
        for name, node in nodes_.items():
            co = node["checkout"]
            assert f"{name}: this checkout is there now, in {co} ({len(held) + 1} files, " in r.stdout, text
            for rel in held:                                                                             # every file git holds, as it is here (links as links)
                here, there = os.path.join(T.REPO, rel), os.path.join(co, rel)
                assert os.path.islink(there) == os.path.islink(here) and (os.readlink(there) == os.readlink(here) if os.path.islink(here) else digest(there) == digest(here)), rel
                assert os.path.islink(here) or os.access(there, os.X_OK) == bool(os.stat(here).st_mode & 0o100), rel
            assert not os.path.exists(os.path.join(co, "results")) and not os.path.exists(os.path.join(co, ".git")) and not os.path.exists(os.path.join(co, "runs", "kept", "run.json"))
            for rel, text_ in own.items():                                                               # what the node had of its own
                assert open(os.path.join(co, rel)).read() == text_, rel
            assert not [x for x in os.listdir(co) if x.startswith(remote.INBOX + ".") and x not in (remote.INBOX + ".files", remote.INBOX + ".lock")]      # no piece is left
            assert sorted(open(os.path.join(co, remote.INBOX + ".files")).read().split("\n")[:-1]) == sorted(held + ["BUILD"])
            # a working ./dfb there, which says which code it is
            env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "DFB_MACHINE", "SESSION_CORES", "SESSION_CORES_FROM")}
            run = lambda *words: subprocess.run([os.path.join(co, "dfb"), *words], cwd=co, env=dict(env, DFB_PYTHON=sys.executable), capture_output=True, text=True, timeout=300)
            assert run("--version").stdout.strip() == f"dream-folding-bench {__version__}"
            listed = run("agents")
            assert listed.returncode == 0 and "baseline-extended" in listed.stdout and "claude-code" in listed.stdout, listed.stdout + listed.stderr
            facts = json.loads(run("node-status", "--node", "--json", "-o", node["runs"]).stdout)["node"]
            build = open(os.path.join(co, "BUILD")).read()
            assert build.startswith(f"version {__version__}\ncommit ") and facts["code"] == " ".join(build.split()) and facts["version"] == __version__ and facts["cores"] == 2, facts
            # `./dfb setup --yes` was run there, and what it said is reported: whether the node is ready, and, one line each, whether
            # sessions can be isolated in the sandbox and in containers there (or why not)
            block = _blocks(r.stdout, nodes_)[name]
            assert "./dfb setup --yes there: " in block and "python 3.11 or newer" in block and "the scorer's program (TMscore)" in block, block
            assert block.count("\n    sandbox isolation: ") == 1 and block.count("\n    container isolation: ") == 1 and "      sandbox isolation:" not in block, block
            possible = [way for way in ("sandbox", "container") if f"\n    {way} isolation: possible (" in block]
            assert ("./dfb setup --yes there: ready\n" in block) == (bool(possible) and "MISSING" not in block), block      # ready: its own side in order, and one way at least
        ready = [name for name in nodes_ if f"{name}: this checkout is there now" in r.stdout and "./dfb setup --yes there: ready" in _blocks(r.stdout, nodes_)[name]]
        assert r.returncode == (0 if len(ready) == 2 else 1) and f"{len(ready)} of 2 nodes are ready" in r.stdout, text
        if os.path.isfile(scorer):
            assert digest(os.path.join(nodes_["near"]["checkout"], "dfbench", "scoring", "bin", "TMscore")) == digest(scorer)
        # once more: a file that the last setup brought and the code no longer has is removed; a file of the node's own never is
        co = nodes_["far"]["checkout"]
        F.write(os.path.join(co, "dfbench", "gone", "module.py"), "# of an earlier version\n")
        F.write(os.path.join(co, "agents", "own", "agent.json"), "{}")
        with open(os.path.join(co, remote.INBOX + ".files"), "a") as f:
            f.write("dfbench/gone/module.py\n../outside.txt\n")
        F.write(os.path.join(d, "far", "outside.txt"), "outside the checkout\n")
        F.write(os.path.join(co, "prompts", "fold.md"), "changed on the node\n")
        r = F.fleet(d, "setup", "--nodes", nf, "far", timeout=900)
        assert "far: this checkout is there now" in r.stdout and "near: " not in r.stdout, r.stdout + r.stderr
        assert not os.path.exists(os.path.join(co, "dfbench", "gone")) and os.path.isfile(os.path.join(co, "agents", "own", "agent.json")) and os.path.isfile(os.path.join(d, "far", "outside.txt"))
        assert digest(os.path.join(co, "prompts", "fold.md")) == digest(os.path.join(T.REPO, "prompts", "fold.md")) and open(os.path.join(co, "machine.json")).read() == own["machine.json"]
        assert "dfbench/gone/module.py" not in open(os.path.join(co, remote.INBOX + ".files")).read()
    finally:
        F.clean(d)


def test_fleet_setup_leaves_a_node_alone_that_is_at_work_or_has_a_checkout_of_its_own():
    held_here()
    d = T.scratch("fleet_iso_setup_refused")
    holder = None
    try:
        node = dict(name="n1", run="local", mode="native", checkout=os.path.join(d, "n1", "checkout"), runs=os.path.join(d, "n1", "runs"), env=dict(DFB_PYTHON=sys.executable))
        nf = nodes_file(d, node, dict(name="img", run="local", mode="docker", image="bench:test", runs=os.path.join(d, "img", "runs")))
        lock = F.write(os.path.join(node["runs"], "under_way", remote.LOCK), "")
        F.write(os.path.join(node["runs"], "finished", remote.LOCK), "")
        holder = subprocess.Popen(["flock", lock, "sleep", "300"])                                        # a worker holds the lock of its run for as long as it lives
        F.until(lambda: subprocess.run(["flock", "-n", lock, "true"]).returncode != 0, 30, why="the lock of the run under way")
        r = F.fleet(d, "setup", "--nodes", nf)
        assert r.returncode == 1 and "n1: NOT brought" in r.stdout and "a run is under way there" in r.stdout and "(under_way); --force brings the code all the same" in r.stdout, r.stdout + r.stderr
        assert not os.path.exists(os.path.join(node["checkout"], "dfb")) and "0 of 1 nodes are ready: n1 not" in r.stdout and os.listdir(node["checkout"]) == []
        holder.kill()
        holder.wait()
        holder = None
        os.makedirs(os.path.join(node["checkout"], ".git"))                                               # a checkout that git keeps there
        r = F.fleet(d, "setup", "--nodes", nf)
        assert r.returncode == 1 and "n1: NOT brought" in r.stdout and "is a git checkout of its own" in r.stdout and "--force writes over it all the same" in r.stdout, r.stdout + r.stderr
        assert os.listdir(node["checkout"]) == [".git"]
        r = F.fleet(d, "setup", "--nodes", nf, "--force", timeout=900)
        assert "n1: this checkout is there now" in r.stdout and os.path.isfile(os.path.join(node["checkout"], "dfb")) and os.path.isfile(os.path.join(node["checkout"], "BUILD")), r.stdout + r.stderr
        for words, why in ((["img"], "img is a docker node: its workers run in the image bench:test"), (["nobody"], "has no node nobody (it has: n1, img)")):
            r = F.fleet(d, "setup", "--nodes", nf, *words)
            assert r.returncode != 0 and why in r.stderr, r.stdout + r.stderr
        only = nodes_file(os.path.join(d, "only"), dict(name="img", run="local", mode="docker", image="bench:test", runs=os.path.join(d, "img", "runs")))
        r = F.fleet(d, "setup", "--nodes", only)
        assert r.returncode != 0 and "has no native node" in r.stderr, r.stdout + r.stderr
        # a node of this machine whose checkout is this one: nothing of it is written over, it is only made ready
        mine = nodes.parse(dict(nodes=[dict(node, checkout=T.REPO)]))["nodes"][0]
        asked, keep = [], remote.ask
        remote.ask = lambda node, script, limit=None: asked.append(script) or remote.Answer(True, 0, "__dfb_setup_begins=\nok      python\n\n__dfb_setup=0\n", "")
        try:
            res = setup.bring(mine, dict(root=os.path.realpath(T.REPO), pieces=["AAAA"], sha256="0" * 64))
        finally:
            remote.ask = keep
        assert asked == [remote.ready(mine)] and res["own"] and res["ok"] and not res["brought"] and res["said"] == ["ok      python"] and "tar" not in asked[0], (asked, res)
        assert not os.path.exists(os.path.join(T.REPO, "BUILD")) and not os.path.exists(os.path.join(T.REPO, remote.INBOX + ".files"))
    finally:
        if holder:
            holder.kill()
        F.clean(d)


def test_fleet_setup_says_what_a_node_is_ready_for():
    """`./dfb setup --yes` on a node says whether the benchmark's own side has what it needs there and, one line each, which
    ways to isolate a session can be used. `dfb fleet setup` reports both. A node for runs in the sandbox has no Docker:
    it is ready, and is not called otherwise; the form of the command before these lines is read too."""
    rows = ["ok      python 3.11 or newer                  3.12.3 (/usr/bin/python3)", "ok      numpy and scipy (the scorer)          numpy 2.1.0, scipy 1.14.0",
            "ok      the scorer's program (TMscore)        /opt/bench/dfbench/scoring/bin/TMscore"]
    no_docker = "the docker command `docker` cannot be started (No such file or directory): Docker is not installed, or its command has another name"
    sandbox, box = "sandbox isolation: possible (Landlock version 8; the Python of the sessions is /opt/dfb/session-python)", f"container isolation: not possible ({no_docker})"
    now = rows + [f"absent  docker (container isolation)          {no_docker}", "The examiner has what it needs on this machine.", sandbox, box]
    own, way = setup.ways(now, 0)
    assert own and way == {"sandbox": (True, "Landlock version 8; the Python of the sessions is /opt/dfb/session-python"), "container": (False, no_docker)}, way
    own, way = setup.ways(now[:-1] + ["container isolation: possible (docker 29.0.0; dream-folding-bench-session:1.0.0 (0123456789ab), built from version 1.0.0)"], 0)
    assert own and way["container"] == (True, "docker 29.0.0; dream-folding-bench-session:1.0.0 (0123456789ab), built from version 1.0.0") and way["sandbox"][0]
    own, way = setup.ways(["MISSING the scorer's program (TMscore)        /opt/bench/dfbench/scoring/bin/TMscore: not there", sandbox, box], 1)
    assert not own and way["sandbox"][0] and not way["container"][0]                                    # the scorer is missing: its own side is not in order, whatever the sessions run in
    # the form before: no such lines, and an exit code of 1 also where only Docker and the session image were missing
    before = rows + [f"MISSING docker                                {no_docker}", "MISSING the session image                     dream-folding-bench-session:1.0.0: not looked for (Docker does not answer)",
                     "absent  the benchmark's image                 dream-folding-bench:1.0.0: not looked for (Docker does not answer)",
                     "2 things are MISSING for an examiner on this machine: docker; the session image."]
    own, way = setup.ways(before, 1)
    assert own and "sandbox" not in way and way["container"][0] is False and way["container"][1].startswith("docker " + no_docker) and "the session image dream-folding-bench-session" in way["container"][1]
    assert setup.ways(before + ["MISSING numpy and scipy (the scorer)          No module named 'numpy'"], 1)[0] is False      # ... but not where the benchmark's own side lacks something
    assert setup.ways(rows + ["An examiner on this machine has what it needs."], 0) == (True, {"container": (True, "everything is there")})
    assert setup.ways(rows, None)[0] is False and setup.ways([], 1)[0] is False
    # the command: a node whose checkout is this one, asked with made-up answers (nothing is packed for it, nothing brought)
    held_here()
    d = T.scratch("fleet_iso_setup_ready")
    nf = nodes_file(d, dict(name="plain", run="local", mode="native", checkout=T.REPO, runs=os.path.join(d, "runs")))
    answer = lambda lines, code: remote.Answer(True, 0, "__dfb_setup_begins=\n" + "\n".join(lines) + f"\n\n__dfb_setup={code}\n", "")      # noqa: E731

    def reported(lines, code):
        said, keep = [], remote.ask
        remote.ask = lambda node, script, limit=None: answer(lines, code)
        try:
            return setup.run(nf, say=said.append), "\n".join(said)
        finally:
            remote.ask = keep

    for lines, code in ((now, 0), (before, 1)):                                                          # a node for runs in the sandbox, in both forms: ready
        ended, text = reported(lines, code)
        assert ended == 0 and "    ./dfb setup --yes there: ready\n" in text and "NOT ready" not in text and "1 of 1 nodes are ready" in text, text
        assert "    container isolation: not possible (" in text and no_docker in text and "in containers of their own on 0" in text, text
    assert "    sandbox isolation: possible (Landlock version 8" in reported(now, 0)[1] and "in the sandbox on 1 of the ready ones" in reported(now, 0)[1]
    ended, text = reported(now[:-2] + ["sandbox isolation: not possible (the Python of the sessions is not on this machine)", box], 0)
    assert ended == 1 and "NOT ready: sessions can be isolated neither in the sandbox nor in containers there" in text and "0 of 1 nodes are ready: plain not" in text, text
    ended, text = reported(["MISSING the scorer's program (TMscore)        /opt/bench/dfbench/scoring/bin/TMscore: not there", sandbox, box], 1)
    assert ended == 1 and "NOT ready: `./dfb setup --yes` there ended with 1" in text and "      MISSING the scorer's program" in text, text


def test_the_archive_of_a_checkout_and_its_pieces():
    """What is packed is what git holds, and nothing of this machine's own; a piece fits a command line where the whole would not."""
    held = held_here()
    lean = setup.pack()
    with tarfile.open(fileobj=__import__("io").BytesIO(lean["data"])) as t:
        members = {m.name: m for m in t.getmembers()}
        build = t.extractfile("BUILD").read().decode()
    assert sorted(members) == sorted(held + ["BUILD"]) and lean["files"] == len(members) and lean["left_out"] > 0 and lean["sha256"] == hashlib.sha256(lean["data"]).hexdigest()
    assert build == f"version {__version__}\ncommit {lean['commit']}\n" and len(lean["commit"].split("+")[0]) == 12
    for never in ("machine.json", "runs", "dfbench/scoring/bin/TMscore", ".git"):
        assert not any(n == never or n.startswith(never + "/") for n in members), never
    assert not any("/references/" in n for n in members) and all(m.uid == 0 and m.gid == 0 and not m.uname and not m.gname for m in members.values())     # no account of this machine
    assert members["dfb"].mode == 0o755 and members["README.md"].mode == 0o644 and all(m.isfile() or m.issym() for m in members.values())
    assert "".join(lean["pieces"]) == __import__("base64").b64encode(lean["data"]).decode() and all(0 < len(p) <= setup.PIECE for p in lean["pieces"])
    assert setup.pieces(b"", 8) == [""] and setup.pieces(b"x" * 30, 8) == ["eHh4eHh4", "eHh4eHh4", "eHh4eHh4", "eHh4eHh4", "eHh4eHh4"]
    # a piece of the full size goes through a transport that takes the command as one argument; the archive as a whole would not
    d = T.scratch("fleet_iso_pieces")
    b = F.stand_ins(d)
    far = dict(name="far", run=f"{b}/via far", fetch=f"{b}/copy far {{src}} {{dst}}", mode="native", checkout=os.path.join(d, "co"), runs=os.path.join(d, "runs"))
    node = nodes.parse(dict(nodes=[far]))["nodes"][0]
    assert remote.ask(node, remote.unpack_begin(node, "t1")).ok is True
    assert remote.ask(node, remote.unpack_piece(node, "t1", 0, "A" * setup.PIECE)).ok is True and os.path.getsize(os.path.join(d, "co", remote.INBOX + ".t1", "00000")) == setup.PIECE
    whole = remote.ask(node, remote.unpack_piece(node, "t1", 1, "A" * 140_000))
    assert whole.ok is None and "Argument list too long" in whole.err, whole                             # no answer: the kernel does not start such a command line
    assert remote.ask(node, remote.unpack_end(node, "t1", "0" * 64, 1)).code == remote.NOT_WHOLE                                                     # not what was sent: nothing is unpacked
    assert not os.path.exists(os.path.join(d, "co", remote.INBOX + ".t1"))
    assert os.listdir(os.path.join(d, "co")) == [remote.INBOX + ".lock"]


# ------------------------------------------------------------------------------------------------ the end of a worker: its sessions' containers
def _node_stop_removes(docker, image, d):
    """`dfb node-stop` on a machine with runs: the containers of that run's sessions are removed, by their label; those of
    another run, and of a run of the same name in another runs directory, stay."""
    mark = "stop-" + os.urandom(4).hex()
    runs, other_runs = os.path.join(d, "runs"), os.path.join(d, "other", "runs")
    env = dict(DFB_DOCKER=" ".join(shlex.quote(w) for w in docker))
    try:
        label, another, elsewhere = a_run(runs, "r1"), a_run(runs, "r2"), a_run(other_runs, "r1")
        assert label.startswith("r1.") and len({label, another, elsewhere}) == 3
        mine = [a_container(docker, image, mark, ["dfb=1", f"dfb.run={label}", f"dfb.session=t00{k}"]) for k in range(2)]
        others = [a_container(docker, image, mark, ["dfb=1", f"dfb.run={another}"]), a_container(docker, image, mark, ["dfb=1", f"dfb.run={elsewhere}"]),
                  a_container(docker, image, mark, [f"dfb.run={label}"])]                                 # (the last: no session's container, whatever it says its run is)
        assert containers(docker, mark, running=True) == sorted(mine + others)
        r = T.dfb("node-stop", "r1", "-o", runs, env=env)
        out = json.loads(r.stdout.strip().splitlines()[-1])
        assert r.returncode == 0 and out["alive"] is False and sorted(out["containers"]) == sorted(mine), r.stdout + r.stderr
        assert containers(docker, mark) == sorted(others)                                                # gone, and not only stopped; the others untouched
        r = T.dfb("node-stop", "r1", "-o", runs, "--leftovers", env=env)                                  # once more: nothing is left, and that is no failure
        assert r.returncode == 0 and json.loads(r.stdout.strip().splitlines()[-1])["containers"] == [], r.stdout + r.stderr
        r = T.dfb("node-stop", "r1", "-o", other_runs, "--leftovers", env=env)                            # what a worker that is gone left: the same, before the run is started again
        assert r.returncode == 0 and json.loads(r.stdout.strip().splitlines()[-1])["containers"] == [others[1]] and containers(docker, mark) == sorted([others[0], others[2]])
    finally:
        remove_all(docker, mark)


def test_node_stop_removes_the_containers_of_its_runs_sessions():
    d = T.scratch("fleet_iso_node_stop")
    docker = stand_in(d)
    _node_stop_removes([docker], "bench:test", os.path.join(d, "stand-in"))
    # a run in the sandbox, and a run without a record: Docker is not asked at all (a machine without Docker ends such a run as before)
    runs = os.path.join(d, "plain", "runs")
    a_run(runs, "sandboxed", "sandbox"), a_run(runs, "old", None), os.makedirs(os.path.join(runs, "empty"))
    before = len(calls(docker))
    for name in ("sandboxed", "old", "empty", "absent"):
        r = T.dfb("node-stop", name, "-o", runs, env=dict(DFB_DOCKER="/no/such/docker"))
        assert r.returncode == 0 and json.loads(r.stdout.strip().splitlines()[-1])["containers"] == [], r.stdout + r.stderr
    assert len(calls(docker)) == before
    # a Docker that cannot remove them, or does not answer: the run is not ended, and the command says so
    label = a_run(runs, "boxed")
    left = a_container([docker], "bench:test", "kept", ["dfb=1", f"dfb.run={label}"])
    for what, word in (("keeps", "could not be removed"), ("broken", "could not be listed")):
        told(docker, what)
        r = T.dfb("node-stop", "boxed", "-o", runs, env=dict(DFB_DOCKER=docker))
        out = json.loads(r.stdout.strip().splitlines()[-1])
        assert r.returncode == 1 and out["containers"] is None and word in out["containers_error"] and "the containers of its sessions could not be removed" in r.stderr, r.stdout + r.stderr
        told(docker, what, False)
    r = T.dfb("node-stop", "boxed", "-o", runs, env=dict(DFB_DOCKER=docker))
    assert r.returncode == 0 and json.loads(r.stdout.strip().splitlines()[-1])["containers"] == [left] and containers([docker], "kept") == []
    F.clean(d)
    real, image = real_docker()
    if real:                                                                                              # and the same with real containers
        _node_stop_removes(real, image, os.path.join(d, "real"))


def _docker_stop_removes(node, docker, image, d, limit):
    """The stop of a docker node (remote.stop): the worker's container is ended, and the containers of its sessions, which
    are containers of the node beside it, are removed by the node's own code; another run's stay."""
    mark = "dstop-" + os.urandom(4).hex()
    name = "fleet-iso-" + os.urandom(4).hex()
    try:
        label, another = a_run(node["runs"], name), a_run(node["runs"], name + "-other")
        worker = a_container(docker, image, mark, name=name)
        mine = [a_container(docker, image, mark, ["dfb=1", f"dfb.run={label}"]) for _ in range(2)]
        other = a_container(docker, image, mark, ["dfb=1", f"dfb.run={another}"])
        a = remote.ask(node, remote.stop(node, name, spec(name)), limit)
        assert a.ok is True and sorted(json.loads(next(x for x in reversed(a.out.splitlines()) if x.startswith("{")))["containers"]) == sorted(mine), a
        assert containers(docker, mark, running=True) == [other] and worker not in containers(docker, mark, running=True) and not set(mine) & set(containers(docker, mark))
        return name, other, mark
    except BaseException:
        remove_all(docker, mark)
        raise


def test_the_stop_of_a_docker_node_removes_the_containers_of_the_sessions():
    d = T.scratch("fleet_iso_docker_stop")
    node, docker = local(d)
    mark = None
    try:
        name, other, mark = _docker_stop_removes(node, [docker], "bench:test", d, 120)
        # how the node's own code was asked: with the socket and its group, and nothing of a worker's network
        helper = [c for c in calls(docker) if c[:1] == ["run"] and "node-stop" in c][-1]
        assert f"{node['docker_socket']}:{remote.SOCKET}" in helper and helper[helper.index("--group-add") + 1] == str(os.stat(node["docker_socket"]).st_gid) and "--network" not in helper
        assert helper[helper.index("bench:test") + 1:] == ["node-stop", name, "-o", "/runs", "--leftovers"] and "--rm" in helper
        # a run in the sandbox is ended as before: Docker is asked about the worker only
        before = len(calls(docker))
        assert remote.ask(node, remote.stop(node, "plain", spec("plain", "sandbox")), 60).ok is True
        assert [c[0] for c in calls(docker)[before:]] == ["kill", "ps"]
        # what could not be removed is said, and the scheduler asks until it is gone
        boxed = "fleet-iso-" + os.urandom(4).hex()
        left = a_container([docker], "bench:test", mark, ["dfb=1", f"dfb.run={a_run(node['runs'], boxed)}"])
        st = State(os.path.join(d, "state"))
        s = scheduler.Scheduler(st, nodes_file(d, {k: v for k, v in node.items() if k in ("name", "run", "mode", "image", "docker", "docker_socket", "runs", "min_free_gb", "env")}),
                                os.path.join(d, "home"), say=lambda text: None)
        s.add([spec(boxed, agent="baseline-extended", model="none")])
        s.new_part(boxed, s.runs[boxed]["spec"])
        s.runs[boxed]["parts"] = [boxed]
        s.parts[boxed].update(status="running", node="doc", sessions=1)
        told(docker, "keeps")
        s.stop([boxed])
        assert s.parts[boxed]["status"] == "stopping" and containers([docker], mark, running=True) == sorted([other, left])       # the node has not said that they are gone
        gone = {"doc": dict(node={}, runs={boxed: dict(exists=True, summary=False, alive=False)})}
        s.judge(gone)                                                                                     # the next round: its worker is not alive, and that is not yet the end of it
        assert s.parts[boxed]["status"] == "stopping"
        told(docker, "keeps", False)
        s.judge(gone)
        assert s.parts[boxed]["status"] == "stopped" and containers([docker], mark, running=True) == [other]
        # a run that has failed for good, its worker gone too often: what its last worker left is removed then
        failed = "fleet-iso-" + os.urandom(4).hex()
        left = a_container([docker], "bench:test", mark, ["dfb=1", f"dfb.run={a_run(node['runs'], failed)}"])
        s.add([spec(failed, agent="baseline-extended", model="none")])
        s.new_part(failed, s.runs[failed]["spec"])
        s.runs[failed]["parts"] = [failed]
        s.parts[failed].update(status="running", node="doc", sessions=1, restarts=int(s.cfg["fleet"]["restarts"]))
        s.gone(failed)
        assert s.parts[failed]["status"] == "failed" and left not in containers([docker], mark) and containers([docker], mark, running=True) == [other]
    finally:
        if mark:
            remove_all([docker], mark)
        F.clean(d)
    real, image = real_docker()
    if not real or not container.image_id(D.image()):
        return                                                                                            # (made above with the stand-in; real containers need Docker and the benchmark's image)
    mark, first = None, "dstop-" + os.urandom(4).hex()
    try:                                                                                                  # the same with real containers: the node's own code runs in the benchmark's image
        node = nodes.parse(dict(nodes=[image_node(os.path.join(d, "real"), real, first)]))["nodes"][0]
        name, other, mark = _docker_stop_removes(node, real, image, d, 300)
    finally:
        for m in (mark, first):
            if m:
                remove_all(real, m)


def test_the_manual_says_how_a_workers_container_is_ended_by_hand():
    """docs/scaling.md, "Container isolation on the nodes": by hand `docker stop`, never `docker kill`, and what a killed
    worker leaves. Held to the code as far as that goes without Docker (the test of a docker node below does both, with
    one): the label what is left is found by, and the time after which a session's container ends itself."""
    from dfbench import session as S
    said = F.flat(F.manual("Container isolation on the nodes"))
    assert "By hand, the container of a worker is ended with `docker stop -t 120 NAME`, never with `docker kill`." in said, said
    assert "`docker kill` ends the worker at once, and the containers of its sessions go on beside it" in said
    assert "each ends itself only five minutes after its session would have been ended" in said and S.LATEST == 300, S.LATEST      # (session.py: the time init.py is told)
    with open(container.__file__) as f:                                                                  # the label every session's container carries, and is found by
        assert "`docker ps --filter label=dfb=1` on the node shows what a killed worker left" in said and '"--filter", "label=dfb=1"' in f.read()
    assert "`dfb fleet stop RUN` removes it, and so does the next start of the same run there" in said


def test_a_run_with_container_isolation_on_a_native_node_and_the_end_of_its_worker():
    """With Docker and the session image: the fleet makes a run whose sessions are containers, on a native node of this
    machine (a made-up agent, no model). Its worker is stopped in the middle, which removes the containers itself; then
    it is killed with everything it started, so that nobody is left to remove them, and `dfb fleet stop` removes them by
    their label; put back, the run is finished and comes home."""
    F.needs_node()
    docker, _ = real_docker()
    try:
        ok, why = container.available()
    except Exception as ex:
        ok, why = False, str(ex)
    if not docker or not ok:
        T.skip(f"needs Docker and the session image on this machine: {why}")
    d = T.scratch("fleet_iso_run")
    there = os.path.join(d, "n1", "runs", "box")
    label = R.run_label(there)
    listed = lambda: subprocess.run(docker + ["ps", "-q", "--no-trunc", "--filter", "label=dfb=1", "--filter", f"label=dfb.run={label}"], capture_output=True, text=True, timeout=60)
    up = lambda: sorted(listed().stdout.split())
    began = lambda: all(os.path.exists(os.path.join(there, "sessions", t, "started.txt")) for t in ("t000", "t001"))
    p = None
    try:
        nf = F.nodes_file(d, n=1)
        jf = F.madeup_jobs(d, "slow:12", '[[runs]]\nname = "box"\ntargets = ["M1", "M2"]\nisolation = "container"\n')
        r = F.fleet(d, "check", "--nodes", nf, "-c", jf)
        assert r.returncode == 0 and "container isolation: possible (docker " in r.stdout and "madeup closed-book, slow-12, container isolation: ready" in r.stdout, r.stdout + r.stderr
        # 1. stopped in the middle: the worker is asked, and removes the containers of its sessions itself
        p = F.fleet(d, "run", "-c", jf, "--nodes", nf, wait=False)
        F.until(lambda: len(up()) == 2 and began(), why="the two sessions of box, each in its container")
        first = up()
        part = F.state(d)["parts"]["box"]
        assert " --isolation container " in part["command"] and part["mode"] == "native" and T.read_json(os.path.join(there, "run.json"))["isolation"] == "container"
        r = F.fleet(d, "stop", "box")
        assert r.returncode == 0, r.stdout + r.stderr
        F.until(lambda: F.state(d)["parts"]["box"]["status"] == "stopped", why="the end of box's worker")
        assert up() == [] and not F.processes_of(there), (up(), F.processes_of(there))                   # no container and no process of the run is left
        assert F.ended(p) == 0
        # 2. killed with everything it started: no supervisor is left to remove a container, and the containers stay
        assert F.fleet(d, "requeue", "box").returncode == 0
        p = F.fleet(d, "run", "--nodes", nf, wait=False)
        F.until(lambda: len(up()) == 2 and not set(up()) & set(first) and began() and F.state(d)["parts"]["box"]["status"] == "running", why="the two sessions of box, started again")
        p.send_signal(2)                                                                                  # the scheduler first: it would start the worker again
        assert F.ended(p) == 130
        for _ in range(3):
            for pid in F.processes_of(there):
                try:
                    os.kill(pid, 9)
                except OSError:
                    pass                                                                                  # (a docker command behind sudo is root's: it ends with its container)
        second = up()
        assert len(second) == 2, second                                                                   # the sessions go on in their containers, with nobody to end them
        r = F.fleet(d, "stop", "box")                                                                     # no scheduler at work: done by the command itself, through `dfb node-stop` on the node
        assert r.returncode == 0 and F.state(d)["parts"]["box"]["status"] == "stopped", r.stdout + r.stderr
        assert up() == [] and not [pid for pid in F.processes_of(there) if T.alive(pid)]
        # 3. put back: the run is made, and comes home as the run it is
        assert F.fleet(d, "requeue", "box").returncode == 0
        r = F.fleet(d, "run", "--nodes", nf, timeout=600)
        assert r.returncode == 0 and "1 of 1 runs done" in r.stdout, r.stdout + r.stderr
        home = os.path.join(d, "home", "box")
        units, head = T.read_jsonl(os.path.join(home, "units.jsonl")), T.read_json(os.path.join(home, "run.json"))
        assert len(units) == 3 and head["isolation"] == "container" and head["container"]["image"] == C.SESSION_IMAGE and up() == []
        assert [x["why"] for x in F.state(d)["parts"]["box"]["starts"]] == ["first start", "it continues there", "it continues there"]
        assert os.path.exists(os.path.join(there, "sessions", "t000.trace.attempt2"))                    # the sessions that were ended twice started from nothing each time
    finally:
        if p and p.poll() is None:
            p.kill()
        F.clean(d)
        for cid in up():
            subprocess.run(docker + ["rm", "-f", "-v", cid], capture_output=True, text=True, timeout=120)


def test_a_run_with_container_isolation_on_a_docker_node_and_the_end_of_its_worker():
    """With Docker and both images: the same on a docker node of this machine. The worker runs in a container of the
    benchmark's image, with the node's Docker socket; its sessions run in containers beside it, each given directories
    of the node that the worker names through its own mounts. When the worker's container is ended with `docker stop`,
    the worker ends its sessions and removes their containers; when it is killed the sessions' containers are still
    there (the manual says both: by hand `docker stop`, never `docker kill`), and the fleet's stop removes them through
    the node's own code; put back, the run is finished and comes home."""
    T.needs_scorer()
    docker, _ = real_docker()
    try:
        ok, why = container.available()
    except Exception as ex:
        ok, why = False, str(ex)
    if not docker or not ok or not container.image_id(D.image()):
        T.skip(f"needs Docker, the session image and the benchmark's image {D.image()} on this machine" + ("" if ok else f": {why}"))
    d = T.scratch("fleet_iso_docker_run")
    mark, name = "drun-" + os.urandom(4).hex(), "fleet-iso-" + os.urandom(4).hex()
    there = os.path.join(d, "runs", name)
    label = R.run_label(there)                                                                            # (the worker makes the same one: the run's directory as the node names it)
    listed = lambda *more: subprocess.run(docker + ["ps", "-q", "--no-trunc", *more], capture_output=True, text=True, timeout=60).stdout.split()
    up = lambda: sorted(listed("--filter", "label=dfb=1", "--filter", f"label=dfb.run={label}"))
    worker = lambda: listed("--filter", f"name=^{name}$")
    began = lambda: all(os.path.exists(os.path.join(there, "sessions", t, "started.txt")) for t in ("t000", "t001"))
    p = None
    try:
        base = image_node(d, docker, mark)
        base["mounts"].append(f"{d}:{d}:ro")                                                              # the made-up dataset and agent, under the paths the job file names
        base["env"] = dict(base["env"], SESSION_CORES="2", SESSION_CORES_FROM=F.cores_of(d, "d1")["SESSION_CORES_FROM"])
        nf = nodes_file(d, base)
        jf = F.madeup_jobs(d, "slow:12", f'[[runs]]\nname = "{name}"\ntargets = ["M1", "M2"]\nisolation = "container"\n')
        r = F.fleet(d, "check", "--nodes", nf, "-c", jf)
        assert r.returncode == 0 and "container isolation: possible (docker " in r.stdout and "the examiner runs in a container, and its mounts are known" in r.stdout, r.stdout + r.stderr
        assert "madeup closed-book, slow-12, container isolation: ready" in r.stdout, r.stdout + r.stderr
        p = F.fleet(d, "run", "-c", jf, "--nodes", nf, wait=False)
        F.until(lambda: len(up()) == 2 and began() and worker(), why="the worker's container, and the two sessions each in a container beside it")
        part = F.state(d)["parts"][name]
        assert f"-v /var/run/docker.sock:{remote.SOCKET} --group-add " in part["command"] and f"-e DFB_EXAMINER_CONTAINER={name} " in part["command"] and part["mode"] == "docker"
        given = json.loads(subprocess.run(docker + ["inspect", "--format", "{{json .Mounts}}", up()[0]], capture_output=True, text=True, timeout=60).stdout)
        assert {m["Destination"]: m["Source"] for m in given}["/work"] in (os.path.join(there, "sessions", "t000"), os.path.join(there, "sessions", "t001")), given      # a directory of the node
        assert not any("docker.sock" in m["Source"] for m in given)                                      # and no session is given the socket
        p.send_signal(2)                                                                                  # the scheduler first: it would start the worker again
        assert F.ended(p) == 130
        # by hand, as the manual says: asked to end, the worker ends its sessions and removes their containers
        said = F.flat(F.manual("Container isolation on the nodes"))
        assert "By hand, the container of a worker is ended with `docker stop -t 120 NAME`, never with `docker kill`." in said and "`docker ps --filter label=dfb=1`" in said, said
        first = up()
        assert subprocess.run(docker + ["stop", "-t", "120", name], capture_output=True, text=True, timeout=180).returncode == 0
        assert worker() == [] and up() == []
        p = F.fleet(d, "run", "--nodes", nf, wait=False)                                                  # the scheduler finds the worker gone, and starts it again
        F.until(lambda: len(up()) == 2 and not set(up()) & set(first) and began() and worker(), why="the worker's container and its sessions' containers, started again")
        p.send_signal(2)
        assert F.ended(p) == 130
        # killed: nobody is left to end the sessions
        assert subprocess.run(docker + ["kill", name], capture_output=True, text=True, timeout=60).returncode == 0
        assert worker() == [] and len(up()) == 2                                                          # the sessions' containers do not end with the worker's
        r = F.fleet(d, "stop", name)                                                                      # no scheduler at work: done by the command itself, on the node
        assert r.returncode == 0 and F.state(d)["parts"][name]["status"] == "stopped", r.stdout + r.stderr
        assert up() == []
        assert F.fleet(d, "requeue", name).returncode == 0
        r = F.fleet(d, "run", "--nodes", nf, timeout=600)
        assert r.returncode == 0 and "1 of 1 runs done" in r.stdout, r.stdout + r.stderr
        home = os.path.join(d, "home", name)
        units, head = T.read_jsonl(os.path.join(home, "units.jsonl")), T.read_json(os.path.join(home, "run.json"))
        assert len(units) == 3 and head["isolation"] == "container" and head["container"]["image"] == C.SESSION_IMAGE and up() == []
        assert open(os.path.join(home, "worker.log")).read().count("task text") == 3                      # what all three containers of the worker printed came home with the run
    finally:
        if p and p.poll() is None:
            p.kill()
        F.clean(d)
        for cid in up():
            subprocess.run(docker + ["rm", "-f", "-v", cid], capture_output=True, text=True, timeout=120)
        subprocess.run(docker + ["rm", "-f", "-v", name], capture_output=True, text=True, timeout=120)
        remove_all(docker, mark)


if __name__ == "__main__":
    T.main(globals())
