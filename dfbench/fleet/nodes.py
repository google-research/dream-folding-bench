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
"""The nodes file: the machines runs are sent to, how each is reached, and the limits that hold over all of them.

    cfg = load("nodes.toml")      # {"path", "fleet": the scheduler's settings, "nodes": [node], "limits": [limit]}

A nodes file (TOML; configs/nodes.example.toml shows every key, docs/scaling.md explains them) has

    [fleet]       settings of the scheduler: seconds between rounds, time limits, what is brought home
    [defaults]    what every node has unless its own table says otherwise
    [[nodes]]     one machine: `name`, how a command is run there (`run`), how a file is copied home (`fetch`), how the worker
                  is started (`mode`: in the image or from a checkout), where runs are written, where its data is
    [[limits]]    a number of sessions that may be under way at a time over all nodes, for the runs that match (counted by
                  one scheduler over the runs of its own state: what else uses the same quota is not seen)

Nothing in this code knows a cloud or a cluster: `run` and `fetch` are command lines of the person who writes the file.
The file is read again in every round of the scheduler, so it may be changed while runs are under way.
"""
import copy
import os
import re
import shlex

MODES = ("docker", "native")
NAME = r"[A-Za-z0-9][A-Za-z0-9_.-]*"
ENV_NAME = r"[A-Za-z_][A-Za-z0-9_]*"

# The scheduler's own settings, with their defaults.
FLEET = dict(
    round=60.0,              # seconds between two rounds
    timeout=60.0,            # seconds a node has to answer a short command (state, start, stop)
    collect_timeout=3600.0,  # seconds for packing a finished run on its node, and as many again for copying it
    collect="light",         # what is brought home: "light" = everything but the sessions' working directories; "full" = all
    collectors=2,            # runs that are brought home at a time
    parallel=16,             # nodes that are asked at a time
    grace=30.0,              # seconds after a start in which a worker that cannot be seen yet is not taken for gone
    restarts=2,              # how often a run whose worker is gone is started again before it counts as failed (and how many failed
                             # starts a run is forgiven once a start of it has failed on every node that could take it)
    recheck=1800.0,          # seconds after which a node is asked again whether it has what a kind of waiting run needs
    split=False,             # true: every run may be split over nodes; or a list of patterns of run names
)
# One node, with the defaults of its keys (None: must be given, or has no default).
NODE = dict(
    name=None, run=None, fetch=None, mode=None, runs=None,
    ready=True,                  # false: gets no further run (what is on it is still watched and brought home)
    sessions=None,               # at most this many sessions at a time there (default: the session cores the node itself reports)
    min_free_gb=10.0,            # a node with less free space where runs go gets no further run
    timeout=None,                # this node's own limit for a short command (default: [fleet] timeout)
    remove_after_collect=False,  # true: a run that is home and verified is removed from the node
    sudo="",                     # put before what touches a run's files on the node (tar, find, chmod, rm, test, cat, tee; mkdir and chown for
                                 # the archives' directory) when they belong to another user ("sudo -n")
    pack_threads=4,              # threads of pigz when a run is packed
    env={},                      # environment of the worker (SESSION_CORES, GOOGLE_CLOUD_PROJECT ...): written on its command line
    env_file=None,               # a file ON THE NODE with NAME=value lines (keys of model providers): only its path is on a command line
    vars={},                     # words of your own for the `run` and `fetch` lines: {zone} ...
    checkout=None,               # native: the directory of the benchmark on the node (holds ./dfb; `dfb fleet setup` brings the code there)
    image=None,                  # docker: the image
    docker="docker",             # docker: the docker command there ("sudo -n docker")
    docker_socket="/var/run/docker.sock",   # docker: the Docker socket there; the worker of a run with container isolation is given it, and no
                                 #         other worker. false: the node takes no such run
    user=None,                   # docker: --user (default: the node account's own user and group)
    pdb_views=None,              # docker: the dated views of the PDB on the node          -> /data/pdb_views
    seqdb=None,                  # docker: a directory with one folder per sequence database -> /data/seqdb, or {name: directory}
    references={},               # docker: {dataset: directory of its reference structures}
    adc=None,                    # docker: the file with application-default credentials    -> /creds/adc.json
    codex_login=None,            # docker: the login file of the Codex CLI                 -> /creds/codex/
    pyrosetta=None,              # docker: the directory that holds pyrosetta/ and rosetta/ (only for the rosetta evaluator)
    mounts=[],                   # docker: further mounts, as docker's -v takes them ("HOST:PLACE[:ro]"); HOST is a full path on the node, or ~/...
    pass_env=[],                 # docker: variables passed by name (-e NAME): the value is taken from the node's environment
    docker_args=[],              # docker: further options of `docker run`
)
LIMIT = dict(name=None, provider=None, model=None, agent=None, max_sessions=None, start_gap=None, endpoints=[])
_PATHS = ("runs", "checkout", "env_file", "pdb_views", "adc", "codex_login", "pyrosetta")


def _fill(text, words):
    """`{name}` and the node's own `vars` in a line or a path; other braces ({src}, {dst}) stay as they are."""
    return re.sub(r"\{(" + ENV_NAME + r")\}", lambda m: str(words[m.group(1)]) if m.group(1) in words else m.group(0), str(text))


def _node(table, defaults, where):
    """One [[nodes]] table over [defaults] -> a node, checked. Tables (env, vars, references) are joined key by key and
    lists (mounts, pass_env, docker_args) one after the other, so a node adds to the defaults instead of replacing them."""
    for src, what in ((defaults, "[defaults]"), (table, where)):
        unknown = sorted(k for k in src if k not in NODE)
        if unknown:
            raise SystemExit(f"{what}: unknown key(s) {', '.join(unknown)} (a node has: {', '.join(sorted(NODE))})")
    n = copy.deepcopy(NODE)
    for src in (defaults, table):
        for k, v in src.items():
            if isinstance(NODE[k], dict) and isinstance(v, dict):
                n[k] = dict(n[k], **v)
            elif isinstance(NODE[k], list) and isinstance(v, list):
                n[k] = n[k] + list(v)
            else:
                n[k] = copy.deepcopy(v)
    name = n["name"]
    if not isinstance(name, str) or not re.fullmatch(NAME, name):
        raise SystemExit(f"{where}: a node needs a `name` of letters, digits, '_', '.', '-' (got {name!r})")
    where = f"{where} ({name})"
    words = dict({k: v for k, v in n["vars"].items()}, name=name)
    for k in ("run", "fetch", "image") + _PATHS:
        if isinstance(n[k], str):
            n[k] = _fill(n[k], words)
    if isinstance(n["seqdb"], str):
        n["seqdb"] = _fill(n["seqdb"], words)
    elif isinstance(n["seqdb"], dict):
        n["seqdb"] = {k: _fill(v, words) for k, v in n["seqdb"].items()}
    elif n["seqdb"] is not None:
        raise SystemExit(f"{where}: `seqdb` is a directory, or a table {{name of the database: directory}}")
    n["references"] = {k: _fill(v, words) for k, v in n["references"].items()}
    n["mounts"] = [_fill(m, words) for m in n["mounts"]]
    if n["mode"] not in MODES:
        raise SystemExit(f"{where}: `mode` must be \"docker\" (the worker runs in the image) or \"native\" (from a checkout), not {n['mode']!r}")
    if not n["run"] or not isinstance(n["run"], str):
        raise SystemExit(f"{where}: `run` is missing: how a shell command is run on the node, e.g. \"ssh {name}\", or \"local\" for this machine")
    if n["run"] != "local":
        try:
            shlex.split(n["run"])
            shlex.split(n["fetch"] or "")
        except ValueError as ex:
            raise SystemExit(f"{where}: `run` or `fetch` is not a command line ({ex})")
        if not n["fetch"] or "{src}" not in n["fetch"] or "{dst}" not in n["fetch"]:
            raise SystemExit(f"{where}: `fetch` is missing or has no {{src}} and {{dst}}: how a file of the node is copied home, e.g. \"scp {name}:{{src}} {{dst}}\"")
    for k in _PATHS:
        if n[k] is not None and not (isinstance(n[k], str) and (n[k].startswith("/") or n[k].startswith("~/"))):
            raise SystemExit(f"{where}: `{k}` must be a full path on the node, or begin with ~/ (got {n[k]!r})")
    # The data too: Docker takes a word that is no full path for the name of a volume of its own, makes it, and the worker
    # finds an empty directory. And a session's container is a container of the NODE's Docker: it can be given only what
    # is a directory of the node (docs/scaling.md).
    data = [("seqdb", n["seqdb"])] if isinstance(n["seqdb"], str) else [(f"seqdb.{k}", v) for k, v in (n["seqdb"] or {}).items()]
    data += [(f"references.{k}", v) for k, v in n["references"].items()]
    for k, v in data:
        if not (isinstance(v, str) and (v.startswith("/") or v.startswith("~/"))):
            raise SystemExit(f"{where}: `{k}` must be a full path on the node, or begin with ~/ (got {v!r})")
    if n["docker_socket"] is True:
        n["docker_socket"] = NODE["docker_socket"]
    if n["docker_socket"] is not False and not (isinstance(n["docker_socket"], str) and n["docker_socket"].startswith("/")):
        raise SystemExit(f"{where}: `docker_socket` is the full path of the Docker socket on the node (default: {NODE['docker_socket']}), or false: the node then takes "
                         f"no run with container isolation (got {n['docker_socket']!r})")
    if not n["runs"]:
        raise SystemExit(f"{where}: `runs` is missing: the directory on the node where runs are written")
    if n["mode"] == "native" and not n["checkout"]:
        raise SystemExit(f"{where}: a native node needs `checkout`: the directory of the benchmark there (it holds ./dfb)")
    if n["mode"] == "docker" and not n["image"]:
        raise SystemExit(f"{where}: a docker node needs `image`: the benchmark's image as the node knows it")
    for k in list(n["env"]) + list(n["pass_env"]):
        if not re.fullmatch(ENV_NAME, str(k)):
            raise SystemExit(f"{where}: {k!r} is not the name of an environment variable")
    n["env"] = {k: str(v) for k, v in n["env"].items()}
    for m in n["mounts"]:
        if ":" not in m:
            raise SystemExit(f"{where}: the mount {m!r} must be HOST:PLACE or HOST:PLACE:ro")
        host = m.split(":", 1)[0]
        if not (host.startswith("/") or host.startswith("~/")):          # (as for the data above: a word that is no path is the name of a Docker volume)
            raise SystemExit(f"{where}: the mount {m!r} must begin with a full path on the node, or with ~/ (got {host!r}): Docker takes any other word for a volume "
                             "of its own, which has no path on the node, and no session's container could be given what lies in it")
    try:
        n["sessions"] = None if n["sessions"] is None else int(n["sessions"])
        n["min_free_gb"], n["pack_threads"] = float(n["min_free_gb"]), max(1, int(n["pack_threads"]))
        n["timeout"] = None if n["timeout"] is None else float(n["timeout"])
    except (TypeError, ValueError):
        raise SystemExit(f"{where}: `sessions`, `min_free_gb`, `pack_threads` and `timeout` are numbers")
    if n["sessions"] is not None and n["sessions"] < 1:
        raise SystemExit(f"{where}: `sessions` must be 1 or more (to give a node no further run: ready = false)")
    return n


def _limit(table, k):
    where = f"[[limits]] number {k}"
    unknown = sorted(x for x in table if x not in LIMIT)
    if unknown:
        raise SystemExit(f"{where}: unknown key(s) {', '.join(unknown)} (a limit has: {', '.join(sorted(LIMIT))})")
    lim = dict(copy.deepcopy(LIMIT), **copy.deepcopy(table))
    if not isinstance(lim["max_sessions"], int) or isinstance(lim["max_sessions"], bool) or lim["max_sessions"] < 1:
        raise SystemExit(f"{where}: `max_sessions` is missing or not a whole number above 0: the sessions that may be under way at a time")
    if lim["start_gap"] is not None:
        lim["start_gap"] = float(lim["start_gap"])
    if ":" in str(lim["provider"] or ""):                                # (runs are counted under their provider's name alone: such a limit would count none)
        raise SystemExit(f"{where}: `provider` names a provider without an interface (got {lim['provider']!r}): a limit holds for a provider whatever interface a run uses")
    eps = lim["endpoints"]
    if not isinstance(eps, list) or not all(isinstance(e, dict) and e and all(re.fullmatch(ENV_NAME, str(x)) for x in e) for e in eps):
        raise SystemExit(f"{where}: `endpoints` is a list of tables of environment variables, e.g. [{{GOOGLE_CLOUD_LOCATION = \"us\"}}, {{GOOGLE_CLOUD_LOCATION = \"eu\"}}]")
    lim["endpoints"] = [{str(a): str(b) for a, b in e.items()} for e in eps]
    lim["name"] = lim["name"] or " ".join(f"{key}={lim[key]}" for key in ("provider", "model", "agent") if lim[key]) or "all runs"
    return lim


def parse(doc, path="the nodes file"):
    """The content of a nodes file -> the checked settings. A mistake ends with what is wrong and where."""
    stray = sorted(k for k in doc if k not in ("fleet", "defaults", "nodes", "limits", "about"))
    if stray:
        raise SystemExit(f"{path}: unknown table(s) {', '.join(stray)} (a nodes file has [fleet], [defaults], [[nodes]] and [[limits]])")
    fleet = dict(FLEET)
    for k, v in (doc.get("fleet") or {}).items():
        if k not in FLEET:
            raise SystemExit(f"{path}: [fleet] has no setting `{k}` (it has: {', '.join(sorted(FLEET))})")
        try:
            fleet[k] = v if k in ("collect", "split") else type(FLEET[k])(v)
        except (TypeError, ValueError):
            raise SystemExit(f"{path}: [fleet] {k} must be a number")
    if fleet["collect"] not in ("light", "full"):
        raise SystemExit(f"{path}: [fleet] collect is \"light\" (everything but the sessions' working directories) or \"full\"")
    if not (isinstance(fleet["split"], bool) or (isinstance(fleet["split"], list) and all(isinstance(x, str) for x in fleet["split"]))):
        raise SystemExit(f"{path}: [fleet] split is true, false or a list of patterns of run names")
    nodes = [_node(t, doc.get("defaults") or {}, f"{path}: [[nodes]] number {k}") for k, t in enumerate(doc.get("nodes") or [], 1)]
    if not nodes:
        raise SystemExit(f"{path}: no [[nodes]] table")
    names = [n["name"] for n in nodes]
    twice = sorted({x for x in names if names.count(x) > 1})
    if twice:
        raise SystemExit(f"{path}: more than one node is named {', '.join(twice)}")
    for n in nodes:
        n["timeout"] = n["timeout"] or fleet["timeout"]
    limits = [_limit(t, k) for k, t in enumerate(doc.get("limits") or [], 1)]
    names = [x["name"] for x in limits]
    twice = sorted({x for x in names if names.count(x) > 1})
    if twice:
        raise SystemExit(f"{path}: more than one limit is named {', '.join(twice)} (give them a `name` each)")
    return dict(path=path, fleet=fleet, nodes=nodes, limits=limits)


def load(path):
    import tomllib
    try:
        with open(path, "rb") as f:
            doc = tomllib.load(f)
    except OSError as ex:
        raise SystemExit(f"cannot read the nodes file {path}: {ex.strerror} (configs/nodes.example.toml is a pattern)")
    except tomllib.TOMLDecodeError as ex:
        raise SystemExit(f"{path} is not valid TOML: {ex}")
    return parse(doc, os.path.abspath(path))


def find(cfg, name):
    """The node of that name, or None (a node may leave the file while a run of it is still in the state)."""
    return next((n for n in cfg["nodes"] if n["name"] == name), None)
