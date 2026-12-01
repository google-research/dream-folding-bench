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
"""The fleet, on one machine: "nodes" that are directories, no network, no model.

    python -m pytest tests/test_fleet.py        or        python tests/test_fleet.py [WORD ...]

Three nodes are three runs directories of this machine, each with session cores of its own (its own range of the machine's
session cores and its own DFB_LOCKS: they stand for three machines, the first with two cores, the others with one),
reached through the transport "local" or through a small script that stands in for ssh and scp. The
workers are real: `./dfb run` of this checkout, started by the scheduler as it would start them on another machine. The
agents need no model: `baseline-extended` on a few short targets of CASP16 (skipped where the reference structures are
not installed), and the made-up agent programs of tests/support.py on its made-up dataset where a test needs sessions
that take time or note when they ran.

What is checked: the nodes file and the three answers of a transport; the placing rules with made-up nodes and runs
(room, limits counted in sessions, endpoints, start gaps, splitting); a job file completed over the nodes; a run split
into parts and merged, equal to the same run made on one node; a scheduler killed in the middle and started again, and a
scheduler whose state is lost, without a session run twice; a node that does not answer; a worker killed in the middle,
continued; a worker that dies every time, failed and put back; limits, by the times the sessions themselves noted;
collection that refuses a cut archive and a run with a unit missing; two schedulers on one state; a round that ends with
an error; a start whose answer is lost, and what the record of starts says of it; runs ended and put back; a node that
runs its workers through `docker` (a stand-in program: no Docker here); one round at a time, a fuller copy fetched
later, a node that writes into the home directory; the export for other schedulers. And what bringing runs home once
left undone: a scheduler killed when a run was in its place at home and its node had not been told, also where the
next scheduler is to bring the fuller copy; a fuller copy asked for while the lighter one was on its way; `--full`,
which is kept in the state; what a merge that was cut left beside the runs; the whole of a split run, which is linked
to what its parts bring home later.
"""
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import support as T  # noqa: E402

from dfbench import datasets, jobs  # noqa: E402
from dfbench.fleet import cli as fleet_cli, collect, export, nodes, place, remote, scheduler  # noqa: E402
from dfbench.fleet.state import State  # noqa: E402

SHORT = ["T1226", "T1284", "T1245s2", "T1231", "T1207", "T1271s8"]      # short chains of CASP16; the last has two evaluation units


# ------------------------------------------------------------------------------------------------ what the tests share
SIZE = dict(n1=2, n2=1, n3=1, d1=2, d2=1, here=2)                         # the session cores of the made-up nodes (n1, d1 and `here` are the same two)


def needs_node():
    """What this machine needs to be a node of these tests: a session, the scorer, the tools a native worker is started
    with, and four session cores: every made-up node has cores of its own, as another machine has."""
    T.needs_sandbox()
    if len(T.C.SESSION_CORES) < 4:
        T.skip(f"the tests of the fleet give their made-up nodes session cores of their own, four in all; this machine has {len(T.C.SESSION_CORES)} (SESSION_CORES)")
    if not os.path.isfile(os.path.join(T.C.PACKAGE, "scoring", "bin", "TMscore")):
        T.skip("the scorer is not built (dfbench/scoring/build.sh)")
    lack = [x for x in ("bash", "flock", "setsid", "nohup", "tar", "sha256sum") if not shutil.which(x)]
    if lack:
        T.skip(f"a node needs {', '.join(lack)}")


def needs_casp16():
    needs_node()
    if datasets.missing_references("casp16"):
        T.skip("the reference structures of CASP16 are not installed (datasets/casp16/README.md)")


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
    return path


def nodes_file(d, n=3, fleet="", node="", more="", names=None):
    """A nodes file with n native nodes of this machine: n1 ... in `d`, each with its own runs directory and session cores (SIZE)."""
    text = f"[fleet]\nround = 0.5\ntimeout = 30\ngrace = 1.5\n{fleet}\n\n[defaults]\nrun = \"local\"\nmode = \"native\"\ncheckout = \"{T.REPO}\"\nmin_free_gb = 0.01\n{node}\n"
    for name in names or [f"n{k}" for k in range(1, n + 1)]:
        text += f"\n[[nodes]]\nname = \"{name}\"\nruns = \"{d}/{name}/runs\"\n{own_cores(d, name)}\n"
    return write(os.path.join(d, "nodes.toml"), text + more)


def cores_of(d, name):
    """The environment that gives a made-up node session cores of its own, as another machine has: its own range of this
    machine's session cores (the first two for n1, d1 and `here`; then one each), and its own place for the locks on them."""
    first = T.C.physical_cores().index(T.C.SESSION_CORES[0]) + dict(n2=2, d2=2, n3=3).get(name, 0)
    return dict(SESSION_CORES=str(SIZE[name]), SESSION_CORES_FROM=str(first), DFB_LOCKS=f"{d}/{name}/locks")


def own_cores(d, name):
    """The same as a line of the node's table in a nodes file."""
    return "env = {" + ", ".join(f'{k} = "{v}"' for k, v in cores_of(d, name).items()) + "}"


def casp16_jobs(d, tables):
    return write(os.path.join(d, "jobs.toml"), "[defaults]\nagent = \"baseline-extended\"\nmodel = \"none\"\ndataset = \"casp16\"\nsetting = \"closed-book\"\n"
                 "evaluator = \"none\"\nminutes = 1\nstart_gap = 0\n\n" + tables)


def madeup_jobs(d, what, tables, name=None):
    """A job file on the made-up dataset with a made-up agent program (support.py: "model", "slow:SECONDS", "cores:SECONDS")."""
    ds, ag = T.dataset(d), T.agent(d, what, name)
    return write(os.path.join(d, "jobs.toml"), f"[defaults]\nagent = \"{ag}\"\nmodel = \"none\"\ndataset = \"{ds}\"\nsetting = \"closed-book\"\nevaluator = \"none\"\n"
                 "minutes = 1\nstart_gap = 0\n\n" + tables)


def fleet(d, *args, wait=True, timeout=300, log="scheduler.log"):
    """`dfb fleet ARGS`, home in `d`/home. wait=False: the started process (its output goes to `d`/`log`)."""
    env = dict(os.environ, PYTHONPATH=T.REPO, PYTHONDONTWRITEBYTECODE="1")
    cmd = [sys.executable, "-m", "dfbench", "fleet", *map(str, args)]
    if args[0] in ("run", "status", "collect", "stop", "requeue"):
        cmd += ["-o", os.path.join(d, "home")]
    if wait:
        return subprocess.run(cmd, cwd=d, env=env, capture_output=True, text=True, timeout=timeout)
    return subprocess.Popen(cmd, cwd=d, env=env, stdout=open(os.path.join(d, log), "a"), stderr=subprocess.STDOUT, start_new_session=True)


def state(d):
    try:
        return T.read_json(os.path.join(d, "home", ".fleet", "state.json"))
    except (OSError, ValueError):
        return {}


def events(d):
    return T.read_jsonl(os.path.join(d, "home", ".fleet", "events.jsonl"))


def until(what, seconds=120, every=0.1, why="the wait"):
    end = time.time() + seconds
    while time.time() < end:
        got = what()
        if got:
            return got
        time.sleep(every)
    raise AssertionError(f"{why} took longer than {seconds} s")


def ended(p, seconds=180):
    try:
        return p.wait(timeout=seconds)
    except subprocess.TimeoutExpired:
        p.kill()
        raise AssertionError(f"the scheduler did not end within {seconds} s")


def processes_of(d):
    """The processes that belong to a test's directory: by a word of their command line, or the HOME of a session."""
    out = []
    for x in os.listdir("/proc"):
        if x.isdigit() and int(x) != os.getpid():
            try:
                with open(f"/proc/{x}/cmdline", "rb") as f:
                    words = f.read().decode(errors="replace")
                with open(f"/proc/{x}/environ", "rb") as f:
                    env = f.read().decode(errors="replace")
            except OSError:
                continue
            if d + "/" in words or f"\0HOME={d}/" in "\0" + env:
                out.append(int(x))
    return out


def clean(d):
    """End whatever a test left running (a test that failed in the middle, too)."""
    for _ in range(3):
        for pid in processes_of(d):
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
        time.sleep(0.1)


def attempts(d):
    """Session directories that were put aside because their session was started again: anywhere under a test's directory."""
    out = []
    for dp, dn, fn in os.walk(d):
        out += [os.path.join(dp, x) for x in dn + fn if ".attempt" in x]
        dn[:] = [x for x in dn if not x.startswith("t") or not x[1:4].isdigit()]       # not into the sessions themselves
    return out


def sessions_made(runs_dir, name):
    """The sessions a run has made in a runs directory: [tNNN]."""
    try:
        return sorted(x for x in os.listdir(os.path.join(runs_dir, name, "sessions")) if x[0] == "t" and x[1:].isdigit())
    except OSError:
        return []


def stable(rows):
    """The lines of a units.jsonl without what differs between two makings of the same run (the time a session took, how
    many snapshots the watcher happened to take), in the order of the units."""
    drop = ("minutes", "versions", "best_version_gdt_ts")
    return sorted(({k: v for k, v in r.items() if k not in drop} for r in rows), key=lambda r: r["unit"])


def stand_ins(d):
    """Scripts that stand in for ssh and scp: `via NODE COMMAND` gives the command (ONE argument) to a shell of this
    machine, `copy NODE SRC DST` copies a file; a node whose file NODE.down exists does not answer. `cut`: a copy that
    loses the end of the file. `hang`: a transport that never answers."""
    b = os.path.join(d, "bin")
    for name, body in (("via", '[ $# -eq 2 ] || { echo "via: the command must be ONE argument, got $(($# - 1))" >&2; exit 254; }\n'
                               '[ -e "$(dirname "$0")/$1.down" ] && { echo "via: $1 is not reachable" >&2; exit 255; }\nexec bash -c "$2"\n'),
                       ("copy", '[ -e "$(dirname "$0")/$1.down" ] && { echo "copy: $1 is not reachable" >&2; exit 255; }\nexec cp "$2" "$3"\n'),
                       ("cut", 'head -c 3000 "$2" > "$3"\n'),
                       ("hang", "exec sleep 600\n")):
        write(os.path.join(b, name), "#!/bin/bash\n" + body)
        os.chmod(os.path.join(b, name), 0o755)
    return b


# ------------------------------------------------------------------------------------------------ the nodes file, the transport
def test_nodes_file_is_read_and_checked():
    doc = dict(fleet=dict(round=5, split=["big_*"]),
               defaults=dict(mode="docker", image="bench:1", run="ssh {name}", fetch="scp {name}:{src} {dst}", runs="~/dfb/runs", env=dict(A="1"), mounts=["/x:/y:ro"],
                             references=dict(casp16="/refs/casp16")),
               nodes=[dict(name="n01"), dict(name="n02", env=dict(B="2"), mounts=["/z:/w"], vars=dict(zone="z9"), run="cloud ssh {name} --zone {zone} --command", sessions=24),
                      dict(name="here", run="local", mode="native", checkout="/opt/bench", runs="/data/runs")],
               limits=[dict(provider="vertex", model="claude-*", max_sessions=106, start_gap=6), dict(agent="gemini-cli", max_sessions=48, endpoints=[dict(LOC="us"), dict(LOC="eu")])])
    cfg = nodes.parse(doc)
    n1, n2, here = cfg["nodes"]
    assert cfg["fleet"]["round"] == 5.0 and cfg["fleet"]["timeout"] == 60.0 and cfg["fleet"]["collect"] == "light" and cfg["fleet"]["split"] == ["big_*"]
    assert n1["run"] == "ssh n01" and n1["fetch"] == "scp n01:{src} {dst}" and n1["timeout"] == 60.0 and n1["remove_after_collect"] is False
    assert n2["run"] == "cloud ssh n02 --zone z9 --command" and n2["env"] == {"A": "1", "B": "2"} and n2["mounts"] == ["/x:/y:ro", "/z:/w"] and n2["sessions"] == 24
    assert here["mode"] == "native" and here["run"] == "local" and here["references"] == {"casp16": "/refs/casp16"}
    assert [x["name"] for x in cfg["limits"]] == ["provider=vertex model=claude-*", "agent=gemini-cli"] and cfg["limits"][1]["endpoints"] == [{"LOC": "us"}, {"LOC": "eu"}]
    assert nodes.find(cfg, "n02") is n2 and nodes.find(cfg, "gone") is None

    def refused(change, word):
        bad = json.loads(json.dumps(doc))
        change(bad)
        try:
            nodes.parse(bad)
        except SystemExit as ex:
            assert word in str(ex), f"{word!r} is not in: {ex}"
            return
        raise AssertionError(f"a nodes file with a mistake ({word}) was taken")

    refused(lambda b: b["nodes"][0].update(colour="red"), "unknown key(s) colour")
    refused(lambda b: b["nodes"][0].update(name="n02"), "more than one node is named n02")
    refused(lambda b: b["defaults"].update(fetch="scp {name}:{src} ."), "{dst}")
    refused(lambda b: b["defaults"].pop("run"), "`run` is missing")
    refused(lambda b: b["defaults"].update(mode="vm"), "`mode` must be")
    refused(lambda b: b["defaults"].update(runs="runs"), "full path")
    refused(lambda b: b["nodes"][1].update(mounts=["dataset-volume:/data/extra:ro"]), "must begin with a full path on the node")     # (Docker would take the word for a volume of its own)
    refused(lambda b: b["nodes"][1].update(mounts=["relative/dir:/data/extra"]), "must begin with a full path on the node")
    assert nodes.parse(dict(doc, nodes=[dict(doc["nodes"][0], mounts=["~/extra:/data/extra:ro"])]))["nodes"][0]["mounts"] == ["/x:/y:ro", "~/extra:/data/extra:ro"]
    refused(lambda b: b["nodes"][2].pop("checkout"), "`checkout`")
    refused(lambda b: b["defaults"].pop("image"), "`image`")
    refused(lambda b: b["limits"][0].pop("max_sessions"), "`max_sessions`")
    refused(lambda b: b["limits"][0].update(provider="vertex:anthropic"), "without an interface")      # runs are counted under their provider alone: such a limit would count none
    refused(lambda b: b["limits"].append(dict(agent="gemini-cli", max_sessions=1)), "more than one limit is named")
    refused(lambda b: b["fleet"].update(rounds=3), "no setting `rounds`")
    refused(lambda b: b.update(node=[]), "unknown table(s) node")
    refused(lambda b: b.pop("nodes"), "no [[nodes]] table")
    example = nodes.load(os.path.join(T.REPO, "configs", "nodes.example.toml"))        # the pattern in the repository is a nodes file
    assert len(example["nodes"]) >= 2 and example["limits"] and {n["mode"] for n in example["nodes"]} == {"docker", "native"}


def test_a_transport_has_three_answers():
    d = T.scratch("fleet_transport")
    b = stand_ins(d)
    local = dict(run="local", timeout=20)
    a = remote.ask(local, "echo one; echo two")
    assert a.ok is True and a.code == 0 and a.out == "one\ntwo\n", a
    a = remote.ask(local, "echo before; exit 7")
    assert a.ok is False and a.code == 7 and a.out.strip() == "before", a                # it ran and said no
    ssh = dict(run=f"{b}/via n1", fetch=f"{b}/copy n1 {{src}} {{dst}}", timeout=20)
    a = remote.ask(ssh, "printf '%s' \"it's $((6 * 7)) and a 'quoted' word\"")
    assert a.ok is True and a.out == "it's 42 and a 'quoted' word", a                  # the script arrives as ONE argument, whatever is in it
    write(os.path.join(b, "n1.down"), "")
    a = remote.ask(ssh, "echo never")
    assert a.ok is None and "not reachable" in a.err and "no answer" in remote.why(a), a   # NO ANSWER is not "no"
    os.remove(os.path.join(b, "n1.down"))
    t0 = time.time()
    a = remote.ask(dict(run=f"{b}/hang", timeout=1), "echo never")
    assert a.ok is None and "no answer within" in a.err and time.time() - t0 < 15, (a, time.time() - t0)
    a = remote.ask(dict(run="local", timeout=1), "sleep 30; echo late")
    assert a.ok is False and a.code == 124 and time.time() - t0 < 30, a                  # the node itself says: too long
    a = remote.ask(dict(run=os.path.join(d, "no-such-program"), timeout=5), "true")
    assert a.ok is None and "cannot start" in a.err, a
    src, dst = write(os.path.join(d, "file"), "content\n"), os.path.join(d, "copied")
    assert remote.fetch(ssh, src, dst, 20) == (True, "") and open(dst).read() == "content\n"
    ok, why = remote.fetch(ssh, os.path.join(d, "absent"), os.path.join(d, "copied2"), 20)
    assert ok is False and "absent" in why, (ok, why)
    assert remote.fetch(dict(run=f"{b}/hang", fetch=f"{b}/hang {{src}} {{dst}}", timeout=1), src, os.path.join(d, "copied3"), 1)[0] is None
    assert remote.fetch(local, src, os.path.join(d, "copied4"), 5) == (True, "") and remote.fetch(local, os.path.join(d, "absent"), os.path.join(d, "c5"), 5)[0] is False


def test_the_lines_a_node_is_given():
    """The command lines for a native and for a docker node (text only: no node is asked)."""
    spec = jobs.make(agent="claude-code", model="vertex/claude-fable-5-2", name="r1", n_concurrent=24, start_gap=30, env={"GOOGLE_CLOUD_LOCATION": "us"})
    cfg = nodes.parse(dict(nodes=[
        dict(name="nat", run="ssh nat", fetch="scp nat:{src} {dst}", mode="native", checkout="~/dream folding", runs="~/dfb/runs", env=dict(SESSION_CORES="24"), env_file="~/keys.env"),
        dict(name="doc", run="ssh doc", fetch="scp doc:{src} {dst}", mode="docker", image="bench:1.0", docker="sudo -n docker", runs="/scratch/runs", pdb_views="/data/pdb_views",
             seqdb=dict(bfd="/disk2/bfd"), references=dict(casp16="~/refs/casp16"), adc="~/creds/adc.json", codex_login="~/.codex/auth.json", pyrosetta="/opt/pyrosetta",
             mounts=["/a b:/c:ro"], env=dict(GOOGLE_CLOUD_PROJECT="my-project"), pass_env=["OPENROUTER_API_KEY"], sudo="sudo -n", remove_after_collect=True)]))
    nat, doc = cfg["nodes"]
    script, line = remote.worker(nat, spec, {"GOOGLE_CLOUD_LOCATION": "us"})
    assert line.startswith("cd \"$HOME\"/'dream folding' && RUNS=\"$HOME\"/dfb/runs SESSION_CORES=24 ") and "./dfb run --name r1 --agent claude-code --model vertex/claude-fable-5-2" in line
    assert "--n-concurrent 24" in line and "--start-gap 30" in line and line.endswith("-o \"$HOME\"/dfb/runs") and "GOOGLE_CLOUD_LOCATION=us" in line
    assert f"exit {remote.ALREADY}" in script and "nohup setsid bash -c" in script and "exec -a dfb:r1 flock" in script and ". \"$HOME\"/keys.env" in script and "flock -n" in script and "< /dev/null &" in script
    assert "node-stop" not in script and "node-stop r1" in remote.worker(nat, spec, {}, again=True)[0]
    named = jobs.make(agent="mini", model="vertex:openai-chat/gemini-4-neon", name="r2")           # a run that names the interface it uses: its worker is told the same
    assert all(" --model vertex:openai-chat/gemini-4-neon " in remote.worker(node, named, {})[1] for node in (nat, doc)), remote.worker(nat, named, {})[1]
    assert " --model vertex:openai-chat/gemini-4-neon " in export.lines([named])[0]["line"]
    script, line = remote.worker(doc, spec, {"GOOGLE_CLOUD_LOCATION": "us"})
    # (behind sudo, which clears the environment, a variable that is passed by name is kept by name: the container would get nothing otherwise)
    assert line.startswith("sudo --preserve-env=OPENROUTER_API_KEY -n docker run -d --name r1 --network host --user \"$(id -u):$(id -g)\" -v /scratch/runs:/runs ")
    assert "sudo -n docker ps --format" in script and "sudo -n docker rm r1" in script and "preserve-env" not in script.replace(line, "")       # only where a container is started
    plain = nodes.parse(dict(nodes=[dict(name="doc2", run="ssh d", fetch="scp d:{src} {dst}", mode="docker", image="bench:1.0", docker="sudo -n docker", runs="/scratch/runs"),
                                    dict(name="doc3", run="ssh d", fetch="scp d:{src} {dst}", mode="docker", image="bench:1.0", runs="/scratch/runs", pass_env=["A_KEY", "B_KEY"]),
                                    dict(name="doc4", run="ssh d", fetch="scp d:{src} {dst}", mode="docker", image="bench:1.0", docker="/usr/bin/sudo -n -u dock docker",
                                         runs="/scratch/runs", pass_env=["A_KEY", "B_KEY"])]))["nodes"]
    assert remote.worker(plain[0], spec, {})[1].startswith("sudo -n docker run -d ") and remote.worker(plain[1], spec, {})[1].startswith("docker run -d ")      # nothing to keep; no sudo
    assert remote.worker(plain[2], spec, {})[1].startswith("/usr/bin/sudo --preserve-env=A_KEY,B_KEY -n -u dock docker run -d ")                                # an option of sudo's own
    assert "--preserve-env=A_KEY,B_KEY -n -u dock docker run --rm " in remote.status(plain[2], ["r1"]) and "sudo -n -u dock docker ps " in remote.status(plain[2], ["r1"])
    for word in ("-v /data/pdb_views:/data/pdb_views:ro", "-v /disk2/bfd:/data/seqdb/bfd:ro", f"-v \"$HOME\"/refs/casp16:{remote.REPO}/datasets/casp16/references:ro",
                 "-v \"$HOME\"/creds/adc.json:/creds/adc.json:ro", "-e GOOGLE_APPLICATION_CREDENTIALS=/creds/adc.json", "-v \"$HOME\"/.codex:/creds/codex:ro",
                 "-e CODEX_AUTH_FILE=/creds/codex/auth.json", "-v /opt/pyrosetta:/opt/dfb/evaluators/pyrosetta:ro", "-v '/a b':/c:ro", "-e GOOGLE_CLOUD_PROJECT=my-project",
                 "-e OPENROUTER_API_KEY ", " bench:1.0 run --name r1 --agent claude-code ", "GOOGLE_CLOUD_LOCATION=us"):
        assert word in line, f"{word!r} is not in: {line}"
    assert line.endswith("-o /runs") and "my-project" in line and f"exit {remote.ALREADY}" in script and "docker rm r1" in script and "'{{.Names}}'" in script
    assert script.startswith("mkdir -p /scratch/runs ||") and "docker logs r1 2>&1 | sudo -n tee -a /scratch/runs/r1/.fleet.log" in script
    st = remote.status(doc, ["r1", "r2"], can=[["casp16", "open-book", "claude-code", ["geometry"]]])
    assert "docker ps --format" in st and "run --rm --user" in st and "--network" not in st and st.rstrip().endswith("-o /runs r1 r2") and "node-status --json --node --can" in st
    assert "node-status --json --node --all" in remote.status(nat, [], everything=True) and "./dfb node-stop r1" in remote.stop(nat, "r1") and "docker kill r1" in remote.stop(doc, "r1")
    light, full = remote.pack(doc, "r1"), remote.pack(doc, "r1", full=True)
    assert "summary.json" in light and "sudo -n tar --null --no-recursion -T - -cf -" in light and "pigz" in light and "sha256sum" in light
    # what the worker printed: the earlier containers' words (read through sudo where this account may not read them), then the
    # last container's, into worker.log; and a marked line where that file cannot be written
    assert "{ cat r1/.fleet.log 2>/dev/null || sudo -n cat r1/.fleet.log 2>/dev/null; sudo -n docker logs r1 2>&1; } | sudo -n tee r1/worker.log >/dev/null || echo __dfb_nolog=1" in light
    own = remote.pack(dict(doc, sudo=""), "r1")                                         # one account: read and written plainly
    assert "{ cat r1/.fleet.log 2>/dev/null; sudo -n docker logs r1 2>&1; } | tee r1/worker.log >/dev/null || echo __dfb_nolog=1" in own and "sudo -n cat" not in own
    assert "worker.log" not in remote.pack(nat, "r1")                                   # (a native worker writes its log itself)
    for text in (light, full, remote.pack(nat, "r1")):                                  # no part of an archive is left by a packer that fails or is cut short
        assert "part=.outbox/r1." in text and "trap 'rm -f \"$part\"' EXIT" in text and text.index("trap ") < text.index("tar --null")
        # (the signal of a time limit removes the part itself, and the pipeline is waited for in a way a signal ends at once: tests/test_fleet_recovery.py shows why)
        assert "trap 'trap \"\" TERM HUP INT; rm -f \"$part\"; exit 143' TERM HUP INT" in text and f"> \"$part\"; }} & wait $! || exit {remote.NO_ARCHIVE}" in text, text
    assert "model.pdb" in light and "r1/sessions/*.private*/tmp" in light and "model.pdb" not in full and ".outbox/r1.full.tgz" in full
    assert "sudo -n rm -rf -- r1" in remote.remove(doc, "r1") and "rm -rf" not in remote.remove(doc, "r1", archives_only=True)
    facts = remote.read_status(doc, remote.Answer(True, 0, "__dfb_up= r1 other\n__dfb_all= r1 r2 other\n__dfb_image=sha256:abc\nnoise\n"
                                                           + json.dumps(dict(node=dict(cores=62), runs=dict(r1=dict(exists=True, alive=None), r2=dict(exists=True, alive=None)))), ""))
    assert facts["runs"]["r1"]["alive"] is True and facts["runs"]["r2"]["alive"] is False and facts["runs"]["r2"]["container"] and facts["node"]["image_id"] == "sha256:abc"
    assert facts["runs"]["other"]["alive"] is True                                    # a container that is up and has written nothing yet
    assert remote.read_status(doc, remote.Answer(True, 0, "no json here", "")) is None and remote.read_status(doc, remote.Answer(None, None, "", "timeout")) is None
    # `dfb fleet check` also asks which programs the node's own shell lacks for packing a run (on a docker node they are not the image's)
    for node in (nat, doc):
        asked = remote.status(node, [], check=True)
        assert "__dfb_shell_lacks=" in asked and all(f" {p}" in asked for p in ("tar", "find", "sha256sum", "tee", "gzip")) and "__dfb_shell_lacks" not in remote.status(node, ["r1"])
    assert " flock setsid nohup " in remote.status(nat, [], check=True) and "flock" not in remote.status(doc, [], check=True)       # what only a worker outside a container needs
    said = json.dumps(dict(node=dict(cores=62), runs={}))
    assert remote.read_status(nat, remote.Answer(True, 0, f"__dfb_shell_lacks= tar GNU-find\n{said}", ""))["node"]["shell_lacks"] == ["tar", "GNU-find"]
    assert remote.read_status(nat, remote.Answer(True, 0, f"__dfb_shell_lacks=\n{said}", ""))["node"]["shell_lacks"] == [] and "shell_lacks" not in remote.read_status(nat, remote.Answer(True, 0, said, ""))["node"]


# ------------------------------------------------------------------------------------------------ the placing rules, alone
class _All(dict):
    """A made-up node that has what every kind of run needs."""
    def get(self, key, default=None):
        return []


def _node(name, capacity, free=None, **more):
    return dict(dict(name=name, capacity=capacity, free=capacity if free is None else free, free_gb=100.0, min_free_gb=10.0, can=_All()), **more)


def _part(name, targets=4, **spec):
    return dict(name=name, targets=targets, avoid=[], prefer=None, spec=dict(dict(name=name, agent="claude-code", provider="vertex", model="claude-fable-5-2", dataset="casp16",
                setting="open-book", evaluators=["geometry", "physics"], n_concurrent=None, start_gap=None, env={}, shard=None), **spec))


KIND = place.kind_key(["casp16", "open-book", "claude-code", ["geometry", "physics"], "provider=vertex"])      # the kind of _part's run: what a node is asked about for it


def test_placing_room_on_the_nodes():
    big, small = _node("big", 62), _node("small", 8)
    d, w = place.place([_part("a", 53), _part("b", 53), _part("c", 3)], [big, small], [], [])
    got = {x["part"]: (x["node"], x["sessions"]) for x in d}
    assert got == {"a": ("big", 53), "b": ("small", 8), "c": ("big", 3)}, got           # one core per session; a small run fills the gap a large one leaves
    d, w = place.place([_part("a", 53, n_concurrent=24), _part("b", 53, n_concurrent=24), _part("c", 53, n_concurrent=24)], [big, small], [], [])
    assert [(x["part"], x["node"], x["sessions"]) for x in d] == [("a", "big", 24), ("b", "big", 24)] and "14 of 62 session cores free" in w["c"] and "small" in w["c"], (d, w)
    d, w = place.place([_part("a", 5)], [_node("x", 16, free=6), _node("y", 16, free=5), _node("z", 16, free=16)], [], [])
    assert d[0]["node"] == "y", d                                                     # the node it fills best, so that larger gaps stay for larger runs
    d, w = place.place([_part("a", 5)], [_node("x", 16, free=4)], [], [])
    assert not d and w["a"] == "x: 4 of 16 session cores free, the run takes 5 at a time", w
    d, w = place.place([_part("a", 5, n_concurrent=2)], [_node("x", 16, free=4, free_gb=3.0)], [], [])
    assert not d and "3 GB free where runs go, 10 asked for" in w["a"], w
    d, w = place.place([_part("a", 5)], [_node("x", 16, can={KIND: ["sequence database seqdb/bfd: /data/seqdb/bfd", "PDB views"]}), _node("y", 16, can={})], [], [])
    assert not d and "x lacks sequence database seqdb/bfd" in w["a"] and "(and 1 more)" in w["a"] and "y: not asked yet" in w["a"], w
    d, w = place.place([dict(_part("a", 5), avoid=["x"])], [_node("x", 16), _node("y", 16)], [], [])
    assert d[0]["node"] == "y", d
    d, w = place.place([dict(_part("a", 5), prefer="y")], [_node("x", 16, free=5), _node("y", 16)], [], [])
    assert d[0]["node"] == "y", d                                                     # where its files from an earlier start are
    # ... and it WAITS for that node: on another it would start from nothing, and fold again what it has scored
    d, w = place.place([dict(_part("a", 53), prefer="y")], [_node("x", 62), _node("y", 62, free=9)], [], [])
    assert not d and w["a"] == "it waits for y, which holds what an earlier start of it made: y: 9 of 62 session cores free, the run takes 53 at a time", (d, w)
    d, w = place.place([dict(_part("a", 5), prefer="y"), _part("b", 5)], [_node("x", 16)], [], [])
    assert [(x["part"], x["node"]) for x in d] == [("b", "x")] and w["a"].startswith("it waits for y, which holds what an earlier start of it made: y takes no run now") \
        and "`ready = false` for y" in w["a"], (d, w)                                 # the node gives no answer, or a start failed there: the way out is said
    d, w = place.place([dict(_part("a", 5), prefer="y", avoid=["y"])], [_node("x", 16), _node("y", 16)], [], [])
    assert d[0]["node"] == "x", d                                                     # its start failed there: it goes elsewhere
    d, w = place.place([dict(_part("a", 53), prefer="y", holds=False)], [_node("x", 62), _node("y", 62, free=9)], [], [])
    assert d[0]["node"] == "x", d                                                     # no session of it was made there: nothing to wait for
    d, w = place.place([dict(_part("a", 5), prefer="y", holds=False)], [_node("x", 16, free=5), _node("y", 16)], [], [])
    assert d[0]["node"] == "y", d                                                     # ... but it goes there first when there is room
    d, w = place.place([dict(_part("a", 5), prefer="y")], [_node("x", 16), _node("y", 16, can={KIND: ["reference structures of casp16"]})], [], [])
    assert d[0]["node"] == "x", d                                                     # the node lacks what the run needs: no use waiting for it
    assert place.kind(_part("a")["spec"])[4:] == ["provider=vertex"] and place.kind(_part("a", provider=None)["spec"])[4:] == [] and place.provider_of(json.loads(KIND)) == "vertex"
    assert place.kind(_part("a", provider="vertex:openai-chat", isolation="container")["spec"])[4:] == ["container", "provider=vertex:openai-chat"]
    d, w = place.place([_part("a", 5)], [], [], [])
    assert not d and w["a"] == "no node takes runs now"
    d, w = place.place([_part("a", 53, n_concurrent=24)], [small], [], [])
    assert not d and "small: 8 of 8 session cores free, the run takes 24 at a time" in w["a"], w                # a larger node may come free: it waits for one
    d, w = place.place([dict(_part("a", 53, n_concurrent=24), largest=8)], [small], [], [])
    assert d[0]["sessions"] == 8, d                                                                              # there is no larger node: it takes what the largest has


def test_placing_limits_are_counted_in_sessions():
    lim = dict(name="fable", provider="vertex", model="claude-fable-*", agent=None, max_sessions=106, start_gap=6, endpoints=[])
    other = dict(name="gemini", provider=None, model=None, agent="gemini-cli", max_sessions=48, start_gap=None, endpoints=[])
    ns = [_node(f"n{k}", 62) for k in range(4)]
    queue = [_part(f"r{k}", 53) for k in range(4)]
    d, w = place.place(queue, ns, [lim, other], [], {}, now=1000.0)
    assert [x["part"] for x in d] == ["r0"] and d[0]["limits"] == [["fable", ""]] and d[0]["start_gap"] == 6 and d[0]["clocks"] == [["fable", "", 1000.0 + 53 * 6]], d
    assert "still starting (318 s more)" in w["r1"], w                                # the next run under the limit starts when the first one's sessions have started
    placed = [dict(spec=queue[0]["spec"], sessions=53, env={})]
    d, w = place.place(queue[1:], ns, [lim], placed, {"fable": {"": 1318.0}}, now=1400.0)
    assert [x["part"] for x in d] == ["r1"] and w["r2"] == "limit fable: 106 of 106 sessions are under way, the run takes 53 at a time", (d, w)
    d, w = place.place(queue[1:], ns, [dict(lim, max_sessions=200)], placed, {"fable": {"": 1318.0}}, now=1300.0)
    assert not d and "still starting (18 s more)" in w["r1"], w
    placed.append(dict(spec=queue[1]["spec"], sessions=53, env={}))
    d, w = place.place(queue[2:], ns, [lim], placed, {}, now=5000.0)
    assert not d and w["r2"] == "limit fable: 106 of 106 sessions are under way, the run takes 53 at a time", w
    assert place.used([lim, other], placed) == {"fable": {"": 106}, "gemini": {}}
    d, w = place.place([_part("g", 53, agent="gemini-cli", model="gemini-4-neon")], ns, [lim, other], placed, {}, now=5000.0)
    assert d[0]["sessions"] == 48 and d[0]["limits"] == [["gemini", ""]], d            # a run never takes more at a time than its limit has
    d, w = place.place([_part("p", 10, provider=None)], ns, [dict(lim, max_sessions=4)], [], {}, now=0.0)
    assert d[0]["sessions"] == 4 and d[0]["limits"] == [["fable", ""]], d              # a run that names no provider counts under every provider
    d, w = place.place([_part("i", 10, provider="vertex:anthropic")], ns, [dict(lim, max_sessions=4)], [], {}, now=0.0)
    assert d[0]["sessions"] == 4 and d[0]["limits"] == [["fable", ""]], d              # a run that names the interface it uses counts under its provider
    assert place.used([lim], [dict(spec=_part("i", 10, provider="vertex:anthropic")["spec"], sessions=7, env={})]) == {"fable": {"": 7}}
    assert place.matches(dict(provider="vertex"), dict(agent="a", model="m", provider="vertex:openai-chat"))
    assert not place.matches(dict(provider="vertex"), dict(agent="a", model="m", provider="google:gemini"))
    assert place.matches(dict(agent="slow*"), dict(agent="/x/agents/slow-2", model="none")) and place.matches(dict(agent="slow*"), dict(agent="/x/slow-2/agent.json"))
    assert not place.matches(dict(model="claude-*"), dict(agent="a", model="gemini-4-neon")) and place.matches({}, dict(agent="a", model="m"))
    d, w = place.place([_part("own", 8, start_gap=1)], ns, [lim], [], {}, now=0.0)
    assert d[0]["start_gap"] == 1, d                                                  # the run's own start gap is kept


def test_placing_the_next_run_under_a_limit_waits_for_the_starts_its_worker_was_given():
    """`start_gap` of a limit: the next run under it starts when the sessions of the run before it have started. The worker
    is given its run's own gap where the run has one, else the largest gap of the limits it is under, and the limit's
    clock counted with the limit's own gap whatever the worker had: under a limit of 6 seconds a run of 20 sessions 30
    seconds apart let the next run start after 120 seconds, when its own starts took 600."""
    lim = dict(name="fable", provider="vertex", model="claude-fable-*", agent=None, max_sessions=106, start_gap=6, endpoints=[])
    ns = [_node(f"n{k}", 62) for k in range(4)]
    d, w = place.place([_part("slow", 53, n_concurrent=20, start_gap=30), _part("next", 53, n_concurrent=20)], ns, [lim], [], {}, now=1000.0)
    assert [x["part"] for x in d] == ["slow"] and d[0]["start_gap"] == 30 and d[0]["clocks"] == [["fable", "", 1000.0 + 20 * 30]], d
    assert w["next"] == "limit fable: the sessions of the run started before it are still starting (600 s more)", w
    # under two limits the worker is given the larger gap, and the clocks of both count with it
    other = dict(name="agent", provider=None, model=None, agent="claude-code", max_sessions=100, start_gap=30, endpoints=[])
    d, w = place.place([_part("both", 53, n_concurrent=20)], ns, [lim, other], [], {}, now=1000.0)
    assert d[0]["start_gap"] == 30 and d[0]["clocks"] == [["fable", "", 1600.0], ["agent", "", 1600.0]], d
    assert place.start_gap(dict(start_gap=None), [lim, other]) == 30 and place.start_gap(dict(start_gap=2), [lim, other]) == 2 and place.start_gap({}, []) is None
    # a run whose own gap is the shorter does not shorten the wait of the next: the limit's own gap holds, as before
    d, w = place.place([_part("quick", 8, start_gap=1)], ns, [lim], [], {}, now=0.0)
    assert d[0]["start_gap"] == 1 and d[0]["clocks"] == [["fable", "", 8 * 6.0]], d
    said = flat(manual("Limits"))
    assert "sessions at a time x gap seconds later, with the gap the worker was given, and with no less than the limit's own" in said, said


def test_placing_endpoints_take_the_least_used():
    lim = dict(name="neon", provider=None, model="gemini-*", agent=None, max_sessions=48, start_gap=None,
               endpoints=[{"GOOGLE_CLOUD_LOCATION": "global"}, {"GOOGLE_CLOUD_LOCATION": "us"}, {"GOOGLE_CLOUD_LOCATION": "eu"}])
    ns = [_node(f"n{k}", 62) for k in range(8)]
    queue = [_part(f"r{k}", 53, model="gemini-4-neon", n_concurrent=24) for k in range(7)] + [_part("fixed", 53, model="gemini-4-neon", n_concurrent=24, env={"GOOGLE_CLOUD_LOCATION": "eu"})]
    d, w = place.place(queue, ns, [lim], [])
    where = [(x["part"], x["env"].get("GOOGLE_CLOUD_LOCATION")) for x in d]
    assert where == [("r0", "global"), ("r1", "us"), ("r2", "eu"), ("r3", "global"), ("r4", "us"), ("r5", "eu")], where
    assert "none of its endpoints takes 24 more sessions now" in w["r6"] and "eu: 48 of 48" in w["r6"], w
    assert w["fixed"] == "limit neon at GOOGLE_CLOUD_LOCATION=eu: 48 of 48 sessions are under way, the run takes 24 at a time", w   # the run's own endpoint is not changed
    placed = [dict(spec=queue[0]["spec"], sessions=24, env={"GOOGLE_CLOUD_LOCATION": "us"}), dict(spec=queue[0]["spec"], sessions=24, env={"GOOGLE_CLOUD_LOCATION": "us"}),
              dict(spec=queue[0]["spec"], sessions=24, env={"GOOGLE_CLOUD_LOCATION": "global"})]
    assert place.used([lim], placed) == {"neon": {"GOOGLE_CLOUD_LOCATION=us": 48, "GOOGLE_CLOUD_LOCATION=global": 24}}
    d, w = place.place(queue[:2] + queue[-1:], ns, [lim], placed)
    assert [(x["part"], x["env"]) for x in d] == [("r0", {"GOOGLE_CLOUD_LOCATION": "eu"}), ("r1", {"GOOGLE_CLOUD_LOCATION": "global"}), ("fixed", {})], d
    # a part that was started before keeps the endpoint it was given then (its `env`), whichever is least used now: the files of
    # the run were made there, and its worker refuses to continue them at another
    back = dict(queue[0], name="back", env={"GOOGLE_CLOUD_LOCATION": "global"})
    d, w = place.place([back], ns, [lim], placed)
    assert [(x["part"], x["env"], x["limits"]) for x in d] == [("back", {}, [["neon", "GOOGLE_CLOUD_LOCATION=global"]])], d       # though eu has none under way
    d, w = place.place([dict(back, env={"GOOGLE_CLOUD_LOCATION": "us"})], ns, [lim], placed)
    assert not d and w["back"] == "limit neon at GOOGLE_CLOUD_LOCATION=us: 48 of 48 sessions are under way, the run takes 24 at a time", w   # and waits for room there


def test_placing_when_a_run_is_split():
    run = lambda targets, split=False, **spec: dict(spec=dict(dict(name="r", agent="a", model="m", n_concurrent=None, shard=None), **spec), targets=targets, split=split)
    assert place.split_into(run(53), [62, 62]) == 0                                   # it fits a node
    assert place.split_into(run(53), [16, 16, 16, 16]) == 0                           # no number asked for: it takes what its node has
    assert place.split_into(run(53, n_concurrent=53), [62, 16]) == 0
    assert place.split_into(run(53, n_concurrent=53), [30, 30, 30]) == 2              # asks for more at a time than any node has: the fewest parts that fit
    assert place.split_into(run(53, n_concurrent=53), [30, 16, 16, 16]) == 4
    assert place.split_into(run(53, split=True), [30, 30]) == 2 and place.split_into(run(53, split=True), [62, 30]) == 0
    assert place.split_into(run(6, split=True), [2, 2, 2]) == 3 and place.split_into(run(6, split=True), [2, 2]) == 2      # all nodes together too small: a part for each
    assert place.split_into(run(53, split=True), [30]) == 0 and place.split_into(run(1, split=True), [2, 2]) == 0
    assert place.split_into(run(53, split=True, shard=[1, 2]), [30, 30]) == 0         # a part is not split again
    assert place.split_into(run(53, split=True), [30, 30], [dict(name="x", agent="a", max_sessions=24)]) == 0             # its limit lets it take 24 at a time: that fits
    parts = place.part_specs(dict(name="r", n_concurrent=53, env={}), 2, 53)
    assert [(p["name"], p["shard"], p["n_concurrent"]) for p in parts] == [("r_part1of2", [1, 2], 27), ("r_part2of2", [2, 2], 26)], parts
    parts = place.part_specs(dict(name="r", n_concurrent=None), 3, 7)
    assert [(p["name"], p["n_concurrent"]) for p in parts] == [("r_part1of3", None), ("r_part2of3", None), ("r_part3of3", None)]


def test_the_scheduler_chooses_targets_as_a_run_does():
    """The scheduler counts the units a run must have from the dataset, as `dfb run` chooses its targets (run.plan)."""
    needs_casp16()
    from dfbench import run as R
    for more in (dict(), dict(targets=SHORT), dict(subset="v0"), dict(targets=SHORT, shard="2/4"), dict(shard="3/7"), dict(subset="v0", shard="1/3")):
        spec = jobs.make(agent="baseline-extended", model="none", setting="closed-book", evaluator="none", **more)
        only = spec["targets"] or (datasets.subset(spec["dataset"], spec["subset"]) if spec.get("subset") else None)
        theirs = R.plan(spec["agent"], spec["model"], spec["provider"], spec["effort"], spec["dataset"], spec["setting"], spec["evaluators"], only, spec["shard"])["records"]
        mine = scheduler.selection(json.loads(json.dumps(spec)))
        assert [(k, r["target"]) for k, r in mine] == [(k, r["target"]) for k, r in theirs] and mine, more
    whole = scheduler.expected(jobs.make(agent="baseline-extended", model="none", targets=",".join(SHORT)))
    assert len(whole["targets"]) == 6 and len(whole["units"]) == 7 and whole["head"]["harness"] == "baseline-extended"
    parts = [scheduler.expected(p) for p in place.part_specs(json.loads(json.dumps(jobs.make(agent="baseline-extended", model="none", targets=",".join(SHORT)))), 3, 6)]
    assert sorted(u for p in parts for u in p["units"]) == sorted(whole["units"]) and [len(p["targets"]) for p in parts] == [2, 2, 2]


def test_an_agent_is_named_as_its_run_records_it():
    """The fleet names an agent by the one rule there is for it (agents.name_of), which is the name its run records. With a
    rule of its own a description in a file `myagent.json` went by the name of its directory, and an agent given as `.`
    by `.`: a limit's `agent` pattern did not hold for the runs of such an agent, and a run of it that came home was
    refused as another test."""
    from dfbench import agents
    d = T.scratch("fleet_agent_name")
    one = T.agent(d, "model", "their-agent")                                                # .../agents/their-agent/agent.json
    kept = T.agent(d, "model", "in-here")
    given = os.path.join(kept, "myagent.json")                                              # a description in a file of another name
    os.rename(os.path.join(kept, "agent.json"), given)
    old = os.getcwd()
    try:
        for cwd, spellings, name in ((d, (given, "agents/in-here/myagent.json"), "myagent"), (kept, ("myagent.json", "./myagent.json"), "myagent"),
                                     (one, (".", "./", "agent.json", one, one + "/", os.path.join(one, "agent.json")), "their-agent"), (d, ("claude-code", "no-such-agent"), None)):
            os.chdir(cwd)
            for agent in spellings:
                assert place.agent_name(agent) == agents.name_of(agent) == (name or agent), f"{agent!r} in {cwd}: {place.agent_name(agent)!r}"
                if name:                                                                    # what the run of it records, and so what a run that comes home must say
                    spec = jobs.make(agent=agent, model="none", name="r1")
                    assert scheduler.expected(spec)["head"]["harness"] == agents.load(agent)["name"] == name, (agent, scheduler.expected(spec)["head"])
                    assert place.matches(dict(agent=name), spec) and not place.matches(dict(agent="in-here"), spec) and not place.matches(dict(agent="."), spec), agent
    finally:
        os.chdir(old)
    assert place.agent_name("") == ""                                                       # (a kind of run without an agent: `dfb fleet check` without a job file)


def test_fleet_run_takes_what_dfb_run_takes():
    """`dfb fleet run` with the options of `dfb run` describes the same runs as `dfb run` itself; a job file is read as `dfb run -c` reads it."""
    import argparse
    from dfbench import cli, cli_run
    ap = cli.parser()
    line = ["-a", "claude-code", "-m", "vertex/claude-fable-5-2", "-d", "casp12", "--setting", "sequence-only", "--evaluator", "geometry", "--effort", "max", "--minutes", "45",
            "--max-turns", "77", "-k", "2", "-n", "5", "--start-gap", "9", "--targets", "T0859,T0860", "--fallback-model", "claude-opus-5", "--fallback-always", "--rerun", "none",
            "--prune-mb", "20", "--name", "mine_r{k}"]
    if any("--env" in x.option_strings for x in fleet_cli._run_parser()._actions):
        line += ["--env", "GOOGLE_CLOUD_LOCATION=eu"]
    seen = []
    keep, cli_run.execute = cli_run.execute, lambda specs, *a, **k: seen.extend(specs) or []
    try:
        cli_run.cmd_run(ap.parse_args(["run"] + line))
    finally:
        cli_run.execute = keep
    mine = fleet_cli.specs_of(ap.parse_args(["fleet", "run"] + line + ["--nodes", "x.toml"]))
    assert mine == seen and len(mine) == 2 and mine[1]["name"] == "mine_r2", (mine, seen)
    known = {x.dest for x in fleet_cli._run_parser()._actions}                         # every option of `dfb run` is carried to the nodes, or refused with a reason
    assert known <= fleet_cli.RUN_OPTIONS | set(fleet_cli.NOT_CARRIED), f"`dfb run` has options `dfb fleet run` does not know: {sorted(known - fleet_cli.RUN_OPTIONS - set(fleet_cli.NOT_CARRIED))}"
    for refused in (["--no-preflight"], ["--again", "T0859", "--why", "by hand"]):
        try:
            fleet_cli.cmd_run(ap.parse_args(["fleet", "run"] + line + refused + ["--nodes", "x.toml"]))
        except SystemExit as ex:
            assert "dfb fleet run does not take " + refused[0] in str(ex), ex
        else:
            raise AssertionError(f"dfb fleet run took {refused[0]}")
    d = T.scratch("fleet_jobfile")
    plain = write(os.path.join(d, "plain.toml"), "[defaults]\nagent = \"baseline-extended\"\nmodel = \"none\"\nattempts = 2\n\n[[runs]]\nsetting = [\"closed-book\", \"open-book\"]\n")
    assert fleet_cli.read_jobs(plain) == jobs.from_file(plain) and len(jobs.from_file(plain)) == 4
    split = write(os.path.join(d, "split.toml"), "[defaults]\nagent = \"baseline-extended\"\nmodel = \"none\"\n\n[[runs]]\nname = \"a\"\nsplit = true\n\n[[runs]]\nname = \"b\"\n")
    got = fleet_cli.read_jobs(split)
    one = lambda **more: jobs.make(agent="baseline-extended", model="none", **more)      # noqa: E731
    assert got == jobs.from_file(split) == [one(name="a", split=True), one(name="b")], "`split` is a key of a job file like any other: both commands read the same descriptions"
    assert [(s["name"], s["split"]) for s in got] == [("a", True), ("b", False)], "every description says whether its run may be split, also where the file does not"
    assert jobs.command(got[0]) == jobs.command(dict(got[0], split=False)) and "split" not in " ".join(jobs.command(got[0])), \
        "only the fleet reads it: the command line of the run itself is the same with it and without"
    with_split = fleet_cli.specs_of(ap.parse_args(["fleet", "run"] + line + ["--split", "--nodes", "x.toml"]))      # on the command line: --split, for the runs given there
    assert not any(s["split"] for s in mine) and with_split == [dict(s, split=True) for s in mine], "--split marks the runs of the command line and changes nothing else of them"
    assert isinstance(ap, argparse.ArgumentParser)


# ------------------------------------------------------------------------------------------------ runs over the nodes
def test_a_job_file_is_completed_over_the_nodes():
    needs_casp16()
    d = T.scratch("fleet_job_file")
    try:
        nf = nodes_file(d)
        jf = casp16_jobs(d, f'[[runs]]\nname = "four_r{{k}}"\nattempts = 4\ntargets = {json.dumps(SHORT[:4])}\n\n[[runs]]\nname = "two"\ntargets = {json.dumps(SHORT[4:])}\n')
        r = fleet(d, "check", "--nodes", nf, "-c", jf)
        assert r.returncode == 0 and "all 3 nodes answer and their sandbox works" in r.stdout and r.stdout.count("casp16 closed-book, baseline-extended: ready") == 3, r.stdout + r.stderr
        r = fleet(d, "run", "-c", jf, "--nodes", nf, "--dry-run")
        assert r.returncode == 0 and r.stdout.count("would start") == 3 and r.stdout.count("would wait") == 2 and "./dfb run --name four_r1 " in r.stdout, r.stdout + r.stderr
        assert not os.path.exists(os.path.join(d, "home"))                                                      # a dry run writes no state and starts nothing
        assert not os.path.isdir(os.path.join(d, "n1", "runs")) or [x for x in os.listdir(os.path.join(d, "n1", "runs")) if not x.startswith(".")] == []
        r = fleet(d, "run", "-c", jf, "--nodes", nf)
        assert r.returncode == 0 and "5 of 5 runs done" in r.stdout, r.stdout + r.stderr
        st = state(d)
        assert len(st["runs"]) == 5 and all(run["status"] == "done" for run in st["runs"].values()) and all(p["status"] == "home" for p in st["parts"].values())
        assert {p["node"] for p in st["parts"].values()} == {"n1", "n2", "n3"}                                   # the work went over all three
        for name, run in st["runs"].items():
            home = os.path.join(d, "home", name)
            units = T.read_jsonl(os.path.join(home, "units.jsonl"))
            assert len(units) == run["units"] == (3 if name == "two" else 4) and os.path.isfile(os.path.join(home, "summary.json"))
            part = T.read_json(os.path.join(home, "fleet.json"))["parts"][0]                                    # where it was made, by which code, with which command, when
            assert part["node"] == st["parts"][name]["node"] and part["sessions_at_a_time"] == SIZE[part["node"]] and len(part["starts"]) == 1
            assert part["command"].startswith(f"cd {T.REPO} && ") and f"./dfb run --name {name} " in part["command"] and part["command"].endswith(f"-o {d}/{part['node']}/runs")
            assert part["starts"][0]["version"] and part["starts"][0]["t"] and len(part["collected"]["sha256"]) == 64 and part["collected"]["mode"] == "light"
            there = os.path.join(d, part["node"], "runs", name)
            made = sessions_made(os.path.join(d, "home"), name)
            for s in made:
                assert os.listdir(os.path.join(home, "sessions", s)) == ["model.pdb"]                           # light: of a working directory only the final model ...
                for kept in (f"{s}.trace/result.json", f"{s}.trace/raw.jsonl", f"{s}.trace/models/v001.pdb", f"{s}.scored.pdb"):
                    assert os.path.isfile(os.path.join(home, "sessions", kept)), kept                           # ... and everything else of the session
                assert len(os.listdir(os.path.join(there, "sessions", s))) > 1                                  # the node still has the whole run (remove_after_collect is not set)
            assert len(made) == run["targets"] and os.path.isfile(os.path.join(home, "worker.log")) and not os.path.exists(os.path.join(home, ".fleet.lock"))
        kinds = [e["event"] for e in events(d)]
        assert kinds.count("start") == 5 and kinds.count("finished") == 5 and kinds.count("home") == 5 and kinds.count("done") == 5 and "gone" not in kinds, kinds
        r = fleet(d, "status")
        assert r.returncode == 0 and "no scheduler is at work" in r.stdout and "5 of 5 runs done" in r.stdout and "n1: 2 session cores" in r.stdout, r.stdout + r.stderr
        assert set(json.loads(fleet(d, "status", "--json").stdout)["runs"]) == set(st["runs"])
        r = fleet(d, "run", "-c", jf, "--nodes", nf)                                                            # the same command again: nothing is left to do, nothing is run again
        assert r.returncode == 0 and "5 of 5 runs done" in r.stdout and "started" not in r.stdout, r.stdout + r.stderr
        assert all(len(p["starts"]) == 1 for p in state(d)["parts"].values()) and not attempts(d)
    finally:
        clean(d)


def test_a_split_run_equals_the_run_made_on_one_node():
    needs_casp16()
    d = T.scratch("fleet_split")
    try:
        nf = nodes_file(d)
        jf = casp16_jobs(d, f'[[runs]]\nname = "whole"\nsplit = true\ntargets = {json.dumps(SHORT)}\n')
        r = fleet(d, "run", "-c", jf, "--nodes", nf)
        assert r.returncode == 0 and "whole is split into 3 parts" in r.stdout, r.stdout + r.stderr
        st, home = state(d), os.path.join(d, "home")
        run = st["runs"]["whole"]
        assert run["status"] == "done" and run["parts"] == ["whole_part1of3", "whole_part2of3", "whole_part3of3"]
        assert sorted(st["parts"][x]["node"] for x in run["parts"]) == ["n1", "n2", "n3"] and [st["parts"][x]["targets"] for x in run["parts"]] == [2, 2, 2]
        merged, head = T.read_jsonl(os.path.join(home, "whole", "units.jsonl")), T.read_json(os.path.join(home, "whole", "run.json"))
        assert len(merged) == 7 and head["parts"] == run["parts"] and not head.get("shard")
        record = T.read_json(os.path.join(home, "whole", "fleet.json"))
        assert [x["shard"] for x in record["parts"]] == [[1, 3], [2, 3], [3, 3]] and all("--shard" in x["command"] for x in record["parts"])
        assert T.read_json(os.path.join(home, "whole_part2of3", "fleet.json"))["part_of"] == "whole"
        for s in T.read_json(os.path.join(home, "whole", "targets.json")):                                     # the whole run reads like any run: its sessions are those of the parts
            assert os.path.isfile(os.path.join(home, "whole", "sessions", s + ".trace", "result.json")) and os.path.isfile(os.path.join(home, "whole", "sessions", s, "model.pdb"))
        one = T.dfb("run", "--name", "whole", "-a", "baseline-extended", "-m", "none", "--setting", "closed-book", "--evaluator", "none", "--minutes", "1", "--start-gap", "0",
                    "--targets", ",".join(SHORT), "-o", os.path.join(d, "single"), env=cores_of(d, "here"))        # the same run on one machine, without the fleet
        assert one.returncode == 0, one.stdout + one.stderr
        single = T.read_jsonl(os.path.join(d, "single", "whole", "units.jsonl"))
        assert stable(merged) == stable(single) and len(single) == 7                                           # the same units with the same scores
        again = T.dfb("rescore", "whole", "-o", home)                                                           # a light copy can be scored again: the scored models came home
        assert again.returncode == 0 and json.loads(again.stdout.strip().splitlines()[-1])["largest_gdt_ts_difference"] == 0.0, again.stdout + again.stderr
    finally:
        clean(d)


# ------------------------------------------------------------------------------------------------ stopped and started again
def _once_each(d, st, sessions=3):
    """Every part was started once, on one node, and no session of it was started a second time."""
    assert not attempts(d), attempts(d)
    for name, part in st["parts"].items():
        assert part["status"] == "home" and part["restarts"] == 0, (name, part["status"], part["restarts"])
        where = [n for n in os.listdir(d) if os.path.isdir(os.path.join(d, n, "runs", name))]
        assert where == [part["node"]], (name, where, part["node"])                                             # on one node only
        assert len(sessions_made(os.path.join(d, part["node"], "runs"), name)) == sessions
        head = T.read_json(os.path.join(d, "home", name, "run.json"))
        assert len(head["starts"]) == 1, head["starts"]                                                         # the worker's own record of its starts


def test_a_scheduler_killed_in_the_middle_goes_on_and_runs_nothing_twice():
    needs_node()
    d = T.scratch("fleet_killed_scheduler")
    try:
        nf = nodes_file(d, n=2)
        jf = madeup_jobs(d, "slow:2", '[[runs]]\nname = "s{k}"\nattempts = 5\ntargets = ["M1", "M2", "M3"]\n')
        p = fleet(d, "run", "-c", jf, "--nodes", nf, wait=False)
        until(lambda: [x["status"] for x in state(d).get("parts", {}).values()].count("running") == 2, why="two runs under way")
        os.kill(p.pid, signal.SIGKILL)                                                                          # the scheduler, not the workers
        p.wait()
        mid = state(d)
        assert State(os.path.join(d, "home", ".fleet")).holder() is None                                        # its lock went with it
        assert [x["status"] for x in mid["parts"].values()].count("queued") == 3 and not any(r["status"] == "done" for r in mid["runs"].values())
        time.sleep(1.0)                                                                                          # the workers go on meanwhile
        r = fleet(d, "run", "-c", jf, "--nodes", nf)                                                            # the same command again
        assert r.returncode == 0 and "5 of 5 runs done" in r.stdout, r.stdout + r.stderr
        st = state(d)
        assert all(run["status"] == "done" and run["units"] == 4 for run in st["runs"].values())
        assert all(len(part["starts"]) == 1 for part in st["parts"].values())                                   # no part was started a second time
        _once_each(d, st)
        assert [e["event"] for e in events(d)].count("start") == 5
    finally:
        clean(d)


def test_a_lost_state_is_found_again_on_the_nodes_and_at_home():
    needs_node()
    d = T.scratch("fleet_lost_state")
    try:
        nf = nodes_file(d, n=2)
        jf = madeup_jobs(d, "slow:2", '[[runs]]\nname = "s{k}"\nattempts = 5\ntargets = ["M1", "M2", "M3"]\n')
        p = fleet(d, "run", "-c", jf, "--nodes", nf, wait=False)
        until(lambda: any(r["status"] == "done" for r in state(d).get("runs", {}).values()) and any(x["status"] == "running" for x in state(d)["parts"].values()),
              why="one run home and one under way")
        os.kill(p.pid, signal.SIGKILL)
        p.wait()
        mid = state(d)
        shutil.rmtree(os.path.join(d, "home", ".fleet"))                                                        # everything the scheduler knew
        r = fleet(d, "run", "-c", jf, "--nodes", nf)
        assert r.returncode == 0 and "5 of 5 runs done" in r.stdout, r.stdout + r.stderr
        assert "whole at home already" in r.stdout and ("is on n1 already" in r.stdout or "is on n2 already" in r.stdout), r.stdout
        st = state(d)
        assert all(run["status"] == "done" for run in st["runs"].values())
        assert not attempts(d)
        for name in st["runs"]:                                                                                 # every run was made once, on one node, whatever the two states say
            where = [n for n in ("n1", "n2") if os.path.isdir(os.path.join(d, n, "runs", name))]
            assert len(where) == 1 and len(sessions_made(os.path.join(d, where[0], "runs"), name)) == 3, (name, where)
            assert len(T.read_json(os.path.join(d, "home", name, "run.json"))["starts"]) == 1
            assert len(T.read_jsonl(os.path.join(d, "home", name, "units.jsonl"))) == 4
        started_before = {n for n, x in mid["parts"].items() if x["starts"]}
        started_after = {e["part"] for e in events(d) if e["event"] == "start"}
        assert not (started_before & started_after), started_before & started_after                           # what the first scheduler had started, the second did not start
    finally:
        clean(d)


# ------------------------------------------------------------------------------------------------ nodes that do not answer
def test_a_node_that_does_not_answer_is_passed_over():
    needs_node()
    d = T.scratch("fleet_silent_node")
    b = stand_ins(d)
    try:
        ds, ag = T.dataset(d), T.agent(d, "model")
        write(os.path.join(b, "n2.down"), "")
        text = (f"[fleet]\nround = 0.5\ntimeout = 30\ngrace = 1.5\n\n[defaults]\nmode = \"native\"\ncheckout = \"{T.REPO}\"\nmin_free_gb = 0.01\n"
                f"run = \"{b}/via {{name}}\"\nfetch = \"{b}/copy {{name}} {{src}} {{dst}}\"\n"
                f"\n[[nodes]]\nname = \"n1\"\nruns = \"{d}/n1/runs\"\n{own_cores(d, 'n1')}\n\n[[nodes]]\nname = \"n2\"\nruns = \"{d}/n2/runs\"\n{own_cores(d, 'n2')}\n"   # n2: the transport fails at once
                f"\n[[nodes]]\nname = \"n3\"\nruns = \"{d}/n3/runs\"\nrun = \"{b}/hang\"\nfetch = \"{b}/hang {{src}} {{dst}}\"\ntimeout = 1\n")  # n3: the transport never answers
        nf = write(os.path.join(d, "nodes.toml"), text)
        head = f"[defaults]\nagent = \"{ag}\"\nmodel = \"none\"\ndataset = \"{ds}\"\nsetting = \"closed-book\"\nevaluator = \"none\"\nminutes = 1\nstart_gap = 0\n\n"
        jf = write(os.path.join(d, "jobs.toml"), head + '[[runs]]\nname = "a{k}"\nattempts = 3\ntargets = ["M1", "M2"]\n')
        r = fleet(d, "check", "--nodes", nf)
        assert r.returncode == 1 and "n1: answers" in r.stdout and "n2: NO ANSWER" in r.stdout and "not reachable" in r.stdout and "n3: NO ANSWER" in r.stdout, r.stdout + r.stderr
        r = fleet(d, "run", "-c", jf, "--nodes", nf)
        assert r.returncode == 0 and "3 of 3 runs done" in r.stdout, r.stdout + r.stderr
        st = state(d)
        assert {x["node"] for x in st["parts"].values()} == {"n1"}                                              # the work went to the node that answers
        assert st["nodes"]["n2"]["silent"] > 0 and "not reachable" in st["nodes"]["n2"]["why"] and st["nodes"]["n3"]["silent"] > 0 and "no answer within" in st["nodes"]["n3"]["why"]
        assert not os.path.exists(os.path.join(d, "n2")) and not os.path.exists(os.path.join(d, "n3"))
        assert sorted(e["node"] for e in events(d) if e["event"] == "silent") == ["n2", "n3"]                   # said once each, not in every round
        assert "n2: NO ANSWER the last" in fleet(d, "status").stdout
        os.remove(os.path.join(b, "n2.down"))                                                                   # n2 is back: it is used again
        jf2 = write(os.path.join(d, "more.toml"), head + '[[runs]]\nname = "b{k}"\nattempts = 2\ntargets = ["M3", "M4"]\n')
        r = fleet(d, "run", "-c", jf2, "--nodes", nf)
        assert r.returncode == 0 and "5 of 5 runs done" in r.stdout and "n2 answers again" in r.stdout, r.stdout + r.stderr
        st = state(d)
        assert sorted(st["parts"][x]["node"] for x in ("b1", "b2")) == ["n1", "n2"] and st["nodes"]["n2"]["silent"] == 0
    finally:
        clean(d)


def test_a_node_that_falls_silent_keeps_its_run():
    """No answer is not "the run is gone": a run on a node that stops answering is left as it is, and taken up when the node is back."""
    needs_node()
    d = T.scratch("fleet_falls_silent")
    b = stand_ins(d)
    try:
        ds, ag = T.dataset(d), T.agent(d, "slow:3")
        nf = write(os.path.join(d, "nodes.toml"), f"[fleet]\nround = 0.5\ntimeout = 30\ngrace = 1.5\n\n[[nodes]]\nname = \"n1\"\nmode = \"native\"\ncheckout = \"{T.REPO}\"\n"
                   f"min_free_gb = 0.01\n{own_cores(d, 'n1')}\nrun = \"{b}/via n1\"\nfetch = \"{b}/copy n1 {{src}} {{dst}}\"\nruns = \"{d}/n1/runs\"\n")
        jf = write(os.path.join(d, "jobs.toml"), f"[[runs]]\nname = \"s\"\nagent = \"{ag}\"\nmodel = \"none\"\ndataset = \"{ds}\"\nsetting = \"closed-book\"\nevaluator = \"none\"\n"
                   "minutes = 1\nstart_gap = 0\ntargets = [\"M1\", \"M2\"]\n")
        p = fleet(d, "run", "-c", jf, "--nodes", nf, wait=False)
        until(lambda: state(d).get("parts", {}).get("s", {}).get("status") == "running", why="the run under way")
        write(os.path.join(b, "n1.down"), "")                                                                   # the node stops answering; its worker goes on
        until(lambda: os.path.isfile(os.path.join(d, "n1", "runs", "s", "summary.json")), why="the worker's end")
        time.sleep(2.5)                                                                                          # rounds without an answer, longer than the grace after a start
        st = state(d)
        assert p.poll() is None and st["parts"]["s"]["status"] == "running" and st["nodes"]["n1"]["silent"] >= 2, (st["parts"]["s"]["status"], st["nodes"]["n1"])
        os.remove(os.path.join(b, "n1.down"))
        assert ended(p) == 0
        st = state(d)
        assert st["runs"]["s"]["status"] == "done" and len(st["parts"]["s"]["starts"]) == 1 and st["parts"]["s"]["restarts"] == 0 and not attempts(d)
        kinds = [e["event"] for e in events(d)]
        assert kinds.count("silent") == 1 and kinds.count("answers") == 1 and "gone" not in kinds, kinds
    finally:
        clean(d)


# ------------------------------------------------------------------------------------------------ workers that are gone
def test_a_worker_killed_in_the_middle_is_continued():
    needs_node()
    d = T.scratch("fleet_killed_worker")
    try:
        nf = nodes_file(d, n=1)
        jf = madeup_jobs(d, "slow:2.5", '[[runs]]\nname = "k"\n')                                                # six targets, two at a time
        there = os.path.join(d, "n1", "runs", "k")
        p = fleet(d, "run", "-c", jf, "--nodes", nf, wait=False)
        scored = lambda: {r["target"] for r in T.read_jsonl(os.path.join(there, "units.jsonl"))} if os.path.exists(os.path.join(there, "units.jsonl")) else set()
        until(lambda: len(scored()) >= 2 and len(processes_of(there)) > 2, why="two targets scored and the next sessions under way")
        before = scored()
        session = int(open(os.path.join(there, ".fleet.pid")).read())
        left = [pid for pid in processes_of(there)]
        os.killpg(session, signal.SIGKILL)                                                                      # the worker (its sessions are in sessions of their own: they are left behind)
        assert ended(p) == 0
        st = state(d)
        part = st["parts"]["k"]
        assert st["runs"]["k"]["status"] == "done" and part["restarts"] == 1 and [x["why"] for x in part["starts"]] == ["first start", "its worker was gone"], part["starts"]
        assert [e["event"] for e in events(d)].count("gone") == 1
        units = T.read_jsonl(os.path.join(d, "home", "k", "units.jsonl"))
        assert len(units) == 7 and len({u["unit"] for u in units}) == 7
        where = T.read_json(os.path.join(there, "targets.json"))
        again = {t for s, t in where.items() if os.path.exists(os.path.join(there, "sessions", s + ".trace.attempt1"))}
        assert again and not (again & before), (again, before)                                                  # what was scored before the kill was not run again; what was cut was
        assert not any(os.path.exists(os.path.join(there, "sessions", s + ".trace.attempt2")) for s in where)
        assert not [pid for pid in left if T.alive(pid)] and not processes_of(there)                            # nothing of the first worker is left running
        assert len(T.read_json(os.path.join(d, "home", "k", "run.json"))["starts"]) == 2
        log = open(os.path.join(d, "home", "k", "worker.log")).read()
        assert log.count("task text") == 2, log                                                                 # the worker's own words, of both starts, came home
    finally:
        clean(d)


def test_a_worker_that_is_gone_every_time_fails_and_can_be_put_back():
    needs_node()
    d = T.scratch("fleet_failing_worker")
    try:
        co = os.path.join(d, "checkout")                                                                        # a checkout whose `dfb run` ends at once while the file `broken` is there
        write(os.path.join(co, "dfb"), f"#!/bin/bash\nif [ \"$1\" = run ] && [ -e \"$(dirname \"$0\")/broken\" ]; then echo 'this worker is broken on purpose'; exit 1; fi\n"
              f"exec {T.REPO}/dfb \"$@\"\n")
        os.chmod(os.path.join(co, "dfb"), 0o755)
        write(os.path.join(co, "broken"), "")
        nf = write(os.path.join(d, "nodes.toml"), f"[fleet]\nround = 0.5\ntimeout = 30\ngrace = 1.0\n\n[[nodes]]\nname = \"n1\"\nrun = \"local\"\nmode = \"native\"\ncheckout = \"{co}\"\n"
                   f"min_free_gb = 0.01\n{own_cores(d, 'n1')}\nruns = \"{d}/n1/runs\"\n")
        jf = madeup_jobs(d, "model", '[[runs]]\nname = "f"\ntargets = ["M1", "M2"]\n\n[[runs]]\nname = "g"\ntargets = ["M3"]\n')
        r = fleet(d, "run", "-c", jf, "--nodes", nf)
        assert r.returncode == 1 and "0 of 2 runs done, 2 failed" in r.stdout and "FAILED  f:" in r.stdout and "dfb fleet requeue" in r.stdout, r.stdout + r.stderr
        st = state(d)
        part = st["parts"]["f"]
        assert part["status"] == "failed" and len(part["starts"]) == 3 and part["restarts"] == 2                # started, and started again twice: then given up
        assert "was gone 3 times" in part["why"] and "broken on purpose" in part["why"], part["why"]            # with the worker's last words
        assert "failed:" in fleet(d, "status").stdout and "broken on purpose" in fleet(d, "status").stdout
        r = fleet(d, "run", "-c", jf, "--nodes", nf)                                                            # again: the failed runs are listed and left alone
        assert r.returncode == 1 and "FAILED  f:" in r.stdout and "started" not in r.stdout and len(state(d)["parts"]["f"]["starts"]) == 3, r.stdout + r.stderr
        os.remove(os.path.join(co, "broken"))                                                                   # mended; put back
        r = fleet(d, "requeue", "--failed")
        assert r.returncode == 0 and state(d)["parts"]["f"]["status"] == "queued" and state(d)["runs"]["g"]["status"] == "queued", r.stdout + r.stderr
        r = fleet(d, "run", "--nodes", nf)                                                                      # no job file: what the state holds
        assert r.returncode == 0 and "2 of 2 runs done" in r.stdout, r.stdout + r.stderr
        assert len(T.read_jsonl(os.path.join(d, "home", "f", "units.jsonl"))) == 3 and state(d)["parts"]["f"]["restarts"] == 0
    finally:
        clean(d)


# ------------------------------------------------------------------------------------------------ limits
def _most_at_a_time(d, name="cores.json"):
    """The most sessions that ran at one moment, by the times the sessions themselves noted (the made-up agent `cores`)."""
    marks = []
    for dp, dn, fn in os.walk(d):
        if name in fn and "/home/" not in dp + "/":                        # the nodes' own copies (the working directories do not come home)
            c = T.read_json(os.path.join(dp, name))
            marks += [(c["start"], 1), (c["end"], -1)]
    live = most = 0
    for _, step in sorted(marks):
        live += step
        most = max(most, live)
    return most, len(marks) // 2


def test_limits_are_held_over_all_nodes():
    needs_node()
    d = T.scratch("fleet_limits")
    try:
        nf = nodes_file(d, n=3, more='\n[[limits]]\nagent = "cores*"\nmax_sessions = 3\n')                     # six session cores in all; three sessions at a time allowed
        jf = madeup_jobs(d, "cores:1.5", '[[runs]]\nname = "c{k}"\nattempts = 6\ntargets = ["M1", "M2"]\nn_concurrent = 1\n')
        r = fleet(d, "run", "-c", jf, "--nodes", nf)
        assert r.returncode == 0 and "6 of 6 runs done" in r.stdout, r.stdout + r.stderr
        most, n = _most_at_a_time(d)
        assert n == 12 and 2 <= most <= 3, (most, n)                                                            # never more than the limit; and it was the limit that held them back
        seen = state(d)["limits"]["agent=cores*"][""]
        assert seen["most"] == 3 and seen["now"] == 0, seen                                                     # the scheduler's own count of what it had under way
        assert "agent=cores*: 0 under way now, 3 at most so far" in fleet(d, "status").stdout
    finally:
        clean(d)


def test_runs_are_spread_over_the_endpoints_of_a_limit():
    needs_node()
    d = T.scratch("fleet_endpoints")
    try:
        nf = nodes_file(d, n=3, more='\n[[limits]]\nname = "places"\nagent = "cores*"\nmax_sessions = 1\nendpoints = [{DFB_TEST_PLACE = "a"}, {DFB_TEST_PLACE = "b"}]\n')
        jf = madeup_jobs(d, "cores:1.0", '[[runs]]\nname = "e{k}"\nattempts = 4\ntargets = ["M1", "M2"]\nn_concurrent = 1\n\n'
                                           '[[runs]]\nname = "fixed"\ntargets = ["M3"]\nn_concurrent = 1\nenv = {DFB_TEST_PLACE = "b"}\n')
        r = fleet(d, "run", "-c", jf, "--nodes", nf)
        assert r.returncode == 0 and "5 of 5 runs done" in r.stdout, r.stdout + r.stderr
        st = state(d)
        places = {n: p["env"].get("DFB_TEST_PLACE") for n, p in st["parts"].items()}
        assert places["fixed"] == "b" and sorted(places[f"e{k}"] for k in range(1, 5)) == ["a", "a", "b", "b"], places   # the least used each time; a run's own choice is kept
        assert st["limits"]["places"]["DFB_TEST_PLACE=a"]["most"] == 1 and st["limits"]["places"]["DFB_TEST_PLACE=b"]["most"] == 1
        most, n = _most_at_a_time(d)
        assert n == 9 and most <= 2, (most, n)                                                                  # one session at a time at each of the two places
        for name, place_ in places.items():
            record = T.read_json(os.path.join(d, "home", name, "fleet.json"))["parts"][0]
            assert record["environment"] == {"DFB_TEST_PLACE": place_} and f"DFB_TEST_PLACE={place_}" in record["command"] and record["limits"] == [["places", f"DFB_TEST_PLACE={place_}"]]
    finally:
        clean(d)


# ------------------------------------------------------------------------------------------------ bringing home
def test_collection_refuses_a_cut_archive_and_a_run_with_a_unit_missing():
    needs_node()
    d = T.scratch("fleet_collect")
    b = stand_ins(d)
    try:
        ds, ag, runs, home = T.dataset(d), T.agent(d, "model"), os.path.join(d, "n1", "runs"), os.path.join(d, "home")
        r = T.dfb("run", "--name", "r1", "-a", ag, "-m", "none", "-d", ds, "--setting", "closed-book", "--evaluator", "none", "--minutes", "1", "--start-gap", "0", "-o", runs,
                  env=cores_of(d, "n1"))
        assert r.returncode == 0, r.stdout + r.stderr
        os.makedirs(home)
        expect = scheduler.expected(json.loads(json.dumps(jobs.make(name="r1", agent=ag, model="none", dataset=ds, setting="closed-book", evaluator="none", minutes=1))))
        assert len(expect["units"]) == 7 and len(expect["targets"]) == 6
        node = lambda fetch, **more: nodes.parse(dict(nodes=[dict(dict(name="n1", run=f"{b}/via n1", fetch=f"{b}/{fetch} n1 {{src}} {{dst}}", mode="native", checkout=T.REPO, runs=runs),
                                                             **more)]))["nodes"][0]
        bring = lambda n, e=expect, **k: collect.bring(n, "r1", home, e, incoming=os.path.join(home, ".fleet", "incoming"), aside=os.path.join(home, ".fleet", "aside"), limit=60, **k)
        nothing_home = lambda: not os.path.exists(os.path.join(home, "r1")) and os.listdir(os.path.join(home, ".fleet", "incoming")) == []
        units = os.path.join(runs, "r1", "units.jsonl")
        lines = open(units).readlines()

        res = bring(node("cut"))                                                                                # the copy loses the end of the archive
        assert not res["ok"] and res["answered"] and "is not the one the node packed" in res["why"] and "Nothing was unpacked" in res["why"], res
        assert nothing_home() and os.path.isfile(os.path.join(runs, "r1", "summary.json"))                      # nothing at home; the node keeps its run
        write(units, "".join(lines[:-1]))                                                                       # a whole archive of a run that lacks a unit
        res = bring(node("copy"))
        assert not res["ok"] and "6 lines in units.jsonl, 7 evaluation units to score" in res["why"] and f"missing: {json.loads(lines[-1])['unit']}" in res["why"] and nothing_home(), res
        write(units, "".join(lines + lines[:1]))                                                                # ... that has a unit twice
        res = bring(node("copy"))
        assert not res["ok"] and f"more than once: {json.loads(lines[0])['unit']}" in res["why"] and nothing_home(), res
        write(units, "".join(lines))
        res = bring(node("copy"), dict(expect, head=dict(expect["head"], minutes=180.0)))                       # ... that is another test under the same name
        assert not res["ok"] and "another test under the same name (minutes: 1.0 there, 180.0 asked for)" in res["why"] and nothing_home(), res
        os.rename(os.path.join(runs, "r1", "summary.json"), os.path.join(runs, "r1", "summary.kept"))           # ... that did not finish
        res = bring(node("copy"))
        assert not res["ok"] and "not finished" in res["why"] and nothing_home(), res
        os.rename(os.path.join(runs, "r1", "summary.kept"), os.path.join(runs, "r1", "summary.json"))
        write(os.path.join(b, "n1.down"), "")                                                                   # a node that does not answer: no failure of the run
        res = bring(node("copy"))
        assert not res["ok"] and res["answered"] is False and nothing_home(), res
        os.remove(os.path.join(b, "n1.down"))
        # A copy that fails. Where the node gives no answer to a short question right after it, it was the node that went away
        # (it had answered the packing): no failure of the run either. Counted like a copy the node refused, as it was, the
        # manual's "a node that gave no answer is not counted" did not hold for the copy.
        for name, body in (("lost", 'touch "$(dirname "$0")/$1.down"\necho "lost: the connection to $1 broke" >&2\nexit 255\n'), ("refused", 'echo "refused: no such file" >&2\nexit 1\n')):
            write(os.path.join(b, name), "#!/bin/bash\n" + body)
            os.chmod(os.path.join(b, name), 0o755)
        res = bring(node("lost"))
        assert not res["ok"] and res["answered"] is False and res["why"] == "copying the archive home: lost: the connection to n1 broke" and nothing_home(), res
        os.remove(os.path.join(b, "n1.down"))
        res = bring(node("refused"))                                                                            # the node answers: the copy that failed counts
        assert not res["ok"] and res["answered"] is True and res["why"] == "copying the archive home: refused: no such file" and nothing_home(), res
        assert "a node that gave no answer is not counted, nor is a copy that failed when the node gives no answer to a short question right after it" in flat(manual("Bringing runs home"))

        for where in (os.path.join(runs, "r1", "sessions", "t000"), os.path.join(runs, "r1", "sessions", "t000.private", "home")):
            os.mkfifo(os.path.join(where, "a pipe"))                                                            # what a session may leave: a named pipe (it would stop a plain archive),
            write(os.path.join(where, "a name with\nmore than one line.txt"), "words\n")                        # a name of two lines, links that lead out or nowhere,
            os.symlink("/etc/hostname", os.path.join(where, "out"))                                             # a directory nobody may write
            os.symlink("nowhere", os.path.join(where, "dangling"))
            os.makedirs(os.path.join(where, "closed", "inner"))
            os.chmod(os.path.join(where, "closed"), 0o555)
        write(os.path.join(home, "r1", "something.txt"), "what was at home under that name\n")
        res = bring(node("copy"))                                                                               # the whole run comes home
        assert res["ok"] and res["units"] == 7 and res["mode"] == "light" and not res["removed"] and len(res["sha256"]) == 64, res
        assert open(os.path.join(home, "r1", "units.jsonl")).read() == "".join(lines) and not os.path.exists(os.path.join(home, "r1", "something.txt"))
        assert open(os.path.join(res["aside"], "something.txt")).read().startswith("what was at home")          # never over what was there: that is kept, aside
        assert os.listdir(os.path.join(home, "r1", "sessions", "t000")) == ["model.pdb"] and os.path.isdir(os.path.join(runs, "r1"))
        assert os.listdir(os.path.join(runs, ".outbox")) == []                                                  # the archive the node made is gone; the run is not
        kept = os.path.join(home, "r1", "sessions", "t000.private", "home")                                     # the agent program's own files come home also in a light copy
        assert open(os.path.join(kept, "a name with\nmore than one line.txt")).read() == "words\n" and not os.path.lexists(os.path.join(kept, "a pipe"))
        assert os.readlink(os.path.join(kept, "out")) == "/etc/hostname" and os.readlink(os.path.join(kept, "dangling")) == "nowhere" and os.path.isdir(os.path.join(kept, "closed", "inner"))
        assert os.access(os.path.join(kept, "closed"), os.W_OK) and not os.access(os.path.join(runs, "r1", "sessions", "t000.private", "home", "closed"), os.W_OK)   # at home it can be removed
        res = bring(node("copy"), full=True)                                                                    # everything: the working directories too, links as links
        assert res["ok"] and res["mode"] == "full" and os.path.islink(os.path.join(home, "r1", "sessions", "t000", "view")) and os.path.isdir(res["aside"]), res
        work = os.path.join(home, "r1", "sessions", "t000")
        assert os.readlink(os.path.join(work, "out")) == "/etc/hostname" and not os.path.lexists(os.path.join(work, "a pipe")) and os.path.isfile(os.path.join(work, "model.pdb"))
        res = bring(node("copy", remove_after_collect=True))                                                    # removed on the node only after it is home and verified
        assert res["ok"] and res["removed"] and not os.path.exists(os.path.join(runs, "r1")) and os.path.isfile(os.path.join(home, "r1", "summary.json")), res
        assert collect.verify(os.path.join(home, "r1"), expect) == (True, "", 7)
    finally:
        clean(d)


def test_a_run_that_cannot_be_brought_home_fails_and_is_fetched_when_put_back():
    needs_node()
    d = T.scratch("fleet_collect_fails")
    b = stand_ins(d)
    try:
        text = (f"[fleet]\nround = 0.2\ntimeout = 30\ngrace = 1.5\n\n[[nodes]]\nname = \"n1\"\nmode = \"native\"\ncheckout = \"{T.REPO}\"\nmin_free_gb = 0.01\n"
                f"{own_cores(d, 'n1')}\nrun = \"{b}/via n1\"\nfetch = \"{b}/FETCH n1 {{src}} {{dst}}\"\nruns = \"{d}/n1/runs\"\n")
        nf = write(os.path.join(d, "nodes.toml"), text.replace("FETCH", "cut"))
        jf = madeup_jobs(d, "model", '[[runs]]\nname = "r"\ntargets = ["M1", "M2"]\n')
        r = fleet(d, "run", "-c", jf, "--nodes", nf)
        assert r.returncode == 1 and "FAILED  r: it finished on n1 but could not be brought home" in r.stdout and "is not the one the node packed" in r.stdout, r.stdout + r.stderr
        assert not os.path.exists(os.path.join(d, "home", "r")) and os.path.isfile(os.path.join(d, "n1", "runs", "r", "summary.json"))
        write(nf, text.replace("FETCH", "copy"))                                                                # the transport is mended in the nodes file
        r = fleet(d, "requeue", "r")
        assert r.returncode == 0 and state(d)["parts"]["r"]["status"] == "finished", r.stdout + r.stderr       # it is finished there: to be fetched, not made again
        r = fleet(d, "run", "--nodes", nf)
        assert r.returncode == 0 and "1 of 1 runs done" in r.stdout and "started" not in r.stdout, r.stdout + r.stderr
        assert len(state(d)["parts"]["r"]["starts"]) == 1 and len(T.read_jsonl(os.path.join(d, "home", "r", "units.jsonl"))) == 3 and not attempts(d)
    finally:
        clean(d)


def one_node_behind_the_stand_ins(d, b, more=""):
    """A nodes file with the one node n1, reached through the stand-ins for ssh and scp (a run is packed, copied and unpacked)."""
    return write(os.path.join(d, "nodes.toml"), f"[fleet]\nround = 0.5\ntimeout = 30\ngrace = 1.5\n\n[[nodes]]\nname = \"n1\"\nmode = \"native\"\ncheckout = \"{T.REPO}\"\n"
                 f"min_free_gb = 0.01\n{own_cores(d, 'n1')}\nrun = \"{b}/via n1\"\nfetch = \"{b}/copy n1 {{src}} {{dst}}\"\nruns = \"{d}/n1/runs\"\n{more}")


KILLED = r'''"""`dfb ARGS`, killed at the moment a run is in its place at home and its node is about to be told (collect.bring, step 7)."""
import os
import signal
import sys

sys.path.insert(0, __REPO__)
from dfbench import cli
from dfbench.fleet import remote


def killed(node, name, archives_only=False):
    os.kill(os.getpid(), signal.SIGKILL)


remote.remove = killed
sys.exit(cli.main(sys.argv[1:]))
'''


def test_a_scheduler_killed_when_a_run_is_in_its_place_at_home_leaves_nothing_on_the_node():
    """Bringing a run home ends on its node: the archive is removed there, and the run too where `remove_after_collect`
    says so. A scheduler that was killed when the run was in its place at home and the node had not been told left both
    there for good: the next one found the run whole at home, took it as home, and never asked the node again. The step
    that puts a run in its place leaves a note of it, and the next scheduler does what was left."""
    needs_node()
    for remove in (True, False):
        d = T.scratch("fleet_killed_at_home")
        b = stand_ins(d)
        try:
            nf = one_node_behind_the_stand_ins(d, b, f"remove_after_collect = {'true' if remove else 'false'}\n")
            jf = madeup_jobs(d, "model", '[[runs]]\nname = "r"\ntargets = ["M1", "M2"]\n')
            script = write(os.path.join(d, "killed.py"), KILLED.replace("__REPO__", repr(T.REPO)))
            home, there = os.path.join(d, "home"), os.path.join(d, "n1", "runs")
            r = subprocess.run([sys.executable, script, "fleet", "run", "-c", jf, "--nodes", nf, "-o", home], cwd=d, env=dict(os.environ, PYTHONPATH=T.REPO, PYTHONDONTWRITEBYTECODE="1"),
                               capture_output=True, text=True, timeout=300)
            assert r.returncode == -signal.SIGKILL, (r.returncode, r.stdout[-2000:], r.stderr[-2000:])
            part = state(d)["parts"]["r"]
            assert part["status"] == "finished" and collect.verify(os.path.join(home, "r"), scheduler.expected(part["spec"]))[0], part      # in its place; the state does not say so yet
            assert os.listdir(os.path.join(there, ".outbox")) == ["r.light.tgz"] and os.path.isdir(os.path.join(there, "r")), "the test needs the node as the kill left it"
            r = fleet(d, "run", "--nodes", nf)                                                                  # the next scheduler
            assert r.returncode == 0 and "1 of 1 runs done" in r.stdout, r.stdout + r.stderr
            assert os.listdir(os.path.join(there, ".outbox")) == [] and os.path.isdir(os.path.join(there, "r")) is not remove, (os.listdir(there), r.stdout)
            part = state(d)["parts"]["r"]
            assert part["status"] == "home" and part["collected"]["mode"] == "light" and len(part["collected"]["sha256"]) == 64 and part["collected"]["removed_from_node"] is remove, part
            assert "r: home from n1 (3 units; light" in r.stdout and ("removed there" in r.stdout) is remove and "whole at home already" not in r.stdout, r.stdout
            assert os.listdir(os.path.join(home, ".fleet", "arrivals")) == [] and not os.path.exists(os.path.join(home, ".fleet", "aside"))      # the note went with the step; no second copy came
            assert len(part["starts"]) == 1 and not attempts(d)
        finally:
            clean(d)


def test_a_fuller_copy_that_is_wanted_when_a_bring_that_was_cut_is_taken_up_is_sent_for_after_it():
    """The test above, and the next scheduler is to bring runs home with everything (`--full`); the node gives no answer
    just then. The bring forgot the note of the light copy before it fetched the full one, and when that fetch failed
    nothing said any more that the node had yet to be told: the run was taken as found at home, the full copy was
    dropped without a word, and the archive and the run stayed on a node that removes what is home. The bring that was
    cut is taken to its end as it was begun, and the fuller copy is sent for like that of any run that is home: it
    comes when the node answers again, and is given up, and said to be, after five tries."""
    needs_node()
    for answers in (True, False):
        d = T.scratch("fleet_cut_then_full")
        b = stand_ins(d)
        try:
            nf = one_node_behind_the_stand_ins(d, b, "remove_after_collect = true\n")
            jf = madeup_jobs(d, "model", '[[runs]]\nname = "r"\ntargets = ["M1", "M2"]\n')
            script = write(os.path.join(d, "killed.py"), KILLED.replace("__REPO__", repr(T.REPO)))
            home, there = os.path.join(d, "home"), os.path.join(d, "n1", "runs")
            r = subprocess.run([sys.executable, script, "fleet", "run", "-c", jf, "--nodes", nf, "-o", home], cwd=d, env=dict(os.environ, PYTHONPATH=T.REPO, PYTHONDONTWRITEBYTECODE="1"),
                               capture_output=True, text=True, timeout=300)
            assert r.returncode == -signal.SIGKILL, (r.returncode, r.stdout[-2000:], r.stderr[-2000:])
            assert os.listdir(os.path.join(there, ".outbox")) == ["r.light.tgz"] and os.path.isdir(os.path.join(there, "r")), "the test needs the node as the kill left it"
            write(os.path.join(b, "n1.down"), "")                                                               # the node gives no answer just now
            r = fleet(d, "run", "--nodes", nf, "--full", "--once")                                              # the next scheduler: runs are to come home with everything
            part = state(d)["parts"]["r"]
            came = part.get("collected") or {}
            assert r.returncode == 0 and "whole at home already" not in r.stdout, r.stdout + r.stderr
            # the copy that is home is taken in as it was brought (the node cannot be told: said) ...
            assert came.get("mode") == "light" and len(came.get("sha256") or "") == 64 and came.get("removed_from_node") is False, part
            assert "r: home from n1 (3 units; light" in r.stdout and "its archive could NOT be removed there (no answer" in r.stdout, r.stdout
            assert os.listdir(os.path.join(home, ".fleet", "arrivals")) == []                                   # (the note went with the bring it was of)
            # ... and the full one is sent for, as the fuller copy of a run that is home
            assert (part["status"], part["collect"].get("full"), part["collect"].get("was_home")) == ("finished", True, True) and "r: its full copy is not home yet from n1" in r.stdout, \
                (part, r.stdout)
            if answers:
                os.remove(os.path.join(b, "n1.down"))
            r = fleet(d, "run", "--nodes", nf)
            part = state(d)["parts"]["r"]
            assert r.returncode == 0 and "1 of 1 runs done" in r.stdout and part["status"] == "home" and not part["collect"].get("full"), (r.stdout + r.stderr, part)
            if answers:                                                                                         # everything is home, and only then is the run gone there
                assert part["collected"]["mode"] == "full" and part["collected"]["removed_from_node"] is True and "r: home from n1 (3 units; full" in r.stdout, (part, r.stdout)
                assert os.path.islink(os.path.join(home, "r", "sessions", "t000", "view")) and not os.path.exists(os.path.join(there, "r")) and os.listdir(os.path.join(there, ".outbox")) == []
            else:                                                                                               # given up, and said: the copy at home stays, and so does the run on its node
                assert part["collected"]["mode"] == "light" and len(part["collected"]["sha256"]) == 64 and os.path.isdir(os.path.join(there, "r")), part
                assert "r: the full copy could not be fetched from n1 (packing on the node: no answer" in r.stdout and "the copy at home stays as it is" in r.stdout, r.stdout
            assert len(part["starts"]) == 1 and not attempts(d) and state(d)["runs"]["r"]["status"] == "done"
        finally:
            clean(d)
    assert ("Where a fuller copy is wanted by then (`--full`), the run stays on its node at that step, and the fuller copy is sent for like that of any run that is home "
            "without it") in flat(manual("Bringing runs home"))


def test_a_bring_that_was_cut_is_taken_up_as_it_was_begun():
    """The rule of the test above in collect.bring by itself: the bring of a light copy was cut before its last step (its
    note is left), on a node that removes what is home. Asked for the full copy now, bring does the last step of the
    copy that is home and says which one that is. It fetches no other in the same go, and it leaves the run on the
    node, where the full copy is still to be had: the bring after it fetches everything, and then the run goes."""
    needs_node()
    d = T.scratch("fleet_note_taken_up")
    b = stand_ins(d)
    try:
        ds, ag, runs, home = T.dataset(d), T.agent(d, "model"), os.path.join(d, "n1", "runs"), os.path.join(d, "home")
        r = T.dfb("run", "--name", "r1", "-a", ag, "-m", "none", "-d", ds, "--setting", "closed-book", "--evaluator", "none", "--minutes", "1", "--start-gap", "0", "-o", runs,
                  env=cores_of(d, "n1"))
        assert r.returncode == 0, r.stdout + r.stderr
        os.makedirs(home)
        expect = scheduler.expected(json.loads(json.dumps(jobs.make(name="r1", agent=ag, model="none", dataset=ds, setting="closed-book", evaluator="none", minutes=1))))
        node = nodes.parse(dict(nodes=[dict(name="n1", run=f"{b}/via n1", fetch=f"{b}/copy n1 {{src}} {{dst}}", mode="native", checkout=T.REPO, runs=runs, remove_after_collect=True)]))["nodes"][0]
        arrivals, outbox, work = os.path.join(home, ".fleet", "arrivals"), os.path.join(runs, ".outbox"), os.path.join(home, "r1", "sessions", "t000")
        bring = lambda full: collect.bring(node, "r1", home, expect, full, incoming=os.path.join(home, ".fleet", "incoming"), aside=os.path.join(home, ".fleet", "aside"), limit=60,  # noqa: E731
                                           arrivals=arrivals)
        kept = remote.remove

        def cut(node, name, archives_only=False):                                                               # the scheduler ends here: the last step is never made
            raise KeyboardInterrupt
        remote.remove = cut
        try:
            bring(False)
        except KeyboardInterrupt:
            pass
        finally:
            remote.remove = kept
        assert os.listdir(arrivals) == ["r1.json"] and os.listdir(outbox) == ["r1.light.tgz"] and os.path.isdir(os.path.join(runs, "r1")), "the test needs what a cut bring leaves"
        res = bring(True)                                                                                       # the bring that was cut, taken to its end
        assert res["ok"] and res["mode"] == "light" and res["removed"] is False and res["archive_left"] is None and len(res["sha256"]) == 64, res
        assert os.listdir(arrivals) == [] and os.listdir(outbox) == [] and os.path.isdir(os.path.join(runs, "r1")) and os.listdir(work) == ["model.pdb"], (os.listdir(runs), os.listdir(work))
        res = bring(True)                                                                                       # the full copy comes, and only then is the run removed on its node
        assert res["ok"] and res["mode"] == "full" and res["removed"] and os.listdir(arrivals) == [] and os.listdir(outbox) == [] and not os.path.exists(os.path.join(runs, "r1")), res
        assert os.path.islink(os.path.join(work, "view")) and collect.verify(os.path.join(home, "r1"), expect) == (True, "", 7)
    finally:
        clean(d)


def test_a_full_copy_asked_for_while_the_light_one_is_on_its_way_comes_home():
    """`dfb fleet collect --full RUN` while the light copy of RUN is being copied home. The command was told that the
    scheduler had taken the request up, and the request was dropped when the light copy arrived; on a node that removes
    what is home the run was gone by then, and its working directories could never be had. The run is not removed
    while the fuller copy is asked for, and that copy is fetched right after the light one."""
    needs_node()
    d = T.scratch("fleet_full_in_flight")
    b = stand_ins(d)
    try:
        write(os.path.join(b, "copy"), '#!/bin/bash\nhere=$(dirname "$0")\n'                                    # a copy that waits, the first time, until it is let go
              'if [ ! -e "$here/first" ]; then touch "$here/first"; for k in $(seq 900); do [ -e "$here/go" ] && break; sleep 0.1; done; fi\nexec cp "$2" "$3"\n')
        nf = one_node_behind_the_stand_ins(d, b, "remove_after_collect = true\n")
        jf = madeup_jobs(d, "model", '[[runs]]\nname = "r"\ntargets = ["M1", "M2"]\n')
        p = fleet(d, "run", "-c", jf, "--nodes", nf, wait=False)
        until(lambda: os.path.exists(os.path.join(b, "first")), why="the light copy on its way")
        r = fleet(d, "collect", "--full", "r")
        assert r.returncode == 0 and "has taken it up" in r.stdout, r.stdout + r.stderr
        write(os.path.join(b, "go"), "")
        assert ended(p) == 0
        part, home = state(d)["parts"]["r"], os.path.join(d, "home", "r")
        assert part["status"] == "home" and part["collected"]["mode"] == "full" and part["collected"]["removed_from_node"] is True and state(d)["runs"]["r"]["status"] == "done", part
        assert os.path.islink(os.path.join(home, "sessions", "t000", "view")) and not os.path.exists(os.path.join(d, "n1", "runs", "r"))      # everything is home, and only then gone there
        came = [e["text"] for e in events(d) if e["event"] == "home"]
        assert len(came) == 2 and "; light" in came[0] and "removed there" not in came[0] and "; full" in came[1] and "removed there" in came[1], came
        assert "Asked for while the lighter copy of the run is on its way, the full one is fetched right after it, and the run is not removed from its node in between" \
            in flat(manual("Bringing runs home"))
    finally:
        clean(d)


def test_full_is_kept_in_the_state_as_the_nodes_file_is():
    """`dfb fleet run --full` brings runs home with the sessions' working directories. The option was the one scheduler's
    that was given it: started again without it (`dfb fleet run --nodes FILE`, which goes on with the runs of the
    state; a round from a timer), the scheduler brought the runs that were left home light, and a node that removes
    what is home lost their working directories for good. It is kept in the state, as the nodes file is, until
    `--no-full`."""
    needs_node()
    d = T.scratch("fleet_full_kept")
    try:
        nf = nodes_file(d, n=1, node="remove_after_collect = true")
        jf = madeup_jobs(d, "slow:2", '[[runs]]\nname = "r"\ntargets = ["M1", "M2"]\n')
        r = fleet(d, "run", "-c", jf, "--nodes", nf, "--full", "--once")                                        # one round: the run is started; it comes home under a later scheduler
        st = state(d)
        assert r.returncode == 0 and st.get("full") is True and st["parts"]["r"]["status"] in ("starting", "running"), (r.stdout + r.stderr, st.get("full"), st.get("parts"))
        assert "with the sessions' working directories (--full)" in fleet(d, "status").stdout
        r = fleet(d, "run", "--nodes", nf)                                                                      # without the option: what the state holds
        assert r.returncode == 0 and "1 of 1 runs done" in r.stdout and "--full was given to this state before" in r.stdout, r.stdout + r.stderr
        part = state(d)["parts"]["r"]
        assert part["collected"]["mode"] == "full" and part["collected"]["removed_from_node"] and os.path.islink(os.path.join(d, "home", "r", "sessions", "t000", "view")), part
        more = write(os.path.join(d, "more.toml"), open(jf).read().replace('name = "r"', 'name = "q"'))
        r = fleet(d, "run", "-c", more, "--nodes", nf, "--no-full")                                             # ... until it is taken back
        st = state(d)
        assert r.returncode == 0 and "2 of 2 runs done" in r.stdout and st["full"] is False and st["parts"]["q"]["collected"]["mode"] == "light", (r.stdout + r.stderr, st["parts"]["q"])
        assert os.listdir(os.path.join(d, "home", "q", "sessions", "t000")) == ["model.pdb"] and "--full" not in fleet(d, "status").stdout
        assert "kept in the state, as the nodes file is: a scheduler that is started again on it without the option does the same, until `--no-full`" in flat(manual("The commands"))
    finally:
        clean(d)


def test_what_a_merge_that_was_cut_left_is_removed_when_the_run_is_put_together():
    """run.merge writes the whole beside its place (RUN.merging.N) and gives it its name at the end. A scheduler that was
    killed in between left that directory at home for good, and the tables listed it as a copy of the run. It goes
    when the run is put together. One of a process that is alive is left alone: a `dfb merge` by hand may be at work."""
    needs_node()
    d = T.scratch("fleet_merge_left")
    gone, at_work = subprocess.Popen(["true"]), subprocess.Popen(["sleep", "600"])                              # a process that is no more, and one that is alive
    gone.wait()
    try:
        nf = nodes_file(d)
        jf = madeup_jobs(d, "model", '[[runs]]\nname = "whole"\nsplit = true\n')
        home = os.path.join(d, "home")
        left, alive = os.path.join(home, f"whole.merging.{gone.pid}"), os.path.join(home, f"whole.merging.{at_work.pid}")
        for path in (left, alive, os.path.join(home, "whole.merging.aside"), os.path.join(home, "other.merging.1")):      # (the last two: not of this run's merge)
            write(os.path.join(path, "sessions", "note.txt"), "what a merge that was cut left\n")
        r = fleet(d, "run", "-c", jf, "--nodes", nf)
        assert r.returncode == 0 and "whole is split into 3 parts" in r.stdout and "1 of 1 runs done" in r.stdout, r.stdout + r.stderr
        assert sorted(x for x in os.listdir(home) if not x.startswith(".")) == sorted(["whole", "whole_part1of3", "whole_part2of3", "whole_part3of3", os.path.basename(alive),
                                                                                       "whole.merging.aside", "other.merging.1"]), os.listdir(home)
        assert scheduler.left_by_merge(os.path.join(home, "whole")) == []                                       # (the rule by itself: only what a process that is no more left)
        os.makedirs(left)
        assert scheduler.left_by_merge(os.path.join(home, "whole")) == [left]
    finally:
        at_work.kill()
        at_work.wait()
        clean(d)


def test_the_whole_of_a_split_run_is_linked_to_what_its_parts_bring_home_later():
    """A split run comes home light: a part has no working directory for a session without a model, and the whole, whose
    sessions are links into its parts, has none either. `dfb fleet collect --full` then brings the parts home with
    everything, and the whole had no way to what came: it was right as it stood, and was left as it stood. It is given
    the links it lacks. It is not put together a second time: a session that was run again by hand in the whole has
    its lines there and nowhere else, and stays as it is."""
    needs_node()
    d = T.scratch("fleet_split_full")
    try:
        nf = nodes_file(d)
        ds, ag = T.dataset(d), T.agent(d, "plan", plan={"M4": "none", "M6": "none", "*": "model"})
        jf = write(os.path.join(d, "jobs.toml"), f'[[runs]]\nname = "whole"\nagent = "{ag}"\nmodel = "none"\ndataset = "{ds}"\nsetting = "closed-book"\nevaluator = "none"\n'
                   'minutes = 1\nstart_gap = 0\nsplit = true\n')
        r = fleet(d, "run", "-c", jf, "--nodes", nf)
        assert r.returncode == 0 and "1 of 1 runs done" in r.stdout, r.stdout + r.stderr
        home = os.path.join(d, "home")
        whole, units = os.path.join(home, "whole", "sessions"), os.path.join(home, "whole", "units.jsonl")
        assert not os.path.lexists(os.path.join(whole, "t003")) and not os.path.lexists(os.path.join(whole, "t005"))      # M4, M6: no model, so no working directory in a light copy
        T.set_plan(ag, {"*": "model"})                                                                          # M4 is run again by hand in the whole (the manual's way), and leaves a model now
        again = T.dfb("run", "--name", "whole", "-a", ag, "-m", "none", "-d", ds, "--setting", "closed-book", "--evaluator", "none", "--minutes", "1", "--start-gap", "0",
                      "--again", "M4", "--why", "its session left no model", "-o", home, env=cores_of(d, "here"))
        assert again.returncode == 0, again.stdout + again.stderr
        assert {x["unit"]: x for x in T.read_jsonl(units)}["M4-D1"]["model"] and os.path.isdir(os.path.join(whole, "t003")) and not os.path.islink(os.path.join(whole, "t003"))
        before = sorted(os.listdir(whole)), open(units).read()
        r = fleet(d, "collect", "--full", "whole")
        st = state(d)
        assert r.returncode == 0 and st["runs"]["whole"]["status"] == "done" and all(st["parts"][x]["collected"]["mode"] == "full" for x in st["runs"]["whole"]["parts"]), r.stdout + r.stderr
        # the working directory of the session without a model can be reached through the whole now ...
        there = os.path.join(home, "whole_part3of3", "sessions", "t005")
        assert os.path.isdir(there) and os.path.islink(os.path.join(whole, "t005")) and os.path.realpath(os.path.join(whole, "t005")) == os.path.realpath(there), os.listdir(whole)
        assert not os.path.isabs(os.readlink(os.path.join(whole, "t005")))                                      # (by its place beside the whole, as the links of a merge are)
        # ... and nothing else of the whole was touched: the session that was run again in it is its own, with its lines
        assert sorted(os.listdir(whole)) == sorted(before[0] + ["t005"]) and open(units).read() == before[1], (sorted(os.listdir(whole)), before[0])
        assert not os.path.islink(os.path.join(whole, "t003")) and os.path.realpath(os.path.join(whole, "t003.trace.attempt1")).startswith(os.path.realpath(os.path.join(home, "whole_part1of3")))
        assert [e["text"] for e in events(d) if e["event"] == "linked"] == ["whole: 1 more of what the sessions of its parts left can be reached through it now (a part came home again with more)"]
        assert scheduler.link_parts(home, "whole", st["runs"]["whole"]["parts"]) == 0                           # (asked again, there is nothing to add)
        assert "the whole is given links to what they hold now; it is not put together a second time" in flat(manual("Bringing runs home"))
    finally:
        clean(d)


# ------------------------------------------------------------------------------------------------ one scheduler; errors; stopping
def test_two_schedulers_on_one_state_the_second_is_refused():
    needs_node()
    d = T.scratch("fleet_two_schedulers")
    try:
        nf = nodes_file(d, n=1)
        jf = madeup_jobs(d, "slow:10", '[[runs]]\nname = "s"\ntargets = ["M1", "M2"]\n')
        st = State(os.path.join(d, "home", ".fleet"))
        p = fleet(d, "run", "-c", jf, "--nodes", nf, wait=False)
        holder = until(lambda: st.holder(), why="the first scheduler's lock")
        until(lambda: state(d).get("parts", {}).get("s", {}).get("status") == "running", why="the run under way")
        r = fleet(d, "run", "-c", jf, "--nodes", nf)
        assert r.returncode != 0 and "another scheduler works on this state" in r.stderr and f"process {holder['pid']} " in r.stderr, r.stdout + r.stderr
        assert "give this one another --state (each state counts the limits of the nodes file over its own runs only" in r.stderr      # what running beside it means for a limit
        assert p.poll() is None and "a scheduler is at work" in fleet(d, "status").stdout
        r = fleet(d, "run", "-c", jf, "--nodes", nf, "--state", os.path.join(d, "other-state"), "--dry-run")    # another state beside it is another matter
        assert r.returncode == 0, r.stdout + r.stderr
        r = fleet(d, "stop")                                                                                    # the scheduler ends; nothing is ended on the node
        assert r.returncode == 0 and "has taken it up" in r.stdout, r.stdout + r.stderr
        assert ended(p) == 3 and st.holder() is None
        assert state(d)["parts"]["s"]["status"] == "running" and not os.path.exists(os.path.join(d, "n1", "runs", "s", "summary.json")) and processes_of(os.path.join(d, "n1", "runs"))
        assert "no scheduler is at work on this state" in fleet(d, "stop").stdout
        r = fleet(d, "run", "-c", jf, "--nodes", nf)                                                            # the same command again takes the run up where it is
        assert r.returncode == 0 and "1 of 1 runs done" in r.stdout, r.stdout + r.stderr
        assert len(state(d)["parts"]["s"]["starts"]) == 1 and not attempts(d)
    finally:
        clean(d)


def test_a_round_that_ends_with_an_error_does_not_end_the_scheduler():
    needs_node()
    d = T.scratch("fleet_round_error")
    try:
        nf = nodes_file(d, n=1)
        jf = madeup_jobs(d, "model", '[[runs]]\nname = "x{k}"\nattempts = 2\ntargets = ["M1", "M2"]\n')
        st, said = State(os.path.join(d, "home", ".fleet")), []
        st.lock()
        try:
            s = scheduler.Scheduler(st, nf, os.path.join(d, "home"), say=said.append)
            s.add(fleet_cli.read_jobs(jf))
            whole, rounds = s.collections, []

            def breaks():
                rounds.append(1)
                if len(rounds) in (2, 3):
                    raise ZeroDivisionError("made up, in the middle of a round")
                return whole()

            s.collections = breaks
            assert s.loop() == 0
        finally:
            st.unlock()
        assert len(rounds) > 3 and all(r["status"] == "done" for r in state(d)["runs"].values())
        errors = open(os.path.join(d, "home", ".fleet", "errors.log")).read()
        assert errors.count("ZeroDivisionError: made up, in the middle of a round") == 2 and "Traceback" in errors
        assert sum("a round ended with an error" in x for x in said) == 1 and [e["event"] for e in events(d)].count("crash") == 1
        assert all(len(p["starts"]) == 1 for p in state(d)["parts"].values()) and not attempts(d)
    finally:
        clean(d)


def test_runs_are_ended_on_their_nodes_and_put_back():
    needs_node()
    d = T.scratch("fleet_stop_runs")
    try:
        nf = nodes_file(d, n=1)
        jf = madeup_jobs(d, "slow:3", '[[runs]]\nname = "a"\ntargets = ["M1", "M2", "M3", "M4"]\n\n[[runs]]\nname = "b"\ntargets = ["M5"]\n')
        there = os.path.join(d, "n1", "runs", "a")
        p = fleet(d, "run", "-c", jf, "--nodes", nf, wait=False)
        until(lambda: len(processes_of(there)) >= 3 and os.path.exists(os.path.join(there, "sessions", "t000", "started.txt")), why="the sessions of a under way")
        mine = processes_of(there)
        r = fleet(d, "stop", "a")                                                                               # asked of the scheduler at work
        assert r.returncode == 0, r.stdout + r.stderr
        until(lambda: state(d)["parts"]["a"]["status"] == "stopped", why="the end of a's worker")
        assert not [pid for pid in mine if T.alive(pid)] and not processes_of(there)                            # the worker and its sessions are gone
        assert ended(p) == 0                                                                                    # b had the node then, and the scheduler ended: nothing left to do
        st = state(d)
        assert st["runs"]["a"]["status"] == "stopped" and st["runs"]["b"]["status"] == "done" and not os.path.exists(os.path.join(there, "summary.json"))
        assert "stopped:" in fleet(d, "status").stdout
        r = fleet(d, "run", "-c", jf, "--nodes", nf)                                                            # a stopped run stays stopped
        assert r.returncode == 0 and state(d)["runs"]["a"]["status"] == "stopped" and len(state(d)["parts"]["a"]["starts"]) == 1, r.stdout + r.stderr
        r = fleet(d, "requeue", "a")                                                                            # no scheduler at work: done by the command itself
        assert r.returncode == 0 and state(d)["parts"]["a"]["status"] == "queued" and state(d)["parts"]["a"]["prefer"] == "n1", r.stdout + r.stderr
        r = fleet(d, "run", "--nodes", nf)
        assert r.returncode == 0 and "2 of 2 runs done" in r.stdout, r.stdout + r.stderr
        part = state(d)["parts"]["a"]
        assert [x["why"] for x in part["starts"]] == ["first start", "it continues there"] and part["restarts"] == 0, part["starts"]
        assert len(T.read_jsonl(os.path.join(d, "home", "a", "units.jsonl"))) == 5 and len(T.read_json(os.path.join(d, "home", "a", "run.json"))["starts"]) == 2
        assert os.path.exists(os.path.join(there, "sessions", "t000.trace.attempt1"))                           # the sessions that were ended started again from nothing
    finally:
        clean(d)


# ------------------------------------------------------------------------------------------------ on a node; through docker; for other schedulers
def test_node_status_and_node_stop_on_a_node():
    """What the scheduler asks of a node, asked by hand: a run's state from its own files, a second start refused, a worker ended."""
    needs_node()
    d = T.scratch("fleet_node_side")
    try:
        ds, slow, long = T.dataset(d), T.agent(d, "slow:3"), T.agent(d, "slow:60")
        node = nodes.parse(dict(nodes=[dict(name="n1", run="local", mode="native", checkout=T.REPO, runs=os.path.join(d, "runs"),
                                            env=cores_of(d, "n1"))]))["nodes"][0]
        spec = lambda name, agent: json.loads(json.dumps(jobs.make(name=name, agent=agent, model="none", dataset=ds, setting="closed-book", evaluator="none", minutes=1,
                                                                    start_gap=0, targets="M1,M2", n_concurrent=2)))
        ask = lambda names=(), **k: remote.read_status(node, remote.ask(node, remote.status(node, names, **k)))
        before = ask()
        assert before["node"]["cores"] == 2 and before["node"]["free"] == 2 and before["node"]["version"] and before["runs"] == {}
        script, line = remote.worker(node, spec("r", slow))
        assert remote.ask(node, script).ok is True
        again = remote.ask(node, script)
        assert again.ok is False and again.code == remote.ALREADY, again                                        # a second start of the same run is refused
        until(lambda: (ask(["r"])["runs"]["r"].get("sessions") or 0) == 2, why="the two sessions")
        f = ask(["r", "absent"])
        assert f["runs"]["r"]["alive"] is True and f["runs"]["r"]["exists"] and not f["runs"]["r"]["summary"] and f["runs"]["r"]["ended"] == 0, f["runs"]
        with open(f"/proc/{int(open(os.path.join(d, 'runs', 'r', '.fleet.pid')).read())}/cmdline", "rb") as c:
            assert c.read().split(b"\0")[0] == b"dfb:r"                                                         # the worker goes by its run's name in the process list
        assert f["runs"]["absent"]["exists"] is False and f["runs"]["absent"]["alive"] is None and f["node"]["free"] == 0
        until(lambda: ask(["r"])["runs"]["r"]["summary"] and not ask(["r"])["runs"]["r"]["alive"], why="the end of the run")
        r = ask(everything=True)["runs"]["r"]
        assert (r["targets"], r["scored"], r["units"], r["sessions"], r["ended"], r["with_model"], r["attempts"]) == (2, 2, 3, 2, 2, 2, 0), r
        text = T.dfb("node-status", "r", "absent", "--node", "-o", os.path.join(d, "runs")).stdout
        assert "r: finished; 2 of 2 targets scored (3 units), 2 of 2 sessions started have ended, 2 with a model" in text and "absent: not here" in text and "session cores" in text, text
        can = ask(can=[[ds, "closed-book", slow, []], ["no-such-dataset", "closed-book", slow, []]])["node"]["can"]
        assert can[0]["lacks"] == [] and can[1]["lacks"], can                                                    # what a kind of run lacks here: the worker's own check
        assert remote.ask(node, remote.worker(node, spec("long", long))[0]).ok is True
        there = os.path.join(d, "runs", "long")
        until(lambda: len(processes_of(there)) >= 3 and os.path.exists(os.path.join(there, "sessions", "t001", "started.txt")), why="the sessions of the long run")
        mine = processes_of(there)
        assert ask(["long"])["runs"]["long"]["alive"] is True
        stopped = remote.ask(node, remote.stop(node, "long"))
        assert stopped.ok is True and json.loads(stopped.out.strip().splitlines()[-1])["alive"] is False, stopped
        assert not [pid for pid in mine if T.alive(pid)] and not processes_of(there) and ask(["long"])["runs"]["long"]["alive"] is False
        assert "worker.log" in os.listdir(there) and "no worker alive" in T.dfb("node-status", "long", "-o", os.path.join(d, "runs")).stdout
    finally:
        clean(d)


DOCKER = r'''#!/usr/bin/env python3
"""A stand-in for docker, for the tests of the fleet: a "container" is a process of this machine, the image's `dfb` is the
checkout's, and what is mounted at /runs is where `-o /runs` writes. It knows the few commands the fleet gives."""
import os
import shutil
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BOX, REPO, args = os.path.join(HERE, "containers"), "__REPO__", sys.argv[1:]


def pid_of(name):
    try:
        return int(open(os.path.join(BOX, name, "pid")).read())
    except (OSError, ValueError):
        return None


def up(name):
    try:
        with open(f"/proc/{pid_of(name)}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] not in ("Z", "X", "x")      # (one that has ended: Z, and X while it is taken off the table)
    except OSError:
        return False


def names():
    return sorted(os.listdir(BOX)) if os.path.isdir(BOX) else []


if args[:1] == ["ps"]:
    print("\n".join(n for n in names() if "-a" in args or up(n)))
elif args[:2] == ["image", "inspect"]:
    print("sha256:stand-in-for-" + args[-1])
elif args[:1] == ["inspect"]:
    sys.exit(0 if args[-1] in names() else 1)
elif args[:1] == ["logs"]:
    sys.stdout.write(open(os.path.join(BOX, args[-1], "log")).read() if args[-1] in names() else "")
    sys.exit(0 if args[-1] in names() else 1)
elif args[:1] == ["rm"]:
    if args[-1] not in names() or up(args[-1]):
        sys.exit(f"Error: cannot remove {args[-1]}: no such container, or it is running")
    shutil.rmtree(os.path.join(BOX, args[-1]))
elif args[:1] == ["kill"]:
    if not up(args[-1]):
        sys.exit(f"Error: {args[-1]} is not running")
    os.kill(pid_of(args[-1]), signal.SIGTERM)          # everything in a container ends with it: the worker is asked, as its first process would be
    for _ in range(100):
        if not up(args[-1]):
            break
        time.sleep(0.1)
    else:
        os.killpg(pid_of(args[-1]), signal.SIGKILL)
elif args[:1] == ["run"]:
    detach, name, mounts, env, k = False, None, {}, dict(os.environ), 1
    while args[k].startswith("-"):
        if args[k] in ("-d", "--rm"):
            detach = detach or args[k] == "-d"
            k += 1
            continue
        if args[k] not in ("--name", "--network", "--user", "--group-add", "-v", "-e"):      # (--group-add: the group of the node's Docker socket, for a
            sys.exit(f"the stand-in for docker does not know {args[k]}")                        # container that is asked whether it could start session containers)
        value = args[k + 1]
        if args[k] == "--name":
            name = value
        elif args[k] == "-v":
            mounts[value.split(":")[1]] = value.split(":")[0]
        elif args[k] == "-e" and "=" in value:
            env[value.split("=", 1)[0]] = value.split("=", 1)[1]
        k += 2
    command = [os.path.join(REPO, "dfb")] + [mounts.get(x, x) for x in args[k + 1:]]
    if not detach:
        sys.exit(subprocess.run(command, env=env).returncode)
    if name in names():
        print(f'docker: Error response from daemon: Conflict. The container name "/{name}" is already in use.', file=sys.stderr)
        sys.exit(125)
    os.makedirs(os.path.join(BOX, name))
    p = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL, stdout=open(os.path.join(BOX, name, "log"), "w"), stderr=subprocess.STDOUT, start_new_session=True)
    with open(os.path.join(BOX, name, "pid"), "w") as f:
        f.write(str(p.pid))
    print("0123456789ab")
else:
    sys.exit(f"the stand-in for docker does not know: {args}")
'''


def test_a_node_that_runs_its_workers_through_docker():
    """A node of mode "docker", with a program that stands in for docker (there is none here): the lines the fleet gives it start,
    see, start again, pack and remove "containers" under the runs' names."""
    needs_node()
    d = T.scratch("fleet_docker")
    try:
        docker = write(os.path.join(d, "bin", "docker"), DOCKER.replace("__REPO__", T.REPO))
        os.chmod(docker, 0o755)
        dk = lambda *a: subprocess.run([docker, *a], capture_output=True, text=True, timeout=60)
        text = (f"[fleet]\nround = 0.5\ntimeout = 30\ngrace = 1.5\n\n[defaults]\nrun = \"local\"\nmode = \"docker\"\nimage = \"bench:test\"\ndocker = \"{docker}\"\nmin_free_gb = 0.01\n"
                "remove_after_collect = true\n" + "".join(f"\n[[nodes]]\nname = \"{n}\"\nruns = \"{d}/{n}/runs\"\n{own_cores(d, n)}\n" for n in ("d1", "d2")))
        nf = write(os.path.join(d, "nodes.toml"), text)
        jf = madeup_jobs(d, "slow:2", '[[runs]]\nname = "kk"\ntargets = ["M1", "M2", "M3", "M4"]\n\n[[runs]]\nname = "x{k}"\nattempts = 2\ntargets = ["M1", "M2"]\n')
        r = fleet(d, "check", "--nodes", nf)
        assert r.returncode == 0 and "d1: answers; docker, image bench:test (sha256:stand-in-for)" in r.stdout and "sandbox: works" in r.stdout, r.stdout + r.stderr
        p = fleet(d, "run", "-c", jf, "--nodes", nf, wait=False)

        def scored():
            node = state(d).get("parts", {}).get("kk", {}).get("node")
            units = os.path.join(d, node or "", "runs", "kk", "units.jsonl")
            return {x["target"] for x in T.read_jsonl(units)} if node and os.path.exists(units) else set()

        until(lambda: len(scored()) >= 2 and "kk" in dk("ps", "--format", "{{.Names}}").stdout.split(), why="two targets of kk scored, its container up")
        refused = dk("run", "-d", "--name", "kk", "bench:test", "run")
        assert refused.returncode == 125 and "already in use" in refused.stderr                                 # a second container of a run's name is refused
        assert dk("kill", "kk").returncode == 0                                                                  # the container ends in the middle (a daemon that was restarted, a reboot)
        assert ended(p) == 0
        st = state(d)
        part = st["parts"]["kk"]
        assert all(run["status"] == "done" for run in st["runs"].values()) and part["restarts"] == 1 and part["mode"] == "docker"
        assert [x["why"] for x in part["starts"]] == ["first start", "its worker was gone"] and part["starts"][0]["image"] == "bench:test"
        assert part["starts"][0]["image_id"].startswith("sha256:stand-in")
        assert part["command"].startswith(f"{docker} run -d --name kk --network host --user ") and f"-v {d}/{part['node']}/runs:/runs" in part["command"]
        assert "-e SESSION_CORES=2" in part["command"] and " bench:test run --name kk " in part["command"] and part["command"].endswith("-o /runs")
        assert "docker.sock" not in part["command"] and "--group-add" not in part["command"], "the worker of a run that asks for no session containers is not given the node's Docker"
        units = T.read_jsonl(os.path.join(d, "home", "kk", "units.jsonl"))
        assert len(units) == 5 and len({u["unit"] for u in units}) == 5
        assert open(os.path.join(d, "home", "kk", "worker.log")).read().count("task text") == 2                 # what both containers printed came home with the run
        record = T.read_json(os.path.join(d, "home", "kk", "fleet.json"))["parts"][0]
        assert record["collected"]["removed_from_node"] is True and record["mode"] == "docker"
        assert not os.path.exists(os.path.join(d, part["node"], "runs", "kk")) and dk("ps", "-a").stdout.split() == []    # removed there once home and verified: files and containers
        assert not processes_of(os.path.join(d, "d1")) and not processes_of(os.path.join(d, "d2"))
    finally:
        clean(d)


def test_export_for_a_scheduler_of_your_own():
    d = T.scratch("fleet_export")
    jf = write(os.path.join(d, "jobs.toml"), '[defaults]\nagent = "claude-code"\nmodel = "vertex/claude-fable-5-2"\ndataset = "casp16"\n\n'
               '[[runs]]\nname = "a_{setting}"\nsetting = ["open-book", "closed-book"]\nn_concurrent = 24\nstart_gap = 30\nenv = {GOOGLE_CLOUD_LOCATION = "us"}\n\n'
               '[[runs]]\nname = "b"\nsubset = "v0"\n')
    r = fleet(d, "export", "-c", jf, "--format", "shell")
    lines = [x for x in r.stdout.splitlines() if x and not x.startswith("#")]
    assert r.returncode == 0 and len(lines) == 3 and r.stdout.startswith("#!/bin/bash\n"), r.stdout + r.stderr
    assert "./dfb run --name a_open-book --agent claude-code --model vertex/claude-fable-5-2 --dataset casp16 --setting open-book" in lines[0] and "GOOGLE_CLOUD_LOCATION=us" in lines[0]
    assert "--n-concurrent 24" in lines[0] and "--start-gap 30" in lines[0] and "--subset v0" in lines[2] and "merge" not in r.stdout
    assert subprocess.run(["bash", "-n"], input=r.stdout, text=True, capture_output=True).returncode == 0       # a script a shell takes
    r = fleet(d, "export", "-c", jf, "--format", "slurm", "--shards", "2", "--program", "./dfb --docker", "-o", "/shared/runs")
    out = r.stdout
    assert r.returncode == 0 and "#SBATCH --array=1-6\n" in out and "#SBATCH --exclusive\n" in out and "#SBATCH --time=0-" in out, out + r.stderr
    tasks = [x.strip() for x in out.splitlines() if x.strip()[:2] in ("1)", "2)", "3)", "4)", "5)", "6)")]
    assert len(tasks) == 6 and tasks[0].startswith("1) ") and "./dfb --docker run --name a_open-book_part1of2 " in tasks[0] and "--shard 1/2 " in tasks[0] + " ", tasks[0]
    assert tasks[0].endswith("-o /shared/runs ;;") and "--n-concurrent 12" in tasks[0] and "--name b_part2of2 " in tasks[5] and "--shard 2/2" in tasks[5] and "--n-concurrent" not in tasks[5]
    assert "#   ./dfb --docker merge a_open-book a_open-book_part1of2 a_open-book_part2of2" in out and "#   ./dfb --docker merge b b_part1of2 b_part2of2" in out
    assert subprocess.run(["bash", "-n"], input=out, text=True, capture_output=True).returncode == 0
    items = export.lines(fleet_cli.read_jobs(jf), 4)
    assert [x["targets"] for x in items if x["run"] == "b"] == [5, 5, 5, 5] and sum(x["targets"] for x in items if x["run"] == "a_open-book") == 53
    assert all(export.minutes_needed(x) > x["spec"]["minutes"] for x in items)
    r = fleet(d, "export", "-c", jf, "--format", "shell", "--only", "nothing-of-that-name")
    assert r.returncode != 0 and "no run left to export" in r.stderr


def test_one_round_at_a_time_with_the_options_of_dfb_run_and_a_full_copy_later():
    needs_casp16()
    d = T.scratch("fleet_once")
    try:
        text = (f"[fleet]\nround = 0.5\ntimeout = 30\ngrace = 1.5\n\n[defaults]\nrun = \"local\"\nmode = \"native\"\ncheckout = \"{T.REPO}\"\nmin_free_gb = 0.01\n"
                f"\n[[nodes]]\nname = \"n1\"\nruns = \"{d}/n1/runs\"\n{own_cores(d, 'n1')}\n\n[[nodes]]\nname = \"n2\"\nruns = \"{d}/n2/runs\"\nready = false\n"
                f"\n[[nodes]]\nname = \"n3\"\nruns = \"{d}/n3/runs\"\nsessions = 1\n{own_cores(d, 'n3')}\n")
        nf = write(os.path.join(d, "nodes.toml"), text)
        r = fleet(d, "run", "-a", "baseline-extended", "-m", "none", "--setting", "closed-book", "--evaluator", "none", "--minutes", "1", "--start-gap", "0",
                  "--targets", ",".join(SHORT[:3]), "-k", "2", "--name", "o_r{k}", "--nodes", nf, "--once")          # the options of `dfb run` instead of a job file; one round
        assert r.returncode == 0 and r.stdout.count("started o_r") == 2, r.stdout + r.stderr
        st = state(d)
        assert {n: (p["node"], p["sessions"]) for n, p in st["parts"].items()} == {"o_r1": ("n1", 2), "o_r2": ("n3", 1)}, st["parts"]   # not on n2 (set aside); one session at a time on n3
        assert "--n-concurrent 1 " in st["parts"]["o_r2"]["command"] and State(os.path.join(d, "home", ".fleet")).holder() is None
        for _ in range(60):                                                                                     # a round at a time, each a process of its own
            r = fleet(d, "run", "--nodes", nf, "--once")
            assert r.returncode == 0 and "started" not in r.stdout, r.stdout + r.stderr
            if all(run["status"] == "done" for run in state(d)["runs"].values()):
                break
            time.sleep(0.3)
        st = state(d)
        assert all(run["status"] == "done" for run in st["runs"].values()) and all(len(p["starts"]) == 1 for p in st["parts"].values()) and not attempts(d)
        assert not os.path.exists(os.path.join(d, "n2", "runs", "o_r1")) and not os.path.exists(os.path.join(d, "n2", "runs", "o_r2"))
        home = os.path.join(d, "home", "o_r1")
        assert os.listdir(os.path.join(home, "sessions", "t008")) == ["model.pdb"] and st["parts"]["o_r1"]["collected"]["mode"] == "light"
        r = fleet(d, "collect", "--full", "o_r1")                                                               # later: everything of one run, the working directories too
        assert r.returncode == 0, r.stdout + r.stderr
        st = state(d)
        assert st["parts"]["o_r1"]["collected"]["mode"] == "full" and st["parts"]["o_r2"]["collected"]["mode"] == "light" and st["runs"]["o_r1"]["status"] == "done"
        assert os.path.islink(os.path.join(home, "sessions", "t008", "view")) and len(T.read_jsonl(os.path.join(home, "units.jsonl"))) == 3
        was = st["parts"]["o_r1"]["collected"]["was_there"]                                                     # the lighter copy was not written over: it is kept aside
        assert was.startswith(os.path.join(d, "home", ".fleet", "aside")) and os.listdir(os.path.join(was, "sessions", "t008")) == ["model.pdb"]
        assert sorted(x for x in os.listdir(os.path.join(d, "home")) if not x.startswith(".")) == ["o_r1", "o_r2"]     # and not beside the runs, where it would look like one
        assert fleet(d, "collect").returncode == 0 and all(len(p["starts"]) == 1 for p in state(d)["parts"].values())
    finally:
        clean(d)


def test_a_node_that_writes_into_the_home_directory_is_not_copied():
    """This machine as a node whose runs directory is home itself: its runs are verified where they are."""
    needs_node()
    d = T.scratch("fleet_in_place")
    try:
        home = os.path.join(d, "home")
        nf = write(os.path.join(d, "nodes.toml"), f"[fleet]\nround = 0.5\ngrace = 1.5\n\n[[nodes]]\nname = \"here\"\nrun = \"local\"\nmode = \"native\"\ncheckout = \"{T.REPO}\"\n"
                   f"min_free_gb = 0.01\n{own_cores(d, 'here')}\nruns = \"{home}\"\nremove_after_collect = true\n")
        jf = madeup_jobs(d, "model", '[[runs]]\nname = "p{k}"\nattempts = 2\ntargets = ["M1", "M2"]\n')
        r = fleet(d, "run", "-c", jf, "--nodes", nf)
        assert r.returncode == 0 and "2 of 2 runs done" in r.stdout and "in place" in r.stdout, r.stdout + r.stderr
        st = state(d)
        assert all(p["collected"]["mode"] == "in place" and not p["collected"]["removed_from_node"] for p in st["parts"].values())
        assert len(os.listdir(os.path.join(home, "p1", "sessions", "t000"))) > 1 and not os.path.exists(os.path.join(home, ".outbox"))    # nothing was packed, nothing removed
        assert os.path.isfile(os.path.join(home, "p1", "fleet.json")) and len(T.read_jsonl(os.path.join(home, "p2", "units.jsonl"))) == 3
        r = fleet(d, "run", "-c", jf, "--nodes", nf)
        assert r.returncode == 0 and "started" not in r.stdout and all(len(p["starts"]) == 1 for p in state(d)["parts"].values()), r.stdout + r.stderr
    finally:
        clean(d)


def test_a_start_whose_answer_is_lost_is_not_made_twice():
    """The scheduler writes down that it starts a run before it asks the node. When the answer to the start does not come,
    it looks: the run that did start is taken as under way, the run whose start never arrived waits again."""
    needs_node()
    d = T.scratch("fleet_lost_answer")
    b = stand_ins(d)
    try:
        # a transport that, once for each flag file, loses the answer to a start (the command ran) or the start itself (it did not)
        write(os.path.join(b, "lossy"), '#!/bin/bash\nhere=$(dirname "$0")\ncase "$2" in *"nohup setsid"*)\n'
              '  if [ -e "$here/drop-start" ]; then rm -f "$here/drop-start"; echo "the connection broke before the command" >&2; exit 255; fi\n'
              '  if [ -e "$here/lose-answer" ]; then rm -f "$here/lose-answer"; bash -c "$2" >/dev/null 2>&1; echo "the connection broke after the command" >&2; exit 255; fi;;\nesac\n'
              'exec bash -c "$2"\n')
        os.chmod(os.path.join(b, "lossy"), 0o755)
        nf = write(os.path.join(d, "nodes.toml"), f"[fleet]\nround = 0.5\ntimeout = 30\ngrace = 1.5\n\n[[nodes]]\nname = \"n1\"\nmode = \"native\"\ncheckout = \"{T.REPO}\"\n"
                   f"min_free_gb = 0.01\n{own_cores(d, 'n1')}\nrun = \"{b}/lossy n1\"\nfetch = \"{b}/copy n1 {{src}} {{dst}}\"\nruns = \"{d}/n1/runs\"\n")
        jf = madeup_jobs(d, "slow:2", '[[runs]]\nname = "never_arrives"\ntargets = ["M1", "M2"]\n\n[[runs]]\nname = "answer_lost"\ntargets = ["M3", "M4"]\n')
        write(os.path.join(b, "drop-start"), "")                                                                # the first start that is asked for never arrives ...
        write(os.path.join(b, "lose-answer"), "")                                                               # ... the second runs, and its answer is lost
        r = fleet(d, "run", "-c", jf, "--nodes", nf)
        assert r.returncode == 0 and "2 of 2 runs done" in r.stdout, r.stdout + r.stderr
        st, kinds = state(d), [e["event"] for e in events(d)]
        assert kinds.count("start-unknown") == 2 and kinds.count("unstarted") == 1 and "gone" not in kinds, kinds
        assert not attempts(d) and all(p["restarts"] == 0 for p in st["parts"].values())
        for name in ("never_arrives", "answer_lost"):                                                           # each run was really started once, however often it was asked for
            assert len(T.read_json(os.path.join(d, "home", name, "run.json"))["starts"]) == 1, name
            assert len(sessions_made(os.path.join(d, "n1", "runs"), name)) == 2
        assert (len(st["parts"]["never_arrives"]["starts"]), len(st["parts"]["answer_lost"]["starts"])) == (2, 1)   # asked for twice, started once; asked for and started once
        # ... and the record says which of them started no worker. It is written before the node is asked; left as it stood, the
        # run's own record at home listed two starts of a run that was started once.
        for starts in (st["parts"]["never_arrives"]["starts"], T.read_json(os.path.join(d, "home", "never_arrives", "fleet.json"))["parts"][0]["starts"]):
            assert [(x["why"], x.get("not_started")) for x in starts] == [("first start", "it never reached the node"), ("first start", None)], starts
        assert "not_started" not in st["parts"]["answer_lost"]["starts"][0], st["parts"]["answer_lost"]["starts"]
        said = flat(manual("What is recorded"))
        assert "`not_started`, with the reason, where it started no worker: it never reached the node, the node refused it, or a worker of the run was alive there already" in said
        assert "every start that was asked for, with its time (one that started no worker says so: `not_started`)" in said, said
    finally:
        clean(d)


def test_every_run_is_ended_with_stop_all():
    needs_node()
    d = T.scratch("fleet_stop_all")
    try:
        nf = nodes_file(d, n=2)
        jf = madeup_jobs(d, "slow:30", '[[runs]]\nname = "s{k}"\nattempts = 3\ntargets = ["M1", "M2"]\n')
        p = fleet(d, "run", "-c", jf, "--nodes", nf, wait=False)
        until(lambda: [x["status"] for x in state(d).get("parts", {}).values()].count("running") == 2 and len(processes_of(os.path.join(d, "n1", "runs"))) >= 3
              and len(processes_of(os.path.join(d, "n2", "runs"))) >= 2, why="two runs with their sessions under way")
        r = fleet(d, "stop", "--all")
        assert r.returncode == 0, r.stdout + r.stderr
        assert ended(p) == 0                                                                                    # nothing left for the scheduler to do
        st = state(d)
        assert all(run["status"] == "stopped" for run in st["runs"].values()) and sorted(x["status"] for x in st["parts"].values()) == ["stopped"] * 3
        assert not processes_of(os.path.join(d, "n1")) and not processes_of(os.path.join(d, "n2"))             # no worker and no session is left on a node
        assert sum(len(x["starts"]) for x in st["parts"].values()) == 2                                         # the one that waited was never started
    finally:
        clean(d)


# ------------------------------------------------------------------------------------------------ the manual (docs/scaling.md)
def manual(section=None):
    """docs/scaling.md, or one section of it (by its heading), as one line."""
    with open(os.path.join(T.REPO, "docs", "scaling.md")) as f:
        text = f.read()
    if section:
        assert f"\n## {section}\n" in text, f"docs/scaling.md has no section {section!r}"
        text = text.split(f"\n## {section}\n")[1].split("\n## ")[0]
    return text


def flat(text):
    return " ".join(text.split())


def test_the_manual_gives_the_published_runs_as_the_job_file_and_the_machine_file_do():
    """"What the published runs used": this page gave one start gap for the six Codex runs where the job file and the
    machine file give two, and a size of a run's directory ten times that of the machine file (which is the measured one)."""
    rows = {}
    for line in manual("What the published runs used").splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if line.startswith("|") and len(cells) == 2:
            rows[cells[0]] = cells[1]
    codex = [s for s in jobs.from_file(os.path.join(T.REPO, "configs", "paper_casp16.toml")) if s["agent"] == "codex"]
    assert codex and len({(s["n_concurrent"], s["start_gap"]) for s in codex}) == 1
    at_a_time, gap = codex[0]["n_concurrent"], codex[0]["start_gap"]                         # what the job file starts: the form of the last three runs
    said = rows["Codex on a ChatGPT login"]
    assert f"three with {at_a_time} at a time {gap:g} s apart" in said and "three runs with 8 sessions at a time 30 s apart" in said, said
    machine = T.read_json(os.path.join(T.REPO, "machine.example.json"))
    gaps = re.search(r"the Codex runs (\d+) or (\d+)", machine["_START_GAP"])
    assert gaps and all(f" {g} s apart" in said for g in gaps.groups()), (machine["_START_GAP"], said)       # both gaps the machine file names, and no other
    assert sorted(re.findall(r"(\d+) s apart", said)) == sorted(gaps.groups()), said
    size = re.search(r"About (\d+) GB per closed-book run of 53 targets \(up to (\d+)\), about (\d+) GB per open-book run \(up to (\d+)\)", machine["_RUNS"])
    assert size, machine["_RUNS"]
    closed, closed_most, opened, opened_most = size.groups()
    said = rows["a run's directory"]
    assert f"about {closed} GB closed-book (0.3 to {closed_most}), about {opened} GB open-book (1.4 to {opened_most})" in said, (said, machine["_RUNS"])
    limits = re.search(r"had (\d+) GB, then (\d+) GB", machine["_FILE_LIMIT"])                # the limit on a session's files: what it was before, as the machine file tells it
    assert limits and f"500 MB at the end ({limits.group(1)} GB, then {limits.group(2)} GB before" in said, (said, machine["_FILE_LIMIT"])


def test_the_limit_on_a_sessions_memory_is_a_setting_of_the_node_as_the_manual_says():
    """"One machine" said that no memory limit is set per session. There is one now where the machine's settings name it
    (SESSION_MEMORY_GB, under container isolation), and on a node of a fleet it is a setting of the node. Held to the
    code: the configuration reads the setting from the environment, the doctor has the row the page names, and what a
    node's `env` says reaches its worker on both kinds of node."""
    from dfbench import doctor
    said = flat(manual("One machine"))
    assert "No limit is set on a session's memory unless the machine's settings name one: `SESSION_MEMORY_GB`, in gigabytes, which holds under container isolation" in said, said
    assert "`./dfb doctor` says in its row `memory of a session`" in said and "in the node's `machine.json`, or in its `env` in the nodes file" in said, said
    with open(doctor.__file__) as f:
        assert '"memory of a session"' in f.read()
    r = subprocess.run([sys.executable, "-c", "from dfbench import config as C; print(C.SESSION_MEMORY_GB)"], env=dict(os.environ, PYTHONPATH=T.REPO, SESSION_MEMORY_GB="8"),
                       capture_output=True, text=True, timeout=120, cwd=T.base())
    assert r.returncode == 0 and r.stdout.strip() == "8.0", r.stdout + r.stderr
    spec = jobs.make(agent="claude-code", model="vertex/claude-fable-5-2", name="r1", isolation="container")
    nat, doc = nodes.parse(dict(nodes=[dict(name="nat", run="ssh nat", fetch="scp nat:{src} {dst}", mode="native", checkout="~/bench", runs="~/runs", env=dict(SESSION_MEMORY_GB="8")),
                                       dict(name="doc", run="ssh doc", fetch="scp doc:{src} {dst}", mode="docker", image="bench:1.0", runs="/runs", env=dict(SESSION_MEMORY_GB="8"))]))["nodes"]
    assert " SESSION_MEMORY_GB=8 ./dfb run " in remote.worker(nat, spec)[1] and " -e SESSION_MEMORY_GB=8 " in remote.worker(doc, spec)[1], (remote.worker(nat, spec)[1], remote.worker(doc, spec)[1])
    example = nodes.load(os.path.join(T.REPO, "configs", "nodes.example.toml"))                # the pattern of a nodes file shows it, for a node whose sessions have containers
    assert [n["name"] for n in example["nodes"] if "SESSION_MEMORY_GB" in n["env"] and "DFB_DOCKER" in n["env"]] == ["n04"], [n["env"] for n in example["nodes"]]


def test_every_option_the_manual_names_for_a_command_is_one_the_command_takes():
    """The table of commands in the manual: every option a row names is an option of the command of that row (a row that
    begins with `...` goes on with the command above it). And the commands that work on a state find it as the manual says."""
    import argparse
    from dfbench import cli

    def commands(parser):
        return next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction)).choices

    top = commands(cli.parser())
    fleet = commands(top["fleet"])
    takes = lambda parser: {o for a in parser._actions for o in a.option_strings}      # noqa: E731
    rows = [[c.strip() for c in re.split(r"(?<!\\)\|", line.strip().strip("|"))] for line in manual("The commands").splitlines() if line.startswith("| `")]
    assert len(rows) >= 14, rows
    parser, seen = None, set()
    for first, what in rows:
        m = re.match(r"`dfb (fleet (\w+)|node-\w+)", first)
        if m:
            parser = fleet[m.group(2)] if m.group(2) else top[m.group(1)]
            seen.add(m.group(1))
        else:
            assert first.startswith("`...") and parser is not None, first
        # (in the second cell only an option that stands by itself, `--all`: one inside a longer line there is another command's)
        for option in re.findall(r"(?<![\w-])--[a-z][a-z-]*", first) + re.findall(r"`(--[a-z][a-z-]*)(?: [A-Z]+)?`", what):
            assert option in takes(parser), f"docs/scaling.md, The commands: `{first.strip('`')}` names {option}, which `{parser.prog}` does not take"
    assert seen == {"fleet " + n for n in fleet} | {"node-status", "node-stop"}, f"commands without a row, or rows without a command: {seen ^ ({'fleet ' + n for n in fleet} | {'node-status', 'node-stop'})}"
    assert "These three and `status` find the state as `run` does: `--state DIR`, or `-o DIR` for the runs directory whose `.fleet` it is." in flat(manual("The commands"))
    for name in ("run", "status", "collect", "stop", "requeue"):
        assert {"--state", "-o"} <= takes(fleet[name]), name


def test_a_session_of_a_merged_run_is_run_again_in_the_whole_as_the_manual_says():
    """The manual: a session of a run that was put together from parts is run again in the merged run. Run again in a
    part, the tables over the runs directory read the parts and are right, and the commands about the one run read the
    merged directory, which is behind until the parts are merged again. Held here to what the commands do."""
    said = flat(manual("A scheduler of your own"))
    assert "A session of a merged run is run again by hand (`docs/rules.md`) in the merged run" in said and "remove `RUN` and merge the parts again" in said, said
    assert "`dfb leaderboard` over the runs directory still reads the parts and is right, but `dfb show RUN` and `dfb publish RUN` read the merged directory, which is then behind" in said
    T.needs_run()
    from dfbench import run as R
    d = T.scratch("fleet_manual_merged")
    ds, runs = T.dataset(d), os.path.join(d, "runs")
    ag = T.agent(d, "plan", plan={"M1": "none", "*": "model"})
    for i in (1, 2):
        T.run(f"p_part{i}of2", ag, d, ds, shard=(i, 2))
    R.merge("p", ["p_part1of2", "p_part2of2"], runs_dir=runs)

    def shown():
        """`dfb show p`: (the GDT_TS of the merged run, how many of its sessions were run again by hand)."""
        r = T.dfb("show", "p", "-o", runs, "--json", cwd=d)
        assert r.returncode == 0, r.stdout + r.stderr
        said = json.loads(r.stdout)
        return said["gdt_ts"], said["sessions"]["again"]["by hand"]

    def board():
        """`dfb leaderboard` over the runs directory: the GDT_TS of its one row."""
        r = T.dfb("leaderboard", runs, "--dataset", ds, "--format", "json", cwd=d)
        assert r.returncode == 0, r.stdout + r.stderr
        rows = json.loads(r.stdout)["datasets"][0]["rows"]
        assert len(rows) == 1, rows
        return rows[0]["settings"]["closed-book"]["gdt_ts"]["mean"]

    def published(name):
        r = T.dfb("publish", "p", "-o", runs, "--out", os.path.join(d, name), cwd=d)
        assert r.returncode == 0, r.stdout + r.stderr
        return {x["unit"]: x for x in T.read_jsonl(os.path.join(d, name, "p", "units.jsonl"))}["M1-D1"]

    first = shown()
    assert first[1] == 0 and abs(board() - first[0]) < 1e-6, (first, board())
    T.set_plan(ag, {"*": "model"})
    T.run("p_part1of2", ag, d, ds, shard=(1, 2), again=["M1"], why="the endpoint left calls unanswered")      # in a part, not in the whole
    assert T.units(d, "p_part1of2")["M1-D1"]["model"] and not T.units(d, "p")["M1-D1"]["model"]
    right = board()
    assert right > first[0] + 5, (right, first)                                                                # the tables read the parts: the second attempt counts
    assert shown() == first and not published("copy_behind")["model"], (shown(), first)                        # the one run's commands read the merged directory: behind
    shutil.rmtree(os.path.join(runs, "p"))
    R.merge("p", ["p_part1of2", "p_part2of2"], runs_dir=runs)
    now = shown()
    assert abs(now[0] - right) < 1e-6 and now[1] == 1 and published("copy_now")["model"] and abs(board() - right) < 1e-6, (now, right)


if __name__ == "__main__":
    T.main(globals())
