#!/usr/bin/env python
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
"""`dfb --docker ...`: the command line of the container, made from this machine's settings. Nothing is started.

    python tests/test_docker.py

The last test needs Docker and the benchmark's image (DFB_IMAGE names another than the code's version) and skips without:
the image holds a docker client of its own, on the search path, for an examiner in it that starts session containers.
"""
import argparse
import json
import os
import re
import shlex
import socket
import subprocess
import sys

import support as T
from dfbench import cli_run, doctor
from dfbench import container as K
from dfbench import docker as D


def mounted(more):
    """-> {path on this machine: (path in the container, mode)} of the `-v` options."""
    out = {}
    for k, x in enumerate(more):
        if x == "-v":
            src, dst, *mode = more[k + 1].split(":")
            out[src] = (dst, (mode or ["rw"])[0])
    return out


def test_what_a_command_names_is_in_the_container_under_its_own_path():
    d = T.scratch("docker_translate")
    job = os.path.join(d, "job.toml")
    open(job, "w").write("[[runs]]\n")
    agent = T.agent(d, "nothing")                                        # a description of your own (a directory with agent.json)
    given = ["run", "-c", job, "--agent", os.path.join(agent, "agent.json"), "-m", "none"]
    argv, runs, more = D.translate(given[:3] + ["-o", os.path.join(d, "runs")] + given[3:])
    assert runs == os.path.join(d, "runs") and argv == given, "the arguments are passed as they are; only where runs go is taken out (it is /runs in every container)"
    m = mounted(more)
    assert m[job] == (job, "ro") and m[agent] == (agent, "ro"), f"the job file, and the description with what lies beside it, read-only under their own paths: {m}"
    assert "-w" not in more, "absolute paths need no directory to start in"
    # `-c=FILE` and `-a=PATH`, which `dfb run` takes as `-c FILE` and `-a PATH`: the same mounts (the file was not mounted, and the command ended in the container)
    sub = argparse.ArgumentParser(add_help=False).add_subparsers()
    cli_run.register(sub)
    spelt = ["run", f"-c={job}", f"-a={os.path.join(agent, 'agent.json')}", "-m", "none"]
    assert (sub.choices["run"].parse_args(spelt[1:]).config, sub.choices["run"].parse_args(spelt[1:]).agent) == (job, os.path.join(agent, "agent.json"))
    argv, runs, more = D.translate(spelt)
    assert argv == spelt and runs is None and mounted(more) == {job: (job, "ro"), agent: (agent, "ro")}, more

    # every spelling of the runs directory is taken out, and nothing else is touched
    for spelt in (["-o", "R"], ["-oR"], ["--runs-dir", "R"], ["--runs-dir=R"]):
        argv, runs, more = D.translate(["table", "a", *spelt, "b", "--json"])
        assert (argv, runs) == (["table", "a", "b", "--json"], "R"), (spelt, argv, runs)
    argv, runs, more = D.translate(["run", "-a", "claude-code", "-m", "vertex/some-model", "--setting", "closed-book", "--name", "r1"])
    assert argv == ["run", "-a", "claude-code", "-m", "vertex/some-model", "--setting", "closed-book", "--name", "r1"] and not more and runs is None, "names are passed on as they are"

    # relative paths hold because the container starts in a directory of the same name; what a command writes is writable
    old = os.getcwd()
    os.chdir(d)
    try:
        os.makedirs("runs/r1")
        argv, runs, more = D.translate(["publish", "runs/r1", "--out", "pub/copy"])
        m = mounted(more)
        assert argv == ["publish", "runs/r1", "--out", "pub/copy"] and more[-2:] == ["-w", os.getcwd()], more
        assert m[os.path.join(d, "runs/r1")][1] == "ro" and m[os.path.join(d, "pub")] == (os.path.join(d, "pub"), "rw"), m
        argv, runs, more = D.translate(["rescore", "runs/r1"])
        assert mounted(more)[os.path.join(d, "runs/r1")][1] == "rw", "a command that writes into the run directories it is given gets them writable"
        argv, runs, more = D.translate(["run", "-a", "nothing", "-m", "none", "--name", "runs"])
        assert argv[-1] == "runs" and all(v[1] == "ro" for v in mounted(more).values()), "a name that happens to be a directory here is still passed as the name"
    finally:
        os.chdir(old)
    try:
        D.translate(["leaderboard", "/"])
        raise AssertionError("the whole file system was given to the container")
    except SystemExit as ex:
        assert "whole file system" in str(ex)


def test_a_short_option_with_two_equals_signs_names_what_the_command_in_the_container_reads():
    """`-c=FILE` is `-c FILE` for `dfb run`, and one `=` is all that is taken off: `-c==NAME` names the file `=NAME`. The
    launcher took every `=` off. It read the ways of NAME, mounted NAME and, where NAME has runs with container
    isolation, gave the benchmark's container this machine's Docker socket; the command in the container read `=NAME`,
    another file, and the sessions of its sandbox runs ran beside the socket. The same for `-a==PATH` and `-o==DIR`."""
    d = T.scratch("docker_two_equals")
    run = '[[runs]]\nagent = "baseline-extended"\nmodel = "none"\n'
    for name, way in (("job.toml", "container"), ("=job.toml", "sandbox")):
        with open(os.path.join(d, name), "w") as f:
            f.write(run + f'isolation = "{way}"\n')
    for name in ("own", "=own"):                                         # two descriptions of one's own
        os.makedirs(os.path.join(d, name))
        with open(os.path.join(d, name, "agent.json"), "w") as f:
            f.write("{}")
    sub = argparse.ArgumentParser(add_help=False).add_subparsers()
    cli_run.register(sub)
    read = lambda *words: sub.choices["run"].parse_args(list(words))      # noqa: E731     (what the command in the container makes of the words)
    old = os.getcwd()
    os.chdir(d)
    try:
        for spelt, file, way in (("-c=job.toml", "job.toml", "container"), ("-cjob.toml", "job.toml", "container"), ("-c==job.toml", "=job.toml", "sandbox")):
            assert read(spelt).config == file, spelt
            assert D.ways(["run", spelt]) == {way}, f"{spelt}: the command reads {file}, whose runs are isolated by {way}; the launcher found {D.ways(['run', spelt])}"
            argv, runs, more = D.translate(["run", spelt])
            assert argv == ["run", spelt] and list(mounted(more)) == [os.path.join(d, file)], (spelt, more)
        assert D.containers(["run", "-c==job.toml"]) is False, "no Docker socket for a file of sandbox runs"
        for spelt, path in (("-a=own", "own"), ("-a==own", "=own")):
            assert read(spelt, "-m", "none").agent == path and list(mounted(D.translate(["run", spelt, "-m", "none"])[2])) == [os.path.join(d, path)], spelt
        for spelt, runs_dir in (("-o=R", "R"), ("-oR", "R"), ("-o==R", "=R")):
            assert read(spelt).runs_dir == runs_dir and D.translate(["run", spelt, "--dry-run"])[:2] == (["run", "--dry-run"], runs_dir), spelt
    finally:
        os.chdir(old)


def test_the_options_that_name_an_agent_are_the_ones_the_commands_have():
    """A description of one's own that is given by its path is mounted with what lies beside it. The launcher knows the
    options that name an agent from a list of its own, which held `--harness`: no command takes that any more."""
    sub = argparse.ArgumentParser(add_help=False).add_subparsers()
    for module in (cli_run, doctor):
        module.register(sub)
    spelt = {command: {o for a in p._actions if a.dest == "agent" for o in a.option_strings} for command, p in sub.choices.items()}
    spelt = {command: options for command, options in spelt.items() if options}
    assert {"run", "doctor"} <= set(spelt) and all(options == set(D.AGENT) for options in spelt.values()), \
        f"dfbench/docker.py takes {D.AGENT} for the options that name an agent; the commands have {spelt}"
    d = T.scratch("docker_agent_options")
    agent = T.agent(d, "nothing")
    for option in D.AGENT:
        argv, _, more = D.translate(["run", option, os.path.join(agent, "agent.json"), "-m", "none"])
        assert argv[1] == option and mounted(more) == {agent: (agent, "ro")}, (option, more)


def test_a_setting_that_names_a_place_reaches_the_container_with_its_whole_path():
    """DFB_AGENTS_PATH and DFB_AGENT_PROGRAMS name directories of this machine, DFB_PROVIDERS a file. Each is mounted under
    its full path. The settings were passed by name, as they stood: a relative one named nothing in the container, which
    starts in another directory, so a description of one's own was not found there although its directory was mounted.
    A setting with a relative path in it is now passed by value, with every path made whole; one that says whole paths
    is passed by its name, as before."""
    d = os.path.realpath(T.scratch("docker_places"))
    mine, programs, providers = os.path.join(d, "my_agents"), os.path.join(d, "programs"), os.path.join(d, "providers.json")
    os.makedirs(mine)
    os.makedirs(programs)
    with open(providers, "w") as f:
        json.dump({"mine": {"about": "a model server of the test", "apis": ["openai-chat"], "url": "http://10.0.0.5:8000"}}, f)
    old, here = dict(os.environ), os.getcwd()
    os.chdir(d)
    try:
        os.environ.update(DFB_AGENTS_PATH="my_agents" + os.pathsep + "/not/there", DFB_AGENT_PROGRAMS="programs", DFB_PROVIDERS="providers.json")
        cmd = D.command(["agents"], runs_dir=os.path.join(d, "runs"))
    finally:
        os.chdir(here)
        os.environ.clear()
        os.environ.update(old)
    passed = [cmd[k + 1] for k, x in enumerate(cmd) if x == "-e"]
    by_value = dict(x.split("=", 1) for x in passed if "=" in x)
    assert (by_value.get("DFB_AGENTS_PATH"), by_value.get("DFB_AGENT_PROGRAMS"), by_value.get("DFB_PROVIDERS")) == (mine + os.pathsep + "/not/there", programs, providers), \
        f"the container is told the places by their full paths: {[x for x in passed if x.startswith('DFB_')]}"
    assert not {"DFB_AGENTS_PATH", "DFB_AGENT_PROGRAMS", "DFB_PROVIDERS"} & set(passed), "none of them is passed by name besides, as it stood"
    m = mounted(cmd)
    assert m[mine] == (mine, "ro") and m[programs] == (programs, "ro") and m[providers] == (providers, "ro") and "/not/there" not in m, m
    # settings that say whole paths: by their names, like every other setting of the environment, and mounted the same
    names = {"DFB_AGENTS_PATH", "DFB_AGENT_PROGRAMS", "DFB_PROVIDERS"}
    old, docker = dict(os.environ), list(D.C.DOCKER)
    try:
        os.environ.update(DFB_AGENTS_PATH=mine + os.pathsep + "/not/there", DFB_AGENT_PROGRAMS=programs, DFB_PROVIDERS=providers)
        cmd = D.command(["agents"], runs_dir=os.path.join(d, "runs"))
        D.C.DOCKER[:] = ["sudo", "-n", "docker"]                           # (sudo clears the environment: it is told to keep the names)
        behind_sudo = D.command(["agents"], runs_dir=os.path.join(d, "runs"))
    finally:
        os.environ.clear()
        os.environ.update(old)
        D.C.DOCKER[:] = docker
    passed = [cmd[k + 1] for k, x in enumerate(cmd) if x == "-e"]
    assert names <= set(passed) and not [x for x in passed if x.split("=", 1)[0] in names and "=" in x], f"whole paths are passed by name: {[x for x in passed if x.startswith('DFB_')]}"
    assert mounted(cmd)[mine] == (mine, "ro") and mounted(cmd)[programs] == (programs, "ro") and mounted(cmd)[providers] == (providers, "ro")
    assert behind_sudo[1].startswith("--preserve-env=") and names <= set(behind_sudo[1].split("=", 1)[1].split(",")), behind_sudo[:3]


def test_the_machines_settings_and_locks_reach_the_container():
    d = T.scratch("docker_settings")
    old, machine = dict(os.environ), dict(D.C.MACHINE)
    try:
        for k in ("SESSION_CORES", "SESSION_CORES_FROM", "START_GAP", "SESSION_MEMORY_GB", "DFB_PROVIDERS", "SESSION_HOLD_FILE"):
            os.environ.pop(k, None)
        os.environ.update(DFB_LOCKS=os.path.join(d, "locks"), START_GAP="30")
        D.C.MACHINE.clear()
        D.C.MACHINE.update(SESSION_CORES=4, SESSION_CORES_FROM=60, START_GAP=6, SESSION_MEMORY_GB=8, RUNTIME="/somewhere/else",
                           providers={"mine": {"apis": ["openai-chat"], "url": "http://10.0.0.5:8000"}})
        cmd = D.command(["doctor"], runs_dir=os.path.join(d, "runs"))
        line = " ".join(cmd)
        assert "-e SESSION_CORES=4" in line and "-e SESSION_CORES_FROM=60" in line, "what the machine file says about the cores is passed by value: the container cannot see the file"
        assert "-e SESSION_MEMORY_GB=8" in line, "... and what it says about the memory of a session's container: an examiner in a container gives its sessions' containers that limit"
        assert "-e START_GAP " in line and "START_GAP=6" not in line, "a setting of the environment wins over the machine file and is passed by name"
        assert "RUNTIME" not in line and "/somewhere/else" not in line, "paths of this machine are not the container's"
        assert f"{os.path.join(d, 'locks')}:/tmp/dfb_locks" in line and os.path.isdir(os.path.join(d, "locks")), "the machine's locks of the session cores are the container's"
        assert "DFB_PROVIDERS_JSON=" in line and '"mine"' in line, "providers of the machine file reach the container"
        os.environ["SESSION_HOLD_FILE"] = os.path.join(d, "runs", "hold")
        assert "-e SESSION_HOLD_FILE=/runs/hold" in " ".join(D.command(["doctor"], runs_dir=os.path.join(d, "runs")))
        os.environ["SESSION_HOLD_FILE"] = os.path.join(d, "elsewhere", "hold")
        try:
            D.command(["doctor"], runs_dir=os.path.join(d, "runs"))
            raise AssertionError("a hold file the container could not see was accepted")
        except SystemExit as ex:
            assert "runs directory" in str(ex)
    finally:
        os.environ.clear()
        os.environ.update(old)
        D.C.MACHINE.clear()
        D.C.MACHINE.update(machine)


def test_a_key_never_stands_on_the_command_line():
    old, command = dict(os.environ), list(D.C.DOCKER)
    try:
        os.environ.update(ANTHROPIC_API_KEY="sk-secret-value-of-the-test", GOOGLE_CLOUD_PROJECT="some-project")
        D.C.DOCKER[:] = ["sudo", "-n", "docker"]                           # the docker command of a machine whose account goes through sudo
        cmd = D.command(["doctor"], runs_dir=T.scratch("docker_command"))
        line = " ".join(cmd)
        assert "sk-secret-value-of-the-test" not in line and "some-project" not in line, "a value of the environment stands on the command line"
        assert "-e ANTHROPIC_API_KEY" in line and "--preserve-env=" in line and "ANTHROPIC_API_KEY" in line.split("--preserve-env=")[1].split()[0], line
        assert cmd[0] == "sudo" and cmd[1].startswith("--preserve-env=") and cmd[2:4] == ["-n", "docker"] and cmd[4] == "run", cmd[:6]
        assert "--network host" in line and f"--user {os.getuid()}:{os.getgid()}" in line and ":/runs" in line
        # the option is the first of sudo's own. It stood before the first word without a dash, which after an option of
        # sudo that takes a word is that option's word: `sudo -u --preserve-env=... NAME docker`
        D.C.DOCKER[:] = ["/usr/bin/sudo", "-n", "-u", "dock", "docker"]
        cmd = D.command(["doctor"], runs_dir=T.scratch("docker_command"))
        assert cmd[0] == "/usr/bin/sudo" and cmd[1].startswith("--preserve-env=") and "ANTHROPIC_API_KEY" in cmd[1].split("=", 1)[1].split(",") \
            and cmd[2:7] == ["-n", "-u", "dock", "docker", "run"], cmd[:8]
        assert "sk-secret-value-of-the-test" not in " ".join(cmd)
    finally:
        os.environ.clear()
        os.environ.update(old)
        D.C.DOCKER[:] = command


def test_the_docker_command_is_the_one_of_the_configuration():
    """`dfb --docker` starts the benchmark's container with the docker command of this machine's settings: DFB_DOCKER of the
    environment, else of the machine file, else `docker`. It read the environment alone, so a machine whose file names
    `sudo -n docker` asked Docker for its session containers through sudo and started the benchmark's container without."""
    assert [w for w in D.docker() if not w.startswith("--preserve-env=")] == K.docker(), "the benchmark's container and the sessions' containers are asked for with one command"
    d = T.scratch("docker_setting")
    with open(os.path.join(d, "machine.json"), "w") as f:
        json.dump({"DFB_DOCKER": "sudo -n docker-of-the-file", "RUNS": os.path.join(d, "runs")}, f)
    with open(os.path.join(d, "empty.json"), "w") as f:
        f.write("{}")

    def started_with(machine, **env):
        """The first words of the line `dfb docker-command -- doctor` prints, up to `run`."""
        keep = {k: v for k, v in os.environ.items() if k != "DFB_DOCKER"}
        r = subprocess.run([sys.executable, "-m", "dfbench", "docker-command", "-o", os.path.join(d, "runs"), "--", "doctor"], capture_output=True, text=True, timeout=120, cwd=d,
                           env=dict(keep, PYTHONPATH=T.REPO, PYTHONDONTWRITEBYTECODE="1", DFB_MACHINE=os.path.join(d, machine), **env))
        assert r.returncode == 0, r.stderr[-1500:]
        words = shlex.split(r.stdout)
        return words[:words.index("run")]

    assert started_with("empty.json") == ["docker"], "no setting: plain docker"
    words = started_with("machine.json")
    assert [w for w in words if not w.startswith("--preserve-env=")] == ["sudo", "-n", "docker-of-the-file"], \
        f"the machine file names the docker command, and the launcher did not take it: {words}"
    assert started_with("machine.json", DFB_DOCKER="docker-of-the-environment") == ["docker-of-the-environment"], "the environment wins over the machine file, as for every setting"
    # ... and the other half of a container's examiner: inside, the command is the image's own client, whatever it is called here
    sock = os.path.join(d, "docker.sock")
    s = socket.socket(socket.AF_UNIX)
    s.bind(sock)
    old = os.environ.get("DOCKER_HOST")
    try:
        os.environ["DOCKER_HOST"] = "unix://" + sock
        inside = D.command(["run", "-a", "baseline-extended", "-m", "none", "--isolation", "container"], runs_dir=os.path.join(d, "runs"))
        assert "DFB_DOCKER=docker" in inside and inside[inside.index("--group-add") + 1] == str(os.stat(sock).st_gid), inside
        assert "DFB_DOCKER=docker" not in D.command(["run", "-a", "baseline-extended", "-m", "none"], runs_dir=os.path.join(d, "runs")), "without container isolation: no socket, no command"
    finally:
        s.close()
        if old is None:
            os.environ.pop("DOCKER_HOST", None)
        else:
            os.environ["DOCKER_HOST"] = old


def test_every_setting_of_this_machine_that_is_no_place_reaches_the_container():
    """The container cannot see this machine's machine file, and of its environment it has what is named to it. So every
    setting the code reads (config._p) is one of three things to the launcher: a place, which the image has of its own
    (what this machine has there is mounted at the image's place); the docker command and the session image, which it
    handles for an examiner in a container; or a setting it passes on (SETTINGS). One that came later, the memory of a
    session's container, was none of the three, and was dropped without a word on its way into the container."""
    read = set()
    for dp, _, fs in os.walk(os.path.join(T.REPO, "dfbench")):
        for name in fs:
            if name.endswith(".py"):
                with open(os.path.join(dp, name)) as f:
                    read |= set(re.findall(r'_p\("([A-Z_0-9]+)"', f.read()))
    places = {"DFB_DATA", "DFB_HOME", "RUNTIME", "SEARCH_TOOLS", "OPENMM_SITE", "PYROSETTA_SITE", "PYROSETTA_LINKS", "PDB_VIEWS", "RUNS", "REPLAYS", "HARNESS_"}
    of_docker = {"DFB_DOCKER", "DFB_SESSION_IMAGE"}
    assert len(read) > 15 and places | of_docker <= read, sorted(read)
    left, stray = sorted(read - places - of_docker - set(D.SETTINGS)), sorted(set(D.SETTINGS) - read)
    assert not left and not stray, f"settings the code reads and the launcher neither passes nor knows as places: {left}; passed and read nowhere: {stray}"
    # ... and the manual of the images names them where it says what reaches a container
    with open(os.path.join(T.REPO, "docker", "README.md")) as f:
        row = [x for x in f if x.startswith("| the settings of this machine's `machine.json` that are no places")]
    assert len(row) == 1 and set(re.findall(r"`([A-Z_]+)`", row[0])) == set(D.SETTINGS), f"docker/README.md names other settings than the launcher passes: {row}"
    old, machine = dict(os.environ), dict(D.C.MACHINE)
    try:
        for k in D.SETTINGS:
            os.environ.pop(k, None)
        D.C.MACHINE.clear()
        D.C.MACHINE.update({k: "7" for k in D.SETTINGS})
        cmd = D.command(["agents"], runs_dir=T.scratch("docker_every_setting"))
        given = [cmd[k + 1] for k, x in enumerate(cmd) if x == "-e"]
        assert not [k for k in D.SETTINGS if f"{k}=7" not in given], f"from the machine file, by value: {given}"
        os.environ.update({k: "9" for k in D.SETTINGS})
        cmd = D.command(["agents"], runs_dir=T.scratch("docker_every_setting"))
        given = [cmd[k + 1] for k, x in enumerate(cmd) if x == "-e"]
        assert not [k for k in D.SETTINGS if k not in given or f"{k}=7" in given], f"from the environment, which goes before the machine file, by name: {given}"
    finally:
        os.environ.clear()
        os.environ.update(old)
        D.C.MACHINE.clear()
        D.C.MACHINE.update(machine)


def test_a_command_whose_runs_are_isolated_in_both_ways_is_refused():
    """For a run with container isolation the benchmark's container is given this machine's Docker socket and the group the
    socket belongs to. A job file may hold runs of both ways. The sessions of its sandbox runs then ran inside that
    container, in that group, beside the socket: the sandbox's rule against unix sockets was all that stood between a
    session and the machine's Docker. Such a command is refused before anything is made; one way in one command is not."""
    d = T.scratch("docker_both_ways")
    run = '[[runs]]\nagent = "baseline-extended"\nmodel = "none"\n'

    def job(name, text):
        with open(os.path.join(d, name), "w") as f:
            f.write(text)
        return os.path.join(d, name)

    both = dict(listed=job("listed.toml", run + 'isolation = ["sandbox", "container"]\n'),                        # one table, one run for each way
                tables=job("tables.toml", run + 'isolation = "container"\n\n' + run + 'isolation = "sandbox"\n'),
                silent=job("silent.toml", run + 'isolation = "container"\n\n' + run),                             # the second says nothing: the machine's setting
                over=job("over.toml", '[defaults]\nisolation = "container"\n\n' + run + "\n" + run + 'isolation = "sandbox"\n'))      # a table goes before [defaults]
    boxed = job("boxed.toml", '[defaults]\nisolation = "container"\n\n' + run + "\n" + run + 'isolation = ["container"]\n')
    plain = job("plain.toml", '[defaults]\nisolation = "container"\n\n' + run + 'isolation = "sandbox"\n')
    sock, runs = os.path.join(d, "docker.sock"), os.path.join(d, "runs")
    s = socket.socket(socket.AF_UNIX)
    s.bind(sock)
    old, way = dict(os.environ), D.C.ISOLATION
    given = lambda cmd: ("DFB_DOCKER=docker" in cmd, "--group-add" in cmd, bool([x for x in cmd if x.endswith(":" + D.SOCKET)]))      # noqa: E731

    def refused(argv):
        try:
            D.command(argv, runs_dir=runs)
        except SystemExit as ex:
            return str(ex)
        raise AssertionError(f"{argv}: the command was not refused")

    try:
        os.environ["DOCKER_HOST"] = "unix://" + sock
        os.environ.pop("ISOLATION", None)
        D.C.ISOLATION = "sandbox"
        for name, path in both.items():
            for argv in (["run", "-c", path], ["run", f"--config={path}"], ["run", f"-c{path}"], ["run", f"-c={path}"], ["run", "-c", path, "--only", "container"]):
                said = refused(argv)
                assert "more than one way (container, sandbox" in said and "Start two commands" in said and "without --docker" in said, (name, said)
        assert not os.path.exists(runs), "refused before anything is made on this machine"
        for spelt in (["-c", boxed], [f"-c={boxed}"]):
            assert given(D.command(["run", *spelt], runs_dir=runs)) == (True, True, True), (spelt, "every run in a container of its own: the socket, as before")
        for spelt in (["-c", plain], [f"-c={plain}"]):
            assert given(D.command(["run", *spelt], runs_dir=runs)) == (False, False, False), (spelt, "every run under the sandbox: no socket, as before")
        assert "more than one way" in refused(["run", "-c", boxed, "-c", plain]), "the files of one command are one command"
        # what a run does not say is the machine's setting, and counts like what it says
        D.C.ISOLATION = "container"
        assert given(D.command(["run", "-c", both["silent"]], runs_dir=runs)) == (True, True, True) and "more than one way" in refused(["run", "-c", both["tables"]])
        D.C.ISOLATION = "sandbox"
        # one way named on the command line is one way (with a job file beside it the command itself refuses the pair); no session, no way
        assert D.ways(["run", "-c", both["listed"], "--isolation", "sandbox"]) == {"sandbox"} and D.ways(["doctor", "--isolation=container"]) == {"container"}
        assert D.ways(["run", "-a", "baseline-extended", "-m", "none"]) == {"sandbox"} and D.ways(["leaderboard", "-c", both["listed"]]) == set() == D.ways([])
        assert D.containers(["run", "-c", both["listed"]]) and not D.containers(["run", "-c", plain]), "whether a command needs Docker at all is asked as before"
        # ... and the launcher itself: it ends with the reason, and the docker command is never started
        stand_in = os.path.join(d, "docker")
        with open(stand_in, "w") as f:
            f.write("#!/bin/sh\necho started > %s\n" % shlex.quote(os.path.join(d, "docker.was.started")))
        os.chmod(stand_in, 0o755)
        env = dict({k: v for k, v in old.items() if k != "ISOLATION"}, PYTHONPATH=T.REPO, PYTHONDONTWRITEBYTECODE="1", DFB_DOCKER=stand_in, DOCKER_HOST="unix://" + sock,
                   DFB_MACHINE=job("machine.json", json.dumps({"RUNS": os.path.join(d, "launched")})))
        for words in (["--docker", "run", "-c", both["listed"]], ["docker-command", "--", "run", "-c", both["listed"]]):
            r = subprocess.run([sys.executable, "-m", "dfbench", *words], capture_output=True, text=True, timeout=120, cwd=d, env=env)
            assert r.returncode == 1 and "more than one way" in r.stderr and "Traceback" not in r.stderr and not r.stdout.strip(), (words, r.returncode, r.stderr[-600:])
        assert not os.path.exists(os.path.join(d, "docker.was.started")) and not os.path.exists(os.path.join(d, "launched")), "nothing was started, and nothing made"
        r = subprocess.run([sys.executable, "-m", "dfbench", "--docker", "run", "-c", boxed], capture_output=True, text=True, timeout=120, cwd=d, env=env)
        assert r.returncode == 0 and os.path.exists(os.path.join(d, "docker.was.started")), f"a file of one way is started: {r.stderr[-600:]}"
    finally:
        s.close()
        os.environ.clear()
        os.environ.update(old)
        D.C.ISOLATION = way


def test_the_benchmarks_image_holds_a_docker_client_of_its_own():
    """An examiner in the benchmark's image that starts every session in a container of its own asks this machine's Docker
    with the image's own client (docker/Dockerfile, the stage `client`): nothing is lent from the machine. Asked as that
    examiner asks: by the name alone, under an account that has no entry in the image, with no network."""
    ok, why = K.docker_answers()
    if not ok:
        T.skip(f"docker does not answer on this machine: {why}")
    image = D.image()
    r = subprocess.run(K.docker() + ["image", "inspect", "--format", "{{json .Config.Labels}}", image], capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL)
    if r.returncode != 0:
        T.skip(f"the benchmark's image {image} is not on this machine (docker/build.sh builds it; DFB_IMAGE names another)")
    if "dfb.agents" not in (json.loads(r.stdout) or {}):                 # (the label came with the client: an image without it is of an earlier Dockerfile)
        T.skip(f"the image {image} was built by an earlier docker/Dockerfile, which installed no docker client: docker/build.sh builds it again")
    name = f"dfb-test-client-{os.getpid()}"
    try:
        r = subprocess.run(K.docker() + ["run", "--rm", "--name", name, "--network", "none", "--user", f"{os.getuid()}:{os.getgid()}", "--cpuset-cpus",
                                         ",".join(map(str, sorted(set(D.C.SHARED_CORES) & os.sched_getaffinity(0)) or sorted(os.sched_getaffinity(0)))),
                                         "--entrypoint", "/bin/sh", image, "-c", "command -v docker && docker --version"],
                           capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL)
    finally:
        subprocess.run(K.docker() + ["rm", "-f", name], capture_output=True, text=True, timeout=60)      # (nothing to remove when it ended by itself)
    said = r.stdout.split("\n")
    assert r.returncode == 0 and said[0].startswith("/") and said[1].startswith("Docker version "), \
        f"the image {image} holds no docker client that answers (exit code {r.returncode}): {r.stdout[-300:]!r} {r.stderr[-300:]!r}"
    with open(os.path.join(T.REPO, "docker", "Dockerfile")) as f:
        pinned = [x.split("=", 1)[1].strip() for x in f if x.startswith("ARG DOCKER_CLIENT_VERSION=")]
    assert pinned and f"Docker version {pinned[0]}," in said[1], f"the image's client says {said[1]!r}; docker/Dockerfile installs {pinned}"


if __name__ == "__main__":
    T.main(globals())
