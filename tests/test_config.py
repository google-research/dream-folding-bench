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
"""Where a setting of the machine comes from (config.py).

    python -m pytest tests/test_config.py        or        python tests/test_config.py

A value is looked up in the environment, then in the machine file, then in the standard layout under DFB_HOME and
DFB_DATA, then it has its default. The machine file is the one DFB_MACHINE names, else `machine.json` in the current
directory, else `machine.json` beside the code. The settings are read once, when the code is loaded, so every case here
is another process: with an environment of its own, in a directory of its own, and with the code reached through a link
in a directory of its own (so that "beside the code" is a place the test controls and the machine file of this checkout
plays no part).
"""
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import support as T  # noqa: E402

ASK = r'''
import json, os, sys
from dfbench import config as C
out = {k: getattr(C, k) for k in ("ROOT", "MACHINE_FILE", "DATA", "HOME", "RUNTIME", "SEARCH_TOOLS", "PDB_VIEWS", "TURNS", "FILE_LIMIT", "START_GAP", "MINUTES", "CORES",
                                  "EFFORT", "EVALUATORS_DEFAULT", "DATASET", "SETTING", "RUNS", "REPLAYS", "AGENTS", "DATASETS", "PROMPTS", "SESSION_CORES", "SHARED_CORES")}
out.update(physical=C.physical_cores(), seqdb=C.seqdb("SEQDB_MADE_UP", "made_up"), rx={n: e["rx"] for n, e in C.EVALUATORS.items()}, prices=C.prices())
if len(sys.argv) > 1:
    from dfbench import agents, providers
    out.update(program={n: agents.load(n)["program"] for n in sys.argv[1].split(",")}, agents=agents.names(), providers=sorted(providers.load()))
print("SETTINGS " + json.dumps(out))
'''


class Refused(Exception):
    """The code would not load with these settings; what it said."""


def settings(name, env=None, here=None, beside=None, named=None, agents=None):
    """The settings another process sees. env: its environment (besides PATH; {D} stands for the test's directory); here:
    the content of machine.json in its current directory; beside: of machine.json beside the code; named: of the file
    DFB_MACHINE names. -> (settings, its current directory, the code's directory)"""
    d = T.scratch("config_" + name)
    root, cwd = os.path.join(d, "code"), os.path.join(d, "cwd")
    os.makedirs(root)
    os.makedirs(cwd)
    for part in ("dfbench", "agents"):
        os.symlink(os.path.join(T.REPO, part), os.path.join(root, part))
    for file, content in ((os.path.join(cwd, "machine.json"), here), (os.path.join(root, "machine.json"), beside), (os.path.join(d, "named.json"), named)):
        if content is not None:
            with open(file, "w") as f:
                json.dump(content, f)
    e = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PYTHONPATH": root, "PYTHONDONTWRITEBYTECODE": "1"}
    e.update({k: v.replace("{D}", d) for k, v in (env or {}).items()})
    if named is not None:
        e["DFB_MACHINE"] = os.path.join(d, "named.json")
    r = subprocess.run([sys.executable, "-c", ASK] + ([agents] if agents else []), cwd=cwd, env=e, capture_output=True, text=True, timeout=120)
    line = [x for x in r.stdout.splitlines() if x.startswith("SETTINGS ")]
    if not line:
        raise Refused(f"the settings could not be read:\n{r.stdout[-1500:]}{r.stderr[-1500:]}")
    return json.loads(line[-1][9:]), cwd, root


def test_defaults_when_nothing_is_set():
    s, cwd, root = settings("defaults")
    assert s["ROOT"] == root and s["MACHINE_FILE"] is None
    assert (s["DATA"], s["HOME"]) == ("/data", "/opt/dfb")
    assert (s["RUNTIME"], s["SEARCH_TOOLS"], s["PDB_VIEWS"], s["seqdb"]) == ("/opt/dfb/session-python", "/opt/dfb/search", "/data/pdb_views", "/data/seqdb/made_up")
    assert s["rx"]["geometry"] == [] and s["rx"]["physics"] == ["/opt/dfb/evaluators/openmm"] and all(x.startswith("/opt/dfb/evaluators/pyrosetta") for x in s["rx"]["rosetta"])
    assert (s["MINUTES"], s["TURNS"], s["CORES"], s["FILE_LIMIT"], s["START_GAP"], s["EFFORT"]) == (180, 400, 2, 500_000_000, 6.0, "max"), "the limits of the published runs"
    assert (s["DATASET"], s["SETTING"], s["EVALUATORS_DEFAULT"]) == ("casp16", "open-book", "geometry,physics")
    assert s["RUNS"] == os.path.join(cwd, "runs") and s["REPLAYS"] == os.path.join(cwd, "replays"), "runs are written where the command is given"
    assert (s["AGENTS"], s["DATASETS"], s["PROMPTS"]) == tuple(os.path.join(root, x) for x in ("agents", "datasets", "prompts"))
    assert not os.path.exists(os.path.join(cwd, "runs")), "reading the settings writes nothing"


def test_the_layout_under_the_two_directories():
    s, _, _ = settings("layout", env={"DFB_HOME": "/somewhere/programs", "DFB_DATA": "/somewhere/data"})
    assert (s["RUNTIME"], s["SEARCH_TOOLS"]) == ("/somewhere/programs/session-python", "/somewhere/programs/search")
    assert (s["PDB_VIEWS"], s["seqdb"]) == ("/somewhere/data/pdb_views", "/somewhere/data/seqdb/made_up")
    assert s["rx"]["physics"] == ["/somewhere/programs/evaluators/openmm"]
    s, _, _ = settings("layout_file", here={"DFB_HOME": "/by/the/file", "DFB_DATA": "/data/by/the/file"})
    assert (s["RUNTIME"], s["PDB_VIEWS"]) == ("/by/the/file/session-python", "/data/by/the/file/pdb_views"), "the two directories may stand in the machine file too"


def test_environment_then_machine_file_then_layout_then_default():
    file = {"RUNTIME": "/from/the/file/python", "DFB_HOME": "/home/of/the/file", "SEQDB_MADE_UP": "/from/the/file/db", "TURNS": 1500, "FILE_LIMIT": 1000}
    s, _, _ = settings("order_env", env={"RUNTIME": "/from/the/environment", "DFB_HOME": "/home/of/the/environment", "TURNS": "7", "START_GAP": "0"}, here=file)
    assert s["RUNTIME"] == "/from/the/environment" and s["TURNS"] == 7 and s["START_GAP"] == 0.0, "the environment comes first"
    assert s["SEARCH_TOOLS"] == "/home/of/the/environment/search" and s["HOME"] == "/home/of/the/environment"
    assert s["seqdb"] == "/from/the/file/db" and s["FILE_LIMIT"] == 1000, "what the environment does not name comes from the machine file"
    s, _, _ = settings("order_file", here=file)
    assert s["RUNTIME"] == "/from/the/file/python" and s["TURNS"] == 1500, "the machine file comes before the layout"
    assert s["SEARCH_TOOLS"] == "/home/of/the/file/search", "what the file does not name follows the layout under the file's DFB_HOME"
    assert s["PDB_VIEWS"] == "/data/pdb_views", "and the default where nothing says otherwise"
    s, _, _ = settings("order_empty", env={"RUNTIME": "", "TURNS": ""}, here=file)
    assert s["RUNTIME"] == "/from/the/file/python" and s["TURNS"] == 1500, "a variable that is set but empty says nothing"


def test_which_machine_file_is_read():
    s, cwd, root = settings("which_named", named={"RUNTIME": "/named"}, here={"RUNTIME": "/here"}, beside={"RUNTIME": "/beside"})
    assert s["MACHINE_FILE"] == os.path.join(os.path.dirname(cwd), "named.json") and s["RUNTIME"] == "/named", "the file DFB_MACHINE names comes first"
    try:
        s, _, _ = settings("which_absent", env={"DFB_MACHINE": "{D}/absent.json"}, here={"RUNTIME": "/here"}, beside={"RUNTIME": "/beside"})
    except Refused as ex:
        assert "DFB_MACHINE" in str(ex) and "absent.json" in str(ex), str(ex)
    else:
        assert False, f"a file DFB_MACHINE names that is not there was passed over (the settings of {s['MACHINE_FILE']} were taken)"
    s, cwd, root = settings("which_here", here={"RUNTIME": "/here"}, beside={"RUNTIME": "/beside"})
    assert s["MACHINE_FILE"] == os.path.join(cwd, "machine.json") and s["RUNTIME"] == "/here", "then machine.json in the current directory"
    s, cwd, root = settings("which_beside", beside={"RUNTIME": "/beside"})
    assert s["MACHINE_FILE"] == os.path.join(root, "machine.json") and s["RUNTIME"] == "/beside", "then machine.json beside the code"


def test_a_machine_file_that_cannot_be_read_is_an_error():
    d = T.scratch("config_broken")
    with open(os.path.join(d, "machine.json"), "w") as f:
        f.write('{"SESSION_CORES": 4, "RUNTIME": "/from/the/file"')          # the closing brace is missing
    r = subprocess.run([sys.executable, "-c", "from dfbench import config as C; print('RUNTIME', C.RUNTIME)"], cwd=d, capture_output=True, text=True, timeout=120,
                       env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PYTHONPATH": T.REPO, "PYTHONDONTWRITEBYTECODE": "1"})
    assert r.returncode != 0 and "machine.json" in r.stderr, f"a machine file with a mistake in it was passed over in silence: {r.stdout.strip()!r}"


def test_session_cores():
    s, _, _ = settings("cores_default")
    cores = s["physical"]
    threads = sorted(t for c in cores for t in c)
    assert threads == sorted(set(threads)) and all(c for c in cores), "every hardware thread belongs to one physical core"
    assert s["SESSION_CORES"] == cores[:max(1, len(cores) - 2)], "by default all physical cores but two are for sessions"
    if len(cores) < 4:
        T.skip(f"this machine has {len(cores)} physical cores: the choice of a range of them cannot be shown")
    s, _, _ = settings("cores_range", here={"SESSION_CORES": 2, "SESSION_CORES_FROM": 1})
    assert s["SESSION_CORES"] == cores[1:3], "SESSION_CORES physical cores from number SESSION_CORES_FROM on"
    shared = s["SHARED_CORES"]
    assert sorted(shared + [t for c in s["SESSION_CORES"] for t in c]) == threads and not set(shared) & {t for c in s["SESSION_CORES"] for t in c}, \
        "what is not a session core is shared by everything else, and no thread is both"
    s, _, _ = settings("cores_env", env={"SESSION_CORES": "1", "SESSION_CORES_FROM": str(len(cores) - 1)}, here={"SESSION_CORES": 2, "SESSION_CORES_FROM": 1})
    assert s["SESSION_CORES"] == cores[-1:], "the environment comes first here too"
    s, _, _ = settings("cores_too_many", env={"SESSION_CORES": str(10 * len(cores)), "SESSION_CORES_FROM": "3"})
    assert s["SESSION_CORES"] == cores and s["SHARED_CORES"], "more cores than the machine has: all of them, and the range starts where it fits"
    s, _, _ = settings("cores_too_far", env={"SESSION_CORES": "2", "SESSION_CORES_FROM": str(10 * len(cores))})
    assert s["SESSION_CORES"] == cores[-2:], "a start beyond the machine: the last cores"


def test_where_agent_programs_and_providers_are_named():
    s, _, _ = settings("programs", agents="claude-code,gemini-cli,baseline-extended")
    assert s["program"]["claude-code"] == "claude" and s["program"]["gemini-cli"] == "gemini", "without a setting a program is looked for on the PATH by its name"
    assert s["program"]["baseline-extended"] == os.path.join(s["AGENTS"], "baseline-extended", "extended.py"), "a program beside its description"
    assert {"claude-code", "gemini-cli", "codex", "baseline-extended"} <= set(s["agents"]) and {"vertex", "chatgpt", "anthropic", "openai"} <= set(s["providers"])
    d = T.scratch("config_more")
    T.agent(d, "model", name="made-up")
    T.agent(d, "none", name="claude-code")
    with open(os.path.join(d, "providers.json"), "w") as f:
        json.dump({"_about": "a made-up provider", "elsewhere": {"apis": ["openai-chat"], "url": "https://models.example.invalid", "key_env": "ELSEWHERE_API_KEY"}}, f)
    s, _, _ = settings("programs_set", agents="claude-code,gemini-cli,made-up",
                       env={"HARNESS_GEMINI_CLI": "/opt/somewhere/gemini", "DFB_AGENTS_PATH": os.path.join(d, "agents"), "DFB_PROVIDERS": os.path.join(d, "providers.json")},
                       here={"HARNESS_GEMINI_CLI": "/from/the/file/gemini", "providers": {"local": {"apis": ["openai-chat"], "url": "http://127.0.0.1:8000", "key_env": "LOCAL_KEY"}}})
    assert s["program"]["gemini-cli"] == "/opt/somewhere/gemini", "HARNESS_<NAME> says where a program is: the environment first"
    assert s["program"]["made-up"] == os.path.join(d, "agents", "made-up", "program.py") and "made-up" in s["agents"], "DFB_AGENTS_PATH names further directories of descriptions"
    assert s["program"]["claude-code"] == os.path.join(d, "agents", "claude-code", "program.py"), "and a description there comes before one of the same name in the checkout"
    assert {"elsewhere", "local", "vertex"} <= set(s["providers"]), "providers of one's own: the file DFB_PROVIDERS names, and `providers` of the machine file"
    s, _, _ = settings("programs_file", agents="gemini-cli", here={"HARNESS_GEMINI_CLI": "/from/the/file/gemini"})
    assert s["program"]["gemini-cli"] == "/from/the/file/gemini"


if __name__ == "__main__":
    T.main(globals())
