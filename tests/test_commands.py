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
"""The commands that say what there is to run, and what the command line says about itself (cli.py, cli_run.py).

    python -m pytest tests/test_commands.py        or        python tests/test_commands.py [WORD ...]

Checked: `dfb agents`, `dfb agents NAME`, `dfb providers`, `dfb datasets`, `dfb datasets NAME` as commands (what they
list is what the code knows, a description that is not usable is said and ends with 1); what the checker of
descriptions refuses that it once passed in silence (a kind of `stream` nothing reads, a parser that is not there or
lacks its function, two fields nothing reads); that an agent given by the path of a directory whose name ends in .json
has the name its run records; what a program that does not start says, where it said why on standard error after a
line on standard output; where the program of an agent is found (a description that is a variant
of another runs the other's program; a relative place is made whole or refused, and never leads to a run of zeros);
where a run is written (a directory for the runs that is given by a relative path gives the run of the full path: on
the command line, for a caller from Python, in the machine's setting); the core limit the examiner gives itself when a
run starts (1 where the machine pipes a process that crashes to a program, for itself and for what it starts);
`dfb merge` and `dfb rescore` as commands, and what `dfb rescore` says where this Python cannot score; what a run that
cannot start here is told; that the help names a model in its full form, PROVIDER:INTERFACE/MODEL, and names
`dfb setup` and `--isolation`; and that every option has one long name.

Needs nothing but this checkout, except the test of `dfb merge`, the runs with a relative directory (of programs, for
the runs) and the run under the examiner's core limit, which make small runs (the sandbox, the scorer).
"""
import argparse
import contextlib
import json
import os
import re
import resource
import shutil
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import support as T  # noqa: E402

from dfbench import agents, cli, cli_run, datasets, doctor, jobs, providers, streams  # noqa: E402
from dfbench import config as C  # noqa: E402
from dfbench import run as R  # noqa: E402
from dfbench import setup as S  # noqa: E402
from dfbench.sandbox import llsandbox  # noqa: E402

NO_PROVIDERS = {"DFB_PROVIDERS": "", "DFB_PROVIDERS_JSON": "", "DFB_AGENTS_PATH": ""}      # the commands as they are without anything of one's own


def refused(f, *words):
    """f() must end with a message for the person who made the mistake, holding these words."""
    try:
        f()
    except SystemExit as ex:
        assert all(w in str(ex) for w in words), f"the message does not say {words}: {ex}"
        return str(ex)
    assert False, "a mistake was accepted in silence"


def described(d, name, files=None, **fields):
    """A made-up description in `d`/agents/<name> with these fields laid over a usable one, and further files beside it. -> its path."""
    path = T.agent(d, "model", name=name, **fields)
    for file, text in (files or {}).items():
        with open(os.path.join(path, file), "w") as f:
            f.write(text)
    return path


# ------------------------------------------------------------------------------------------------ what there is
def test_the_commands_that_list_what_there_is():
    r = T.dfb("agents", env=NO_PROVIDERS)
    lines = [x for x in r.stdout.splitlines() if x.strip()]
    names = agents.names()
    assert r.returncode == 0 and [x.split()[0] for x in lines[:-1]] == names and {"claude-code", "gemini-cli", "codex", "baseline-extended", "mini"} <= set(names), r.stdout + r.stderr
    assert lines[-1].startswith("A description of your own:") and "agents/README.md" in lines[-1]
    column = {x.index(" providers: ") for x in lines[:-1]}
    assert len(column) == 1, f"the columns stand under each other, whatever the length of a name: {sorted(column)}"
    for line in lines[:-1]:
        a = agents.load(line.split()[0])
        every = providers.load()
        ways = [p for p in every if providers.api_for(a, every[p])] + [x for x in ("proxy", "none") if x in a["endpoints"]]
        assert ("here" if agents.there(a) else "NOT INSTALLED") in line and f"providers: {', '.join(ways)}" in line and (a.get("about") or "")[:60] in line, line
    # one description: what it holds, and whether it is usable
    r = T.dfb("agents", "baseline-extended", env=NO_PROVIDERS)
    shown = json.loads(r.stdout[:r.stdout.rindex("}") + 1])
    assert r.returncode == 0 and r.stdout.rstrip().endswith("problems: none") and shown["name"] == "baseline-extended" and shown["stream"] == "text", r.stdout + r.stderr
    r = T.dfb("agents", "no-such-agent", env=NO_PROVIDERS)
    assert r.returncode != 0 and "no agent 'no-such-agent'" in r.stderr and "Traceback" not in r.stderr, r.stderr

    r = T.dfb("providers", env=NO_PROVIDERS)
    lines = [x for x in r.stdout.splitlines() if x.strip()]
    every = {k: v for k, v in T.read_json(os.path.join(T.REPO, "dfbench", "providers.json")).items() if not k.startswith("_")}
    assert r.returncode == 0 and [x.split()[0] for x in lines[:-1]] == list(every) and {"vertex", "anthropic", "openai", "openrouter"} <= set(every), r.stdout + r.stderr
    for line in lines[:-1]:
        p = every[line.split()[0]]
        assert f"interfaces: {', '.join(p['apis'])}" in line and (" ready " in line or " no credentials " in line), line
    assert not [x for x in r.stdout.split() if x.startswith(("sk-", "ya29."))], "whether credentials are there is said, never a credential"

    r = T.dfb("datasets")
    assert r.returncode == 0, r.stdout + r.stderr
    for n in datasets.names():
        recs = datasets.load(n)
        assert re.search(rf"^{n} +{len(recs)} targets, {sum(len(x['units']) for x in recs)} evaluation units; settings: {', '.join(datasets.info(n)['settings'])}; references: ", r.stdout, re.M), r.stdout
    assert {"casp16", "casp12"} <= set(datasets.names())
    r = T.dfb("datasets", "casp12")
    recs = datasets.load("casp12")
    lines = r.stdout.splitlines()
    assert r.returncode == 0 and len(lines) == len(recs) == 41 and [x.split()[0] for x in lines] == [x["target"] for x in recs], r.stdout[:400] + r.stderr
    assert lines[0].split()[1:3] == [str(recs[0]["length"]), "residues"] and lines[0].endswith("units " + " ".join(u["unit"] for u in recs[0]["units"])), lines[0]
    r = T.dfb("datasets", "no-such-dataset")
    assert r.returncode != 0 and "Traceback" not in r.stderr, r.stderr


# ------------------------------------------------------------------------------------------------ a description that is not usable
def test_a_kind_of_stream_that_nothing_reads_is_refused():
    """The `stream` of a description names how what the program prints is read. A word that is no kind of stream was read
    like generic-json without a word, and a parser of one's own that was not there, or had no such function, was found
    out when the first session of a run started. `dfb agents NAME`, the doctor and every run now say what is wrong."""
    d = T.scratch("commands_stream")
    ds = T.dataset(d)
    parser = "def events(line):\n    return []\n"
    usable = {"by name": described(d, "by-name", stream="generic-json"), "a parser": described(d, "own", {"parse.py": parser}, stream="parse.py:events"),
              "a parser given a name another way": described(d, "assigned", {"parse.py": "from json import loads as events\nrecords = events\n"}, stream="parse.py:records"),
              "a parser defined where it cannot be followed": described(d, "inside", {"parse.py": "if True:\n    def events(line):\n        return []\n"}, stream="parse.py:events")}
    for what, path in usable.items():
        assert agents.check(agents.load(path)) == [], f"{what}: {agents.check(agents.load(path))}"
    for kind in agents.STREAMS:
        assert agents.check(agents.load(described(d, "kind-" + kind, stream=kind))) == [], kind
        assert f'"{kind}"' in streams.__doc__, f"dfbench/streams.py does not name the kind {kind} that descriptions may use"
    not_usable = [
        ("a slip in the word", dict(stream="cluade"), {}, ("`stream` is 'cluade'", "claude, gemini, codex, generic-json, text", "FILE.py:FUNCTION", "agents/README.md")),
        ("a kind of another time", dict(stream="json"), {}, ("`stream` is 'json'",)),
        ("a parser that is not there", dict(stream="parse.py:events"), {}, ("the parser parse.py", "cannot be read", "beside the description")),
        ("a parser without the function", dict(stream="parse.py:records"), {"parse.py": parser}, ("the function records of parse.py", "defines none of that name")),
        ("a parser that is not Python", dict(stream="parse.py:events"), {"parse.py": "def events(line:\n"}, ("the parser parse.py", "is not Python")),
        ("no function named", dict(stream="parse.py:"), {"parse.py": parser}, ("after the colon stands the name of the parser's function",)),
        ("not a word at all", dict(stream=["claude"]), {}, ("`stream` must be a string",)),
    ]
    for k, (what, fields, files, words) in enumerate(not_usable):
        path = described(d, f"bad{k}", files, **fields)
        bad = agents.check(agents.load(path))
        assert len(bad) == 1 and all(w in bad[0] for w in words), f"{what}: {bad}"
        said = refused(lambda: R.plan(path, "none", dataset=ds, setting="closed-book", evaluators=[]), f"bad{k}", "is not usable", words[0])
        assert "Traceback" not in said
    assert agents.check(dict(agents.load(usable["a parser"]), dir=None)) == [], "a description that was not read from a file: its parser is not looked for"
    # through the commands: said, with exit code 1, and no session is started for a run of it
    path = described(d, "bad0", stream="cluade")
    r = T.dfb("agents", path)
    assert r.returncode == 1 and "problems: `stream` is 'cluade'" in r.stdout and "Traceback" not in r.stderr, r.stdout[-600:] + r.stderr
    r = T.dfb("run", "-a", path, "-m", "none", "-d", ds, "--setting", "closed-book", "--evaluator", "none", "--targets", "M1", "-o", os.path.join(d, "runs"))
    assert r.returncode != 0 and "is not usable: `stream` is 'cluade'" in r.stderr and "Traceback" not in r.stderr and not os.path.exists(os.path.join(d, "runs")), r.stdout + r.stderr
    found = [x for x in doctor.rows(ds, "closed-book", path, [], runs_dir=os.path.join(d, "runs"), isolation="sandbox") if x[0] == "agent bad0"]
    assert len(found) == 1 and found[0][1] is False and "`stream` is 'cluade'" in found[0][2], found


def test_a_field_that_nothing_reads_is_an_unknown_field():
    """The checker of descriptions passed two fields, `state` and `python`, that no code reads and no document names: a
    description that used one believed it had said something."""
    d = T.scratch("commands_fields")
    for field in ("state", "python", "colour"):
        bad = agents.check(agents.load(described(d, "with-" + field, **{field: "x"})))
        assert bad == [f"unknown field `{field}`"], (field, bad)
    assert agents.check(agents.load(described(d, "noted", _state="a field that begins with _ is a note"))) == []
    manual = open(os.path.join(T.REPO, "agents", "README.md")).read()
    unnamed = {k for k in agents._KEYS - {"name", "dir", "path"} if f"`{k}`" not in manual}      # (those three are what load() adds)
    assert unnamed <= {"network", "gateway_env"}, f"fields a description may have that agents/README.md does not name: {sorted(unnamed)} (the two of the earlier form apart)"


def test_the_list_of_agents_goes_on_past_a_file_that_is_no_description():
    """In a directory named in DFB_AGENTS_PATH every NAME.json and every NAME/agent.json is taken for a description. One that
    was not JSON ended `dfb agents` after the rows before it, the benchmark's own agents not shown; a JSON file of another
    kind that lay there (a file of providers) stood in the list like an agent that is merely not installed."""
    d = T.scratch("commands_list")
    mine = os.path.join(d, "mine")
    usable = described(mine, "usable")
    os.makedirs(os.path.join(mine, "agents", "slip"))
    with open(os.path.join(mine, "agents", "slip", "agent.json"), "w") as f:
        f.write('{\n "program": "true",\n "argv": ["{PROGRAM}"]\n "stream": "text"\n}\n')
    with open(os.path.join(mine, "agents", "providers.json"), "w") as f:
        json.dump({"standin": {"apis": ["openai-chat"], "url": "http://127.0.0.1:1"}}, f)
    r = T.dfb("agents", env=dict(NO_PROVIDERS, DFB_AGENTS_PATH=os.path.join(mine, "agents")))
    rows = {x.split()[0]: x for x in r.stdout.splitlines() if x.strip() and not x.startswith("A description")}
    assert set(rows) == {"usable", "slip", "providers"} | set(agents.names()), f"every description is listed, the benchmark's own too: {sorted(rows)}"
    assert " NOT READABLE " in rows["slip"] and os.path.join(mine, "agents", "slip", "agent.json") in r.stderr and "is not JSON" in r.stderr and "Traceback" not in r.stderr, r.stderr[-600:]
    assert " NOT USABLE " in rows["providers"] and "`dfb agents providers` says why" in rows["providers"] and "`program` is missing" in rows["providers"], rows["providers"]
    assert " here " in rows["usable"] and " here " in rows["baseline-extended"] and os.path.basename(usable) == "usable"
    assert r.returncode == 1, "a description that cannot be read is said by the exit code too"
    assert T.dfb("agents", env=NO_PROVIDERS).returncode == 0


def test_an_agent_in_a_directory_whose_name_ends_in_json_is_named_as_its_run_records_it():
    """agents.name_of() names an agent where its description need not be (the name of a run, the fleet's record of it), and
    must give the name load() gives, which the run records. A directory with agent.json in it whose name ends in .json
    was `x` by the first and `x.json` by the second: the run's name and the fleet said `x`, the run recorded `x.json`,
    and such a run that came home was refused as another test. A directory called agent.json was named by the one above it."""
    d = T.scratch("commands_agent_directory_json")
    x, called = described(d, "x.json"), described(d, "agent.json")
    old = os.getcwd()
    try:
        os.chdir(os.path.join(d, "agents"))
        for given, name in (("x.json", "x.json"), ("x.json/", "x.json"), ("./x.json", "x.json"), (x, "x.json"), (os.path.join(x, "agent.json"), "x.json"),
                            ("agent.json", "agent.json"), ("agent.json/", "agent.json"), (called, "agent.json"), (os.path.join(called, "agent.json"), "agent.json")):
            assert agents.name_of(given) == agents.load(given)["name"] == name, (given, agents.name_of(given), agents.load(given)["name"])
            assert jobs.make(agent=given, model="none")["name"].startswith(f"none_{name}_"), (given, jobs.make(agent=given, model="none")["name"])
    finally:
        os.chdir(old)
    assert agents.name_of(os.path.join(d, "nowhere", "mine.json")) == "mine", "a path that is not on this machine: named by the path alone, as before"


def test_a_program_that_does_not_start_says_why():
    """`PROGRAM --version` that fails: the first line of what a Python program says then is "Traceback (most recent call
    last):", which was all the doctor kept. A program file that may not be run was "unknown (PermissionError)". A
    program that printed a line before it failed was reported by that line, and not by the reason it gave on standard
    error."""
    d = T.scratch("commands_version")
    broken = os.path.join(d, "broken.py")
    with open(broken, "w") as f:
        f.write("#!/usr/bin/python3\nimport no_such_module_of_the_tests\n")
    os.chmod(broken, 0o755)
    said = agents.version(dict(program=broken))
    assert said.startswith("DOES NOT START: ") and "No module named 'no_such_module_of_the_tests'" in said and "Traceback" not in said, said
    plain = os.path.join(d, "plain.py")
    with open(plain, "w") as f:
        f.write("#!/usr/bin/python3\nprint('made-up 3.0')\nprint('a second line')\n")
    os.chmod(plain, 0o644)
    if os.geteuid() != 0:
        said = agents.version(dict(program=plain))
        assert said == f"DOES NOT START: {plain} cannot be run by this account (is it executable? chmod +x)", said
    os.chmod(plain, 0o755)
    assert agents.version(dict(program=plain)) == "made-up 3.0", "of a program that answers: the first line, as before"
    for name, script, want in (("chatty.sh", "echo 'first line'\necho 'the reason is on the last line' >&2\nexit 3", "the reason is on the last line"),
                               ("usage.sh", "echo 'first line'\necho 'usage: no such option'\nexit 2", "usage: no such option"),      # (nothing on standard error: what it printed last)
                               ("noisy.sh", "echo 'a warning of its own' >&2\necho 'made-up 4.0'", None)):                         # (it answers: the first line it printed)
        path = os.path.join(d, name)
        with open(path, "w") as f:
            f.write("#!/bin/sh\n" + script + "\n")
        os.chmod(path, 0o755)
        said = agents.version(dict(program=path))
        assert said == (f"DOES NOT START: {want}" if want else "made-up 4.0"), (name, said)


def test_a_first_part_of_a_model_that_is_no_provider_is_said_in_the_plan():
    """`-m PROVIDER/MODEL` with a slip in the provider's name (or in a shell without the file that names it): the whole
    word is then the model's name at the first provider that can be used, and nothing but the plan's line showed it."""
    d = T.scratch("commands_no_provider")
    ds, ag = T.dataset(d), T.agent(d, "model")
    run = lambda model: T.dfb("run", "-a", ag, "-m", model, "-d", ds, "--setting", "closed-book", "--evaluator", "none", "--targets", "M1", "-o", os.path.join(d, "runs"), "--dry-run")      # noqa: E731
    r = run("nosuch/some-model")
    assert r.returncode == 0 and "`nosuch` is no provider here (`dfb providers` lists them): the model is called `nosuch/some-model` as it stands, at none" in r.stdout, r.stdout + r.stderr
    r = run("none")
    assert r.returncode == 0 and "is no provider here" not in r.stdout, r.stdout
    assert not os.path.exists(os.path.join(d, "runs"))


# ------------------------------------------------------------------------------------------------ where the program of an agent is
@contextlib.contextmanager
def settings(**values):
    """Settings of the machine as the environment gives them, for a while (None: not set), and no machine file beside them."""
    before, machine = {k: os.environ.get(k) for k in values}, C.MACHINE
    try:
        C.MACHINE = {}
        for k, v in values.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
        yield
    finally:
        C.MACHINE = machine
        for k, v in before.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)


def test_a_description_that_is_a_variant_of_another_runs_the_same_program():
    """agents/gemini-cli-one-model.json is the description of Gemini CLI with one difference. On a machine whose machine file
    says where that program is (HARNESS_GEMINI_CLI) the variant was "NOT INSTALLED" until a second setting, of its own
    name, said the same again. A description that names its program by a bare name takes the place another agent's
    setting gives a program of that name (as session.program_of() reads the record of the image)."""
    d = T.scratch("commands_variant")
    place, other = os.path.join(d, "opt", "bin", "made-up-cli"), os.path.join(d, "elsewhere", "made-up-cli")
    for p in (place, other):
        os.makedirs(os.path.dirname(p))
        shutil.copy(os.path.join(described(d, "source"), "program.py"), p)
    first = described(d, "made-up-cli", program="made-up-cli")
    variant = os.path.join(d, "agents", "made-up-cli-one-model.json")    # a file beside the directory, as the benchmark's own variant is
    with open(variant, "w") as f:
        json.dump(dict(T.read_json(os.path.join(first, "agent.json")), about="The same program with one difference."), f)
    unset = dict(HARNESS_MADE_UP_CLI=None, HARNESS_MADE_UP_CLI_ONE_MODEL=None, HARNESS_ANOTHER=None, DFB_AGENT_PROGRAMS=None)
    with settings(**unset):
        assert agents.load(variant)["name"] == "made-up-cli-one-model" and agents.load(variant)["program"] == "made-up-cli" and not agents.there(agents.load(variant)), \
            "no setting names the program: its bare name, which PATH finds or nothing does"
    with settings(**dict(unset, HARNESS_MADE_UP_CLI=place)):
        a = agents.load(variant)
        assert agents.load(first)["program"] == place and a["program"] == place and agents.there(a), f"the variant finds the program the other's setting names: {a['program']}"
        assert agents.check(a) == []
    with settings(**dict(unset, HARNESS_MADE_UP_CLI=place, HARNESS_MADE_UP_CLI_ONE_MODEL=other)):
        assert agents.load(variant)["program"] == other and agents.load(first)["program"] == place, "a setting of its own name goes first"
    with settings(**dict(unset, HARNESS_MADE_UP_CLI=place, HARNESS_ANOTHER=other)):
        assert agents.load(variant)["program"] == "made-up-cli", "two settings that give a program of that name different places: neither is taken for it"
    with settings(**dict(unset, HARNESS_MADE_UP_CLI=place, HARNESS_ANOTHER=place)):
        assert agents.load(variant)["program"] == place, "two settings that name one place: that place"
    with settings(**dict(unset, HARNESS_MADE_UP_CLI="made-up-cli")):
        assert agents.load(variant)["program"] == "made-up-cli", "a setting that gives a bare name names no place"
    with settings(**dict(unset, HARNESS_MADE_UP_CLI=place, DFB_AGENT_PROGRAMS=os.path.dirname(other))):
        assert agents.load(variant)["program"] == other, "a directory of DFB_AGENT_PROGRAMS that holds the program goes before the other agents' settings"
    with settings(**dict(unset, HARNESS_MADE_UP_CLI=os.path.join(d, "opt", "bin", "another-name"))):
        assert agents.load(variant)["program"] == "made-up-cli", "a setting that names a program of another file name is none for this one"
    # the benchmark's own pair
    with settings(HARNESS_GEMINI_CLI="/somewhere/prefix/bin/gemini", HARNESS_GEMINI_CLI_ONE_MODEL=None, DFB_AGENT_PROGRAMS=None):
        assert agents.load("gemini-cli-one-model")["program"] == agents.load("gemini-cli")["program"] == "/somewhere/prefix/bin/gemini"
    manual = open(os.path.join(T.REPO, "machine.example.json")).read()
    assert "HARNESS_GEMINI_CLI" in manual and "Any agent has such a setting" in manual


def test_a_relative_place_of_an_agent_program_is_made_whole_or_refused():
    """A relative directory in DFB_AGENT_PROGRAMS, or a relative HARNESS_<NAME>: the doctor found the program (it looks from
    where the command is given), the run began, and every session ended at once without a model, because a session
    starts in a directory of its own, from where the path led nowhere. The run ended with zeros and exit code 0."""
    d = T.scratch("commands_relative")
    ds = T.dataset(d)
    ag = described(d, "elsewhere", program="made-up-program")            # its program is named by a bare name
    progs = os.path.join(d, "progs")
    os.makedirs(progs)
    shutil.copy(os.path.join(ag, "program.py"), os.path.join(progs, "made-up-program"))
    whole = os.path.join(progs, "made-up-program")
    unset = dict(HARNESS_ELSEWHERE=None, DFB_AGENT_PROGRAMS=None)
    with settings(**dict(unset, DFB_AGENT_PROGRAMS=os.path.relpath(progs))):
        a = agents.load(ag)
        assert a["program"] == whole and agents.program_path()[0] == progs and agents.there(a), f"a relative directory of programs is made whole where the command is given: {a['program']}"
    with settings(**dict(unset, HARNESS_ELSEWHERE=os.path.relpath(whole))):
        assert agents.load(ag)["program"] == whole, "and so is a relative place in the agent's own setting"
    with settings(**dict(unset, HARNESS_ELSEWHERE=whole)):
        assert agents.load(ag)["program"] == whole
    # a relative path written into the description itself leads nowhere from a session's directory: said, and no run starts with it
    for k, (program, usable) in enumerate((("bin/made-up-program", False), ("./made-up-program", False), ("{AGENT_DIR}/program.py", True), (whole, True), ("made-up-program", True))):
        with settings(**unset):
            path = described(d, f"written{k}", program=program)
            bad = agents.check(agents.load(path))
            assert (bad == []) == usable, (program, bad)
            if not usable:
                assert len(bad) == 1 and f"`program` is the relative path {program!r}" in bad[0] and "{AGENT_DIR}/..." in bad[0] and "HARNESS_<NAME>" in bad[0], bad
                refused(lambda: R.plan(path, "none", dataset=ds, setting="closed-book", evaluators=[]), "is not usable", "`program` is the relative path")
    # a run started beside a relative directory of programs: its session gets its model
    T.needs_run()
    runs = os.path.join(d, "runs")
    r = T.dfb("run", "--name", "rel", "-a", ag, "-m", "none", "-d", ds, "--setting", "closed-book", "--evaluator", "none", "--minutes", "1", "--start-gap", "0", "--targets", "M1",
              "-o", runs, cwd=d, env={"DFB_AGENT_PROGRAMS": "progs", "HARNESS_ELSEWHERE": ""})
    assert r.returncode == 0 and "never began" not in r.stdout and "Traceback" not in r.stderr, r.stdout[-2000:] + r.stderr[-2000:]
    row = T.read_jsonl(os.path.join(runs, "rel", "units.jsonl"))[0]
    assert row["model"] and row["gdt_ts"] > 0 and "retry" not in row, row
    assert T.read_json(os.path.join(runs, "rel", "run.json"))["harness_version"] == "made-up 1.0", "the program was found and asked for its version"


# ------------------------------------------------------------------------------------------------ where a run is written
def test_a_runs_directory_given_by_a_relative_path_gives_the_run_of_the_full_path():
    """`dfb run ... -o runs`: a directory relative to where the command is given. A session starts in a directory of its
    own, and from there the path led nowhere: under sandbox isolation every session ended before its program started,
    was run once more and ended the same way, and the run finished with zeros and exit code 0. The directory is made
    whole wherever it enters: on the command line, in run.run() for a caller from Python, in the machine's setting RUNS."""
    T.needs_run()
    d = T.scratch("commands_relative_runs")
    ds, ag = T.dataset(d), T.agent(d, "model")
    what = ["--name", "r", "-a", ag, "-m", "none", "-d", ds, "--setting", "closed-book", "--evaluator", "none", "--minutes", "1", "--start-gap", "0", "--targets", "M1,M2"]
    # (By unit: the file holds the lines in the order in which the sessions ended, and the two sessions of a run go side by side. Compared in the
    # order of the file, two of the three runs differed whenever their sessions ended in another order, and the test failed by chance.)
    lines = lambda runs: sorted((r["unit"], r["gdt_ts"], r["model"], r["stop"], r["ending"], r.get("retry")) for r in T.read_jsonl(os.path.join(runs, "r", "units.jsonl")))      # noqa: E731
    whole, given = T.dfb("run", *what, "-o", os.path.join(d, "whole"), cwd=d), T.dfb("run", *what, "-o", "given", cwd=d)
    assert whole.returncode == 0 and whole.stdout.rstrip().endswith("2 of 2 targets with a model; " + os.path.join(d, "whole", "r")), whole.stdout[-2000:] + whole.stderr[-2000:]
    assert given.returncode == 0 and "Traceback" not in given.stderr, given.stdout[-2000:] + given.stderr[-2000:]
    assert lines(os.path.join(d, "given")) == lines(os.path.join(d, "whole")) and all(x[1] > 0 and x[2] and x[5] is None for x in lines(os.path.join(d, "given"))), \
        f"the sessions of the run with the relative directory: {lines(os.path.join(d, 'given'))}"
    assert given.stdout.rstrip().endswith("2 of 2 targets with a model; " + os.path.join(d, "given", "r")), f"the run is the one of the full path, and is named by it: {given.stdout[-300:]}"
    assert sorted(os.listdir(d)) == ["agents", "given", "madeup", "whole"], f"nothing is written beside the two directories: {sorted(os.listdir(d))}"
    # a caller from Python: a path that is relative to where this process is
    summary = T.run("r", ag, d, ds, only=["M1", "M2"], runs_dir=os.path.relpath(os.path.join(d, "python")))
    assert summary["targets_without_model"] == 0 and lines(os.path.join(d, "python")) == lines(os.path.join(d, "whole")), lines(os.path.join(d, "python"))
    # the machine's setting, from the environment and from the machine file: whole from where the command is given
    machine = os.path.join(d, "machine.json")
    with open(machine, "w") as f:
        json.dump(dict(C.MACHINE, RUNS="by_the_file"), f)
    for given_by, want in (({"RUNS": "by_the_environment"}, "by_the_environment"), ({"RUNS": "", "DFB_MACHINE": machine}, "by_the_file")):
        p = subprocess.run([sys.executable, "-c", "from dfbench import config as C; print(C.RUNS)"], cwd=d, capture_output=True, text=True, timeout=120,
                           env=dict(os.environ, PYTHONPATH=T.REPO, PYTHONDONTWRITEBYTECODE="1", **given_by))
        assert p.returncode == 0 and p.stdout.strip() == os.path.join(d, want), p.stdout + p.stderr[-800:]
    # a job file names no directory for its runs: `-o` beside `-c` says it, on the same command line
    refused(lambda: jobs.make(agent=ag, model="none", runs_dir="given"), "unknown option(s) for a run: runs_dir")


# ------------------------------------------------------------------------------------------------ the examiner's own core limit
def test_the_examiner_sets_its_own_core_limit_to_one_where_the_machine_pipes_a_crash_to_a_program():
    """Where kernel.core_pattern is a pipe to a program, the kernel starts that program as root for a process that dies of
    a signal, with the memory of the dead process on its input. A core limit of 0 does not stop it; a limit of exactly
    1 does (sandbox/llsandbox.py has the rule, and gives a session that limit). What the examiner starts for itself had
    whatever limit the command was started under: a gateway, which holds the provider's credentials in its memory, a
    supervisor or a relay that died of a signal was handed to that program. No process dies here: the limits are read."""
    d = T.scratch("commands_core_limit")
    patterns = {}
    for name, text in (("pipe", "|/usr/share/crash-reporter/report -p%p -s%s -- %E\n"), ("file", "core.%p\n"), ("socket", "@/run/crash-handler.sock\n"), ("empty", "")):
        patterns[name] = os.path.join(d, name)
        with open(patterns[name], "w") as f:
            f.write(text)
    hard = resource.getrlimit(resource.RLIMIT_CORE)[1]                   # (of this process, and of every process it starts)
    look = ("first = list(resource.getrlimit(resource.RLIMIT_CORE))\ngave = cli_run.away_from_the_crash_handler(sys.argv[1])\n"
            "after = 'import json, resource; print(json.dumps(list(resource.getrlimit(resource.RLIMIT_CORE))))'\n"
            "started = json.loads(subprocess.run([sys.executable, '-c', after], capture_output=True, text=True, timeout=60).stdout)\n"
            "print(json.dumps([first, gave, list(resource.getrlimit(resource.RLIMIT_CORE)), started, llsandbox.core_limit(sys.argv[1])]))")

    def asked(pattern, soft, hard=hard):
        """In a process of its own that has this core limit: -> [the limit before, what the function gave, the limit after, the
        limit of a process started after it, the limit the sandbox would give a session started after it]."""
        code = f"import json, resource, subprocess, sys\nfrom dfbench import cli_run\nfrom dfbench.sandbox import llsandbox\nresource.setrlimit(resource.RLIMIT_CORE, ({soft}, {hard}))\n"
        p = subprocess.run([sys.executable, "-c", code + look, pattern], capture_output=True, text=True, timeout=120, cwd=T.base(),
                           env=dict(os.environ, PYTHONPATH=T.REPO, PYTHONDONTWRITEBYTECODE="1"))
        assert p.returncode == 0, p.stderr[-2000:]
        return json.loads(p.stdout)

    if hard != 0:                                                        # (under a hard limit of 0 nothing can be raised: the last case below)
        for soft in (0, hard) if hard != 1 else (0,):                    # no core file at all, as most commands are started; and as much as the hard limit gives
            assert asked(patterns["pipe"], soft) == [[soft, hard], 1, [1, hard], [1, hard], 1], \
                "a pipe: the soft limit is 1, for this process and what it starts; the hard limit stays, so the sandbox finds what it gives a session"
        assert asked(patterns["pipe"], 1) == [[1, hard], None, [1, hard], [1, hard], 1], "a limit that is 1 already is left"
    for name in ("file", "socket", "empty", "absent"):                   # no pipe, or nothing that can be read: left as it was
        for soft in (0, 1) if hard != 0 else (0,):
            got = asked(patterns.get(name) or os.path.join(d, "no-such-file"), soft)
            assert got[:4] == [[soft, hard], None, [soft, hard], [soft, hard]], f"{name}: {got}"
    assert asked(patterns["pipe"], 0, 0) == [[0, 0], None, [0, 0], [0, 0], 0], "a hard limit of 0 cannot be raised: left as it is (`dfb doctor` says what follows)"
    assert cli_run.CORE_PATTERN == llsandbox.CORE_PATTERN == "/proc/sys/kernel/core_pattern", "the examiner reads what the sandbox reads"
    # a run: the examiner, and what it has started for a session, have that limit while the session is under way
    T.needs_run()
    try:
        with open(cli_run.CORE_PATTERN, "rb") as f:
            pipe = f.read(1) == b"|"
    except OSError:
        pipe = False
    want = 1 if pipe and hard != 0 else resource.getrlimit(resource.RLIMIT_CORE)[0]
    ds, ag = T.dataset(d), T.agent(d, "slow:4")
    p = T.dfb("run", "--name", "r", "-a", ag, "-m", "none", "-d", ds, "--setting", "closed-book", "--evaluator", "none", "--minutes", "1", "--start-gap", "0", "--targets", "M1",
              "-o", os.path.join(d, "runs"), wait=False)
    seen, end = {}, time.time() + 120
    try:
        while not seen and p.poll() is None and time.time() < end:
            if os.path.exists(os.path.join(d, "runs", "r", "sessions", "t000", "started.txt")):      # the session's program is at work
                try:
                    started = [int(x) for thread in os.listdir(f"/proc/{p.pid}/task") for x in open(f"/proc/{p.pid}/task/{thread}/children").read().split()]
                    seen = dict({"the examiner": resource.prlimit(p.pid, resource.RLIMIT_CORE)[0]}, **{f"its process {x}": resource.prlimit(x, resource.RLIMIT_CORE)[0] for x in started})
                except OSError:
                    seen = {}
            time.sleep(0.05)
        out = p.communicate(timeout=300)[0]
    finally:
        if p.poll() is None:
            p.kill()
    assert p.returncode == 0 and len(seen) >= 2, f"the examiner and the supervisor of its session were not both seen ({seen}): {out[-2000:]}"
    assert all(soft == want for soft in seen.values()), f"the soft core limits while a session ran: {seen}; on this machine (a pipe: {pipe}; the hard limit: {hard}) the examiner's is {want}"
    assert T.read_jsonl(os.path.join(d, "runs", "r", "units.jsonl"))[0]["gdt_ts"] > 0


# ------------------------------------------------------------------------------------------------ parts of a run, and scoring again, as commands
def test_merge_and_rescore_as_commands():
    T.needs_run()
    d = T.scratch("commands_merge")
    ds, ag, runs = T.dataset(d), T.agent(d, "model"), os.path.join(d, "runs")
    there = ["-a", ag, "-m", "none", "-d", ds, "--setting", "closed-book", "--evaluator", "none", "--minutes", "1", "--start-gap", "0", "--targets", "M1,M2,M3,M4", "-o", runs]
    for part in ("1/2", "2/2"):
        r = T.dfb("run", "--name", "part" + part[0], "--shard", part, *there)
        assert r.returncode == 0, r.stdout + r.stderr
    r = T.dfb("merge", "whole", "part1", "part2", "-o", runs)
    summary = json.loads(r.stdout)
    assert r.returncode == 0 and (summary["name"], summary["targets"], summary["units"], summary["parts"]) == ("whole", 4, 5, ["part1", "part2"]), r.stdout + r.stderr
    assert summary == T.read_json(os.path.join(runs, "whole", "summary.json")) and len(T.read_jsonl(os.path.join(runs, "whole", "units.jsonl"))) == 5
    r = T.dfb("merge", "whole", "part1", "part2", "-o", runs)
    assert r.returncode != 0 and "exists already" in r.stderr and "Traceback" not in r.stderr, r.stderr
    r = T.dfb("merge", "twice", "part1", "part1", "-o", runs)
    assert r.returncode != 0 and "more than one part" in r.stderr and not os.path.exists(os.path.join(runs, "twice")), r.stderr
    r = T.dfb("merge", "none", "part1", "no-such-part", "-o", runs)
    assert r.returncode != 0 and "not a run" in r.stderr and "Traceback" not in r.stderr, r.stderr
    r = T.dfb("rescore", "whole", "part1", "-o", runs)
    again = [json.loads(x) for x in r.stdout.splitlines()]
    assert r.returncode == 0 and [(x["run"], x["units"], x["largest_gdt_ts_difference"]) for x in again] == [("whole", 5, 0.0), ("part1", 2, 0.0)], r.stdout + r.stderr


def test_rescore_says_what_scoring_needs_where_this_python_lacks_it():
    """`dfb rescore` with a Python that has no scipy (a machine with the image only) ended in a traceback that named a
    module. It says what scoring needs, and the two ways to have it."""
    d = T.scratch("commands_rescore_bare")
    ds, hidden, run = T.dataset(d), os.path.join(d, "hidden"), os.path.join(d, "runs", "r")
    os.makedirs(hidden)
    os.makedirs(run)
    with open(os.path.join(hidden, "scipy.py"), "w") as f:               # stands before the real one on the path of the command: this Python then has none
        f.write('raise ImportError("No module named scipy (it is hidden by the test)")\n')
    for file, content in (("run.json", dict(name="r", dataset=ds)), ("targets.json", {"t000": "M1"})):
        with open(os.path.join(run, file), "w") as f:
            json.dump(content, f)
    with open(os.path.join(run, "units.jsonl"), "w") as f:
        f.write(json.dumps(dict(unit="M1-D1", target="M1", gdt_ts=50.0, tm=0.5, model=True)) + "\n")
    r = T.dfb("rescore", "r", "-o", os.path.join(d, "runs"), env={"PYTHONPATH": hidden + os.pathsep + T.REPO})
    assert r.returncode != 0 and "Traceback" not in r.stderr, r.stderr[-800:]
    for words in ("scoring needs numpy and scipy, which this Python lacks", "hidden by the test", "./dfb --docker rescore RUN", "DFB_PYTHON"):
        assert words in r.stderr, f"`{words}` is not in: {r.stderr[-600:]}"
    assert not os.path.exists(os.path.join(run, "units_rescored.jsonl"))


def test_what_a_run_lacks_is_said_before_it_starts_with_where_to_look():
    d = T.scratch("commands_lacking")
    ds = T.dataset(d)
    absent = described(d, "absent", program="no-such-program-of-the-tests")
    r = T.dfb("run", "-a", absent, "-m", "none", "-d", ds, "--setting", "closed-book", "--evaluator", "none", "--targets", "M1", "-o", os.path.join(d, "runs"))
    assert r.returncode != 0 and "this machine lacks what these runs need:" in r.stderr, r.stderr[-800:]
    assert "agent absent: no-such-program-of-the-tests (not installed: no program of that name on PATH or in a directory of DFB_AGENT_PROGRAMS; the setting HARNESS_ABSENT says where it is)" \
        in r.stderr, f"a program that is not found: where it was looked for, and the setting that names it: {r.stderr[-800:]}"
    for words in ("`dfb doctor` says more", "`dfb --docker ...` brings everything but the data", "an agent of your own: agents/README.md says how its program reaches the image",
                  "--no-preflight starts all the same"):
        assert words in r.stderr, f"`{words}` is not in: {r.stderr[-600:]}"
    assert "Traceback" not in r.stderr and not os.path.exists(os.path.join(d, "runs")), "a run that is refused leaves nothing behind"
    manual = open(os.path.join(T.REPO, "agents", "README.md")).read()
    assert "DFB_AGENT_PROGRAMS" in manual and "docker/build.sh" in manual, "agents/README.md says how the program of an agent of one's own reaches the image"


# ------------------------------------------------------------------------------------------------ what the command line says about itself
def options(command):
    """-> the options of one command, as argparse holds them."""
    sub = argparse.ArgumentParser(add_help=False).add_subparsers()
    for module in (cli_run, doctor, S):
        module.register(sub)
    return [a for a in sub.choices[command]._actions if a.option_strings and a.dest != "help"]


def test_the_help_names_a_model_in_its_full_form_and_the_isolation():
    """A run names its model as PROVIDER/MODEL, and as PROVIDER:INTERFACE/MODEL where the provider's first interface that
    the agent has is not the one to use. Every text that tells how a model is named says the whole form."""
    whole = "[PROVIDER[:INTERFACE]/]MODEL"
    top = T.dfb("--help").stdout
    assert f"dfb run -a AGENT -m {whole}" in top and "vertex:openai-chat/gemini-4-neon" in top and "docs/models.md" in top, top
    assert "[--isolation sandbox|container]" in top and "docs/isolation.md" in top and re.search(r"^ +dfb setup \[--yes\] ", top, re.M) and "dfb doctor [--isolation container]" in top, top
    assert "[--evaluator geometry,physics|rosetta|none]" in top, "every evaluator there is"
    by = {a.dest: a for a in options("run")}
    assert whole in by["model"].help and "vertex:openai-chat/gemini-4-neon" in by["model"].help and "PROVIDER:INTERFACE" in by["provider"].help, (by["model"].help, by["provider"].help)
    assert "the dataset" in by["dataset"].help and "target set" not in " ".join(a.help or "" for a in options("run")), "one word for a dataset"
    assert f"where it names none: {C.EFFORT}" in by["effort"].help and agents.effort(dict(name="x")) == C.EFFORT, "the effort of a description that names none is said where the option is"
    last = T.dfb("providers", env=NO_PROVIDERS).stdout.rstrip().split("\n")[-1]
    assert whole in last and "vertex:openai-chat/gemini-4-neon" in last and "docs/models.md" in last, last
    refused(lambda: jobs.make(agent="claude-code"), whole)
    assert whole in R.run.__doc__ and "[PROVIDER/]MODEL" not in R.__doc__ + R.run.__doc__ + cli.__doc__
    for name in ("providers.json", os.path.join("..", "tests", "e2e", "providers_mini.json")):
        assert "PROVIDER:INTERFACE/MODEL" in T.read_json(os.path.join(T.REPO, "dfbench", name))["_about"], name
    # the form is the one the code reads
    assert providers.split("vertex:openai-chat/gemini-4-neon") == ("vertex:openai-chat", "gemini-4-neon") and providers.split("vertex/claude-fable-5-2") == ("vertex", "claude-fable-5-2")
    listed = T.dfb("--help").stdout
    for command in ("run", "merge", "rescore", "agents", "providers", "datasets", "doctor", "setup"):
        assert re.search(rf"^    {command} +\S", listed, re.M), f"`dfb --help` does not list {command}"


def test_every_option_has_one_long_name():
    """An option that has two long names has one that no document names (`--harness` stood beside `--agent`, in no
    document and no test). One long name, and at most one short one."""
    for command in ("run", "merge", "rescore", "agents", "providers", "datasets", "doctor", "setup"):
        for a in options(command):
            long, short = [o for o in a.option_strings if o.startswith("--")], [o for o in a.option_strings if not o.startswith("--")]
            assert len(long) == 1 and len(short) <= 1, f"dfb {command}: {a.option_strings}"
    assert {a.dest for a in options("setup")} == {"yes", "isolation"} and {"isolation", "data", "runs_dir"} <= {a.dest for a in options("doctor")}
    p = T.dfb("run", "--harness", "claude-code", "-m", "vertex/some-model", "--dry-run")
    assert p.returncode == 2 and "--harness" in p.stderr, p.stderr


if __name__ == "__main__":
    T.main(globals())
