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
"""Descriptions of runs and job files (jobs.py).

    python -m pytest tests/test_jobs.py        or        python tests/test_jobs.py

One run is described completely by a dictionary; a job file stands for many: lists stand for one run per value (all
combinations), `attempts` repeats every run, a `name` template names them. Mistakes are refused with what is wrong (an
unknown key, a name twice, a file without runs, one option under its two names, the two fields of a run that are no
keys of a job file: `attempt` and `evaluators`). The command line made for a run starts
exactly that run, sessions that are run again by hand and their reason included: printed by `dfb run --dry-run` and
given back to `dfb run --dry-run`, it comes out the same. The job files that come with the benchmark load, and name
agents and efforts that exist.
"""
import glob
import os
import shlex
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import support as T  # noqa: E402

from dfbench import agents, jobs  # noqa: E402
from dfbench import config as C  # noqa: E402


def refused(f, *words):
    """f() must end with a message for the person who made the mistake, holding these words."""
    try:
        f()
    except SystemExit as ex:
        assert all(w in str(ex) for w in words), f"the message does not say {words}: {ex}"
        return str(ex)
    assert False, "a mistake was accepted in silence"


def write(d, name, text):
    p = os.path.join(d, name)
    with open(p, "w") as f:
        f.write(text)
    return p


def test_one_run_described():
    s = jobs.make(agent="claude-code", model="vertex/claude-fable-5-2")
    assert set(s) == set(jobs.FIELDS), "a description has every field, set or not"
    assert (s["provider"], s["model"], s["dataset"], s["setting"], s["evaluators"], s["minutes"], s["rerun"]) == \
        ("vertex", "claude-fable-5-2", "casp16", "open-book", ["geometry", "physics"], 180.0, "paper"), "what a run is when nothing else is said: the published main setting"
    assert s["targets"] is None and s["subset"] is None and s["shard"] is None and s["fallback"] == [] and s["fallback_always"] is False and s["env"] == {}
    assert s["name"] == "claude-fable-5-2_claude-code_set16_open-book_r1"
    assert jobs.make(agent="claude-code", model="claude-fable-5-2", provider="vertex") == s, "the provider may be given apart from the model"
    t = jobs.make(agent="gemini-cli", model="vertex/gemini-4-neon", setting="closed-book", evaluator="none", minutes=600, attempt=3, shard="2/4", targets="T1201,T1231",
                  fallback="a,b", effort="XHIGH", turns=1500, env={"GOOGLE_CLOUD_LOCATION": "eu"})
    assert t["name"] == "gemini-4-neon_gemini-cli_set16_closed-book_eval-none_600m_r3_part2of4", "a name says what differs from the main setting"
    assert (t["evaluators"], t["shard"], t["targets"], t["fallback"], t["minutes"], t["env"]) == ([], (2, 4), ["T1201", "T1231"], ["a", "b"], 600.0, {"GOOGLE_CLOUD_LOCATION": "eu"})
    assert jobs.make(agent="x", model="m", evaluator=["geometry"])["evaluators"] == ["geometry"] and jobs.make(agent="x", model="m", evaluator="rosetta, geometry")["evaluators"] == ["rosetta", "geometry"]
    assert jobs.make(agent="x", model="m", targets=["T1201"], fallback=["a"], shard=[1, 3])["shard"] == (1, 3)


def test_a_model_name_may_hold_a_slash():
    s = jobs.make(agent="x", model="openrouter/qwen/qwen3-coder")
    assert (s["provider"], s["model"]) == ("openrouter", "qwen/qwen3-coder"), "the part before the first slash is a provider if one has that name"
    s = jobs.make(agent="x", model="qwen/qwen3-coder")
    assert (s["provider"], s["model"]) == (None, "qwen/qwen3-coder") and s["name"].startswith("qwen-qwen3-coder_x_"), "otherwise it belongs to the model's name, and the run's name has no slash"
    s = jobs.make(agent="x", model="qwen/qwen3-coder", provider="openrouter")
    assert (s["provider"], s["model"]) == ("openrouter", "qwen/qwen3-coder")


def test_an_agent_given_by_path_names_the_run_by_its_directory():
    d = T.scratch("jobs_agent_path")
    path = T.agent(d, "model", name="my-agent")
    for given in (path, os.path.join(path, "agent.json")):
        assert jobs.make(agent=given, model="none")["name"].startswith("none_my-agent_set16_"), given


def test_an_agent_has_one_name_however_its_path_is_written():
    """The name of a run, the fleet's record of it and the run's own record (`harness`) are made in three places, and the
    first two where the description need not be. They agree only if a path gives the name the loaded description has:
    given as `.`, an agent was named `.` by the first two and by its directory by the third, and the fleet took the run
    that came home for another test."""
    d = T.scratch("jobs_agent_spellings")
    path = T.agent(d, "model", name="my-agent")
    with open(os.path.join(d, "agents", "single.json"), "w") as f:       # a description that is one file, named by the file
        f.write(open(os.path.join(path, "agent.json")).read())
    os.makedirs(os.path.join(path, "sub"))
    old = os.getcwd()
    try:
        for cwd, spellings, name in ((path, (".", "./", "./agent.json", "agent.json", "../my-agent", "../my-agent/", "sub/..", path, path + "/", path + "//",
                                             os.path.join(path, "agent.json"), os.path.join(path, ".", "agent.json")), "my-agent"),
                                     (os.path.join(path, "sub"), ("..", "../", "../agent.json"), "my-agent"),
                                     (os.path.join(d, "agents"), ("my-agent/", "./my-agent", "my-agent/agent.json"), "my-agent"),
                                     (os.path.join(d, "agents"), ("single.json", "./single.json", os.path.join(d, "agents", "single.json")), "single")):
            os.chdir(cwd)
            for given in spellings:
                assert agents.name_of(given) == agents.load(given)["name"] == name, f"{given!r} in {cwd}: {agents.name_of(given)!r}, loaded as {agents.load(given)['name']!r}"
                assert jobs.make(agent=given, model="none")["name"].startswith(f"none_{name}_set16_"), (given, jobs.make(agent=given, model="none")["name"])
    finally:
        os.chdir(old)
    for known in agents.names():                                         # a name is itself
        assert agents.name_of(known) == known == agents.load(known)["name"]
    assert agents.name_of("no-such-agent") == "no-such-agent" and agents.name_of("/nowhere/at/all/their-agent/agent.json") == "their-agent", "asked without looking for the description"


def test_mistakes_are_refused():
    refused(lambda: jobs.make(agent="claude-code"), "agent", "model")
    refused(lambda: jobs.make(model="vertex/claude-fable-5-2"), "agent", "model")
    refused(lambda: jobs.make(agent="x", model="m", minuts=5), "minuts")
    refused(lambda: jobs.make(agent="x", model="m", name_template="mine_{k}"), "name_template", "`name`")      # (two keys that were once taken and dropped without a word)
    refused(lambda: jobs.make(agent="x", model="m", attempts=3), "attempts", "job file")
    # one option under its two names: given both, one was dropped without a word (the table's lost to the one of [defaults]), and the run was named by the other
    refused(lambda: jobs.make(agent="x", model="m", evaluator="none", evaluators=["geometry"]), "`evaluator` and `evaluators` are one option", "give one of them")
    refused(lambda: jobs.make(agent="x", model="m", evaluator="geometry", evaluators=["geometry"]), "one option")
    assert jobs.make(agent="x", model="m", evaluators=["geometry"])["evaluators"] == jobs.make(agent="x", model="m", evaluator="geometry")["evaluators"] == ["geometry"]
    assert jobs.make(agent="x", model="m", evaluator="none")["evaluators"] == jobs.make(agent="x", model="m", evaluators=[])["evaluators"] == [], "either name alone is taken, also for no evaluator"
    assert jobs.make(agent="x", model="m", evaluator=None, evaluators=None)["evaluators"] == ["geometry", "physics"]
    refused(lambda: jobs.make(agent="x", model="m", name="a run"), "a run")
    refused(lambda: jobs.make(agent="x", model="m", name="../elsewhere"), "elsewhere")
    refused(lambda: jobs.make(agent="x", model="m", shard="1of2"), "1of2", "I/N")
    # sessions run again by hand without the reason: the run refuses it when it starts, and so does its description (a dry run printed a line that could not start)
    refused(lambda: jobs.make(agent="x", model="m", again="T1"), "`again`", "only with the reason given", "`why`")
    refused(lambda: jobs.make(agent="x", model="m", again=["T1", "T2"], why="  "), "only with the reason given")
    assert jobs.make(agent="x", model="m", again="T1,T2", why="a second look")["again"] == ["T1", "T2"] and jobs.make(agent="x", model="m", why="a reason without targets")["again"] is None
    d = T.scratch("jobs_mistakes")
    refused(lambda: jobs.from_file(write(d, "no_runs.toml", '[defaults]\nagent = "x"\n')), "no [[runs]]")
    refused(lambda: jobs.from_file(write(d, "table.toml", '[[run]]\nagent = "x"\nmodel = "m"\n')), "run")
    refused(lambda: jobs.from_file(write(d, "key.toml", '[[runs]]\nagent = "x"\nmodel = "m"\nsettting = "open-book"\n')), "settting")
    refused(lambda: jobs.from_file(write(d, "twice.toml", '[[runs]]\nagent = "x"\nmodel = "m"\n[[runs]]\nagent = "x"\nmodel = "m"\n')), "m_x_set16_open-book_r1")
    refused(lambda: jobs.from_file(write(d, "name.toml", '[[runs]]\nagent = "x"\nmodel = ["m", "n"]\nname = "same"\n')), "same")
    refused(lambda: jobs.from_file(write(d, "template.toml", '[[runs]]\nagent = "x"\nmodel = "m"\nname_template = "mine_{k}"\n')), "name_template")
    refused(lambda: jobs.from_file(write(d, "both.toml", '[defaults]\nagent = "x"\nmodel = "m"\nevaluator = "none"\n[[runs]]\nevaluators = ["geometry"]\n')),
            "`evaluator` and `evaluators` are one option", "a job file says `evaluator`")
    refused(lambda: jobs.from_file(write(d, "no_reason.toml", '[[runs]]\nagent = "x"\nmodel = "m"\nname = "a_run"\nagain = ["T1"]\n')), "only with the reason given")
    assert [s["name"] for s in jobs.from_file(write(d, "named.toml", '[[runs]]\nagent = "x"\nmodel = "m"\nname = "mine_{k}"\nattempts = 2\n'))] == ["mine_1", "mine_2"], \
        "the two keys a table of a job file has besides the fields of a run"
    # ... and two fields of a run that are no keys of a job file, each beside the key that is. They were taken without a word: `attempt = 3` gave one run (the
    # number of a repetition is counted, whatever a file says), and a list under `evaluators` gave one run with every entry, its "none" dropped
    base = '[[runs]]\nagent = "x"\nmodel = "m"\n'
    for where in (base + "{}\n", "[defaults]\n{}\n" + base):
        refused(lambda: jobs.from_file(write(d, "attempt.toml", where.format("attempt = 3"))), "`attempt` is no key of a job file", "`attempts = K` repeats every run K times")
        refused(lambda: jobs.from_file(write(d, "evaluators.toml", where.format('evaluators = ["rosetta", "none"]'))), "`evaluators` is no key of a job file", "a job file says `evaluator`")
        assert len(jobs.from_file(write(d, "attempts.toml", where.format("attempts = 3")))) == 3
        assert [s["evaluators"] for s in jobs.from_file(write(d, "evaluator.toml", where.format('evaluator = ["rosetta", "none"]')))] == [["rosetta"], []]
    said = refused(lambda: jobs.from_file(write(d, "key2.toml", base + "evaluatorz = 1\n")), "evaluatorz", "also takes `attempts`")
    assert "attempt," not in said and "evaluators" not in said and " evaluator," in said, f"the keys a job file takes, and not the two it refuses: {said}"
    assert jobs.make(agent="x", model="m", attempt=3)["name"].endswith("_r3") and jobs.make(agent="x", model="m", evaluators=["rosetta"])["evaluators"] == ["rosetta"], \
        "a description itself has both fields, as before (the command line and the fleet make it so)"


def test_lists_attempts_and_names_of_a_job_file():
    d = T.scratch("jobs_file")
    specs = jobs.from_file(write(d, "many.toml", '''
about = "a job file of the tests"

[defaults]
dataset = "casp12"
minutes = 60
attempts = 2
evaluator = "geometry,physics"

[[runs]]
agent = "claude-code"
model = ["vertex/claude-fable-5-2", "vertex/claude-opus-5"]
setting = ["open-book", "closed-book"]
effort = "max"
fallback = ["claude-opus-5"]
env = {GOOGLE_CLOUD_LOCATION = "eu"}

[[runs]]
agent = "gemini-cli"
model = "vertex/gemini-4-neon"
evaluator = ["geometry,physics", "none", "rosetta"]
minutes = [180, 600]
attempts = 1
n_concurrent = 24
start_gap = 30
name = "neon_{evaluator}_{minutes}_{k}"

[[runs]]
agent = ["claude-code", "codex"]
model = "m"
effort = "low"
attempts = 1
dataset = "casp16"
targets = ["T1201", "T1231"]
'''))
    first, second, third = specs[:8], specs[8:14], specs[14:]
    assert len(specs) == 16, "2 models x 2 settings x 2 attempts, then 3 evaluators x 2 times, then 2 agents"
    assert [s["name"] for s in first] == [f"{m}_claude-code_set12_{s}_60m_r{k}" for m in ("claude-fable-5-2", "claude-opus-5") for s in ("open-book", "closed-book") for k in (1, 2)], \
        "all combinations, the first list outermost, the attempts innermost"
    assert all(s["dataset"] == "casp12" and s["minutes"] == 60.0 and s["fallback"] == ["claude-opus-5"] and s["env"] == {"GOOGLE_CLOUD_LOCATION": "eu"} and s["effort"] == "max" for s in first)
    assert [s["attempt"] for s in first] == [1, 2] * 4
    assert [s["name"] for s in second] == [f"neon_{e}_{m}_1" for e in ("geometry-physics", "none", "rosetta") for m in ("180", "600")], "a name template is filled in for every run"
    assert [s["evaluators"] for s in second] == [["geometry", "physics"]] * 2 + [[]] * 2 + [["rosetta"]] * 2, "a list of evaluator choices is one run per choice; a string with a comma is one choice"
    assert all(s["n_concurrent"] == 24 and s["start_gap"] == 30 and s["env"] == {} and s["fallback"] == [] for s in second), "a table's keys do not leak into the next"
    assert [(s["agent"], s["effort"]) for s in third] == [("claude-code", "low"), ("codex", "low")]
    assert all(s["dataset"] == "casp16" and s["targets"] == ["T1201", "T1231"] and s["minutes"] == 60.0 for s in third), "a table says otherwise than the defaults where it names a key"
    assert len({s["name"] for s in specs}) == len(specs)
    one = jobs.expand(dict(agent="x", model="m", attempts=3))
    assert [s["name"] for s in one] == [f"m_x_set16_open-book_r{k}" for k in (1, 2, 3)]


def test_the_command_line_of_a_run_starts_that_run():
    from dfbench import cli, cli_run
    d = T.scratch("jobs_command")
    ds, ag = T.dataset(d), T.agent(d, "model", name="made-up")
    base = dict(agent=ag, dataset=ds, setting="closed-book")
    specs = [jobs.make(name="plain", model="none", evaluator="none", minutes=1, **base),
             jobs.make(name="half", model="none", evaluator="geometry", minutes=2.5, **base),
             jobs.make(name="full_2", model="none", evaluator="geometry", effort="high", minutes=30, turns=1500, n_concurrent=3, start_gap=0.5, shard="2/3",
                       fallback=["one-model", "another-model"], fallback_always=True, rerun="none", targets=["M1", "M2", "M5"], attempt=2, **base),
             jobs.make(name="both", model="none", minutes=3, **base),                      # the evaluators of a run that names none: geometry and physics
             jobs.make(agent="claude-code", model="vertex/claude-fable-5-2", subset="v0", minutes=600),
             # sessions that are run a second time by hand, and why: left out of the line, what a dry run printed continued the run and ran nothing again
             jobs.make(name="by_hand", model="none", evaluator="none", minutes=1, again=["M2", "M5"], why="the endpoint left its calls unanswered: a second look, it's due", **base)]
    assert specs[3]["evaluators"] == ["geometry", "physics"]
    by_hand = jobs.command(specs[5])
    assert by_hand[by_hand.index("--again") + 1] == "M2,M5" and by_hand[by_hand.index("--why") + 1] == "the endpoint left its calls unanswered: a second look, it's due", by_hand
    assert "--again" not in jobs.command(specs[0]) and "--why" not in jobs.command(specs[0]) and "--why" not in jobs.command(dict(specs[0], why="a reason without targets"))
    ap = cli.parser()
    for s in specs:
        line = jobs.command(s)
        assert line[:2] == ["dfb", "run"] and all(isinstance(x, str) for x in line)
        a = ap.parse_args(line[1:])
        again = cli_run.specs(a)                                         # read as the command reads it: the same description (but for the number of the
        assert len(again) == 1 and {k: v for k, v in again[0].items() if k != "attempt"} == {k: v for k, v in s.items() if k != "attempt"}, \
            f"{s['name']}: {[(k, s[k], again[0][k]) for k in s if s[k] != again[0][k]]}"      # repetition, which is in the name the line carries)
        assert (a.name, a.agent, a.dataset, a.setting, a.minutes, a.rerun, a.subset) == (s["name"], s["agent"], s["dataset"], s["setting"], s["minutes"], s["rerun"], s["subset"])
        assert a.model == (s["provider"] + "/" if s["provider"] else "") + s["model"] and a.evaluator == (",".join(s["evaluators"]) or "none")
        assert (a.effort, a.max_turns, a.n_concurrent, a.start_gap) == (s["effort"], s["turns"], s["n_concurrent"], s["start_gap"])
        assert (a.targets.split(",") if a.targets else None) == s["targets"] and a.fallback_always == s["fallback_always"]
        assert ([x for x in (a.fallback_model or "").split(",") if x], a.shard) == (s["fallback"], f"{s['shard'][0]}/{s['shard'][1]}" if s["shard"] else None)
        assert ((a.again.split(",") if a.again else None), a.why) == (s["again"], s["why"])
    # the same through the command itself: the line of a run, given to `dfb run --dry-run`, is printed again as it is.
    # (--dry-run plans the run, and a run with the physics evaluator is refused where its library is not on the machine:
    # that description is given to the command only where the library is. The three others need nothing.)
    physics = all(os.path.isdir(x) for x in C.EVALUATORS["physics"]["rx"])
    for s in (specs[:4] if physics else specs[:3]) + specs[5:]:
        line = shlex.join(jobs.command(s))                               # (as a shell takes it: a reason is a sentence)
        r = T.dfb(*jobs.command(s)[1:], "--dry-run", "-o", os.path.join(d, "runs"))
        printed = [x for x in r.stdout.splitlines() if x.startswith("dfb run ")]
        assert r.returncode == 0 and printed == [line] and shlex.split(printed[0]) == jobs.command(s), r.stdout[-2000:] + r.stderr[-2000:]
        assert line == " ".join(jobs.command(s)) or s["why"], "a line without a sentence in it is printed word by word, as it was"
    assert not os.path.exists(os.path.join(d, "runs")), "--dry-run starts nothing and writes nothing"
    # a job file that says so: the line of its run carries both
    path = write(d, "again.toml", f'[[runs]]\nname = "by_hand"\nagent = "{ag}"\nmodel = "none"\ndataset = "{ds}"\nsetting = "closed-book"\nevaluator = "none"\n'
                                  'minutes = 1\nagain = ["M2", "M5"]\nwhy = "the endpoint left its calls unanswered: a second look, it\'s due"\n')
    r = T.dfb("run", "-c", path, "--dry-run", "-o", os.path.join(d, "runs"))
    printed = [x for x in r.stdout.splitlines() if x.startswith("dfb run ")]
    assert r.returncode == 0 and len(printed) == 1 and shlex.split(printed[0]) == by_hand, r.stdout[-2000:] + r.stderr[-2000:]


BESIDE_A_FILE = {"config", "only", "targets", "subset", "n_concurrent", "start_gap", "env", "prune_mb", "runs_dir", "dry_run", "no_preflight"}


def test_beside_a_job_file_the_command_line_says_how_the_runs_go_and_never_what_is_run():
    """`dfb run -c FILE`: what is run is the file's to say. An option that says what is run is refused beside the file
    (dropped in silence, it would leave someone believing they had run something else). The options about how the runs go
    on this machine, and about which part of them, are laid over every run of the file. No option of `dfb run` is neither."""
    import argparse
    from dfbench import cli, cli_run
    d = T.scratch("jobs_beside_a_file")
    ds, ag = T.dataset(d), T.agent(d, "model", name="made-up")
    path = write(d, "jobs.toml", f'[defaults]\nagent = "{ag}"\nmodel = "none"\ndataset = "{ds}"\nsetting = "closed-book"\nevaluator = "none"\nminutes = 1\n'
                                 'targets = ["M1", "M2", "M3"]\nenv = {PLACE = "file", KEPT = "yes"}\n\n'
                                 '[[runs]]\nname = "first_r{k}"\nattempts = 2\nn_concurrent = 3\nstart_gap = 4\n\n[[runs]]\nname = "second"\n')
    ap = cli.parser()
    specs = lambda *more: cli_run.specs(ap.parse_args(["run", "-c", path, *more]))      # noqa: E731
    plain = specs()
    assert plain == jobs.from_file(path) and [s["name"] for s in plain] == ["first_r1", "first_r2", "second"]

    # every option of `dfb run`: refused beside the file by its name, or one of those that are laid over the file's runs
    scratch = argparse.ArgumentParser(add_help=False).add_subparsers()
    cli_run.register(scratch)
    seen = set()
    for action in scratch.choices["run"]._actions:
        if action.dest in ("help", "config"):
            continue
        seen.add(action.dest)
        value = ([] if action.nargs == 0 else [str(action.choices[0])] if action.choices else ["2"] if action.type in (int, float)
                 else [dict(only="first", targets="M1", env="A=1", shard="1/2").get(action.dest, "x")])
        line = [max(action.option_strings, key=len)] + value
        if action.dest in BESIDE_A_FILE:
            assert specs(*line), line
        else:
            said = refused(lambda: specs(*line), "-c " + path, "what is run", "the file's to say",
                           "Beside -c: --only, --targets, --subset, -n, --start-gap, --env, --prune-mb, -o, --dry-run")
            assert any(o + " says what is run" in said for o in action.option_strings), f"the message names the option that was given ({line}): {said}"
    assert BESIDE_A_FILE - {"config"} <= seen and {"agent", "model", "minutes", "setting", "evaluator", "rerun", "name", "again", "attempts", "shard"} <= seen - BESIDE_A_FILE
    refused(lambda: specs("--minutes", "5", "--rerun", "none"), "--minutes, --rerun say what is run")

    # how the runs go on this machine, and which part of them: laid over every run of the file
    over = specs("--targets", "M2,M5", "-n", "1", "--start-gap", "0", "--prune-mb", "20", "--env", "PLACE=line", "--env", "MORE=1")
    laid = ("targets", "n_concurrent", "start_gap", "prune_mb", "env")
    assert len(over) == 3 and all((s["targets"], s["n_concurrent"], s["start_gap"], s["prune_mb"]) == (["M2", "M5"], 1, 0.0, 20.0) for s in over), over
    assert all(s["env"] == {"PLACE": "line", "KEPT": "yes", "MORE": "1"} for s in over), "a setting of the gateway that the line names replaces the file's; the file's others stay"
    assert [{k: v for k, v in s.items() if k not in laid} for s in over] == [{k: v for k, v in s.items() if k not in laid} for s in plain], "nothing else of a run is changed"
    assert (plain[0]["n_concurrent"], plain[0]["start_gap"], plain[2]["n_concurrent"], plain[0]["env"]) == (3, 4, None, {"PLACE": "file", "KEPT": "yes"})
    assert all(s["subset"] == "v0" and s["targets"] is None for s in specs("--subset", "v0")), "a subset named on the line stands in place of the file's targets: one or the other"
    assert jobs.from_file(path, over=dict(targets=None, subset=None, n_concurrent=None, start_gap=None, prune_mb=None, env=None)) == plain
    refused(lambda: jobs.from_file(path, over=dict(minutes=5)), "minutes cannot be laid over")

    # --only chooses among the runs of the file, by words of their names
    assert [s["name"] for s in specs("--only", "second,r2")] == ["first_r2", "second"]
    refused(lambda: specs("--only", "third"), "--only third", "first_r1", "first_r2", "second")
    refused(lambda: cli_run.specs(ap.parse_args(["run", "-a", ag, "-m", "none", "--only", "second"])), "--only", "-c FILE")

    # through the command itself: refused without a trace of the program, and what is laid over stands in the lines it prints
    runs = os.path.join(d, "runs")
    r = T.dfb("run", "-c", path, "--minutes", "5", "--dry-run", "-o", runs)
    assert r.returncode != 0 and "--minutes says what is run" in r.stderr and "Traceback" not in r.stderr and "dfb run " not in r.stdout, r.stdout + r.stderr
    r = T.dfb("run", "-c", path, "--only", "second,r1", "--targets", "M2", "-n", "1", "--env", "PLACE=line", "--dry-run", "-o", runs)
    lines = [x for x in r.stdout.splitlines() if x.startswith("dfb run ")]
    assert r.returncode == 0 and [x.split()[3] for x in lines] == ["first_r1", "second"], r.stdout + r.stderr
    assert all(" --targets M2 " in x + " " and " --n-concurrent 1 " in x and " --env PLACE=line" in x and " --env KEPT=yes" in x and " --minutes 1 " in x for x in lines), lines
    assert not os.path.exists(runs), "--dry-run starts nothing and writes nothing"


def test_a_list_of_efforts_gives_runs_with_names_of_their_own():
    d = T.scratch("jobs_efforts")
    specs = jobs.from_file(write(d, "efforts.toml", '[[runs]]\nagent = "claude-code"\nmodel = "vertex/claude-fable-5-2"\neffort = ["low", "max"]\n'))
    assert [s["effort"] for s in specs] == ["low", "max"] and len({s["name"] for s in specs}) == 2
    specs = jobs.from_file(write(d, "named.toml", '[[runs]]\nagent = "claude-code"\nmodel = "vertex/claude-fable-5-2"\neffort = ["low", "max"]\nname = "fable_{effort}_{k}"\n'))
    assert [s["name"] for s in specs] == ["fable_low_1", "fable_max_1"]


def test_the_command_line_carries_the_settings_of_the_gateway():
    s = jobs.make(agent="gemini-cli", model="vertex/gemini-4-neon", env={"GOOGLE_CLOUD_LOCATION": "eu"})
    assert "eu" in " ".join(jobs.command(s)), " ".join(jobs.command(s))


def test_a_dataset_given_by_path_names_the_run_by_its_directory():
    d = T.scratch("jobs_dataset_path")
    s = jobs.make(agent="baseline-extended", model="none", dataset=T.dataset(d), setting="closed-book", evaluator="none")
    assert s["name"] == "none_baseline-extended_madeup_closed-book_eval-none_r1", s["name"]


def test_the_job_files_that_come_with_the_benchmark():
    from dfbench import cli
    import tomllib
    files = []
    for path in sorted(glob.glob(os.path.join(T.REPO, "configs", "*.toml"))):      # the job files among them: the ones that describe runs
        with open(path, "rb") as f:
            if "runs" in tomllib.load(f):
                files.append(path)
    names = {os.path.basename(p) for p in files}                         # the job files the README names: the published experiments, a quick first look
    assert {"paper_casp16.toml", "paper_casp16_ablation.toml", "paper_casp12.toml", "quick.toml"} <= names, f"configs/ holds {sorted(names)}"
    ap, known = cli.parser(), set(agents.names())
    for path in files:
        specs = jobs.from_file(path)
        assert specs and len({s["name"] for s in specs}) == len(specs), path
        for s in specs:
            assert s["agent"] in known, f"{os.path.basename(path)}: no agent {s['agent']}"
            assert agents.effort(agents.load(s["agent"]), s["effort"]) == (s["effort"] or agents.load(s["agent"]).get("effort") or "max"), f"{os.path.basename(path)}: {s['name']}"
            assert s["provider"], f"{os.path.basename(path)}: {s['name']} names no provider with its model"
            assert ap.parse_args(jobs.command(s)[1:]).name == s["name"]


def test_the_name_of_a_run_does_not_say_where_its_targets_are_from():
    """A session can read the path of its workspace, and with it the name of its run. The task text says nothing of where
    a target comes from; neither may the names the benchmark gives by itself."""
    for path in sorted(os.listdir(os.path.join(C.ROOT, "configs"))):
        if not path.endswith(".toml") or "[[runs]]" not in open(os.path.join(C.ROOT, "configs", path)).read():
            continue
        for s in jobs.from_file(os.path.join(C.ROOT, "configs", path)):
            assert "casp" not in s["name"].lower(), f"configs/{path}: the run {s['name']} carries the dataset's name into every session's path"
    for dataset in ("casp16", "casp12"):
        assert "casp" not in jobs.make(agent="claude-code", model="vertex/some-model", dataset=dataset)["name"].lower()


if __name__ == "__main__":
    T.main(globals())
