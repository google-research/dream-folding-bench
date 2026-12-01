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
"""Do the documents say what the code does?

    python -m pytest tests/test_documents.py        or        python tests/test_documents.py [WORD ...]

The statements of README.md, VERSIONS.md, docs/rules.md, docs/results.md, docs/models.md, agents/README.md,
configs/README.md, prompts/README.md, datasets/README.md, tests/README.md, dfbench/evaluators/README.md and CONTRIBUTING.md
that can be held against the code, against the published per-unit scores (results/published) and, where they are on this
machine, against the published runs themselves. Each test stands for a statement that was wrong once, or for one that was
asked for and is held to what it says:

    the leaderboard of README.md      is `dfb leaderboard results/published --evaluator geometry,physics` to the digit; a row over
                                      fewer units says so; sessions run again outside the rule are marked, with the scores without them
    commands and files                every `dfb` command the documents print is one the code takes; every file they name is there
                                      (the reference pages too: docs/models.md, docs/results.md, docs/scaling.md, the agents' own pages)
    the quick start                   its board shows its run; its examples run the published models as published; what it says of
                                      seconds, of cost and of what a machine needs is what is measured here; how the docker command
                                      is named where Docker needs sudo
    the image                         where a command given with `--docker` puts things; which commands need no more than python3;
                                      how an agent of one's own reaches the container; what the two images hold; what a package
                                      installed without its checkout says
    what a session has                the libraries it can import by its evaluators, and pyhmmer in every setting; the one kind of
                                      endpoint whose session holds a key; what the gateways refuse of what a provider kept; what the
                                      sandbox gives a program, what the program finds when it starts, and which exceptions a
                                      container of its own can add; which evaluators a run has by default, and what they report on
                                      after a session
    the agents                        the state of every description as its own words give it; the optional description of Gemini CLI;
                                      what is read of what a program prints; where a description's program is looked for, and what
                                      `dfb agents` marks in a directory of descriptions; what the check of a description does not
                                      ask; what "one agent" does not stop; a name before the slash that is no provider, with the
                                      credentials of a provider and without any
    scoring                           which chain is the model (the first among the lines whose numbers the target has), and whether
                                      the order of its residues counts; what lDDT does not ask, and what a file that is no structure
                                      gets on it over the dataset of the published table; whose doing a scoring program out of its
                                      time is
    sessions run again                what decides each case of the rule (the words of a broken connection, how long a gateway waits
                                      for an endpoint, a program that never began); a run that is started again, and what the rule
                                      still gives a session that had ended; a session at which the examiner itself failed; one whose
                                      agent program was never started; the twelve run again by hand
    what a run leaves                 every name a session's end can have, the fields that go with them, and what the tables read of
                                      a session's own directory; what the line of a unit whose scoring failed holds, and what
                                      `dfb rescore` writes and prints (docs/results.md)
    what a result must state          every option that says what is run; settings share a row and never a cell
    job files                         every key and every field of a name is in their manual; sessions run again by a job file; what
                                      `prune_mb` removes, and how pruned.json lists it; what the image has for a dry run; the first
                                      look is the share it says; the files of the published experiments stand for the published runs
    a dataset of one's own            given by its path, it is told where the lines of a setting belong (datasets/README.md)
    what is private                   the check passes over an example address, and over nothing that stands beside one or only
                                      begins like one
    the page of the tests             every test file has a row of its own, and the time of the whole suite is what the times of
                                      its files add up to (tests/README.md)
    the release check                 what its last lines name, and where a test that skips for anything else is said (CONTRIBUTING.md)
    VERSIONS.md                       a row for every part of the carried-over code that was changed; the rows on the gateways, the
                                      readers, the proxy, the watch, and on a run that is started again, against the code; the rows
                                      on what the sandbox's filter answers itself since the published runs (a socket that listens,
                                      a new namespace, the newer mount calls, the mount table, the attributes of files), against
                                      the sandbox and, where the earlier code is here, against the sandbox of the published runs
    counts of the published runs      which Gemini runs had which settings and which sessions the whole answers, which Claude Code
                                      sessions the earlier command line and which several closing records, what the workspaces and
                                      the final models hold (VERSIONS.md, docs/rules.md), in how many sessions the agents modelled
                                      with PyRosetta: counted again from the runs themselves (skipped unless DFB_EARLIER_RUNS and
                                      DFB_EARLIER_RUNS_CASP12 name them; two also need DFB_EARLIER_REPOSITORY). The search of every
                                      line every session printed, behind three rows of VERSIONS.md, runs only with DFB_SLOW=1; for
                                      the four kinds the repository's audit reports it is the audit's own search (held on a made-up
                                      record, which needs nothing).

A sentence that is reworded keeps its test by keeping what the test reads: the number, the command, the name. No model, no
network; the programs started are `dfb` on the published scores and on made-up runs, the scorer (also with a stand-in for
its TM-score program that fails), probes in the sandbox of a session, and the check for what is private on made-up copies
of a repository.
"""
import calendar
import collections
import contextlib
import io
import json
import os
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import support as T  # noqa: E402

from dfbench import agents, cli, cli_run, datasets, jobs, providers  # noqa: E402
from dfbench import config as C  # noqa: E402
from dfbench import docker as D  # noqa: E402
from dfbench.report import board as B  # noqa: E402
from dfbench.report import render  # noqa: E402

DOCUMENTS = ("README.md", "VERSIONS.md", "docs/rules.md", "agents/README.md", "agents/opencode/README.md", "configs/README.md", "prompts/README.md",
             "dfbench/evaluators/README.md")
# The reference pages, which also name a command by its name alone (`dfb show`) or with a letter where a number goes (`dfb run -n N`): of their
# commands the name and every option must be the code's; what the parser misses of such a span is only what the page left out on purpose.
PAGES = ("docs/models.md", "docs/results.md", "docs/scaling.md", "agents/antigravity/README.md", "agents/mini/README.md", "results/README.md", "CONTRIBUTING.md")
NAMED_ONLY = re.compile(r"the following arguments are required|expected one argument|invalid (?:int|float) value: '[A-Z]+'")
PUBLISHED = os.path.join(T.REPO, "results", "published")
MAIN = ["geometry", "physics"]                                          # the evaluators of the published main results
EXAMPLES = ("myagent", "path/to/", "yourprovider", "some/model")         # made-up names the documents use where a reader puts their own
WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 9: "nine", 12: "twelve"}
ORDINALS = {2: "second", 3: "third", 4: "fourth", 5: "fifth"}


def text(*path):
    with open(os.path.join(T.REPO, *path), encoding="utf-8") as f:
        return f.read()


def flat(s):
    """A passage as one line: sentences run over line breaks."""
    return " ".join(s.split())


def section(doc, head, level="## "):
    """The text under one heading of a document, up to the next heading of that level."""
    assert level + head in doc, f"the document has no section {head!r}"
    return doc.split(level + head, 1)[1].split("\n" + level, 1)[0]


def paragraph(doc, words):
    """The one paragraph of a document that holds these words."""
    found = [p for p in doc.split("\n\n") if words in flat(p)]
    assert len(found) == 1, f"{len(found)} paragraphs hold {words!r}"
    return flat(found[0])


def blocks(doc):
    """The code blocks of a document: -> [[line]]."""
    return [b.split("\n")[1:] for b in doc.split("```")[1::2]]


def command(line):
    """A line or a span that gives a `dfb` command -> its arguments (without a leading --docker), or None where it is no
    command to be taken at its word: no `dfb` at all, a synopsis (brackets, a bar, `<...>`), or nothing after the dots.
    What follows a `#` is a comment. In a synopsis a description may follow the command after a gap without one: of the
    pieces between such gaps as many are taken as `dfb` still reads (all of them where it reads none: then the line is
    reported as it stands)."""
    line = re.split(r"\s+#(\s|$)", line.strip(), 1)[0]
    if re.search(r"[\[\]|<>]", line):
        return None
    pieces, first = re.split(r"\s{3,}", line), None
    for k in range(len(pieces), 0, -1):
        try:                                                             # (dots that stand for what is left out are no argument; "..." in quotes is one)
            words = shlex.split(re.sub(r"(?:(?<=\s)|^)\.\.\.(?=\s|$)", "", " ".join(pieces[:k])))
        except ValueError:
            return None
        while words and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", words[0]):     # NAME=VALUE before the command
            words = words[1:]
        if not words or words[0] not in ("./dfb", "dfb"):
            return None
        argv = words[1:]
        if argv[:1] == ["--docker"]:
            argv = argv[1:]
        first = first or argv
        if not argv or "--help" in argv or parsed(argv)[0] is not None:
            return argv or None
    return first


def commands(doc):
    """Every `dfb` command a document prints, in its code blocks and between backquotes in its text: -> [arguments]."""
    out = [command(line) for b in blocks(doc) for line in b]
    out += [command(span) for span in re.findall(r"`([^`\n]+)`", "".join(doc.split("```")[0::2]))]
    return [a for a in out if a]


_parser = []


def parsed(argv):
    """The arguments as `dfb` reads them, or the parser's complaint."""
    if not _parser:
        _parser.append(cli.parser())
    said = io.StringIO()
    try:
        with contextlib.redirect_stderr(said), contextlib.redirect_stdout(io.StringIO()):
            return _parser[0].parse_args(argv), ""
    except SystemExit as ex:
        return None, said.getvalue().strip().split("\n")[-1] or f"it ended with {ex.code}"


_boards = {}


def boards(**kw):
    """The boards of the published per-unit scores, as `dfb leaderboard results/published ...` builds them."""
    key = json.dumps(kw, sort_keys=True)
    if key not in _boards:
        _boards[key] = B.build([PUBLISHED], **kw)[0]
    return _boards[key]


def board(name, **kw):
    if kw.get("subset"):                                                 # (a subset is a subset of a dataset: the board is then asked for that one)
        kw["dataset"] = name
    return next(b for b in boards(**kw) if b["dataset"] == name)


def cell(value):
    """A score as the README prints it: mean ± standard deviation over the runs."""
    return render.pm(value, "gdt_ts", wide=False)


def published_row(model, **kw):
    return next(r for r in board("casp16", evaluators=MAIN, **kw)["rows"] if r["model"] == model)


def by_hand():
    """The sessions of the published runs that were run again by a decision the rule does not cover, as the comparison of the
    rule with the published runs names them (tests/parity/test_rule_parity.py): {run: {session}}."""
    if os.path.join(T.TESTS, "parity") not in sys.path:
        sys.path.insert(0, os.path.join(T.TESTS, "parity"))
    import test_rule_parity as P
    out = {}
    for run, session in P.BY_HAND:
        out.setdefault(run, set()).add(session)
    return out, P


# ------------------------------------------------------------------------------------------------ the leaderboard of the README
def test_the_leaderboard_of_the_readme_is_the_board_of_the_published_runs():
    """README.md, "Leaderboard": the table is `dfb leaderboard results/published --evaluator geometry,physics`, row for row and
    to the digit; the row of a reference predictor says over how many units it is when that is not all of them; the sentence
    on CASP12 gives the numbers of that board."""
    readme = text("README.md")
    lb = section(readme, "Leaderboard")
    b = board("casp16", evaluators=MAIN, show_baselines="shown")
    rows = [[c.strip() for c in line.strip().strip("|").split("|")] for line in lb.split("\n") if line.startswith("|")]
    mine = [r for r in rows if r[0].isdigit()]
    marks = lambda name: name.replace(" §", "")                           # (the mark of the next test is not the board's)
    said = [(int(r[0]), marks(r[1]), r[2], r[3].strip("*"), r[4].strip("*")) for r in mine]
    there = [(r["rank"], r["name"] + (" " + render.MARK if r["marked"] else ""), r["agent_name"], cell(r["settings"]["closed-book"]["gdt_ts"]),
              cell(r["settings"]["open-book"]["gdt_ts"])) for r in b["rows"]]
    assert said == there, "README.md and the board differ:\n" + "\n".join(f"  README {x}\n  board  {y}" for x, y in zip(said, there) if x != y) \
        + f"\n  ({len(said)} rows in README.md, {len(there)} on the board)"
    head = flat(lb.split("|", 1)[0])
    assert f"{b['targets']} targets, {b['units']} evaluation units" in head and "three runs" in head, head
    assert {c["n"] for r in b["rows"] for c in r["settings"].values()} == {3} and {r["minutes"] for r in b["rows"]} == {180.0}, "three runs of three hours in every cell"
    best = max(b["rows"], key=lambda r: r["settings"]["open-book"]["gdt_ts"]["mean"])
    assert [r[4] for r in mine if r[4].startswith("**")] == ["**" + cell(best["settings"]["open-book"]["gdt_ts"]) + "**"], "the best open-book score is the one in bold"

    # the reference predictor: its score as the board gives it, and over how many units where that is not every unit
    others = [r for r in rows if not r[0].isdigit() and r[1] and not set(r[1]) <= set("-") and r[1] != "Model"]
    assert len(others) == 1, others
    ref = next(x for x in b["baselines"] if x["name"] in others[0][1])
    assert others[0][4].strip("*") == f"{ref['gdt_ts']:.1f}", (others[0], ref["gdt_ts"])
    assert ref["units"] == ref["of"] or f"{ref['units']} of the {ref['of']} units" in others[0][1], \
        f"{ref['name']} is over {ref['units']} of the {ref['of']} units, and its row does not say so: {others[0][1]}"

    # CASP12: the two runs of the first model, and the best server of that assessment on the same units
    m = re.search(r"On CASP12 .*? (Claude Fable 5\.2) reaches ([\d.]+) with ten hours a target and ([\d.]+) with three; the best automated server of that assessment, "
                  r"(\S+), reached ([\d.]+) on the same units", flat(lb))
    assert m, "the sentence on CASP12"
    c12 = board("casp12", evaluators=MAIN, show_baselines="shown")
    of = {r["minutes"]: f"{r['settings']['open-book']['gdt_ts']['mean']:.1f}" for r in c12["rows"] if r["name"] == m.group(1)}
    assert (of[600.0], of[180.0]) == (m.group(2), m.group(3)), (of, m.groups())
    server = next(x for x in c12["baselines"] if str(x["kind"]).lower() == "server")
    assert (server["name"], f"{server['gdt_ts']:.1f}", server["units"]) == (m.group(4), m.group(5), server["of"]), (server, m.groups())
    # and the command that prints all of it is the one given here: the plain board has the rows of the evaluator ablation among these
    assert "`./dfb leaderboard results/published --evaluator geometry,physics`" in flat(lb), "the README names the command that prints its table"
    assert len(board("casp16")["rows"]) > len(b["rows"]) and "`--baselines`" in flat(lb), "without the option the table has more rows; the reference predictors come with --baselines"


def test_the_readme_marks_the_model_whose_sessions_were_run_again_by_hand():
    """Twelve published sessions of one model were run a second time by a decision the rule for second attempts does not
    cover. The tables cannot tell them from the others (the runs recorded them as failures of the infrastructure), so the
    README's row of that model carries a mark, and its note and docs/rules.md give the scores without them."""
    hand, P = by_hand()
    models, with_, without = set(), {}, {}
    for r in board("casp16", evaluators=MAIN)["rows"]:
        for setting, c in r["settings"].items():
            mine = [run for run in c["runs"] if run in hand]
            if not mine:
                continue
            models.add(r["name"])
            means = []
            for run in c["runs"]:                                        # the run with those sessions as they first ended: without a model, zero
                where = T.read_json(os.path.join(PUBLISHED, run, "targets.json"))
                gone = {where[s] for s in hand.get(run, ())}
                means.append(statistics.mean(0.0 if u["target"] in gone else u["gdt_ts"] for u in T.read_jsonl(os.path.join(PUBLISHED, run, "units.jsonl"))))
            with_[setting], without[setting] = f"{c['gdt_ts']['mean']:.1f}", f"{statistics.mean(means):.1f}"
    assert len(models) == 1 and len(P.BY_HAND) == 12, (models, len(P.BY_HAND))
    lb = section(text("README.md"), "Leaderboard")
    marked = [line.split("|")[2].strip() for line in lb.split("\n") if line.startswith("|") and "§" in line]
    assert marked == [models.pop() + " §"], f"the row of the model with sessions run again by hand carries the mark, and no other: {marked}"
    note = flat(next(p for p in lb.split("\n\n") if p.startswith("§")))
    assert note.startswith("§ " + WORDS[len(P.BY_HAND)].capitalize() + " sessions") and f"{without['closed-book']} and {without['open-book']}" in note and "`docs/rules.md`" in note, \
        f"the note gives the scores without them, {without}: {note}"
    rules = flat(text("docs", "rules.md"))
    assert f"{WORDS[len(P.BY_HAND)]} sessions" in rules, "docs/rules.md names their number"
    assert (f"(open-book {with_['open-book']}, {without['open-book']} without them; closed-book {with_['closed-book']}, {without['closed-book']} without them)") in rules, (with_, without)


def test_the_readme_names_both_exceptions_of_the_rule():
    """The rule classes the published sessions as they were handled but for two lists the comparison holds: the sessions run
    again by hand, and those whose refusal the gateway of their day did not log. The README's sentence names both."""
    _, P = by_hand()
    said = paragraph(text("README.md"), "classes the published sessions as they were handled")
    assert "one decision made by hand" in said and f"{WORDS[len(P.NOT_LOGGED)]} refusals of a filter" in said, said
    # the same sentence on how a session is started: the command line, the environment and the settings files are those of the published code (tests/parity
    # compares them); the sandbox program is not, wherever the comparison of the carried-over code lists a difference of it (the sentence said `same sandbox`)
    import test_code_parity as carried
    assert "the same command line of the sandbox and of the program" in said and "same sandbox," not in said, said
    assert ("in a sandbox that refuses more than theirs did, each difference listed there" in said) == bool(carried.SANDBOX), f"{len(carried.SANDBOX)} listed differences of the sandbox program"
    assert "`dfbench/sandbox/llsandbox.py`" in section(text("VERSIONS.md"), "Where the published runs differ from this code")


# ------------------------------------------------------------------------------------------------ commands and files
def test_every_command_the_documents_print_is_one_the_code_takes():
    wrong, read = [], {}
    for name in DOCUMENTS + PAGES:
        for argv in commands(text(name)):
            if argv in (["fleet"],) or "--help" in argv or "-h" in argv:   # the name of a group of commands; a call for the help
                continue
            a, why = parsed(argv)
            read[name] = read.get(name, 0) + 1
            if a is None and not (name in PAGES and NAMED_ONLY.search(why) and not unknown_options(argv)):
                wrong.append(f"{name}: dfb {' '.join(argv)}: {why}" + (f" (and it has no option {', '.join(unknown_options(argv))})" if unknown_options(argv) else ""))
    assert not wrong, "the documents print commands that `dfb` does not take:\n  " + "\n  ".join(wrong)
    assert len(commands(text("README.md"))) > 25, "the commands of the README were read"
    assert all(read.get(name, 0) >= 3 for name in ("docs/models.md", "docs/results.md", "docs/scaling.md", "results/README.md")), f"the commands of the reference pages were read: {read}"
    # (the rule for a command that is only named lets nothing through that the code does not have)
    assert NAMED_ONLY.search(parsed(["show"])[1]) and not NAMED_ONLY.search(parsed(["no-such-command"])[1]) and not NAMED_ONLY.search(parsed(["show", "RUN", "--no-such-option"])[1])
    assert unknown_options(["show", "--no-such-option"]) == ["--no-such-option"] and unknown_options(["fleet", "check", "--nodes"]) == [] and unknown_options(["run", "-n", "N"]) == []


def unknown_options(argv):
    """The options of a command line that the command it names does not have. (Asked apart: where a command is only named,
    the parser complains of what is missing and says nothing of an option it does not know.)"""
    p = cli.parser()
    for word in argv:
        choices = next((a.choices for a in p._actions if isinstance(a.choices, dict)), None)      # the commands below this one, if it is a group
        if word.startswith("-") or not choices or word not in choices:
            break
        p = choices[word]
    known = {o for a in p._actions for o in a.option_strings}
    return [w for w in argv if w.startswith("-") and not re.fullmatch(r"-[\d.]+", w) and w.split("=")[0] not in known]


def test_every_option_the_readme_names_for_a_run_is_one_of_dfb_run():
    """README.md, "Running": the synopsis and the line that sends to `./dfb run --help` name options; each is one."""
    block = next(b for b in blocks(section(text("README.md"), "Running")) if any(line.startswith("./dfb run -a AGENT") for line in b))
    named = set(re.findall(r"(?<![\w-])(--[a-z][a-z-]+|-[a-z])(?![\w-])", "\n".join(block)))
    known = {o for action in cli_run_actions() for o in action.option_strings} | {"--help", "-h"}
    assert named <= known, f"README.md names options `dfb run` does not have: {sorted(named - known)}"
    helped = next((line for line in block if line.startswith("./dfb run --help")), "")
    assert {"--provider", "--prune-mb", "--max-turns", "--fallback-model", "--rerun"} <= set(re.findall(r"--[a-z-]+", helped)), \
        f"the synopsis says where every option is, and names the ones a result depends on and the one for the disk: {helped}"


def cli_run_actions():
    import argparse
    scratch = argparse.ArgumentParser(add_help=False).add_subparsers()
    cli_run.register(scratch)
    return scratch.choices["run"]._actions


def test_a_run_names_the_interface_with_its_provider_as_the_pages_show():
    """README.md, "Running" and "Add your model", and agents/README.md, "Endpoints": a model is given as
    `[PROVIDER[:INTERFACE]/]MODEL`, and the example names a model behind another interface of its provider than the first
    the agent can talk. Each example is taken at its word: some agent uses the named interface with it, and another
    without it."""
    readme = text("README.md")
    assert any(line.startswith("./dfb run -a AGENT -m [PROVIDER[:INTERFACE]/]MODEL") for b in blocks(section(readme, "Running")) for line in b), "the synopsis of README.md"
    seen = 0
    for name in ("README.md", "agents/README.md"):
        for spec in re.findall(r"`-m ([a-z]+:[a-z-]+/[\w.-]+)`", text(name)):
            provider, model = providers.split(spec)
            plain, interface = provider.split(":")
            assert model and interface in providers.load()[plain]["apis"], f"{name}: `-m {spec}`: the provider {plain} has no interface {interface}"
            ways = []
            for n in agents.names():
                try:
                    ways.append((providers.choose(agents.load(n), plain)[2], providers.choose(agents.load(n), provider)[2]))
                except SystemExit:                                       # (an agent that cannot talk to this provider, or not through this interface)
                    continue
            assert any(named == interface and first != interface for first, named in ways), \
                f"{name}: `-m {spec}`: no agent uses the interface {interface} with it and another without it ({ways})"
            seen += 1
    assert seen >= 2, "both pages give the example"


def test_every_file_the_documents_name_is_there():
    top = [n for n in os.listdir(T.REPO) if not n.startswith(".") and n not in ("runs", "replays", "jobs", "machine.json")]
    missing, seen = [], 0
    for name in DOCUMENTS + PAGES:
        doc = text(name)
        words = [w for span in re.findall(r"`([^`\n]+)`", "".join(doc.split("```")[0::2])) for w in span.split()]
        words += [w for b in blocks(doc) for line in b for w in line.split("#")[0].split()[:2]]      # a program, or `python3 PROGRAM`
        for w in words:
            w = w.strip("(),;:.\"'")
            if not any(w == t or w.startswith(t + "/") for t in top) or any(x in w for x in EXAMPLES):
                continue
            if re.search(r"[<>*{}$\[\]]|\.\.\.", w) or (re.search(r"(^|/)[A-Z_]+(\.|/|$)", w.split("/", 1)[-1]) and not os.path.exists(os.path.join(T.REPO, w))):
                continue                                                 # a pattern or a place holder, not a file
            if "/references" in w:                                       # the reference structures are not in the repository
                continue
            seen += 1
            if not os.path.exists(os.path.join(T.REPO, w.rstrip("/"))):
                missing.append(f"{name}: {w}")
    assert not missing and seen > 60, f"the documents name files that are not in the repository ({seen} looked at):\n  " + "\n  ".join(missing)


# ------------------------------------------------------------------------------------------------ the quick start
def test_the_board_of_the_quick_start_shows_the_run_before_it():
    """A plain `dfb leaderboard` ranks the runs that hold every unit of their dataset. Where a document makes a run of a
    subset and then asks for the board, the board must be asked over that subset, or the run just made is in no table."""
    for name in DOCUMENTS:
        for b in blocks(text(name)):
            run = None
            for argv in filter(None, map(command, b)):
                a, _ = parsed(argv)
                if a is None:
                    continue
                if a.command == "run" and a.subset:
                    run = a
                elif a.command == "leaderboard" and run is not None and not a.runs_dirs:
                    assert (a.subset, a.dataset or C.DATASET) == (run.subset, run.dataset or C.DATASET), \
                        f"{name}: after a run of the subset {run.subset} the board is asked as `dfb {' '.join(argv)}`: over the whole dataset, where that run is not ranked"
    quick = section(text("README.md"), "Quick start")
    assert "--subset v0\n./dfb leaderboard -d casp16 --subset v0" in quick, "the quick start asks for the board over the subset of its first run"
    # the job file for a first look is a run of a subset too: its manual gives the command of its board
    specs = jobs.from_file(os.path.join(T.REPO, "configs", "quick.toml"))
    row = next(line for line in text("configs", "README.md").split("\n") if line.startswith("| `quick.toml`"))
    a, why = parsed(next(c for c in commands(row) if c[0] == "leaderboard"))
    assert a is not None and {(s["dataset"], s["subset"]) for s in specs} == {(a.dataset, a.subset)}, f"configs/README.md gives the board of quick.toml: {row} ({why})"


def test_the_examples_run_the_published_models_as_published():
    """An example that runs a published model with a published agent program runs it at the effort of the published row:
    without `--effort` a run has the effort of the agent's description, which is not that of every model."""
    rows = {(r["agent"], r["model"]): r["effort"] for name in ("casp16", "casp12") for r in board(name, evaluators=MAIN)["rows"]}
    seen = 0
    for name in DOCUMENTS:
        for argv in commands(text(name)):
            a, _ = parsed(argv)
            if a is None or a.command != "run" or not a.agent or not a.model or a.agent not in agents.names():
                continue
            model = providers.split(a.model, a.provider)[1]
            if (a.agent, model) in rows:
                seen += 1
                effort = agents.effort(agents.load(a.agent), a.effort)
                assert effort == rows[(a.agent, model)], \
                    f"{name}: `dfb {' '.join(argv)}` runs {model} at effort {effort}; the published row of that model is at {rows[(a.agent, model)]}"
    assert seen >= 4, "the examples with published models were read"


def test_the_quick_start_promises_no_second_where_a_session_waits_for_its_start():
    """Every session waits the gap between session starts before it begins, the first too: a command that leaves the gap as
    it is takes that long at least, whatever the documents call it."""
    readme = text("README.md")
    with open(os.path.join(C.PACKAGE, "config.py")) as f:               # (the default as the code has it: this machine's settings may name another)
        gap = float(re.search(r'START_GAP = float\(_p\("START_GAP", ([\d.]+)\)\)', f.read()).group(1))
    line = next(line for b in blocks(section(readme, "Quick start")) for line in b if "baseline-extended" in line)
    assert gap >= 1 and "--start-gap" not in line, "the case this test is about: the default gap, several seconds"
    for name in ("README.md", "agents/README.md"):
        assert "in a second" not in flat(text(name)), f"{name} promises the pipeline in a second; with the default gap of {gap:g} s between session starts it takes longer"
    assert "in a few seconds" in flat(section(readme, "Quick start"))


def test_what_the_quick_start_needs_is_what_its_commands_need():
    """The reference structures are made by two commands of the dataset, and the second needs numpy: the README says both,
    and names the Python the launcher needs."""
    quick = section(text("README.md"), "Quick start")
    needed, lines = paragraph(quick, "Needed:"), [line for b in blocks(quick) for line in b]
    for program in ("datasets/casp16/build/fetch_raw.sh", "datasets/casp16/build/build_refs.py"):
        assert any(program in line for line in lines) and os.path.isfile(os.path.join(T.REPO, program)), f"the quick start gives the command {program}"
    assert os.access(os.path.join(T.REPO, "datasets/casp16/build/fetch_raw.sh"), os.X_OK), "the first is given as a program"
    assert "one script" not in flat(quick) and "two commands" in flat(quick)
    doctor = next(i for i, line in enumerate(lines) if "doctor" in line)
    assert all(i < doctor for i, line in enumerate(lines) if "build_refs.py" in line), "the references come before the doctor, which looks for them"
    a, _ = parsed(command(lines[doctor]))
    assert a.setting == "closed-book", "the doctor of the quick start asks about the setting its first runs have: without --setting it asks about the open-book data"
    bare = [sys.executable, "-S", "-c", "import numpy"]                   # this Python without its packages
    if subprocess.run(bare, capture_output=True).returncode != 0:
        r = subprocess.run([sys.executable, "-S", os.path.join(T.REPO, "datasets/casp16/build/build_refs.py"), "--help"], capture_output=True, text=True, timeout=120)
        if r.returncode != 0:
            assert "numpy" in r.stderr and "numpy" in needed, f"build_refs.py needs numpy ({r.stderr.strip().splitlines()[-1]}); README.md, Needed: {needed}"
    with open(os.path.join(T.REPO, "pyproject.toml")) as f:
        version = re.search(r'requires-python = ">=([\d.]+)"', f.read()).group(1)
    assert f"`python3`, {version} or newer" in needed, f"the launcher needs Python {version} (pyproject.toml): {needed}"
    for word in ("x86-64", "AVX2", "6.12", "Docker", "`curl`", "`tar`"):
        assert word in needed, f"README.md, Needed, does not name {word}: {needed}"


def test_the_quick_start_says_how_the_docker_command_is_named_where_docker_needs_sudo():
    """README.md, "Quick start": two of its first commands use Docker, the build of the images and `./dfb --docker`. Where
    Docker needs `sudo` both end in docker's own `permission denied` unless the docker command is named, and the quick
    start says how, before its reader meets it: both take the command from `DFB_DOCKER`. (The variable was first named
    in the section after it.)"""
    quick = section(text("README.md"), "Quick start")
    lines = [line for b in blocks(quick) for line in b]
    assert any(line.startswith("docker/build.sh") for line in lines) and any(line.startswith("./dfb --docker ") for line in lines), "the commands of the quick start that use Docker"
    said = paragraph(quick, "Where Docker needs `sudo`")
    assert '`export DFB_DOCKER="sudo docker"`' in said and "`docker/build.sh`" in said and "`./dfb --docker ...`" in said and "take the docker command from that variable" in said, said
    assert quick.index("Where Docker needs `sudo`") < quick.index("Try the whole pipeline"), "said with the first commands, before the first run"
    with open(os.path.join(T.REPO, "docker", "build.sh")) as f:
        assert 'read -r -a docker <<< "${DFB_DOCKER:-docker}"' in f.read(), "docker/build.sh takes the docker command from DFB_DOCKER"
    # `./dfb --docker`: the words of the variable begin the command line of the container (asked in a process of its own: the setting is read when the code is loaded)
    r = subprocess.run([sys.executable, "-c", "import json; from dfbench import docker as D; print(json.dumps(D.docker()))"], capture_output=True, text=True, timeout=120, cwd=T.base(),
                       env=dict(os.environ, PYTHONPATH=T.REPO, PYTHONDONTWRITEBYTECODE="1", DFB_DOCKER="sudo docker"))
    assert r.returncode == 0 and (json.loads(r.stdout)[0], json.loads(r.stdout)[-1]) == ("sudo", "docker"), (r.stdout, r.stderr[-300:])


def test_what_the_documents_say_of_cost_is_what_the_published_runs_recorded():
    readme = flat(text("README.md"))
    # the first real run of the quick start: the published runs of that model and setting over that subset
    run = next(a for a in (parsed(c)[0] for c in commands(section(text("README.md"), "Quick start"))) if a is not None and a.command == "run" and a.subset)
    model = providers.split(run.model, run.provider)[1]
    c = next(r for r in board("casp16", evaluators=MAIN, subset=run.subset)["rows"] if r["model"] == model)["settings"][run.setting]
    m = re.search(r"a run of this kind cost about \$([\d,]+) with this model", readme)
    assert m and abs(int(m.group(1).replace(",", "")) - c["sessions"]["cost_usd"]) < 0.02 * c["sessions"]["cost_usd"], \
        f"README.md: {m and m.group(0)}; the published runs recorded {c['sessions']['cost_usd']:.0f} dollars a run"
    assert f"{len(datasets.subset('casp16', run.subset))} sessions of up to three hours" in readme and C.MINUTES == 180
    # the runs of the main table
    cells = [c for r in board("casp16", evaluators=MAIN)["rows"] for c in r["settings"].values()]
    total = sum(c["sessions"]["cost_usd"] * c["n"] for c in cells if c["sessions"]["cost_usd"] is not None)
    m = re.search(r"The (\d+) runs of the main table recorded about \$([\d,]+) of model cost", readme)
    assert m and int(m.group(1)) == sum(c["n"] for c in cells) and abs(int(m.group(2).replace(",", "")) - total) < 0.01 * total, f"{m and m.group(0)}; recorded: {total:.0f}"
    none = {r["name"] for r in board("casp16", evaluators=MAIN)["rows"] for c in r["settings"].values() if c["sessions"]["cost_usd"] is None}
    assert any(n.startswith("GPT") for n in none) and "the GPT runs" in readme, f"rows without any recorded cost: {none}"


# ------------------------------------------------------------------------------------------------ the image
def test_a_command_given_with_docker_names_runs_as_the_container_does():
    """In the image the runs directory is /runs and the replay pages are under it: what a command prints there is not the
    place on the machine. The README says which place it is."""
    image = T.read_json(os.path.join(T.REPO, "docker", "machine.docker.json"))
    assert image["RUNS"] == D.RUNS == "/runs" and os.path.relpath(image["REPLAYS"], image["RUNS"]) == "replays"
    said = paragraph(text("README.md"), "A command given with `--docker` prints")
    assert "`/runs/<name>`" in said and "`runs/<name>/`" in said and "`runs/replays/<name>/`" in said, said


def test_the_commands_said_to_need_only_python_run_without_numpy():
    """README.md names the commands that need nothing but python3. They are run here on the published scores with this
    Python without its packages; `replay`, which the README does not name, says there that it needs numpy."""
    said = paragraph(text("README.md"), "need nothing but `python3`")
    plain = re.findall(r"`(\w+)`", said.split("need nothing but `python3`")[0].rsplit(";", 1)[-1])
    one = os.path.join(PUBLISHED, sorted(n for n in os.listdir(PUBLISHED) if n.endswith("_gp_dbon_r1"))[0])
    two = one[:-1] + "2"
    lines = dict(leaderboard=["leaderboard", PUBLISHED, "-d", "casp12"], table=["table", one, two], show=["show", one], curve=["curve", one])
    assert sorted(plain) == sorted(lines), f"README.md names as needing only python3: {plain}"
    bare = dict(os.environ, PYTHONPATH=T.REPO, PYTHONDONTWRITEBYTECODE="1", DFB_REEXEC="1")     # (DFB_REEXEC: stay in this Python; do not go on with the sessions')
    if subprocess.run([sys.executable, "-S", "-c", "import numpy"], capture_output=True, env=bare).returncode == 0:
        T.skip("this Python has numpy also without its site packages: nothing here can show what a Python without it does")
    for name, argv in lines.items():
        r = subprocess.run([sys.executable, "-S", "-m", "dfbench", *argv], capture_output=True, text=True, env=bare, cwd=T.base(), timeout=300)
        assert r.returncode == 0 and r.stdout.strip(), f"`dfb {name}` without numpy and scipy: {r.stderr.strip()[-400:]}"
    r = subprocess.run([sys.executable, "-S", "-m", "dfbench", "replay", one, "--n", "1", "--out", os.path.join(T.scratch("documents_replay"), "pages")],
                       capture_output=True, text=True, env=bare, cwd=T.base(), timeout=300)
    assert r.returncode != 0 and "numpy" in r.stderr, f"`dfb replay` is not among them: {r.returncode} {r.stderr.strip()[-300:]}"


def mounted(more):
    """-> {path on this machine: (path in the container, mode)} of the `-v` options of a docker command."""
    out = {}
    for k, x in enumerate(more):
        if x == "-v":
            src, dst, *mode = more[k + 1].split(":")
            out[src] = (dst, (mode or ["rw"])[0])
    return out


def test_an_agent_of_ones_own_reaches_the_image_as_the_manual_says():
    """agents/README.md, "Add your agent", step 2. With `dfb --docker` a name is passed on as it is, so a directory made under
    agents/ of the checkout is not in the container; a description given by path is mounted with its directory; the
    directories DFB_AGENTS_PATH and DFB_AGENT_PROGRAMS name are mounted and looked through; a program is built into the
    images by an install step beside its description. The manual names all of it, and so the last line of `dfb agents`,
    which sends its reader there, leads somewhere."""
    d = T.scratch("documents_agent")
    mine, programs = os.path.join(d, "agents", "myagent"), os.path.join(d, "programs")
    os.makedirs(mine), os.makedirs(programs)
    with open(os.path.join(mine, "agent.json"), "w") as f:
        json.dump(dict(about="made up", program="myagent", argv=["{PROGRAM}", "{PROMPT}"], endpoints={"none": {}}, stream="text"), f)
    with open(os.path.join(programs, "myagent"), "w") as f:
        f.write("#!/bin/sh\n")
    assert D.translate(["agents", "myagent"]) == (["agents", "myagent"], None, []), "a name is passed on as it is: nothing of this machine goes with it"
    _, _, more = D.translate(["run", "-a", os.path.join(mine, "agent.json"), "-m", "none"])
    assert mounted(more) == {mine: (mine, "ro")}, "a description given by path is in the container with its directory"
    old = dict(os.environ)
    try:
        os.environ.update(DFB_AGENTS_PATH=os.path.join(d, "agents"), DFB_AGENT_PROGRAMS=programs, DFB_LOCKS=os.path.join(d, "locks"))
        line = D.command(["agents", "myagent"], runs_dir=os.path.join(d, "runs"))
        m = mounted(line)
        assert m[os.path.join(d, "agents")] == (os.path.join(d, "agents"), "ro") and m[programs] == (programs, "ro"), "both directories are in the container under their own paths"
        told = dict((x.split("=", 1) + [None])[:2] for k, x in enumerate(line) if k and line[k - 1] == "-e")      # (a setting is passed by its name, or with its value)
        assert {"DFB_AGENTS_PATH", "DFB_AGENT_PROGRAMS"} <= set(told) and told["DFB_AGENT_PROGRAMS"] in (None, programs), f"and named to it: {told}"
        assert "myagent" in agents.names() and agents.load("myagent")["program"] == os.path.join(programs, "myagent"), "there the agent is found by name, its program by its bare name"
        assert agents.program_path()[0] == programs, "before the image's own places"
    finally:
        os.environ.clear()
        os.environ.update(old)
    assert "myagent" not in agents.names()
    # a directory of descriptions holds NAME/agent.json or NAME.json; and through the image a description's `program_dirs` are not mounted with its program
    with open(os.path.join(d, "agents", "single.json"), "w") as f:
        json.dump(dict(about="made up", program="myagent", argv=["{PROGRAM}", "{PROMPT}"], endpoints={"none": {}}, stream="text", program_dirs=[os.path.join(d, "more")]), f)
    os.makedirs(os.path.join(d, "more"))
    try:
        os.environ.update(DFB_AGENTS_PATH=os.path.join(d, "agents"), DFB_AGENT_PROGRAMS=programs, DFB_LOCKS=os.path.join(d, "locks"))
        both = agents.names()
        there = mounted(D.command(["doctor", "-a", "single"], runs_dir=os.path.join(d, "runs")))
    finally:
        os.environ.clear()
        os.environ.update(old)
    assert {"myagent", "single"} <= set(both), f"a description is NAME/agent.json or NAME.json: {both}"
    manual = text("agents", "README.md")
    step = flat(manual.split("2. Check it and try it", 1)[1].split("\n3. Check the four things", 1)[0])
    assert ("what a description names in `program_dirs` is not mounted with it" in step) == (os.path.join(d, "more") not in there), \
        f"mounted for a description with `program_dirs`: {sorted(there)}"
    assert "a description is `NAME/agent.json` or a file `NAME.json`" in step, "what a directory of descriptions may hold"
    for word in ("`./dfb --docker ...`", "`-a agents/myagent/agent.json`", "`DFB_AGENTS_PATH=$PWD/agents ./dfb --docker agents myagent`", "`DFB_AGENT_PROGRAMS`", "{AGENT_DIR}/myagent",
                 "`docker/build.sh --agents myagent`", "`agents/myagent/install.sh`", "`PROGRAM=/opt/dfb/agents/extra/myagent/...`", "`HARNESS_MYAGENT`"):
        assert word in step, f"agents/README.md, step 2, does not say {word}"
    # the way into the images, as the manual tells it, is the way of the descriptions that bring an install step
    record, steps = T.read_json(os.path.join(T.REPO, "docker", "machine.docker.json")), 0
    for n in agents.names():
        path = os.path.join(C.AGENTS, n, "install.sh")
        if os.path.isfile(path):
            steps += 1
            with open(path) as f:
                program = re.findall(r"^PROGRAM=(\S+)", f.read(), re.M)
            assert len(program) == 1 and program[0].startswith(f"/opt/dfb/agents/extra/{n}/") and record.get("HARNESS_" + n.upper().replace("-", "_")) == program[0], \
                f"agents/{n}/install.sh names its program as {program}; the record of the images names {record.get('HARNESS_' + n.upper().replace('-', '_'))}"
    with open(os.path.join(T.REPO, "docker", "build.sh")) as f:
        assert "--agents" in f.read() and steps, "docker/build.sh has the option the manual names, and a description that uses it is there to copy from"
    said = io.StringIO()
    with contextlib.redirect_stdout(said):
        cli_run.cmd_agents(cli.parser().parse_args(["agents"]))
    for setting in re.findall(r"DFB_[A-Z_]+", said.getvalue().strip().split("\n")[-1]):
        assert "agents/README.md" in said.getvalue() and setting in manual, f"`dfb agents` sends its reader to agents/README.md for {setting}, which is not there"
    own = flat(section(text("README.md"), "Add your agent"))
    assert "`DFB_AGENT_PROGRAMS`" in own and "`DFB_AGENTS_PATH`" in own and "--docker" in own, "README.md, Add your agent, says what the image needs"


def test_installed_without_its_checkout_the_command_says_so():
    """README.md, "Quick start": `pip install -e .` in a checkout adds the command `dfb`; installed without its checkout the
    command cannot run, and says so. The command of an installed package is the function that asks (pyproject.toml), and
    the package alone on the path, as a wheel has it, answers every command with that sentence."""
    said = paragraph(text("README.md"), "runs from the checkout")
    assert "`pip install -e .`" in said and "`pip install .`" in said and "says so" in said, said
    with open(os.path.join(T.REPO, "pyproject.toml")) as f:
        assert re.search(r'^dfb = "dfbench\.__main__:main"$', f.read(), re.M), "the installed command is the function that looks for the checkout"
    d = T.scratch("documents_installed")
    os.symlink(C.PACKAGE, os.path.join(d, "dfbench"))                    # the package, and nothing of the checkout beside it
    env = dict(os.environ, PYTHONPATH=d, PYTHONDONTWRITEBYTECODE="1", DFB_REEXEC="1")
    for argv in (["agents"], ["run", "-a", "baseline-extended", "-m", "none"]):
        r = subprocess.run([sys.executable, "-m", "dfbench", *argv], capture_output=True, text=True, env=env, cwd=d, timeout=120)
        assert r.returncode != 0 and "installed without its checkout" in r.stderr and "pip install -e ." in r.stderr, (argv, r.returncode, r.stderr[-300:])


def stages(dockerfile):
    """The stages of a Dockerfile -> {name: (the stage it begins from, the stages it copies from, its lines)}; the last stage,
    which has no name, is ""."""
    out, name = {}, None
    for line in dockerfile.split("\n"):
        m = re.match(r"FROM (\S+)(?: AS (\S+))?\s*$", line)
        if m:
            name = m.group(2) or ""
            out[name] = (m.group(1), [], [])
        elif name is not None:
            out[name][2].append(line)
            out[name][1].extend(re.findall(r"^COPY --from=(\S+)", line))
    return out


def test_what_versions_says_the_two_images_hold():
    """VERSIONS.md: the session image is the benchmark's image without the repository, the scorer and the docker client, and
    holds of the repository only the session's tools and the agent descriptions. Read from the image definition: which
    stage each image is, and what each stage takes from which."""
    with open(os.path.join(T.REPO, "docker", "Dockerfile")) as f:
        definition = f.read()
    st = stages(definition)
    assert st[""][0] == "session" and sorted(st[""][1]) == ["client", "repository"], "the benchmark's image: the session image, a docker client, the repository"
    below, todo = set(), ["session"]
    while todo:                                                          # everything the session image is made of
        s = todo.pop()
        s = "system" if s.startswith("system$") else s                   # (`system` or `system-extra`, by a build argument: both are followed)
        for x in [s] + (["system-extra"] if s == "system" else []):
            if x in st and x not in below:
                below.add(x)
                todo += [st[x][0]] + st[x][1]
    assert below >= {"session", "system", "tools", "fetch", "agents"} and not below & {"repository", "tmscore", "client"}, \
        f"no stage of the session image takes anything from the repository, the scorer or the docker client: {sorted(below)}"
    assert st["repository"][1] == ["tmscore"], "the scorer comes with the repository"
    copied = [w for line in st["tools"][2] if line.startswith("COPY ") for w in line.split()[1:-1]]
    files = [p for w in copied if not w.startswith("agents") for p in ([w] if os.path.isfile(os.path.join(T.REPO, w)) else
             [os.path.join(w, n) for n in sorted(os.listdir(os.path.join(T.REPO, w))) if os.path.isfile(os.path.join(T.REPO, w, n))])]
    assert "agents/" in copied and any(line.split()[-1] == "/out/descriptions/" for line in st["tools"][2] if line.startswith("COPY agents/")), "the descriptions are a copy of agents/"
    versions = text("VERSIONS.md")
    head = flat(versions.split("\n## ", 1)[0])
    assert "the same without the repository and the docker client" in head and "holds of the repository only the session's tools and the agent descriptions" in head, head
    assert "(it has no scorer and no docker client)" in head
    row = next(line for line in section(versions, "This image and the image of the published results").split("\n") if line.startswith("| the session image"))
    assert f"copies of {WORDS[len(files)]} files of this repository" in row and "`/opt/dfb/descriptions`" in row, f"the tools are {files}: {row[-330:]}"
    # the docker client: the version and the checksum the image is built with
    version, checksum = (re.search(rf"^ARG {name}=(\S+)$", definition, re.M).group(1) for name in ("DOCKER_CLIENT_VERSION", "DOCKER_CLIENT_SHA256"))
    row = next(line for line in section(versions, "System").split("\n") if line.startswith("| docker client"))
    assert f"| {version}, the static build of download.docker.com" in row and f"`{checksum}`" in row and "not in the session image" in row, row
    with open(os.path.join(T.REPO, "docker", "versions.txt")) as f:
        record = f.read().split("[session image]", 1)[1]
    assert "this image holds no scorer" in record and "this image holds no docker client" in record, "the record of the images says the same of the session image"


# ------------------------------------------------------------------------------------------------ what a session has
def test_the_documents_name_the_kind_of_endpoint_whose_session_holds_a_key():
    """With a `proxy` endpoint the program is given its key itself (`pass_env`): the sentence that a session holds no
    credential names that exception wherever it stands."""
    keyed = [n for n in agents.names() for api, e in agents.load(n)["endpoints"].items() if api == "proxy" and e.get("pass_env")]
    assert keyed, "a description with a proxy endpoint that is given a key (the case this test is about)"
    for name, words in (("README.md", "A session holds no credential"), ("agents/README.md", "A session holds no credential"),
                        ("agents/README.md", "no other network and no credential")):
        doc = text(name)
        assert "never holds a credential" not in flat(doc), f"{name} says a session never holds a credential; a session of {keyed[0]} is given one"
        assert "`proxy`" in paragraph(doc, words), f"{name}: the sentence names the exception"


def test_what_the_page_on_models_says_of_what_the_provider_kept_is_what_the_gateways_refuse():
    """docs/models.md, "refuses what the provider has kept and a call only names", asked of the rule all three gateways ask
    (gateway_api.provider_side): of an answer the provider stored, the items pass one by one, each in its own form with
    its id; the answer as a whole, an item by a bare reference and a picture the provider made, named by the id of the
    call that made it, do not. (The page said that a session cannot name an answer of its own that the provider stores.)"""
    from dfbench.sandbox import gateway_api as G
    said = paragraph(text("docs", "models.md"), "refuses what the provider has kept and a call only names")
    asked = {"the items one by one": [{"type": "reasoning", "id": "rs_1", "summary": []}, {"type": "message", "id": "msg_1", "role": "assistant",
                                                                                         "content": [{"type": "output_text", "text": "x"}]}],
             "the answer as a whole": "x", "an item by a bare reference": [{"type": "item_reference", "id": "msg_1"}],
             "a picture the provider made": [{"type": "image_generation_call", "id": "ig_1"}]}
    refused = {name: bool(G.provider_side("openai-responses", dict(input=items, **({"previous_response_id": "resp_1"} if name == "the answer as a whole" else {}))))
               for name, items in asked.items()}
    assert ("a later call can name the items one by one, each in its own form, which may carry the item's id" in said
            and "that passes; the answer as a whole and an item by a bare reference do not" in said) == (refused == dict(zip(asked, (False, True, True, True)))), refused
    assert "cannot name in a later call either" not in said and ("a picture the provider made, by the id of the call that made it: `image_generation_call`" in said) \
        == refused["a picture the provider made"], refused


# What the sandbox answers a program of a session, each as the error the program gets ("allowed" where it gets none).
SANDBOX = r'''
import errno, fcntl, json, os, socket, sys
out = {}
def tried(name, f):
    try:
        f()
        out[name] = "allowed"
    except OSError as ex:
        out[name] = errno.errorcode.get(ex.errno, str(ex.errno))
def tcp(then, *more):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM, *more)
    try:
        then(s)
    finally:
        s.close()
tried("a terminal device", lambda: os.close(os.open("/dev/ptmx", os.O_RDWR)))
tried("/proc", lambda: os.listdir("/proc"))
tried("a unix socket", lambda: socket.socket(socket.AF_UNIX, socket.SOCK_STREAM).close())
tried("a pair of unix sockets", lambda: [s.close() for s in socket.socketpair()])
tried("a pair of unix datagram sockets", lambda: [s.close() for s in socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)])
tried("a TCP socket", lambda: tcp(lambda s: None))
tried("listening", lambda: tcp(lambda s: s.listen(1)))
tried("binding a port", lambda: tcp(lambda s: s.bind(("127.0.0.1", 0))))
tried("another local port", lambda: tcp(lambda s: s.connect(("127.0.0.1", 9))))
tried("a stream socket of another protocol", lambda: tcp(lambda s: None, 262))
tried("a datagram socket", lambda: socket.socket(socket.AF_INET, socket.SOCK_DGRAM).close())
r, w = os.pipe()
tried("TIOCSTI", lambda: fcntl.ioctl(r, 0x5412, b"x"))
tried("TIOCSETD", lambda: fcntl.ioctl(r, 0x5423, b"\0\0\0\0"))
tried("another request of a terminal", lambda: fcntl.ioctl(r, 0x5401, b"\0" * 64))
import resource
tried("new limits for a process outside", lambda: resource.prlimit(os.getppid(), resource.RLIMIT_NOFILE, (256, 256)))
core = list(resource.getrlimit(resource.RLIMIT_CORE))
tried("its own core limit set to 0", lambda: resource.setrlimit(resource.RLIMIT_CORE, (0, 0)))
print("LIMITS " + json.dumps(dict(core=core, after=list(resource.getrlimit(resource.RLIMIT_CORE)))), flush=True)
import shutil
print("FOUND " + json.dumps(dict(cwd=os.getcwd(), time_left=bool(shutil.which("time_left")), path=os.environ["PATH"].split(":")[0], threads=len(os.sched_getaffinity(0)),
                                 whole_path=os.environ["PATH"].split(":"), program=sys.executable,
                                 **{k: os.environ.get(k) for k in ("HOME", "TMPDIR", "SESSION_ENDS_AT", "SESSION_MINUTES", "OMP_NUM_THREADS", "USER", "LOGNAME", "TERM", "LANG")})), flush=True)
print("SANDBOX " + json.dumps(out), flush=True)
'''
# an exception of a session's container -> (the sandbox's option that opens it, the words the documents name it by)
EXCEPTIONS = dict(pty=("--pty", "pseudo-terminals"), proc=("--proc", "`/proc`"), listen=("--listen", "listen"))


def test_what_the_sandbox_gives_a_program_and_what_a_container_of_its_own_can_add():
    """agents/README.md, after step 3: a program has no terminal devices, no unix socket but pairs of its own making, no port
    to listen on and no other network; README.md, docs/rules.md and the manual's row `container` name the exceptions a
    session can be given under container isolation, and only there. A probe in the sandbox of a session meets each
    refusal (the three rows of VERSIONS.md on the sandbox's filter say what this code refuses: the same probe); the
    exceptions the documents name are the ones the code knows, by their number and each by its name."""
    from dfbench import container, session
    said = paragraph(text("agents", "README.md"), "The program runs inside the sandbox")
    for words in ("no terminal devices", "no unix socket but pairs of its own making", "no port to listen on", "no other network", "ONE local port"):
        assert words in said, f"agents/README.md, what a program has in the sandbox: {words!r} is not said"
    # the exceptions: as many as the code knows, each by its name, under container isolation only
    known = sorted(container.EXCEPTIONS)
    asked = {x for key, values in agents.EXCEPTIONS.items() for x in (values if key == "devices" else [key])}
    assert set(known) <= set(EXCEPTIONS) and asked == set(known), \
        f"the exceptions a description may ask for ({sorted(asked)}) and those a session's container is given ({known}); this test knows {sorted(EXCEPTIONS)}"
    with open(os.path.join(C.PACKAGE, "sandbox", "llsandbox.py")) as f:
        usage = f.read().split('"""')[1].split("usage:", 1)[1]
    for name in known:
        assert f"[{EXCEPTIONS[name][0]}]" in usage, f"the sandbox has no option {EXCEPTIONS[name][0]} for the exception `{name}`"
    count = WORDS[len(known)].capitalize() + " things"
    for doc, words in (("agents/README.md", "The program runs inside the sandbox"), ("docs/rules.md", "A session is isolated in one of two ways"),
                       ("README.md", "cannot run in the sandbox alone")):
        p = paragraph(text(doc), words)
        assert count in p or count.lower() in p, f"{doc}: {len(known)} exceptions ({', '.join(known)}); the paragraph does not say `{count}`: {p[:200]}"
        assert all(EXCEPTIONS[n][1] in p for n in known), f"{doc} does not name every exception ({[EXCEPTIONS[n][1] for n in known]}): {p}"
        assert "container isolation" in p or "`container`" in p, doc
    row = next(line for line in text("agents", "README.md").split("\n") if line.startswith("| `container` |"))
    for name in known:
        form = '{"devices": ["pty"]}' if name == "pty" else '{"%s": true}' % name
        assert f"`{form}`" in row, f"agents/README.md, the row `container`, does not give the form {form}"
        a = dict(agents.load("baseline-extended"), isolation="container", container=json.loads(form))
        assert session.allowed(a, "container") == [name], f"a description that asks for `{name}` is given it under container isolation"
        try:
            session.allowed(a, "sandbox")
            raise AssertionError(f"a description that asks for `{name}` was taken under sandbox isolation")
        except SystemExit:
            pass
    assert "`run.json`" in row and "`result.json`" in row, "where the exception is recorded"
    # VERSIONS.md, what this code's filter refuses and the published one let through: three rows, and the one exception among them
    sockets, listens, terminal = (versions_cells(what)[0] for what in ("the sockets a session can make", "a socket of a session that listens", "two requests of a terminal"))
    assert sockets.startswith("a TCP socket and no other") and "`dfbench/sandbox/llsandbox.py`" in sockets and terminal.startswith("refused by the filter, on any descriptor")
    assert "a unix stream or sequenced-packet pair" in sockets and "no other pair" in sockets, sockets
    assert listens.startswith("none: the filter refuses `listen`") and ("The one exception" in listens and "(`listen`;" in listens) == ("listen" in known), listens
    # and the sandbox alone: what a program of a session meets
    T.needs_sandbox()
    began = time.time()
    _, lines, work = T.probe(T.scratch("documents_sandbox"), SANDBOX)
    met = T.printed(lines, "SANDBOX")
    assert met == {"a terminal device": "EACCES", "/proc": "EACCES", "a unix socket": "EPERM", "a pair of unix sockets": "allowed", "a pair of unix datagram sockets": "EPERM",
                   "a TCP socket": "allowed",
                   "listening": "EPERM", "binding a port": "EACCES", "another local port": "EACCES", "a stream socket of another protocol": "EPERM",
                   "a datagram socket": "EPERM", "TIOCSTI": "EPERM", "TIOCSETD": "EPERM", "another request of a terminal": "ENOTTY",
                   "new limits for a process outside": "EPERM", "its own core limit set to 0": "allowed"}, met
    # the core limit: 1 where the machine pipes the memory of a process that dies to a program, else 0, and what the session asks for changes nothing
    import resource
    with open("/proc/sys/kernel/core_pattern") as f:
        piped = f.read().startswith("|")
    limit, limits = (1 if piped and resource.getrlimit(resource.RLIMIT_CORE)[1] != 0 else 0), T.printed(lines, "LIMITS")
    assert limits == dict(core=[limit, limit], after=[limit, limit]), \
        f"the core limit of a session where the machine {'pipes' if piped else 'does not pipe'} a dying process's memory: {limits}"
    others, dying = (versions_cells(what)[0] for what in ("the limits of other processes", "what the kernel does with a process of a session that dies of a signal"))
    assert "the filter refuses `prlimit64` with new limits for every process but the caller itself" in others, others
    assert "the sandbox gives a session the core limit 1" in dying and "keeps that limit whatever the session asks for" in dying and "elsewhere the limit is 0" in dying, dying
    # what the program finds when it starts, as the manual lists it, and the words a command gets where the sandbox stops it
    found, around = T.printed(lines, "FOUND"), paragraph(text("agents", "README.md"), "What the program finds when it starts")
    assert (found["cwd"], found["HOME"], found["TMPDIR"]) == (work, work + ".private/home", work + ".private/tmp"), found
    assert found["path"] == os.path.join(C.RUNTIME, "bin") and found["time_left"] and found["SESSION_MINUTES"] == "1", found
    assert int(found["OMP_NUM_THREADS"]) == min(C.CORES, found["threads"]), f"the numeric libraries are told the hardware threads of the session's core: {found}"
    assert began < float(found["SESSION_ENDS_AT"]) <= time.time() + 60, f"SESSION_ENDS_AT is a Unix time, a minute after the session began: {found}"
    # ... the rest of its PATH, and who and where it is told it is (a newcomer learned these from his program's first record)
    probe = T.read_json(os.path.join(T.PROBE, "agent.json"))["program"]
    assert found["whole_path"][-4:] == [os.path.dirname(probe), "/usr/local/bin", "/usr/bin", "/bin"] \
        and "then the directory of the program itself and the system's (`/usr/local/bin`, `/usr/bin`, `/bin`)" in around, \
        f"the end of a session's PATH (the probe's program is {probe}): {found['whole_path']}"
    assert (found["USER"], found["LOGNAME"], found["TERM"], found["LANG"]) == ("agent", "agent", "dumb", "C.UTF-8") \
        and "`USER` and `LOGNAME` are `agent`, `TERM` is `dumb`, `LANG` is `C.UTF-8`" in around, found
    for words in ("`{WORKDIR}`", "`{PRIVATE}/home`", "`{PRIVATE}/tmp`", "`time_left`", "`SESSION_ENDS_AT` (a Unix time)", "`SESSION_MINUTES`", "`OMP_NUM_THREADS`",
                  "`Permission denied` for a path outside its directories and for another port", "`Operation not permitted` for a socket that is no TCP socket"):
        assert words in around, f"agents/README.md, what the program finds when it starts: {words!r} is not said"
    assert os.strerror(13) == "Permission denied" and os.strerror(1) == "Operation not permitted", "EACCES and EPERM, by their words"


# What a program can do about the number of a port it listens on, in the sandbox with the exception `listen`; and, for the
# sandbox of the published runs, with a socket that was never bound. Its arguments: the number of its gateway's port, which
# sandbox it is in, the kernel's range of local ports (a session cannot read it), and numbers of that range to ask for.
# Any of those numbers may be another program's at the moment (a busy machine holds thousands of them): asked for by the
# option, such a number answers EADDRINUSE, which says nothing of the sandbox, and the next one is asked for.
LISTENING = r'''
import errno, json, socket, struct, sys
gateway, earlier, out = int(sys.argv[1]), sys.argv[2] == "earlier", {}
RANGE = 51                                                                  # the socket option IP_LOCAL_PORT_RANGE
def tried(name, f):
    try:
        out[name] = f()
    except OSError as ex:
        out[name] = errno.errorcode.get(ex.errno, str(ex.errno))
def listening(address, number=0, wanted=None):
    s = socket.socket()
    if wanted:
        s.setsockopt(socket.SOL_IP, RANGE, struct.pack("I", wanted | (wanted << 16)))
    if not earlier:
        s.bind((address, number))
    s.listen(8)
    return s
def number_of(*a, **kw):
    s = listening(*a, **kw)
    try:
        return s.getsockname()[1]
    finally:
        s.close()
def to_myself(address):
    s, c = listening(address, wanted=gateway), socket.socket()
    c.settimeout(10)
    c.connect((address, gateway))
    a, _ = s.accept()
    c.sendall(b"to myself")
    try:
        return a.recv(20).decode()
    finally:
        [x.close() for x in (a, c, s)]
def for_ipv6_alone(wanted):
    s = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
    try:
        s.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
        s.setsockopt(socket.SOL_IP, RANGE, struct.pack("I", wanted | (wanted << 16)))
        if not earlier:
            s.bind(("::", 0))
        s.listen(8)
        return s.getsockname()[1]
    finally:
        s.close()
low, high, numbers = int(sys.argv[3]), int(sys.argv[4]), [int(n) for n in sys.argv[5:]]
def by_the_option():
    for n in numbers:
        try:
            return number_of("127.0.0.1", wanted=n) == n
        except OSError as ex:
            if ex.errno != errno.EADDRINUSE:
                raise
    raise OSError(errno.EADDRINUSE, "every number that was asked for is taken")
free = numbers[-1]
tried("a number named", lambda: number_of("127.0.0.1", free) == free)
tried("no number named", lambda: low <= number_of("127.0.0.1") <= high)
tried("a wanted number, by the option", by_the_option)
tried("a number below the range, by the option", lambda: number_of("127.0.0.1", wanted=1000) == 1000)
tried("the gateway's number on its own address, by the option", lambda: number_of("127.0.0.1", wanted=gateway) == gateway)
tried("the gateway's number for IPv6 alone, by the option", lambda: for_ipv6_alone(gateway) == gateway)
if not earlier:
    tried("the gateway's number on another address, by the option, and a connection to it", lambda: to_myself("127.0.0.2"))
    tried("a connection to another number", lambda: socket.create_connection(("127.0.0.1", free), 5).close())
print("LISTENING " + json.dumps(out), flush=True)
'''
# Two programs, each in a sandbox of its own, as two sessions are. The first listens for IPv6 alone on the number of the
# other's gateway port: a socket that was never bound (bound to the port 0 where its last argument says so), with the range
# of its local ports narrowed to that number. The second connects to `::1` at the number of its own gateway's port.
LISTENS_FOR_THE_OTHER = r'''
import errno, json, socket, struct, sys
theirs, out = int(sys.argv[1]), {}
try:
    s = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
    s.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
    s.setsockopt(socket.SOL_IP, 51, struct.pack("I", theirs | (theirs << 16)))
    if sys.argv[2] == "bound":
        s.bind(("::", 0))
    s.listen(8)
    out["listens on"] = s.getsockname()[1]
    open("listens", "w").close()
    s.settimeout(20)
    c, _ = s.accept()
    out["got"] = c.recv(100).decode()
    c.sendall(b"from the first")
    c.close()
except OSError as ex:
    out["failed"] = errno.errorcode.get(ex.errno, str(ex.errno))
    open("listens", "w").close()
print("FIRST " + json.dumps(out), flush=True)
'''
CONNECTS_TO_ITS_OWN_NUMBER = r'''
import errno, json, os, socket, sys, time
mine, out, until = int(sys.argv[1]), {}, time.time() + 20
while not os.path.exists("listens") and time.time() < until:
    time.sleep(0.05)
try:
    c = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
    c.settimeout(10)
    c.connect(("::1", mine))
    c.sendall(b"from the second")
    out["got"] = c.recv(100).decode()
except OSError as ex:
    out["failed"] = errno.errorcode.get(ex.errno, str(ex.errno))
print("SECOND " + json.dumps(out), flush=True)
'''


def sandboxed(d, sandbox, port, options, program, *arguments):
    """The command line of a made-up program in a sandbox that may connect to this port, as a session's is."""
    rules = ["--rx", "/usr", "--ro", "/etc", "--rwx", d, "--chdir", d]
    for p in ("/bin", "/lib", "/lib64"):                                    # (a machine where these are not links into /usr)
        if os.path.isdir(p) and not os.path.islink(p):
            rules += ["--rx", p]
    return ["/usr/bin/python3", "-B", sandbox, *rules, "--tcp-connect", str(port), *options, "--", "/usr/bin/python3", "-B", program, *map(str, arguments)]


NUMBERS = 32                                                                # so many numbers of the kernel's range the probe may ask for, one after the other


def listening(d, sandbox, *options, earlier=False):
    """Run LISTENING in a sandbox with these options, a listener of the test standing for the session's gateway. -> what it met.
    The first of the numbers the probe may ask for is held here while it runs, where no other program holds it already:
    the probe is to get past a number that is taken. (The test asked for one number and took it for free: it failed
    whenever a program of the machine held that number, and a busy machine holds thousands of the range.)"""
    import socket
    probe = write(d, "listening.py", LISTENING)
    with open("/proc/sys/net/ipv4/ip_local_port_range") as f:
        low, high = (int(x) for x in f.read().split())
    with socket.socket() as gateway, socket.socket() as taken:
        gateway.bind(("127.0.0.1", 0))
        gateway.listen(8)
        port = gateway.getsockname()[1]
        numbers = [n for n in range(low + 1001 if high - low > 2000 else low, high + 1) if n != port][:NUMBERS]
        try:
            taken.bind(("127.0.0.1", numbers[0]))
            taken.listen(1)
        except OSError:                                                     # (another program has it: all the same to the probe)
            pass
        r = subprocess.run(sandboxed(d, sandbox, port, options, probe, port, "earlier" if earlier else "now", low, high, *numbers), capture_output=True, text=True, timeout=300,
                           stdin=subprocess.DEVNULL)
    assert r.returncode == 0 and "LISTENING " in r.stdout, (r.returncode, r.stdout[-300:], r.stderr[-600:])
    return json.loads(r.stdout.split("LISTENING ", 1)[1])


def two_sessions(d, sandbox, *options, bound=False):
    """Run the two programs above, each in a sandbox of its own with a listener of the test as its gateway on `127.0.0.1`.
    -> (what the first met, what the second met, whether a connection came to the second one's own gateway)."""
    import socket
    first, second = write(d, "first.py", LISTENS_FOR_THE_OTHER), write(d, "second.py", CONNECTS_TO_ITS_OWN_NUMBER)
    if os.path.exists(os.path.join(d, "listens")):
        os.remove(os.path.join(d, "listens"))
    with socket.socket() as one, socket.socket() as other:
        for gateway in (one, other):
            gateway.bind(("127.0.0.1", 0))
            gateway.listen(8)
            gateway.settimeout(0.5)
        mine, theirs = one.getsockname()[1], other.getsockname()[1]
        started = [subprocess.Popen(line, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, stdin=subprocess.DEVNULL)
                   for line in (sandboxed(d, sandbox, mine, options, first, theirs, "bound" if bound else "never bound"), sandboxed(d, sandbox, theirs, options, second, theirs))]
        said = [p.communicate(timeout=120) for p in started]
        try:
            other.accept()[0].close()
            came = True
        except OSError:
            came = False
    assert all(p.returncode == 0 for p in started) and "FIRST " in said[0][0] and "SECOND " in said[1][0], [(p.returncode, o[-300:], e[-600:]) for p, (o, e) in zip(started, said)]
    return json.loads(said[0][0].split("FIRST ", 1)[1]), json.loads(said[1][0].split("SECOND ", 1)[1]), came


def test_what_a_program_can_do_about_the_number_of_the_port_it_listens_on_is_what_the_pages_say():
    """agents/README.md, the row `container`, and VERSIONS.md, a socket of a session that listens: with the exception
    `listen` a program binds a port without naming a number, and a bind to a number stays refused; within the kernel's
    range of local ports it gets the number it wants all the same (by a socket option, for one), and none outside
    the range; it reaches what it listens on only where it listens on its gateway's number
    on another address of its loopback, where it talks to itself; the gateway's own address stays taken. (The pages
    said that the port is one the kernel chooses and that a session reaches it only by chance: a reviewer of the
    sandbox listened on the gateway's number at will.) Asked of the sandbox itself, with the option and without; and,
    where the earlier code is on this machine, of the sandbox of the published runs, whose row says what a socket that
    was never bound got there: a wanted number, a gateway's own number for IPv4 not, for IPv6 alone yes, so that two
    programs, each in a sandbox of its own, talked (the first listened on the number of the other's gateway port).
    A number that is asked for may be another program's at the moment: the probe goes on to the next one, and the test
    holds the first itself (listening())."""
    T.needs_sandbox()
    d = T.scratch("documents_listening")
    sandbox = os.path.join(C.PACKAGE, "sandbox", "llsandbox.py")
    row = next(line for line in text("agents", "README.md").split("\n") if line.startswith("| `container` |"))
    met = listening(d, sandbox, "--listen")
    assert met["no number named"] is True, met
    assert ("(port 0; a bind to a number stays refused)" in row) == (met["a number named"] == "EACCES"), met
    by_option = "the gateway's number on another address, by the option, and a connection to it"
    assert ("Within that range a program can get the number it wants all the same (by the socket option `IP_LOCAL_PORT_RANGE`, for one)" in row) \
        == (met["a wanted number, by the option"] is True), met
    assert ("a number outside the range cannot be had" in row) == (met["a number below the range, by the option"] is False), met
    with open(os.path.join(T.TESTS, "test_llsandbox_options.py")) as f:     # the other way to a number, binding again until it comes: the sandbox's own test holds it as a known limit
        held = f.read()
    assert ("Without the option it can bind again until a number comes" in row and "(`tests/test_llsandbox_options.py` holds both ways as a known limit)" in row) \
        == ("def test_known_limit_with_listen_a_program_gets_the_number_it_wants_and_reaches_itself_there(" in held
            and "again and again, until it is the number of the port it may connect to" in held), "the sandbox's test of the two ways to a number"
    assert ("it reaches what it listens on only where it listens on that number on another address of its loopback, and there it talks to itself" in row) \
        == (met[by_option] == "to myself" and met["a connection to another number"] == "EACCES"), met
    assert ("the gateway's own address stays taken" in row) == (met["the gateway's number on its own address, by the option"] == "EADDRINUSE"), met
    mine, theirs = versions_cells("a socket of a session that listens")
    assert "within its range of local ports a program can get the one it wants (`agents/README.md`, the row `container`)" in mine, mine
    for doc, words in (("README.md", "cannot run in the sandbox alone"), ("docs/rules.md", "A session is isolated in one of two ways")):
        p = paragraph(text(doc), words)
        assert "kernel's choice" not in p and "the kernel chooses" not in p and "cannot name" in p, f"{doc}: {p[-500:]}"
    # without the option: no port to listen on at all
    import socket
    try:
        with socket.socket(socket.AF_INET6) as s:
            s.bind(("::1", 0))
        ipv6 = True
    except OSError:                                                         # (a machine without IPv6: nothing here can show what a socket for IPv6 alone gets)
        ipv6 = False
    without = listening(d, sandbox)
    assert {v for k, v in without.items() if ipv6 or "IPv6" not in k} == {"EACCES"}, f"without the option `--listen` nothing of it is given: {without}"
    # two sessions: without the exception the first cannot listen at all (with it each session is in a container of its own, without a network)
    if ipv6:
        first, second, came = two_sessions(d, sandbox)
        assert first == {"failed": "EPERM"} and "got" not in second and not came and mine.startswith("none: the filter refuses `listen`"), (first, second, came)
    # the sandbox of the published runs: a socket that was never bound, told to listen
    earlier = os.path.join(os.environ.get("DFB_EARLIER_REPOSITORY") or "", "src", "bench", "sandbox", "llsandbox.py")
    if os.path.isfile(earlier):
        had = listening(d, earlier, earlier=True)
        assert ("Within the kernel's range of local ports a program could have had the number it wanted (the socket option `IP_LOCAL_PORT_RANGE`)" in theirs) \
            == (had["no number named"] is True and had["a wanted number, by the option"] is True), had
        # a number on which a gateway listened: taken for IPv4, because the gateways listened on 127.0.0.1 alone; a socket for IPv6 alone got that very number, and a
        # second program, in a sandbox of its own whose gateway had that number, reached it at ::1 (the row said the number was taken; a checker of the pages did this)
        for name in ("gateway.py", "gateway_chatgpt.py"):
            with open(os.path.join(os.path.dirname(earlier), name)) as f:
                assert 'asyncio.start_server(lambda r, w: handle(r, w, secret, a.log), "127.0.0.1", 0' in f.read(), f"where the earlier {name} listened"
        assert "but for a number on which a gateway listened, which was taken" not in theirs
        if ipv6:
            assert ("A number on which a gateway listened was taken for IPv4 only: the gateways listened on `127.0.0.1`, and a socket for IPv6 alone got that very number" in theirs) \
                == (had["the gateway's number on its own address, by the option"] == "EADDRINUSE" and had["the gateway's number for IPv6 alone, by the option"] is True), had
            first, second, came = two_sessions(d, earlier)
            talked = first.get("got") == "from the second" and second.get("got") == "from the first" and not came
            assert ("two sessions that both looked for each other could have talked: one listening for IPv6 on the number of the other's gateway port" in theirs
                    and "the other connecting to that number on `::1`" in theirs and "`tests/test_documents.py`" in theirs) == talked, \
                f"two programs under the sandbox of the published runs, each in a sandbox of its own: the first {first}, the second {second}; a connection came to the second one's own gateway: {came}"


LIBRARIES = dict(physics=("openmm", "OpenMM"), rosetta=("pyrosetta", "PyRosetta"))      # evaluator -> (the module a session imports, its name in the documents)
IMPORTS = r'''
import json, os, sys
out = {}
for name, module in %r:
    place = os.environ.get("EVALUATE_PYTHONPATH_" + name.upper())
    if place:
        sys.path.insert(0, place)
        try:
            __import__(module)
            out[module] = "imported"
        except Exception as ex:
            out[module] = "not imported: " + repr(ex)[:200]
print("LIBRARIES " + json.dumps(out), flush=True)
'''
# What the Python of a session has of HMMER, and which search programs are on the session's PATH.
PYHMMER = r'''
import json, shutil, subprocess
python = shutil.which("python3")
asked = subprocess.run([python, "-c", "import pyhmmer"], capture_output=True, text=True)
print("PYHMMER " + json.dumps(dict(python=python, imported=asked.returncode == 0, programs=[p for p in ("hhblits", "hhsearch", "mmseqs") if shutil.which(p)])), flush=True)
'''


def test_the_rules_name_every_library_a_session_can_import():
    """A session of a run with an evaluator is given that evaluator's library, to read and to run, and where it is: its own
    programs can import it. For `rosetta` that library is modelling software. docs/rules.md names each, and takes the
    run with `rosetta` out of its sentence that no modelling software is installed. The Python package pyhmmer is the
    session's Python's own, in every setting, and the table of the settings says so in a row of its own, apart from the
    search programs, which come with the data. (One row named both and said `no` for the closed-book setting, against
    the paragraph under it.)"""
    given = {n: e for n, e in C.EVALUATORS.items() if e["pythonpath"]}
    assert set(given) == set(LIBRARIES), f"the evaluators that bring a library: {sorted(given)}"
    rules = text("docs", "rules.md")
    said = paragraph(rules, "things a session can import")
    assert said.startswith(WORDS[1 + len(given)].capitalize() + " things a session can import") and "`pyhmmer`" in said, said[:80]
    settings = [[c.strip() for c in line.strip().strip("|").split("|")] for line in section(rules, "Settings").split("\n") if line.startswith("|")]
    assert settings[0] == ["", "closed-book", "open-book", "sequence-only"], settings[0]
    programs, package = ([cells for cells in settings if cells[0].startswith(first)] for first in ("search programs", "the Python package pyhmmer"))
    assert len(programs) == 1 and programs[0][1:] == ["no", "yes", "yes"] and "pyhmmer" not in programs[0][0], f"docs/rules.md, Settings, the row of the search programs: {programs}"
    assert len(package) == 1 and all(x.startswith("yes") for x in package[0][1:]) and "In any setting: the Python package `pyhmmer`" in said, \
        f"docs/rules.md, Settings: a row of its own for the Python package pyhmmer, which a session of any setting can import: {package}"
    for n, (_, library) in LIBRARIES.items():
        assert f"`{n}` evaluator" in said and library in said, f"docs/rules.md does not say that a session of a run with `{n}` can import {library}"
    row = next(line for line in rules.split("\n") if line.startswith("| modelling software"))
    assert "Rosetta" in row and "`--evaluator rosetta`" in row and "PyRosetta" in row, f"the row on modelling software names the exception: {row}"
    # the evaluators' own page says the same: each library with the variable that names its place, and what the one of `rosetta` is
    own = paragraph(text("dfbench", "evaluators", "README.md"), "An evaluator runs inside the session")
    for n, (_, library) in LIBRARIES.items():
        assert f"`EVALUATE_PYTHONPATH_{n.upper()}`" in own and library in own, f"dfbench/evaluators/README.md does not say that a session of a run with `{n}` can import {library}"
    assert "modelling software" in own and "`docs/rules.md`" in own, own
    # and it is so: a probe in the sandbox of a session, with what a run of each kind gives its sessions (run.fold)
    T.needs_sandbox()
    d = T.scratch("documents_libraries")
    for k, evaluators in enumerate((["rosetta"], ["geometry", "physics"], [])):
        if any(not os.path.isdir(x) for n in evaluators for x in C.EVALUATORS[n]["rx"]):
            continue                                                     # (an evaluator whose library is not on this machine)
        rx = [x for n in evaluators for x in C.EVALUATORS[n]["rx"]]
        env = {"EVALUATE_PYTHONPATH_" + n.upper(): C.EVALUATORS[n]["pythonpath"] for n in evaluators if C.EVALUATORS[n]["pythonpath"]}
        _, lines, _ = T.probe(d, IMPORTS % ([(n, m) for n, (m, _) in LIBRARIES.items()],), session=f"t{k:03d}", rx=rx, more_env=env)
        assert T.printed(lines, "LIBRARIES") == {LIBRARIES[n][0]: "imported" for n in evaluators if n in LIBRARIES}, (evaluators, T.printed(lines, "LIBRARIES"))
    # ... and pyhmmer in a session without data, as the closed-book setting has it: the Python of the sessions is the same in every setting (what it has of the
    # package there, it has here), and no search program is on the session's PATH
    has = subprocess.run([os.path.join(C.RUNTIME, "bin", "python3"), "-c", "import pyhmmer"], capture_output=True, timeout=120).returncode == 0
    _, lines, _ = T.probe(d, PYHMMER, session="t010")
    met = T.printed(lines, "PYHMMER")
    assert met == dict(python=os.path.join(C.RUNTIME, "bin", "python3"), imported=has, programs=[]), \
        f"a session without data: its Python, whether that imports pyhmmer (outside a session it does: {has}), the search programs on its PATH: {met}"


def test_the_evaluators_page_names_the_default_and_what_is_reported_after_a_session():
    """dfbench/evaluators/README.md: a run without --evaluator has the evaluators of the published main results (the page
    said it had none); after a session the evaluators report on the versions of its model, on every one up to the bound
    the code has for a session that kept very many (the page said EVERY version when there was no bound)."""
    from dfbench import run as R
    page = text("dfbench", "evaluators", "README.md")
    first, names = flat(page.split("\n\n")[1]), C.EVALUATORS_DEFAULT.split(",")
    assert first.startswith("By default a session has the evaluators " + " and ".join(f"`{n}`" for n in names) + f" (`--evaluator {C.EVALUATORS_DEFAULT}`"), first[:140]
    spec = jobs.expand(dict(agent="baseline-extended", model="none"))[0]
    assert spec["evaluators"] == names == MAIN and "With `--evaluator none` it has none" in first, (spec["evaluators"], first[:200])
    said = paragraph(page, "Every report is kept")
    most, seconds = getattr(R, "VERSIONS", None), getattr(R, "VERSIONS_SECONDS", None)
    if most is None:
        assert "EVERY version of the model" in said, said
    else:
        assert f"more than {most} versions" in said and f"{seconds // 60:g} minutes" in said and "the last one among them" in said and "EVERY version" not in said, \
            f"at most {most} versions of a model are reported on after a session, for {seconds} s at most (dfbench/run.py): {said[-400:]}"
        assert list(R.spread(1000))[0] == 999 and len(list(R.spread(1000))) == most, "the last version first, and no more than the bound"
        # ... which no published session comes near: the most versions one of them kept, by the lines of its units (first attempts too)
        kept = max(u.get("versions") or 0 for n in os.listdir(PUBLISHED) for f in os.listdir(os.path.join(PUBLISHED, n)) if f.startswith("units") and f.endswith(".jsonl")
                   for u in T.read_jsonl(os.path.join(PUBLISHED, n, f)))
        assert kept < most and f"No session of the published runs kept more than {kept}." in said, f"the most versions a published session kept: {kept}; {said[-120:]}"


# ------------------------------------------------------------------------------------------------ the agents
STATES = (("NOT USABLE YET", "not usable yet"), ("NOT TESTED", "not tested"))        # the first words of a description's `about` -> the words of the pages
ASKED = dict(pty="pseudo-terminal", proc="`/proc`", listen="listen")                # an exception a description asks for -> the word a page says it with


def agents_table():
    """The table of agents/README.md: {the name in its first cell: its last cell, the state}."""
    out = {}
    for line in text("agents", "README.md").split("\n## ", 1)[0].split("\n"):
        cells = [c.strip() for c in line.strip().strip("|").split(" | ")]
        if line.startswith("| `") and len(cells) == 3:
            out[cells[0].strip("`")] = cells[2]
    return out


def test_the_pages_say_of_every_agent_what_its_description_says():
    """The table of agents/README.md and the sentence "Included: ..." of README.md say of every description whether it can
    be used. A description that cannot, or was never run, says so in the first words of its `about`, which is what
    `dfb agents` prints: the pages say the same of each, name every description there is, and say of a description that
    runs under container isolation only which exceptions it asks for."""
    from dfbench import container
    table, included = agents_table(), paragraph(text("README.md"), "Included:")
    state, works = {}, []
    for n in agents.names():
        a = agents.load(n)
        row = table.get(n) or table.get(os.path.relpath(a["path"], T.REPO))
        assert row, f"agents/README.md has no row for the description {n} ({sorted(table)})"
        state[n] = next((words for first, words in STATES if a["about"].startswith(first)), None)
        for first, words in STATES:
            assert row.startswith(words) == (state[n] == words), f"{n}: its `about` begins {a['about'][:40]!r}; its row begins {row[:40]!r}"
        asked = container.exceptions(a.get("container"))
        assert (a.get("isolation") == "container") == bool(asked), f"{n}: isolation {a.get('isolation')!r}, exceptions {asked}"
        for x in asked:
            assert ASKED[x] in row and "container" in row, f"{n} asks for the exception `{x}`: its row does not say so ({row})"
            assert ASKED[x] in included.split(f"`{n}` (", 1)[1].split(")", 1)[0], f"README.md, Included: the clause on `{n}` does not name what it asks for ({ASKED[x]})"
        if state[n] is None and n in table and set(a["endpoints"]) != {"none"}:
            works.append(n)
    # README.md: the ones that work by name (but the one without a model, and the optional one, which has a paragraph of its own), then those that do not
    plain = works
    first, rest = included.split("Included:", 1)[1].split(" more descriptions are there", 1)
    assert sorted(re.findall(r"`([a-z-]+)`", first.split("these", 1)[0])) == sorted(plain) and f"these {WORDS[len(plain)]} work" in first, \
        f"the descriptions that work: {plain}; README.md: {first}"
    without = [n for n in agents.names() if state[n]]
    assert first.strip().endswith(WORDS[len(without)].capitalize()) and sorted(re.findall(r"`([a-z-]+)` \(", rest)) == sorted(without), \
        f"the descriptions that do not: {without}; README.md: {rest}"
    # the agents of the published results: the three the pages call so, in the versions their rows give
    published = {T.read_json(os.path.join(PUBLISHED, n, "run.json"))["harness"] for n in os.listdir(PUBLISHED)}
    assert published == {n for n in table if "result published with the benchmark" in table[n]}, published
    for n in published:
        assert f"({agents.load(n)['version']}, " in table[n] and state[n] is None, f"{n}: version {agents.load(n)['version']}; its row: {table[n][:80]}"
    for n in published:
        assert f"`{n}`" in first.split("(the published results)", 1)[0], f"README.md names {n} among the agents of the published results"


def test_the_optional_description_of_gemini_cli_is_named_with_its_state():
    """agents/gemini-cli-one-model.json lies beside the published description of Gemini CLI. README.md and the table of
    agents/README.md name it with its state: what it changes (the program's own calls go to the model under test, at
    the run's thinking level), what follows (the program's check for loops works and can end a session: another
    entry), how it was checked, and that the published results were made with the other description."""
    one, published = agents.load("gemini-cli-one-model"), agents.load("gemini-cli")
    file = os.path.relpath(one["path"], T.REPO)
    assert file == "agents/gemini-cli-one-model.json" and published["path"] == os.path.join(C.AGENTS, "gemini-cli", "agent.json")
    # what it changes: every use of the program's own names the session's model, the loop check among them; one rule gives every call of that model the run's level
    settings = lambda a: next(v for k, v in a["files"].items() if k.endswith("settings.json"))["modelConfigs"]
    mine, theirs = settings(one), settings(published)
    assert {v["modelConfig"].get("model") for v in mine["customAliases"].values()} == {"{MODEL}"}, "every alias names the session's model"
    more = set(mine["customAliases"]) - set(theirs["customAliases"])
    assert set(theirs["customAliases"]) < set(mine["customAliases"]) and any("loop-detection" in n or "flash-base" in n for n in more), sorted(more)
    assert mine["customOverrides"] == theirs["customOverrides"] and json.dumps(mine["customOverrides"]).count('"thinkingLevel": "{EFFORT}"') == 1
    assert {k for k in one if one[k] != published.get(k)} <= {"about", "files", "endpoints", "name", "dir", "path"}, "one difference, in the settings file"
    # no published result was made with it
    runs = [T.read_json(os.path.join(PUBLISHED, n, "run.json")) for n in os.listdir(PUBLISHED)]
    assert {h["harness"] for h in runs if h["model"].startswith("gemini")} == {"gemini-cli"} and "No published result was made with this description" in one["about"]
    line = next(x for x in text("agents", "README.md").split("\n") if x.startswith(f"| `{file}` |"))
    for words in ("optional", "no published result", "the published results were made with `gemini-cli`", "the model under test", "the run's thinking level", "loop check",
                  "can end a session", "another entry", "`tests/test_gemini_one_model.py`", "one real session"):
        assert words in line, f"agents/README.md, the row of {file}: {words!r} is not said"
    said = paragraph(text("README.md"), "lies an optional one")
    for words in (f"`{file}`", "the model under test", "the run's thinking level", "check for loops", "can end a session", "another entry", "one real session",
                  "the published results were made with the other description"):
        assert words in said, f"README.md on {file}: {words!r} is not said"
    assert os.path.isfile(os.path.join(T.TESTS, "test_gemini_one_model.py"))
    # the published description's `about` and VERSIONS.md give one number for the runs that still had the program's defaults
    counted = re.match(r"(\d+) of the (\d+) Gemini runs of the main results had the CLI's defaults", versions_row("Gemini CLI: its wait for an answer to begin"))
    assert counted and f"{counted.group(1)} of the {counted.group(2)} Gemini runs of the published main results still had this default" in published["about"], \
        f"VERSIONS.md: {counted and counted.group(0)}; agents/gemini-cli/agent.json says another number"


def test_what_the_manual_says_a_program_prints_is_what_the_readers_take():
    """agents/README.md, "What the program prints": what the reader of `generic-json` takes of a record, by its type and
    its fields, and what it does not; the events of a parser of one's own; the token counts a cost is worked out from;
    and, in the table of the fields, the effort of a description that names none. Each row is read by the reader itself.
    (The manual said `read as well as its fields allow` and named a source file for the rest: somebody who followed it
    printed records of his own design, and his sessions had no turns, no tokens and no closing record.)"""
    from dfbench import streams
    said = flat(section(text("agents", "README.md"), "What the program prints", "### "))
    read = lambda record: streams.parser("generic-json")(json.dumps(record))
    kinds = lambda record: [e["kind"] for e in read(record)]
    for word in ("tool_use", "tool_call", "command", "exec", "function_call"):           # a tool call: by its type, or by a `command`
        e = read({"type": "step." + word, "tool_name": "shell", "args": {"cmd": "ls"}})
        assert f"`{word}`" in said and [x["kind"] for x in e] == ["tool"] and e[0]["name"] == "shell", (word, e)
    assert kinds({"type": "step", "command": "ls"}) == ["tool"] and all(f"`{x}`" in said for x in ("name", "tool_name", "input", "args", "parameters"))
    e = read({"type": "result", "status": "success", "usage": {"total_tokens": 5}, "text": "done"})[0]
    assert e == dict(kind="end", ok=True, usage={"total_tokens": 5}, final="done", record="result"), e
    # the closing record's own fields, which the manual lists: each is read (tests/test_generic_stream.py takes them one by one). The manual said that
    # no count of turns, no cost and no `is_error` are read, which the reader of that day did not: it reads them since.
    e = read({"type": "result", "status": "success", "usage": {"total_tokens": 5}, "result": "done", "is_error": True, "subtype": "time_limit", "num_turns": 44, "total_cost_usd": 1.5})[0]
    all_read = (e["kind"], e["ok"], e.get("ended"), e.get("turns"), e.get("cost_usd"), e["usage"], e["final"]) == ("end", False, "time_limit", 44, 1.5, {"total_tokens": 5}, "done")
    assert all(f"- `{x}`" in said for x in ("is_error", "subtype", "result", "num_turns", "total_cost_usd", "usage")) == all_read and all_read, f"the fields of a closing record: {e}"
    assert "no count of turns" not in said and "no `is_error`" not in said and "A program that prints no closing record is recorded without one" in said
    # ... `subtype` for its two words and no other; a text under one of the names of a text goes before `result` as the last words
    assert [read({"type": "result", "usage": {}, "subtype": w})[0].get("ended") for w in ("time_limit", "loop_check", "error", "success")] == ["time_limit", "loop_check", None, None]
    assert "Any other word is not read" in said and read({"type": "result", "usage": {}, "text": "first", "result": "second"})[0]["final"] == "first"
    assert "(A text under one of the names above goes before it as the last words.)" in said
    assert read({"type": "result", "status": "error", "text": "x"})[0]["ok"] is False and read({"type": "result", "stats": {"n": 1}})[0]["ok"] is True
    assert "a success if it is `success` or `completed`, or not there" in said and read({"type": "result", "status": "completed"})[0]["ok"] is True
    assert kinds({"type": "tool_result", "content": "x"}) == ["result"] and kinds({"type": "message", "text": "hello"}) == ["say"]
    # the rows are tried from the top: the two examples the manual gives of a name that is read otherwise than it is meant
    assert "The rows are tried from the top and the first that fits is taken" in said and "`tool_use_result`" in said
    assert kinds({"type": "tool_use_result", "content": "x"}) == ["tool"] and kinds({"type": "tool_result", "status": "ok", "content": "x"}) == ["end"]
    for name in ("text", "content", "message", "aggregated_output", "output"):          # the text of a record
        assert f"`{name}`" in said and read({"type": "note", name: "words"})[0].get("text") == "words", name
    # the events of a parser of one's own: the kinds and the fields the manual names are those of the reader's own list
    listed = streams.__doc__.split("An event is", 1)[1].split("Any event may also", 1)[0]
    for kind, fields in dict(say=["text"], think=["text", "seconds"], tool=["name", "input"], result=["text", "error"], retry=["status", "error", "attempt"], other=["record"],
                             end=["ok", "turns", "cost_usd", "usage", "final", "error"]).items():
        line = next(x for x in listed.split("\n") if x.strip().startswith(kind + " "))
        assert f"`{kind}`" in said and all(f"`{x}`" in said for x in fields) and all(f'"{x}"' in (listed if kind == "end" else line) for x in fields), (kind, line)
    assert '`"ended": "time_limit"`' in said and '"ended": "time_limit"' in listed
    from dfbench import session as S                                       # what a session's result says of each: the word of its `stop`
    for mark, stop in (("time_limit", "time limit"), ("loop_check", "loop check")):
        assert (f'`"ended": "{mark}"`' in said and f"`{stop}`" in said) == (f'"ended": "{mark}"' in listed and S.ENDED.get(mark) == stop), \
            f"an `end` event with \"ended\": \"{mark}\": the reader lists it: {mark in listed}; a session's result says {S.ENDED.get(mark)!r}"
    # the cost: the four names of the token counts it is worked out from
    assert all(f"`{x}`" in said for x in ("total_tokens", "input", "cached", "input_tokens", "cost_usd")) and "`dfbench/prices.json`" in said
    # a parser of one's own: what it keeps between two lines is one session's
    d = T.scratch("documents_parser")
    write(d, "counts.py", "SEEN = []\n\n\ndef lines(line):\n    SEEN.append(line)\n    return [dict(kind='say', text=str(len(SEEN)))]\n")
    one, other = streams.parser("counts.py:lines", d), streams.parser("counts.py:lines", d)
    counted = [e["text"] for reader in (one, one, other) for e in reader("a line")]
    row = next(x for x in text("agents", "README.md").split("\n") if x.startswith("| `stream` |"))
    assert ("the file of such a parser is loaded anew for every session, so what it keeps between two lines is one session's" in row) == (counted == ["1", "2", "1"]), \
        f"two sessions of one parser that counts its lines: {counted}; agents/README.md: {row[-300:]}"
    # a description that names no effort
    row = next(x for x in text("agents", "README.md").split("\n") if x.startswith("| `effort`, `efforts` |"))
    assert agents.effort(dict(name="made-up")) == C.EFFORT and f"the benchmark's own default, `{C.EFFORT}`" in row, row


def test_what_a_session_costs_where_its_program_names_no_cost_is_what_the_manual_says():
    """agents/README.md, "What the program prints": where the closing record gives no cost, one is worked out from the
    token counts and the list price of the model, and only where the record names all four counts; a record that
    lacks one has no cost and stands as it is. (The manual said that a record with the total alone is priced wrongly,
    which the code of that day did: every token as output. The code no longer prices such a record.) Made-up sessions
    of a description read as `generic-json`, whose program prints the closing record it is given."""
    T.needs_sandbox()
    from dfbench import session
    said = flat(section(text("agents", "README.md"), "What the program prints", "### "))
    prices = C.prices()["prices"]
    assert prices, "dfbench/prices.json names no model"
    model = sorted(prices)[0]
    d = T.scratch("documents_cost")
    ag = os.path.join(d, "agents", "prints")
    os.makedirs(ag)
    write(ag, "agent.json", json.dumps(dict(T.read_json(os.path.join(T.PROBE, "agent.json")), stream="generic-json", endpoints={"none": {}})))

    def cost_of(k, usage):
        code = "import json\nprint(json.dumps(%r))" % dict(type="result", status="success", usage=usage)
        with T.core() as cpus:
            res = session.run(ag, model, code, os.path.join(d, "sessions", f"t{k:03d}"), ro=dict(view=C.VIEW), minutes=1, cpus=cpus, who=f"t{k:03d}", search_tools=False, start_gap=0)
        return res["cost_usd"], res["cost_from"], res["tokens"]

    four = {"input": 1000000, "cached": 2000000, "input_tokens": 3000000, "total_tokens": 3400000}
    per_million = prices[model]
    cost, by, tokens = cost_of(0, four)
    assert (cost, by, tokens) == (round(1.0 * per_million[0] + 2.0 * per_million[2] + 0.4 * per_million[1], 4), "token counts and list prices", four), (cost, by, tokens)
    assert "`input` (the tokens of the prompt that were not read from a cache) at the price of input, `cached` at the price of cached input, and `total_tokens` less `input_tokens` at the price of output" in said
    lacking = [{"total_tokens": 3400000}, {k: v for k, v in four.items() if k != "cached"}, {"prompt_tokens": 3000000, "completion_tokens": 400000, "total_tokens": 3400000}]
    got = [cost_of(k, usage) for k, usage in enumerate(lacking, 1)]
    none = all(x == (None, None, usage) for x, usage in zip(got, lacking))
    assert ("only where `usage` names all four of `input`, `cached`, `input_tokens` and `total_tokens`" in said and "A `usage` that lacks one of the four has no cost, and stands in the result as it is" in said) == none, \
        f"records that lack one of the four counts: {got}; agents/README.md: {said[said.find('The cost of a session'):][:700]}"
    # docs/models.md, "What a model costs", says the same of a closing record of one's own harness (it said that the rule prices whatever has a total)
    costs = flat(section(text("docs", "models.md"), "What a model costs"))
    assert ("a record that lacks one of them has no cost, and its counts stand in the result as they are" in costs
            and "own names (`prompt_tokens`, `completion_tokens`, `total_tokens`) is not priced" in costs) == none and "prices whatever has a total" not in costs, costs[-900:]
    assert "gives no cost and names all four of the token counts `input`, `cached`, `input_tokens` and `total_tokens`" in costs, costs[:500]


def test_a_name_before_the_slash_that_is_no_provider_is_part_of_the_models_name_and_the_plan_says_so():
    """docs/models.md: the part before the first `/` is read as a provider only if a provider of that name exists; a
    name that is misspelt is then part of the model's name, and the plan of the run says so. (A newcomer who misspelt
    his own provider sent its name to another one as a model's, and nothing told him.) Asked of the command's own plan,
    which names no provider that is not there; where this machine has the credentials of none, of the words the plan has
    for it. And where the machine has the credentials of no provider the agent can use, there is no plan: the run stops
    at the refusal, which names the providers the agent can use. (The page said `the plan says so` without more, and a
    newcomer's first try, with no credentials yet, was told nothing of the slip.) The command is given an environment
    without the providers' keys; the refusal itself names the slip where it is told the model (providers.choose)."""
    said = paragraph(text("docs", "models.md"), "Without a provider (`-m claude-fable-5-2`)")
    assert "is read as a provider only if a provider of that name exists" in said and "the plan of the run says so (`... is no provider here`), also with `--dry-run`" in said, said
    assert providers.split("nosuch/some-model") == (None, "nosuch/some-model") and providers.split("openrouter/qwen/qwen3-coder") == ("openrouter", "qwen/qwen3-coder")
    with open(os.path.join(C.PACKAGE, "cli_run.py")) as f:
        assert "is no provider here (`dfb providers` lists them): the model is called" in f.read(), "the words of the plan (dfbench/cli_run.py)"
    d = T.scratch("documents_no_provider")
    r = T.dfb("run", "-a", "mini", "-m", "nosuch/some-model", "--setting", "closed-book", "--targets", "T1231", "--dry-run", "-o", os.path.join(d, "runs"))
    if r.returncode == 0:                                                   # (a machine with the credentials of a provider that the agent can use: the plan is made)
        assert "`nosuch` is no provider here" in r.stdout and "the model is called `nosuch/some-model` as it stands" in r.stdout, r.stdout[-600:]
    # no credentials of any provider: the keys are empty in the command's environment, and the two credential files are named where nothing is
    mini = agents.load("mini")
    usable = [n for n, p in providers.load().items() if providers.api_for(mini, p)]
    nowhere = {p["key_env"]: "" for p in providers.load().values() if p.get("key_env")}
    nowhere.update(GOOGLE_APPLICATION_CREDENTIALS=os.path.join(d, "none", "adc.json"), CODEX_AUTH_FILE=os.path.join(d, "none", "auth.json"))
    old, refused = dict(os.environ), {}
    try:
        os.environ.update(nowhere)
        open_to_all = [n for n in usable if providers.credentials(providers.load()[n])[0]]
        for model in ("nosuch/some-model", "some-model", "openrouter/some-model"):
            try:
                providers.choose(mini, None, model)
                refused[model] = ""
            except SystemExit as ex:
                refused[model] = str(ex)
    finally:
        os.environ.clear()
        os.environ.update(old)
    if open_to_all:                                                         # (a provider of one's own that needs no credentials: with it there is always a plan)
        T.skip(f"this machine's list of providers has one that needs no credentials ({', '.join(open_to_all)}): nothing here can show a run without the credentials of any")
    r = T.dfb("run", "-a", "mini", "-m", "nosuch/some-model", "--setting", "closed-book", "--targets", "T1231", "--dry-run", "-o", os.path.join(d, "runs"), env=nowhere)
    stopped = r.returncode != 0 and "no credentials for any provider the agent mini can use" in r.stderr and len(usable) > 1 and all(n in r.stderr for n in usable) \
        and "the model is called" not in r.stdout
    assert ("Where the machine has the credentials of no provider the agent can use, there is no plan to say it in: the run stops at `no credentials for any provider ...`, "
            "which names the providers the agent can use" in said) == stopped, \
        f"`dfb run -a mini -m nosuch/some-model --dry-run` without the credentials of any provider: exit code {r.returncode}; it said: {r.stdout[-300:]}{r.stderr[-600:]}"
    # ... and the refusal names the slip itself, where it is told the model: a name before the slash that is no provider's, and no other
    assert all("no credentials for any provider" in words for words in refused.values()), refused
    assert {model: "is no provider here" in words for model, words in refused.items()} == {"nosuch/some-model": True, "some-model": False, "openrouter/some-model": False} \
        and "`nosuch` is no provider here (`dfb providers` lists them): `nosuch/some-model` was read as the name of a model" in refused["nosuch/some-model"], refused
    # ... which the command's refusal does exactly where the plan of a run tells the refusal the model (dfbench/run.py): the page says so then, and not before
    named = "`nosuch` is no provider here" in r.stderr
    assert ("and the name before the `/` that is none of them" in said) == named, \
        f"the refusal of `dfb run` {'names' if named else 'does not name'} the name that is no provider's; docs/models.md says otherwise: {said[-330:]}"


WHERE = r'''
import json, sys
from dfbench import agents
a = agents.load(sys.argv[1])
print(json.dumps(dict(program=a["program"], bad=agents.check(a))))
'''


def test_where_the_program_of_a_description_is_looked_for_is_what_the_manual_says():
    """agents/README.md, the row `program`: a bare name without a setting of the agent's own is looked for in the
    directories of DFB_AGENT_PROGRAMS, then at the place that another agent's setting HARNESS_* gives a program of that
    file name, where all such settings name one place (the optional description of Gemini CLI so runs the program the
    published one runs), then in the image's places and on PATH; a relative path as `program` is refused; a relative
    setting, and a relative directory in DFB_AGENT_PROGRAMS, are read from the directory in which the command is given.
    And step 2: every .json file at the top of a directory of DFB_AGENTS_PATH is taken for a description; `dfb agents`
    marks one that cannot be used and one that cannot be read, lists the others, and ends with 1 for the second.
    Asked of the code in a process of its own, with a machine file that names nothing and no setting but the test's."""
    d = T.scratch("documents_program_place")
    for place in ("one/bin", "two/bin", "named", "descriptions"):
        os.makedirs(os.path.join(d, place), exist_ok=True)
    for place in ("one/bin", "two/bin", "named"):
        os.chmod(write(os.path.join(d, place), "tool", "#!/bin/sh\necho made-up 1.0\n"), 0o755)
    nothing = write(d, "machine.json", "{}")

    def description(name, program):
        return write(os.path.join(d, "descriptions"), name + ".json", json.dumps(dict(about="A made-up description of the tests.", program=program, argv=["{PROGRAM}", "{PROMPT}"],
                                                                                    endpoints={"none": {}}, stream="claude")))

    def environment(**settings):
        e = {k: v for k, v in os.environ.items() if not k.startswith("HARNESS_") and k not in ("DFB_AGENT_PROGRAMS", "DFB_AGENTS_PATH")}
        return dict(e, PYTHONPATH=T.REPO, PYTHONDONTWRITEBYTECODE="1", DFB_MACHINE=nothing, **settings)

    def where(agent, **settings):
        r = subprocess.run([sys.executable, "-c", WHERE, agent], cwd=d, env=environment(**settings), capture_output=True, text=True, timeout=120)
        assert r.returncode == 0, r.stderr[-600:]
        got = json.loads(r.stdout)
        return got["program"], got["bad"]

    row = next(x for x in text("agents", "README.md").split("\n") if x.startswith("| `program` |"))
    one, two, named = (os.path.join(d, place, "tool") for place in ("one/bin", "two/bin", "named"))
    bare = description("variant", "tool")
    assert where(bare) == ("tool", []), "a bare name that nothing names stays what it is: PATH finds it, or nothing does"
    # another agent's setting: where all such settings name one place
    others = (where(bare, HARNESS_OTHER=one)[0], where(bare, HARNESS_OTHER=one, HARNESS_THIRD=one)[0], where(bare, HARNESS_OTHER=one, HARNESS_THIRD=two)[0])
    assert ("at the place that another agent's setting `HARNESS_*` gives a program of that file name, where all such settings name one place" in row) == (others == (one, one, "tool")), \
        f"one other setting, two that name one place, two that name two places: {others}; agents/README.md: {row[:700]}"
    # the order: the agent's own setting before everything, DFB_AGENT_PROGRAMS before another agent's setting
    assert where(bare, HARNESS_VARIANT=two, HARNESS_OTHER=one, DFB_AGENT_PROGRAMS=os.path.join(d, "named"))[0] == two, "a setting of the agent's own says where its program is"
    assert ("A bare name without such a setting is looked for in the directories of `DFB_AGENT_PROGRAMS`, then at the place that another agent's setting" in row) \
        == (where(bare, HARNESS_OTHER=one, DFB_AGENT_PROGRAMS=os.path.join(d, "named"))[0] == named), row[:700]
    assert "then in the image's own places, and last on PATH" in row and agents._image_places() == [os.path.join(C.HOME, "agents"), os.path.join(C.HOME, "agents", "node", "bin")]
    # the example: the optional description of Gemini CLI runs the program that the setting of the published one names
    gemini = os.path.join(d, "one", "bin", "gemini")
    os.chmod(write(os.path.join(d, "one", "bin"), "gemini", "#!/bin/sh\necho made-up 1.0\n"), 0o755)
    assert ("(`gemini-cli-one-model` so runs the `gemini` that `HARNESS_GEMINI_CLI` names)" in row) == (where("gemini-cli-one-model", HARNESS_GEMINI_CLI=gemini)[0] == gemini), row[:700]
    # a relative path as `program`; a relative setting and a relative directory, read where the command is given
    program, bad = where(description("relative", "one/bin/tool"))
    refused = any("relative path" in x and "{AGENT_DIR}" in x for x in bad)
    assert ("A relative path as `program` leads nowhere from the directory a session starts in, and a description with one is refused" in row) == refused, (program, bad)
    assert ("a relative `HARNESS_<NAME>`, and a relative directory in `DFB_AGENT_PROGRAMS`, are read from the directory in which the command is given" in row) \
        == (where(bare, HARNESS_VARIANT="one/bin/tool") == (one, []) and where(bare, DFB_AGENT_PROGRAMS="named") == (named, [])), row[:900]
    # a directory of DFB_AGENTS_PATH: every .json file at its top is taken for a description
    said = paragraph(text("agents", "README.md"), "every `.json` file at its top is taken for one")
    write(os.path.join(d, "descriptions"), "broken.json", "{ this is no JSON")
    os.makedirs(os.path.join(d, "descriptions", "whole"), exist_ok=True)
    with open(bare) as f:
        write(os.path.join(d, "descriptions", "whole"), "agent.json", f.read())      # (the other form of a description there: NAME/agent.json)
    listed = T.dfb("agents", cwd=d, env=environment(DFB_AGENTS_PATH=os.path.join(d, "descriptions")))
    state = {x.split()[0]: " ".join(x.split()[1:3]) for x in listed.stdout.split("\n") if x.strip() and x[0] != " " and not x.startswith("A description")}
    marks = ("NOT USABLE", "NOT READABLE")
    marked = (state.get("relative"), state.get("broken")) == marks and all(n in state and state[n] not in marks for n in ("whole", "variant"))
    goes_on = all(n in state for n in ("claude-code", "codex", "gemini-cli")) and listed.returncode == 1
    os.remove(os.path.join(d, "descriptions", "broken.json"))
    without = T.dfb("agents", cwd=d, env=environment(DFB_AGENTS_PATH=os.path.join(d, "descriptions")))
    assert ("`./dfb agents` marks a description that cannot be used `NOT USABLE` and a file that cannot be read as one `NOT READABLE`, lists the others all the same, "
            "and ends with 1 where a file could not be read" in said) == (marked and goes_on and without.returncode == 0 and "NOT USABLE" in without.stdout), \
        f"with a file that is no JSON: exit code {listed.returncode}, {state}; without it: exit code {without.returncode}; agents/README.md: {said[:600]}"


def test_what_the_manual_says_the_check_of_a_description_does_not_ask_and_what_one_agent_does_not_stop():
    """agents/README.md. `./dfb agents NAME` checks the form of a description, and two descriptions pass it that a run
    refuses later: one without `endpoints`, by a run that names a provider; one with a variable that carries a key, by a
    run under container isolation. (A newcomer found both; the sentence follows the check, and goes when the check names
    them.) And "One agent": a session's gateway refuses a call for another model, and nothing stops a command of the
    agent that starts the agent program a second time, which the test of the Antigravity description holds as a
    stated limit."""
    from dfbench import container
    manual = text("agents", "README.md")
    d = T.scratch("documents_check")
    made = dict(about="A made-up description of the tests.", program="{AGENT_DIR}/program", argv=["{PROGRAM}", "{PROMPT}"], stream="generic-json")
    keyed = dict(made, endpoints={"openai-chat": {"gateway_env": {"OPENAI_BASE_URL": "http://127.0.0.1:{PORT}/{SECRET}/v1", "OPENAI_API_KEY": "sk-not-a-real-key"}}})
    found = []
    for name, description in (("no-endpoints", made), ("keyed", keyed)):
        os.makedirs(os.path.join(d, name))
        os.chmod(write(os.path.join(d, name), "program", "#!/bin/sh\necho made-up 1.0\n"), 0o755)
        found.append(agents.check(agents.load(write(os.path.join(d, name), "agent.json", json.dumps(description)))))
    said = paragraph(manual, "checks the form of a description")
    assert ("`problems: none` does not say that a run will take it" in said and "one without `endpoints`" in said and "one with a variable that carries a key" in said) == (found == [[], []]), \
        f"what the check says of a description without endpoints and of one with a key-like variable: {found}; agents/README.md: {said}"
    try:                                                                    # ... and what a run says of each
        providers.choose(agents.load(os.path.join(d, "no-endpoints", "agent.json")), "vertex")
        refused = ""
    except SystemExit as ex:
        refused = str(ex)
    assert "cannot talk to the provider" in refused and "(`cannot talk to the provider`, before anything starts)" in said, refused
    env = keyed["endpoints"]["openai-chat"]["gateway_env"]
    assert container.keys_in(env) == ["OPENAI_API_KEY"] and not container.keys_in(dict(env, OPENAI_API_KEY=container.NO_KEY[0])), "which variable carries a key"
    with open(os.path.join(C.PACKAGE, "session.py")) as f:
        assert "cannot run under `--isolation container`: its session's environment would hold" in f.read(), "where a session in a container refuses such a variable"
    assert "when its first session starts" in said and "**No variable carries a credential.**" in manual
    # the list of `dfb agents`: a description that runs under container isolation only, whose program is the session image's and not on this machine
    listed = io.StringIO()
    with contextlib.redirect_stdout(listed):
        cli_run.cmd_agents(cli.parser().parse_args(["agents"]))
    state = {line.split()[0]: " ".join(line.split()[1:3]) for line in listed.getvalue().split("\n") if line.strip() and line[0] != " "}
    only = [n for n in agents.names() if agents.load(n).get("isolation") == "container"]
    assert sorted(only) == ["antigravity", "opencode"] and "(`antigravity`, `opencode`)" in said, only
    away = [n for n in only if not agents.there(agents.load(n))]
    if away:                                                                # (on a machine that has such a program itself, the list says `here`)
        assert ("stands there as `NOT INSTALLED` on a machine whose sessions can have it" in said) == all(state.get(n) == "NOT INSTALLED" for n in away), \
            f"`dfb agents` on descriptions that run under container isolation only, whose program is not on this machine: { {n: state.get(n) for n in away} }"
    # one agent
    one = flat(manual.split("3. **One agent.**", 1)[1].split("\n4. **Pictures.**", 1)[0])
    with open(os.path.join(C.PACKAGE, "sandbox", "gateway_api.py")) as f:
        assert ' !! model not served"' in f.read() and "(`!! model not served` in `network.log`)" in one, "how a gateway logs a call for a model it does not serve"
    with open(os.path.join(T.TESTS, "test_antigravity.py")) as f:
        held = "def test_container_known_limit_a_command_can_start_the_program_a_second_time(" in f.read()
    assert ("a command of the agent can start the agent program itself a second time" in one and "`tests/test_antigravity.py` holds it as a stated limit" in one) == held, one
    assert "the session's records do not count its calls or its tokens" in one and "it was not tried with the others" in one


# ------------------------------------------------------------------------------------------------ scoring
def test_which_atoms_of_a_file_are_the_model_is_what_the_rules_say():
    """docs/rules.md, "Scoring": the model is the first chain of the file among the atom lines whose residue numbers the
    target's numbering has (a run drops every other line before a chain is chosen), and what stands under another chain
    letter is not read; its residues are taken by their numbers in whatever order the file has them, under whatever
    names; a line that cannot be read is passed over; a file that is no structure scores zero on every measure, and a
    residue with too many atoms voids a model only in the model's own chain, under a number the target's numbering has
    and without an insertion code (so the row of VERSIONS.md on the scorer). (The page said only that residues
    correspond by number, and the scorer of that day paired a chain written backwards with nothing. Then it said `the
    first chain of the file` and no more: a first chain of numbers the target lacks is dropped whole, and the chain
    after it is the model.) The scorer is asked, and the scoring of a run (run.score), with a made-up chain that is its
    own reference; each sentence follows what they do."""
    T.needs_scorer()
    from dfbench import run as R
    from dfbench.scoring import pdbio, score
    d = T.scratch("documents_chain")
    lines = T.pdb(T.sequence(7, 60), None, None, T.REFERENCE_ATOMS).splitlines(True)
    number = lambda line: int(line[22:26])
    ref = write(d, "reference.pdb", "".join(lines) + "TER\nEND\n")
    rec = dict(numbering=list(range(1, 61)), units=[dict(unit="U", reference_path=ref, ranges=[[1, 60]])])      # the target of a run: its sequence, numbered as its reference
    scored = lambda name, atoms: score.evaluate(write(d, name + ".pdb", "".join(atoms) + "END\n"), ref)
    same = lambda s: (s["GDT_TS"], s["TM_score"], s["lDDT"], s["n_model_residues_in_unit"]) == (100.0, 1.0, 1.0, 60)
    assert same(scored("as it is", lines))
    said = paragraph(text("docs", "rules.md"), "The model is the first chain of the file")
    # two chain letters: the chain that stands first in the file is the model, whatever its letter, and the other is not read
    other = lambda line: line[:21] + "B" + line[22:]
    for name, atoms in (("the second half under another letter", [x if number(x) <= 30 else other(x) for x in lines]),
                        ("the first half under another letter, written last", [x for x in lines if number(x) > 30] + [other(x) for x in lines if number(x) <= 30])):
        s = scored(name, atoms)
        assert s["n_model_residues_in_unit"] == 30 and 40 <= s["GDT_TS"] <= 60 and s["lDDT"] < 0.7, f"{name}: half of the chain is the model ({s})"
    assert "What stands under another chain letter is not read" in said, said
    # ... the first chain among the lines whose numbers the target has. A run gives a model the target's numbering before it is scored and drops every line of
    # another number (run.renumber): ten residues written first under numbers the target lacks are no chain to the scorer, and the chain after them is the model;
    # the same ten under their own numbers are the first chain, and the chain after them is not read
    taken = {}
    for by, name in ((1000, "a first chain of numbers the target lacks"), (0, "a first chain of numbers the target has")):
        first = [x[:22] + "%4d" % (number(x) + by) + x[26:] for x in lines if number(x) <= 10]
        got = R.score(write(d, name + ".pdb", "".join(first + [other(x) for x in lines]) + "END\n"), rec, os.path.join(d, name + ".scored.pdb"))["U"]
        taken[by] = (got["n_model_residues_in_unit"], got["GDT_TS"] == 100.0)
    assert ("among the atom lines whose residue numbers the target's numbering has (a line with another number is dropped first)" in said) \
        == (taken == {1000: (60, True), 0: (10, False)}), \
        f"ten residues under another chain letter before the whole chain, numbered beyond the sequence and as the sequence: the model has {taken} residues; docs/rules.md: {said[:260]}"
    # the order of the residues, their names, a line that cannot be read: the page says of each what the scorer does
    for words, name, atoms in (("in whatever order the file has them", "backwards", [x for k in range(60, 0, -1) for x in lines if number(x) == k]),
                               ("the names the file gives them play no part in a score", "without names", [x[:17] + "   " + x[20:] for x in lines]),
                               ("a line of an atom that cannot be read is passed over", "a line cut short", lines + ["ATOM    999  CA  ALA A  61      1.0"])):
        try:
            unchanged = same(scored(name, atoms))
        except ValueError:
            unchanged = False
        assert (words in said) == unchanged, f"{name}: the score is {'the same' if unchanged else 'another'}; docs/rules.md {'says' if words in said else 'does not say'}: {words}"
    # no structure: fewer than four places of CA atoms, as the atoms have them or as the program reads them; too many atoms in one residue
    assert "A file that is no structure scores zero on every measure" in said and "fewer than four different places" in said
    one_place = scored("one place", [x[:30] + "%8.3f%8.3f%8.3f" % (1.0, 2.0, 3.0) + x[54:] for x in lines])
    assert one_place.get("degenerate") and (one_place["GDT_TS"], one_place["lDDT"]) == (0.0, 0.0), one_place
    if hasattr(score, "read_by_tmscore"):
        wide = scored("too wide", [x[:30] + "%8.3f" % 1e30 + x[38:] if " CA " in x else x for x in lines])
        assert wide.get("degenerate") and (wide["GDT_TS"], wide["lDDT"]) == (0.0, 0.0) and "a coordinate too wide for its columns is another number there" in said, wide
    most = getattr(pdbio, "MOST_ATOMS", None)
    if most is not None:
        more = lines + ["ATOM  %5d  X%-2d ALA A  60    %8.3f%8.3f%8.3f  1.00  0.00           C\n" % (k, k, 1.0 + k, 2.0, 3.0) for k in range(most)]
        got = R.score(write(d, "many.pdb", "".join(more) + "END\n"), rec, os.path.join(d, "many.scored.pdb"))["U"]
        assert (got["GDT_TS"], got["TM_score"]) == (0.0, 0.0) and "atoms in residue" in got["error"] and f"more than {most} atoms in one residue" in said, got
        # ... and such a residue under a second chain letter, which no score takes (it voided the model once)
        aside = lines + ["ATOM  %5d %-4s ALA B  60    %8.3f%8.3f%8.3f  1.00  0.00           C\n" % (k, "Y%03d" % k, 1.0 + k, 2.0, 3.0) for k in range(most + 1)]
        try:
            kept = same(scored("many in a second chain", aside))
        except ValueError:
            kept = False
        scorer_row = versions_cells("the scorer")[0]
        assert (f"more than {most} atoms in one residue of the model's chain" in said) == kept == (f"more than {most} atoms in one residue of its first chain" in scorer_row), \
            f"a residue of {most + 1} atoms under a second chain letter: the model is {'scored as without it' if kept else 'void'}; docs/rules.md: {said[-400:]}"
        coded = lines + ["ATOM  %5d %-4s ALA A  30A   %8.3f%8.3f%8.3f  1.00  0.00           C\n" % (k, "Y%03d" % k, 1.0 + k, 2.0, 3.0) for k in range(most + 1)]
        try:                                                              # (... or in the model's chain, under an insertion code, which no score takes either)
            kept = same(scored("many under an insertion code", coded))
        except ValueError:
            kept = False
        assert ("(a residue with an insertion code" in said and "which no score takes, is not read)" in said) == kept, \
            f"a residue of {most + 1} atoms under an insertion code: the model is {'scored as without it' if kept else 'void'}; docs/rules.md: {said[-400:]}"
        # ... or in the model's chain under a number the target's numbering does not have: a run drops such a residue before the scorer reads the file (the page
        # named the insertion code alone, and of a run that was half of it). A number beyond the sequence; and the last of the sequence where the references
        # do not number that residue
        kept = {}
        for name, at, numbering, residues in (("beyond the sequence", 65, rec["numbering"], 60), ("of the sequence, and not numbered in the references", 60, rec["numbering"][:59] + [None], 59)):
            crowded = [x for x in lines if number(x) != at] + ["ATOM  %5d %-4s ALA A %3d    %8.3f%8.3f%8.3f  1.00  0.00           C\n" % (k, "Y%03d" % k, at, 1.0 + k, 2.0, 3.0)
                                                             for k in range(most + 1)]
            got = R.score(write(d, f"many {name}.pdb", "".join(crowded) + "END\n"), dict(rec, numbering=numbering), os.path.join(d, f"many {name}.scored.pdb"))["U"]
            kept[name] = not got.get("error") and got["n_model_residues_in_unit"] == residues and got["TM_score"] > 0.95
        assert ("or with a number that the target's numbering does not have, which no score takes, is not read)" in said) == all(kept.values()), \
            f"a residue of {most + 1} atoms under a number the target's numbering does not have: the model is scored as without it: {kept}; docs/rules.md: {said[-400:]}"
    else:
        assert "atoms in one residue" not in said
    # the examiner's own failure is no score
    own = paragraph(text("docs", "rules.md"), "A failure of the examiner's own while it scores is none")
    if hasattr(R, "examiners_own"):
        assert all(R.examiners_own(x) for x in ("MemoryError()", "OSError(28, 'No space left on device')", "CalledProcessError(-9, ['TMscore'])"))
        assert not R.examiners_own("ValueError('more than 100 atoms in residue 60: this is no model of a protein')") and issubclass(R.NotScored, Exception)
        assert "the run is not finished" in own and "scored as it stands when the run is started again" in own, own


def test_whose_doing_a_scoring_program_out_of_its_time_is_follows_how_long_it_had_the_processor():
    """docs/rules.md, "Scoring": a failure of the examiner's own is no score, and the model is scored again, so many times
    in all. The scoring program out of its time is the examiner's own failure where it had the processor for less than
    half of its time (the machine was busy), and the model's own doing where it had it for half or more: then the zero
    stands. Where the machine does not say how long, the failure is the examiner's own until the N-th start of the run
    at which it happens. The scorer is given a program that does not return, with each account of its processor time,
    and what the run level makes of the scorer's own words is asked of the run level; each sentence follows it."""
    T.needs_scorer()
    from dfbench import run as R
    from dfbench.scoring import score
    own = paragraph(text("docs", "rules.md"), "A failure of the examiner's own while it scores is none")
    d = T.scratch("documents_late")
    lines = T.pdb(T.sequence(7, 60), None, None, T.REFERENCE_ATOMS)
    ref, model, out = write(d, "reference.pdb", lines + "TER\nEND\n"), write(d, "model.pdb", lines + "END\n"), os.path.join(d, "scored.pdb")
    rec = dict(numbering=list(range(1, 61)), units=[dict(unit="U", reference_path=ref, ranges=[[1, 60]])])
    real, waits, calls = score.run_tmscore, getattr(R, "SCORE_WAIT", None), []

    def late(worked, of=62, tries=None):
        """What the lines of a run get where the program does not return within `of` seconds and had the processor for
        `worked` of them (None: the machine does not say). -> (the scorer's words, the lines; or the failure that keeps them back)."""
        def no_return(*a, **kw):
            calls.append(worked)
            ex = subprocess.TimeoutExpired("TMscore", of)
            if worked is not None:
                ex.worked = worked
            raise ex
        score.run_tmscore = no_return
        try:
            said = R.score(model, rec, out)["U"].get("error", "")
            if not hasattr(R, "score_for_a_run"):
                return said, R.score(model, rec, out)
            try:
                return said, R.score_for_a_run(model, rec, out, **(dict(tries=tries) if tries else {}))
            except R.NotScored as ex:
                return said, ex
        finally:
            score.run_tmscore = real

    zero = lambda got: isinstance(got, dict) and (got["U"]["GDT_TS"], got["U"]["TM_score"], got["U"]["lDDT"]) == (0.0, 0.0, 1.0) and "did not return" in got["U"]["error"]
    try:
        if waits is not None:
            R.SCORE_WAIT = 0.0                                              # (how long it waits between two tries is not what is asked here)
        # how often a model is scored where the failure is the examiner's own
        del calls[:]
        said, got = late(4)
        tries = len(calls) - 1                                              # (one call was the look at the scorer's own words)
        assert "did not return within 62 s" in said, said
        assert (f"the model is scored again, {WORDS.get(tries)} times in all" in own) == (tries > 1 and not isinstance(got, dict)), \
            f"a program that had the processor for 4 of its 62 s: scored {tries} times, then {type(got).__name__}; docs/rules.md: {own[:400]}"
        # by how long it had the processor
        examiners = {worked: not isinstance(late(worked, tries=1)[1], dict) for worked in (4, 30, 31, 61)}
        by_half = examiners == {4: True, 30: True, 31: False, 61: False}
        assert ("for less than half of its time, the machine was busy, and that is the examiner's own failure too" in own) == by_half, (examiners, own)
        assert ("for half of it or more, the model gave it that work, and its zero stands" in own) == (by_half and zero(late(61, tries=1)[1]) and zero(late(31, tries=1)[1])), own
        # where the machine does not say how long: the examiner's own, until the N-th start of the run at which it happens
        said, never = late(None, tries=1)
        starts, settle = getattr(R, "NOT_SCORED_STARTS", None), getattr(R, "_out_of_time", None)
        assert "had the processor" not in said and "did not return" in said, said
        trace, held = os.path.join(d, "t000.trace"), 0
        os.makedirs(trace, exist_ok=True)
        if settle and not isinstance(never, dict):
            for start in range(1, 9):
                try:
                    got = settle(trace, never)
                    break
                except R.NotScored:
                    held = start
            assert held + 1 == starts and zero(got), f"the scorer's result stands at start {held + 1} at which the program did not return; NOT_SCORED_STARTS is {starts}"
            assert f"until the {ORDINALS[starts]} start of the run at which it happens: then the zero stands" in own, own
            # ... and never where the scorer says that the machine was busy: that failure is the examiner's own at every start
            busy = late(4, tries=1)[1]
            for start in range(starts + 2):
                try:
                    settle(trace, busy)
                    assert False, "a failure of the examiner's own became a score"
                except R.NotScored:
                    pass
        else:
            assert "start of the run at which it happens" not in own, own
    finally:
        if waits is not None:
            R.SCORE_WAIT = waits


# What the lDDT gives a file that is no structure: every heavy atom of the chain at a random point on one sphere. The atoms
# of each residue, so that the file holds the atoms the reference has.
SIDE_CHAINS = dict(ALA="CB", ARG="CB CG CD NE CZ NH1 NH2", ASN="CB CG OD1 ND2", ASP="CB CG OD1 OD2", CYS="CB SG", GLN="CB CG CD OE1 NE2", GLU="CB CG CD OE1 OE2", GLY="",
                   HIS="CB CG ND1 CD2 CE1 NE2", ILE="CB CG1 CG2 CD1", LEU="CB CG CD1 CD2", LYS="CB CG CD CE NZ", MET="CB CG SD CE", PHE="CB CG CD1 CD2 CE1 CE2 CZ",
                   PRO="CB CG CD", SER="CB OG", THR="CB OG1 CG2", TRP="CB CG CD1 CD2 NE1 CE2 CE3 CZ2 CZ3 CH2", TYR="CB CG CD1 CD2 CE1 CE2 CZ OH", VAL="CB CG1 CG2")
RESIDUES = dict(A="ALA", R="ARG", N="ASN", D="ASP", C="CYS", Q="GLN", E="GLU", G="GLY", H="HIS", I="ILE", L="LEU", K="LYS", M="MET", F="PHE", P="PRO", S="SER", T="THR",
                W="TRP", Y="TYR", V="VAL")


def no_structure(sequence, seed, radius):
    """A file with the atoms of a chain and nothing of a structure: each at a random point on one sphere, made from the sequence alone."""
    import math
    import random
    rng, lines = random.Random(seed), []
    for i, letter in enumerate(sequence, 1):
        name = RESIDUES.get(letter, "ALA")
        for atom in ["N", "CA", "C", "O"] + SIDE_CHAINS[name].split():
            while True:
                x, y, z = (rng.uniform(-1, 1) for _ in range(3))
                r = math.sqrt(x * x + y * y + z * z)
                if 1e-6 < r <= 1:
                    break
            lines.append("ATOM  %5d %-4s %3s A%4d    %8.3f%8.3f%8.3f  1.00  0.00           %s\n"
                         % (len(lines) % 100000 + 1, (" " + atom) if len(atom) < 4 else atom, name, i, radius * x / r, radius * y / r, radius * z / r, atom[0]))
    return "".join(lines) + "END\n"


def test_the_lddt_asks_for_no_structure_and_the_rules_say_how_much_that_gives():
    """docs/rules.md, "Scoring" (with the README's row on scoring): this lDDT compares distances and has no check of
    stereochemistry, so a file that is no structure scores on it; the page gives what such a file gets over the dataset
    of the published table beside its GDT_TS, and how many closed-book rows of that table have less lDDT. Measured
    here with the scorer on the references of that dataset (skipped where they are not on the machine); the count of
    rows is taken from the published per-unit scores."""
    from dfbench import run as R
    said, row = paragraph(text("docs", "rules.md"), "compares distances between atoms and nothing else"), next(x for x in text("README.md").split("\n") if x.startswith("| **Scoring**"))
    assert "no check of stereochemistry" in said and "read beside GDT_TS" in said and "never alone" in said, said
    assert "without a check of stereochemistry" in row and "`docs/rules.md`" in row, row
    listed = next(x for x in section(text("VERSIONS.md"), "Scoring").split("\n") if x.startswith("| lDDT"))
    assert "with no check of stereochemistry" in listed and "`dfbench/scoring/score.py`" in listed, f"VERSIONS.md, where the measure is listed: {listed}"
    assert "`dfb leaderboard --baselines`" in said and "not a value of this code" in said and "not the same measure" in said, "the lDDT of the reference predictors is their assessment's"
    if not T.scorer_missing():                                           # the measure as the page defines it is the one the scorer has
        import inspect
        from dfbench.scoring import score
        cut, steps = inspect.signature(score.lddt).parameters["radius"].default, [f"{x:g}" for x in score.THRESH]
        assert f"within {cut:g} Å of each other in the reference" in said and "to within " + ", ".join(steps[:-1]) + f" and {steps[-1]} Å" in said and "`dfbench/scoring/score.py`" in said, \
            f"the lDDT of the scorer: radius {cut:g} Å, thresholds {steps}; docs/rules.md: {said[:330]}"
    m = re.search(r"at a random point on one sphere of ([\d.]+) Å radius, the lDDT over the (\d+) units of CASP16 is ([\d.]+) beside a GDT_TS of ([\d.]+), "
                  r"more lDDT than (\d+) of the (\d+) closed-book rows of the published table have", said)
    assert m and "The points are drawn at random" in said and "`tests/test_documents.py`" in said, f"the sentence with the numbers, and whose numbers they are: {said}"
    radius, units, lddt, gdt, below, rows = float(m.group(1)), int(m.group(2)), float(m.group(3)), float(m.group(4)), int(m.group(5)), int(m.group(6))
    cells = [r["settings"]["closed-book"]["lddt"]["mean"] for r in board("casp16", evaluators=MAIN)["rows"]]
    assert (sum(x < lddt for x in cells), len(cells)) == (below, rows), f"closed-book rows of the published table with an lDDT below {lddt}: {sum(x < lddt for x in cells)} of {len(cells)}"
    T.needs_scorer()
    recs = datasets.load("casp16")
    if not all(os.path.isfile(os.path.join(C.DATASETS, "casp16", u["reference"])) for rec in recs for u in rec["units"]):
        T.skip("the reference structures of casp16 are not on this machine: what the file gets is not measured (datasets/casp16/README.md)")
    d, scores = T.scratch("documents_lddt"), []
    for k, rec in enumerate(recs):
        got = R.score(write(d, rec["target"] + ".pdb", no_structure(rec["sequence"], 1000 + k, radius)), rec, os.path.join(d, rec["target"] + ".scored.pdb"))
        scores += [(s["GDT_TS"], 100 * s["lDDT"]) for s in got.values()]
    assert len(scores) == units == board("casp16", evaluators=MAIN)["units"]
    assert (f"{statistics.mean(x[1] for x in scores):.1f}", f"{statistics.mean(x[0] for x in scores):.1f}") == (m.group(3), m.group(4)), \
        (f"the file that is no structure: lDDT {statistics.mean(x[1] for x in scores):.2f}, GDT_TS {statistics.mean(x[0] for x in scores):.2f} over {len(scores)} units; "
         f"docs/rules.md: {m.group(0)}")
    assert min(x[1] for x in scores) > 3 * max(1.0, statistics.mean(x[0] for x in scores)), "on every unit the lDDT of the file is several times its mean GDT_TS"


# ------------------------------------------------------------------------------------------------ sessions that are run again
GATEWAY_LOG = '12:00:00 gateway starts: {"gateway": "gateway_api.py", "log": 2, "models": ["model-a"], "fallback": []}'
ANSWERED = "12:{:02d}:00    5.0s POST /SECRET/v1/messages -> 200, 900 bytes{}"
FLAGGED = "API Error: The model's safeguards flagged this message."


def classed(name, words="", log=None, events=None, closing=True, printed=True, first=GATEWAY_LOG, record=None, **res):
    """How the rule classes a made-up session without a model: one that closed with these words as its error (a closing
    record of Claude Code's form; closing=False: none; record: this record in its place), beside this log of its gateway
    (None: no gateway; first: the log's first line, which names its form) and these events of its timeline.
    printed=False: a program that printed nothing at all. res: what its result says besides."""
    from dfbench import run as R
    d = os.path.join(T.scratch("documents_rule_" + name), "t000.trace")
    os.makedirs(d)
    record = record or {"type": "result", "subtype": "success", "is_error": bool(words), "num_turns": 9, "result": words}
    with open(os.path.join(d, "raw.jsonl"), "w") as f:
        if printed:
            f.write(json.dumps(dict(t=1.0, line=json.dumps(record if closing else {"type": "assistant"}))) + "\n")
    if log is not None:
        with open(os.path.join(d, "network.log"), "w") as f:
            f.write("\n".join([first] + log) + "\n")
    if events is not None:
        with open(os.path.join(d, "events.jsonl"), "w") as f:
            f.writelines(json.dumps(e) + "\n" for e in events)
    return R.ending(d, dict(dict(ok=not words and closing, final=words, turns=9, stop="ended"), **res), **({"model": res.pop("model")} if "model" in res else {}))[0]


def test_what_decides_each_case_of_the_rule_is_what_the_rules_say():
    """docs/rules.md, "Sessions that are run a second time": what each of the three cases rests on. Where a session's gateway
    recorded how its calls ended, the words the session closes with decide none of them by themselves: a broken
    connection, a refused call for another model and a safeguard's stop must stand in the gateway's log, with no answer
    after them; a filter's refusal is the gateway's record of the last answered call. Without such a record the words
    decide, and a session behind the proxy is never run again as stopped by a safeguard. A session that was ended from
    outside is run again; one with a model, one at its time limit and one that its memory limit ended are not. Each
    sentence against the rule itself, with made-up sessions."""
    rules = flat(section(text("docs", "rules.md"), "Sessions that are run a second time"))
    answered, connection = ANSWERED.format(3, ""), "API Error: Connection error."
    assert "the session's own words decide none of this by themselves" in rules and "in each case that no answer began after it" in rules
    # a safeguard's stop: the gateway's log must show that the provider ended an answer for that reason, and no answer after it
    assert "that the provider ended an answer for that reason (`finish refusal`" in rules
    stop = ANSWERED.format(5, ", finish refusal")
    assert classed("words", FLAGGED, [answered]) == "agent", "the words alone, beside a log that shows no stop"
    assert classed("stop", FLAGGED, [answered, stop]) == "safeguard", "the same words where the gateway saw the provider end the last answer"
    assert classed("after", FLAGGED, [stop, ANSWERED.format(9, "")]) == "agent", "... and an answer began after it"
    # a broken connection: the endpoint failed a call, and not the session's own crowd at its gateway's door
    assert "that the endpoint failed a call (no answer in all the tries the gateway made, or an answer that broke off)" in rules and "sent too many at a time" in rules
    failed = "12:05:00   40.0s POST /SECRET/v1/messages !! ConnectionResetError after 3 tries"
    assert classed("connection_words", connection, [answered]) == "agent", "the words of a broken connection, beside a log in which no call failed"
    assert classed("connection", connection, [answered, failed]) == "infrastructure", "the same words where the gateway saw the endpoint fail the last call"
    assert classed("connection_after", connection, [failed, ANSWERED.format(9, "")]) == "agent", "... and an answer began after it"
    assert classed("crowd", connection, [answered, "12:05:00    0.0s ? [refused: too many requests at a time]"]) == "agent", "the session's own requests kept its gateway busy"
    silent = classed("silent", connection, []) == "infrastructure"       # (a gateway that answered no call of a model in the whole session: the page follows the rule)
    assert ("or that no call of a model was answered in the whole session" in rules) == silent, f"a session whose gateway answered no call: {'run again' if silent else 'not run again'}"
    # ... a session whose gateway had ended before it did (`gateway_gone` in its result, which the examiner writes): the page names it among these exactly where
    # the rule takes it for a failed connection (the log of a gateway that is gone names no failed call: the examiner's record stands for that line)
    gone = classed("gateway_gone", connection, [answered], gateway_gone=True) == "infrastructure"
    assert ("or that the session's gateway had ended before the session did (`gateway_gone` in its result, the examiner's own record)" in rules) == gone, \
        f"a session that closed with the words of a broken connection after its gateway had ended: {'run again' if gone else 'not run again'}; docs/rules.md says otherwise"
    # ... and so does the row of docs/isolation.md on the tests of this rule (it said `only where its gateway saw the reason` when the rule had this case too)
    assert ("only where its gateway saw the reason, or the examiner recorded that the gateway itself had ended under the session" in flat(text("docs", "isolation.md"))) == gone, \
        f"docs/isolation.md, the row of tests/test_ending_marks.py, and a session whose gateway had ended under it, which is {'run again' if gone else 'not run again'}"
    # without such a record the words decide, as for the published sessions; behind the proxy a broken connection by its words, a safeguard's stop never
    assert "Without such a record the words decide" in rules and "never run again as stopped by a safeguard" in rules
    assert classed("none", FLAGGED) == "safeguard" and classed("none_connection", connection) == "infrastructure", "a session without a gateway's log is read by its words"
    assert classed("proxy", FLAGGED, api="proxy") == "agent" and classed("proxy_connection", connection, api="proxy") == "infrastructure"
    # a filter's refusal: the last answered call carries `blocked` (dfbench/session.py reads it from the gateway's log into the result), also at the time limit
    assert "The gateway's log decides it: the last answered call of the session carries `blocked`" in rules and "holds also for a session that was at its time limit then" in rules
    assert classed("filter", blocked="SAFETY") == "filter" and classed("filter_late", blocked="SAFETY", stop="time limit") == "filter"
    from dfbench import session as S                                      # (what the session core writes into the result, from the gateway's log in the trace)
    d, marks = T.scratch("documents_rule_blocked"), []
    refused = "12:06:00    0.0s POST /SECRET/v1/messages !! model not served"
    for log in ([ANSWERED.format(4, ", blocked SAFETY")], [ANSWERED.format(4, ", blocked SAFETY"), ANSWERED.format(5, "")], [ANSWERED.format(4, ", blocked SAFETY"), refused]):
        with open(os.path.join(d, "network.log"), "w") as f:
            f.write("\n".join([GATEWAY_LOG] + log) + "\n")
        marks.append(S._logged_calls(d).get("blocked"))
    assert marks == ["SAFETY", None, "SAFETY"], f"the result's `blocked` is the mark of the last answered call in the gateway's log (a call the gateway refused is none): {marks}"
    # the infrastructure besides: a program that never began; a session ended from outside, by the examiner's own record; any other program by its parser's last `end` event
    assert classed("never", closing=False, turns=0) == "infrastructure"
    assert "the session was ended from outside" in rules and "it asks Docker how the session's container ended" in rules
    assert classed("outside", closing=False, turns=4, ended_from_outside="the kernel ended a process of the container for memory") == "infrastructure"
    assert "nothing follows from the mark" in rules and classed("killed", closing=False, turns=4, stop="killed from outside") == "agent"
    assert "the closing record is the last `end` event its parser gives (`dfbench/streams.py`), read by the same words" in rules
    # a closing record of Claude Code's form, whatever program printed it (the form the manual states for `generic-json`): `is_error` with the words in `result`;
    # a failure that the record says by its `status` alone gives the rule no words, though the reader takes it for a failure with those last words
    from dfbench import streams
    by_form, by_status = ({"type": "result", "is_error": True, "result": connection, "usage": {"total_tokens": 5}},
                          {"type": "result", "status": "error", "text": connection, "usage": {"total_tokens": 5}})
    read = [streams.parser("generic-json")(json.dumps(x))[0] for x in (by_form, by_status)]
    assert [(e["kind"], e["ok"], e["final"]) for e in read] == [("end", False, connection)] * 2, read
    got = [classed(name, connection, [answered, failed], record=x, events=[e]) for name, x, e in zip(("by_form", "by_status"), (by_form, by_status), read)]
    assert ("read in the same way whatever program printed it: a record whose `type` is `result` and that says `\"is_error\": true`, with the words in `result`" in rules) \
        == (got[0] == "infrastructure"), f"a closing record of that form with the words of a broken connection, beside a log in which the last call failed: {got[0]}"
    assert ("a failure that such a record says by its `status` alone gives the rule no words" in rules) == (got[1] == "agent"), f"the same said by `status` and a text: {got[1]}"
    assert classed("parser", closing=False, events=[dict(kind="end", ok=False, final="fetch failed")]) == "infrastructure"
    went_on = [dict(kind="end", ok=False, final="fetch failed"), dict(kind="say", text="on")]
    assert classed("parser_went_on", closing=False, events=went_on) == "agent", "an `end` event after which the session went on is no closing record"
    from dfbench import run as R
    assert "for the Antigravity CLI, by the words it closed with" in rules and "network issue connecting" in R.CONNECTION
    words = rules.split("The words, in any writing of capitals:", 1)[1].split(";", 1)[0]
    assert sorted(w.lower() for w in re.findall(r"`([^`]+)`", words)) == sorted(R.CONNECTION), f"the words of a broken connection: {R.CONNECTION}; docs/rules.md: {words}"
    assert classed("other_words", "the connection to the model broke") == "agent", "a closing record with other words for a lost connection is the agent's own end"
    # a parser's own `end` event: the error the program closed with stands apart from the agent's last message; counts so far are no closing record
    assert "as `error` of its `end` event, apart from the agent's last message" in rules and "(`so_far`) is no closing record" in rules
    assert classed("error_apart", closing=False, events=[dict(kind="end", ok=False, final="I stop here.", error="fetch failed")]) == "infrastructure"
    assert classed("so_far", closing=False, events=[dict(kind="end", ok=False, final="fetch failed", so_far=True)]) == "agent"
    # the endpoint that leaves a call unanswered for as long as the gateway keeps asking; a program that gave up before its gateway did
    from dfbench.sandbox import gateway_vertex as V
    assert f"for the {V.RESEND_FOR // 60} minutes the gateway keeps sending it" in rules and "Its log names no failed call, and it is not run again" in rules
    # a call of the session's own that fails at its gateway: given up after every try failed, or answered as busy at every try
    gave_up = "12:05:00 1500.0s POST /SECRET/v1/messages !! closed without an answer after 14 tries"
    busy = "12:05:00   60.0s POST /SECRET/v1/messages !! busy (429) after 20 tries -> 429, 166 bytes (sent 21 times)"
    assert classed("gave_up", connection, [answered, gave_up]) == "infrastructure"
    assert ("the provider answers every try that it is busy" in rules) == (classed("busy", connection, [answered, busy]) == "infrastructure"), "a provider that is busy at every try"
    # ... or an answer that the endpoint breaks off (the gateways' own line for it: dfbench/sandbox/gateway_api.py)
    with open(os.path.join(C.PACKAGE, "sandbox", "gateway_api.py")) as f:
        assert 'f" !! {broken} after {n} bytes of the answer"' in f.read(), "how a gateway logs an answer that broke off"
    broke_off = "12:05:00   40.0s POST /SECRET/v1/messages !! the answer ended early after 3000 bytes of the answer"
    assert ("or the endpoint breaks an answer off" in rules) == (classed("broke_off", connection, [answered, broke_off]) == "infrastructure"), "an answer that the endpoint breaks off"
    # the gateway's own answer to a call it gave up on: the words of a broken connection where its log shows that call, and only there (the page called a
    # program that closed with it the agent's own end, after the rule had come to take it so)
    its_own = "API Error: 502: the model endpoint does not answer (given up after 3 tries in 0 minutes)"
    taken = [classed(name, its_own, log) for name, log in (("gateways_words", [answered, gave_up]), ("gateways_words_no_call", [answered]), ("gateways_words_no_log", None))]
    assert ("Where a gateway of this code recorded how the calls ended, its own answer to a call it gave up on (`the model endpoint does not answer`, with the status 502) "
            "counts as these words" in rules) == (taken == ["infrastructure", "agent", "agent"]) and "so is one that closes with the gateway's own answer" not in rules, \
        f"a program that closes with the gateway's 502, beside a log that shows the call given up on, one that does not, and no log: {taken}"
    # agents/README.md says the same in one sentence: beside every log the 502 is classed as the words are. (It said that the log must show the call the gateway
    # gave up on: with an answer after that call the rule says agent, and with no call in the log at all it says infrastructure.)
    manual = paragraph(text("agents", "README.md"), "What a program meets at its gateway")
    logs = {"given_up": [answered, gave_up], "answered": [answered], "answer_after": [answered, gave_up, ANSWERED.format(9, "")], "silent": [], "only_given_up": [gave_up]}
    alike = {k: (classed("gw502_" + k, its_own, log), classed("gw502_words_" + k, connection, log)) for k, log in logs.items()}      # (the 502, the words)
    assert ("The rule for sessions that are run again takes the gateway's 502, where the gateway's log says how calls ended, for the words of a broken connection, "
            "and that log decides it as it decides them" in manual) == (all(a == b for a, b in alike.values()) and taken[2] == "agent") \
        and "does not know the gateway's 502" not in manual, f"agents/README.md; the 502 and the words beside each log: {alike}; without a log: {taken[2]}"
    assert {k: a for k, (a, _) in alike.items()} == dict(given_up="infrastructure", answered="agent", answer_after="agent", silent="infrastructure", only_given_up="infrastructure"), alike
    # how long a gateway waits: it sends a call that fails again for so long; for an endpoint that says nothing, each as its own constant has it
    from dfbench.sandbox import gateway_api as G, gateway_chatgpt as X
    assert f"is sent again by the gateway, for up to {G.RESEND_FOR // 60} minutes" in manual and G.RESEND_FOR == V.RESEND_FOR == X.RESEND_FOR, manual
    assert (f"{G.HEAD_WAIT // 60} minutes for the beginning of its answer (the Codex gateway: {X.HEAD_WAIT // 60} minutes a try), and by the gateway to Vertex AI for as long as the session "
            "lasts" in manual) == (not hasattr(V, "HEAD_WAIT")), f"the waiting times of the three gateways: {G.HEAD_WAIT}, {X.HEAD_WAIT}, {getattr(V, 'HEAD_WAIT', None)}; {manual}"
    models = flat(text("docs", "models.md"))                              # (the page on models named the 25 minutes alone, as if no call were held longer)
    assert f"no more once {G.RESEND_FOR // 60} minutes have passed since the call came" in models and (
        f"An endpoint that takes a request and then says nothing is waited for longer: {G.HEAD_WAIT // 60} minutes for the beginning of its answer by `gateway_api.py`, "
        f"{X.HEAD_WAIT // 60} minutes a try by `gateway_chatgpt.py`, and for as long as the session lasts by `gateway_vertex.py`" in models) == (not hasattr(V, "HEAD_WAIT")), \
        f"docs/models.md, how long each gateway waits for the beginning of an answer: {G.HEAD_WAIT} s, {X.HEAD_WAIT} s, {getattr(V, 'HEAD_WAIT', 'no time')}"
    # a program that never began: no closing record, and its gateway answered no call of a model, whatever its record names; a tool call on record stands against it.
    # Each sentence follows the rule: the page said that such a session is run again also where its gateway answered its calls, which the rule of that day did.
    began = classed("no_turn", closing=False, turns=0, log=[answered, ANSWERED.format(4, "")]) == "agent"
    assert ("(no closing record, and no call answered by its gateway)" in rules
            and "a program whose gateway answered a call had begun, and its end without a closing record is the agent's own" in rules) == began, \
        "a session without a closing record and without a tool call whose gateway answered two calls is " + ("the agent's own end" if began else "run again as never begun")
    assert ("not an agent that ended its own program after its gateway had answered a call" in rules) == began and "is run again as never begun, also where its gateway answered" not in rules
    unanswered = classed("no_answer", closing=False, turns=0, log=[]) == "infrastructure"
    assert ("the gateway's log must show that no call of a model was answered in the whole session" in rules) == (began and unanswered), \
        f"no closing record and no tool call: the gateway answered no call: {'run again' if unanswered else 'not run again'}; it answered two: {'not run again' if began else 'run again'}"
    on_record = classed("turns", closing=False, turns=4, log=[answered]) == "agent" == classed("turns_no_answer", closing=False, turns=4, log=[])
    assert ("A tool call on record stands against it in every case" in rules) == on_record, "a session with tool calls on record and no closing record, whatever its gateway answered"
    from dfbench import streams                                            # (the turns of a session without a closing record are the tool calls its reader finds)
    plain, records = streams.parser("text"), streams.parser("generic-json")
    assert [e["kind"] for line in ("$ ls -l", "Running a command") for e in plain(line)] == ["say", "say"] and [e["kind"] for e in records('{"type": "message", "text": "x"}')] == ["say"]
    assert "a program whose output names no tool call (plain text, or records without one) has no turn on record whatever its session did" in rules
    # ... without a gateway (no model, or the proxy) it had begun if it printed anything (the made-up session's record holds one line), and never began if it printed nothing
    printed = [classed(name, closing=False, turns=0, api=api) for name, api in (("alone", "none"), ("behind_proxy", "proxy"))]
    nothing = [classed(name, closing=False, turns=0, api=api, printed=False) for name, api in (("alone_silent", "none"), ("behind_proxy_silent", "proxy"))]
    assert ("never began if it printed nothing at all" in rules) == (printed == ["agent", "agent"] and nothing == ["infrastructure", "infrastructure"]), \
        f"a program without a gateway and behind the proxy, no closing record and no tool call: one that printed a line {printed}, one that printed nothing {nothing}"
    assert ("Nor can the rule tell, behind the proxy, a program that never began from one that had printed nothing when a command of its session ended it: such a session is run again"
            in rules) == (nothing[1] == "infrastructure")
    # ... and with a gateway, a program that ended while its first answer was still passing: the gateway's line for such an answer is none of an answered call
    with open(os.path.join(C.PACKAGE, "sandbox", "gateway_api.py")) as f:
        assert '(the gateway stopped while the answer was passing)"' in f.read(), "how a gateway logs an answer that was passing when it was stopped"
    passing = "12:04:00    3.0s POST /SECRET/v1/messages -> 200 (the gateway stopped while the answer was passing)"
    first, later = (classed(name, closing=False, turns=0, log=log) for name, log in (("passing_first", [passing]), ("passing_later", [answered, passing])))
    assert ("So is one whose program ended, without a closing record or a tool call, while the first answer of its model was still passing: an answer that has not ended is no "
            "answered call in the log" in rules) == (first == "infrastructure" and later == "agent"), f"a program ended while an answer was passing: its first {first}, a later one {later}"
    # ... and the published sessions as they were: a log that does not say how answers ended (theirs), or none, is read by the record alone
    as_published = [classed("as_published", closing=False, turns=0), classed("as_published_log", closing=False, turns=0, log=[answered], first=ANSWERED.format(1, ""))]
    assert ("their sessions are classed as they were, as never begun where the record holds neither a closing record nor a tool call" in rules) == (as_published == ["infrastructure"] * 2), as_published
    assert "A program that the examiner could not start at all is another case, and no session" in rules, "the two are kept apart: never began (run once more) and never started (no session)"
    # VERSIONS.md, the row on the gateway's log, names the same as a difference from the published runs (their count: the test of the sessions without a closing record)
    mine, theirs = versions_cells("the gateway's log, which decides whether a session is run again")
    assert ("A program that left no closing record counts as never begun only if the gateway answered no call of a model (a program without a gateway: only if it printed nothing); "
            "that its record names no tool call is not enough" in mine) == (began and unanswered and printed == ["agent"] * 2 and nothing == ["infrastructure"] * 2), mine
    assert ("A program counted as never begun where its record held neither a closing record nor a tool call, whatever its gateway had answered" in theirs) == (as_published == ["infrastructure"] * 2)
    # nothing else: a session with a model, whatever it closed with; one at its time limit; one that its memory limit ended; an agent that ended its own program
    assert "not a session that has written a model, not one that ran out of time, not one that the limit on its memory ended" in rules
    assert classed("model", FLAGGED, [stop], model=True) == "model" and classed("time", stop="time limit", closing=False) == "agent" and classed("own", "I give up.") == "agent"
    assert classed("memory", closing=False, turns=4, stop="memory limit", ended_from_outside="the kernel ended a process of the container for memory") == "agent"
    from dfbench import container
    limits = paragraph(text("docs", "rules.md"), "Limits of a session")
    assert "`SESSION_MEMORY_GB`" in limits and "has ended by its own doing" in limits and hasattr(C, "SESSION_MEMORY_GB"), "the limit on memory is a setting of the machine"
    assert f"the processes and threads a session has at a time: {container.PIDS:,}" in limits, limits
    assert "who made a call" in rules, "what the rule cannot tell"


def test_a_run_that_is_started_again_goes_on_from_what_its_directory_holds():
    """docs/rules.md: a run that was stopped and is started again is no second attempt. A session that had ended by then is
    scored as it stands and never begun anew, and the rule may still give it its second attempt; a session that was
    under way begins anew, and what it left is put aside. (The page said that a session which had ended is `never run
    again`: its own words for the second attempt, which such a session gets like any other.) A made-up run is cut
    after its sessions: the lines of two targets are taken away (they had not been written), and of one of the two also
    the session's result (it had not ended). Then a run whose first session ended without a model on the words of a
    broken connection, the rule's first case, cut before the lines of that session were written, and started again
    with the rule. docs/results.md, "Second attempts", says the same of such a session."""
    T.needs_run()
    said = paragraph(text("docs", "rules.md"), "A run that was stopped and is started again")
    assert "begins anew with the full time" in said and "`tNNN*.attemptK`" in said and "no second attempt" in said and "never run again" not in said, said
    d = T.scratch("documents_again")
    ds, ag = T.dataset(d, n=3), T.agent(d, "model")
    T.run("cut", ag, d, ds, rerun="none")
    run_dir, first = T.run_dir(d, "cut"), T.units(d, "cut")
    where = {t: s for s, t in T.read_json(os.path.join(run_dir, "targets.json")).items()}
    ended, under_way = where["M1"], where["M2"]
    with open(os.path.join(run_dir, "units.jsonl"), "w") as f:
        f.writelines(json.dumps(u) + "\n" for u in first.values() if u["target"] == "M3")
    os.remove(os.path.join(run_dir, "summary.json"))
    os.remove(os.path.join(run_dir, "sessions", under_way + ".trace", "result.json"))
    began = os.stat(os.path.join(run_dir, "sessions", ended + ".trace", "raw.jsonl")).st_mtime_ns
    T.run("cut", ag, d, ds, rerun="none")
    again, there = T.units(d, "cut"), sorted(os.listdir(os.path.join(run_dir, "sessions")))
    assert sorted(again) == sorted(first) and all(again[u]["gdt_ts"] == first[u]["gdt_ts"] for u in first), "every unit is there again"
    assert not [n for n in there if n.startswith(ended + ".") and "attempt" in n] and os.stat(os.path.join(run_dir, "sessions", ended + ".trace", "raw.jsonl")).st_mtime_ns == began, \
        f"the session that had ended was scored as it stood: nothing of it was put aside, and no new session was made ({there})"
    assert {under_way + ".attempt1", under_way + ".trace.attempt1"} <= set(there), f"the session that was under way began anew, and what it left was put aside ({there})"
    assert not any(u.get("retry") for u in again.values()) and not os.path.exists(os.path.join(run_dir, "reruns.json")), "and none of it is a second attempt of the rule"
    # with the rule: the session of M1 had ended without a model, on the words of a broken connection, when the run was cut before its lines were written
    planned = T.agent(d, "plan", plan={"M1": "connection", "*": "model"})
    T.run("ruled", planned, d, ds, rerun="none")                           # (the run as its sessions first ended: the rule is not asked yet)
    run_dir, first = T.run_dir(d, "ruled"), T.units(d, "ruled")
    ended = {t: s for s, t in T.read_json(os.path.join(run_dir, "targets.json")).items()}["M1"]
    assert not first["M1-D1"]["model"] and first["M1-D1"]["ending"] == "infrastructure", first["M1-D1"]
    with open(os.path.join(run_dir, "units.jsonl"), "w") as f:
        f.writelines(json.dumps(u) + "\n" for u in first.values() if u["target"] != "M1")
    os.remove(os.path.join(run_dir, "summary.json"))
    began = os.stat(os.path.join(run_dir, "sessions", ended + ".trace", "raw.jsonl")).st_mtime_ns
    T.set_plan(planned, {"*": "model"})
    T.run("ruled", planned, d, ds)                                          # the same run, started again
    again, there = T.units(d, "ruled"), T.session_dirs(d, "ruled")
    before = T.units(d, "ruled", "units.before_retry_1.jsonl")              # the run as it stood before the second attempt: the session as it had ended
    stood = not before["M1-D1"]["model"] and before["M1-D1"]["gdt_ts"] == 0.0 and "retry" not in before["M1-D1"] \
        and os.stat(os.path.join(run_dir, "sessions", ended + ".trace.attempt1", "raw.jsonl")).st_mtime_ns == began
    second = again["M1-D1"].get("retry") == "infrastructure" and again["M1-D1"]["model"] and sorted(T.read_json(os.path.join(run_dir, "reruns.json"))) == ["M1"] \
        and {ended + ".attempt1", ended + ".trace.attempt1"} <= set(there) and not [n for n in there if n.endswith(".attempt2")]
    assert ("scored as it stands and never begun anew; the rule may still give it its second attempt" in said) == (stood and second), \
        f"a session that had ended without a model in a case of the rule: scored as it stood: {stood}; then given its second attempt: {second} ({again['M1-D1']}; {there}); docs/rules.md: {said}"
    page = paragraph(text("docs", "results.md"), "A run that is started again after an interruption")
    assert ("is scored as it stands and never begun anew; the rule may still give it its second attempt" in page) == (stood and second) and "never run again" not in page, page


def test_a_session_at_which_the_examiner_itself_failed_stands_as_the_rules_say():
    """docs/rules.md: a session at which the examiner itself failed after the agent program had started has had its
    attempt. It stands as ended, with the failure on record, is scored on what it left, and is neither begun anew at a
    later start of the run nor run a second time by the rule, whatever it printed last. Where the examiner failed before
    the session's record was begun, there was no session: the target has no lines, the run is not finished, and its
    next start begins that session. A made-up run of two sessions, one that leaves a model and one that ends without a
    model on the words of a broken connection (the rule's first case); the examiner is made to fail after each, and
    then before. (A program that could not be started at all: the next test.)"""
    T.needs_run()
    from dfbench import session
    said = paragraph(text("docs", "rules.md"), "A session at which the examiner itself failed after the agent program had started")
    d = T.scratch("documents_examiner")
    ds, ag = T.dataset(d, n=2), T.agent(d, "plan", plan={"M1": "model", "*": "connection"})
    real, started, before = session.run, [], set()

    def fails(a, model, prompt, workdir, *more, **kw):
        if os.path.basename(workdir) in before:                             # ... before the agent program has started
            raise RuntimeError("the examiner's own failure, made up, before the program")
        started.append(os.path.basename(workdir))
        real(a, model, prompt, workdir, *more, **kw)
        os.remove(os.path.join(workdir + ".trace", "result.json"))         # ... after the session has ended, before its result is written
        raise TypeError("the examiner's own failure, made up, after the program")

    def units_of(name):
        by = {}
        for r in T.read_jsonl(os.path.join(T.run_dir(d, name), "units.jsonl")):
            by.setdefault(r["target"], []).append(r)
        return by

    session.run = fails
    try:
        T.run("after", ag, d, ds)                                           # (with the rule: a session without a model on the words of a broken connection is its first case)
        run_dir, by = T.run_dir(d, "after"), units_of("after")
        where = {t: n for n, t in T.read_json(os.path.join(run_dir, "targets.json")).items()}
        with_model, without = by["M1"][0], by["M2"][0]
        results = {t: T.read_json(os.path.join(run_dir, "sessions", where[t] + ".trace", "result.json")) for t in ("M1", "M2")}
        on_record = all("TypeError: the examiner's own failure, made up, after the program" in r.get("examiner_error", "") and r["stop"] == "examiner error" for r in results.values()) \
            and all("the examiner failed at this session" in " ".join(r.get("after_session_errors", [])) for rows in by.values() for r in rows)
        scored = with_model["model"] and with_model["gdt_ts"] > 0 and not without["model"] and without["gdt_ts"] == 0.0
        not_by_the_rule = sorted(started) == sorted(where.values()) and not any(r.get("retry") for rows in by.values() for r in rows) \
            and not os.path.exists(os.path.join(run_dir, "reruns.json"))
        assert "connection" in " ".join(json.dumps(x) for x in T.read_jsonl(os.path.join(run_dir, "sessions", where["M2"] + ".trace", "raw.jsonl"))).lower(), \
            "the session without a model ended on the words of a broken connection"
        # the same run, cut before the lines of the session with a model were written, and started again
        with open(os.path.join(run_dir, "units.jsonl"), "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in by["M2"])
        os.remove(os.path.join(run_dir, "summary.json"))
        T.run("after", ag, d, ds)
        again = units_of("after")
        not_anew = sorted(started) == sorted(where.values()) and not [n for n in T.session_dirs(d, "after") if "attempt" in n] \
            and [r["gdt_ts"] for r in again["M1"]] == [r["gdt_ts"] for r in by["M1"]]
        stands = on_record and scored and not_by_the_rule and not_anew
        assert ("has had its attempt" in said
                and "with the failure on record (`examiner_error` in the `result.json` of its trace, where `stop` is `examiner error`; `after_session_errors` in its lines of the run)" in said
                and "scored on what it left" in said and "neither begun anew at a later start of the run nor run a second time by the rule, whatever it printed last" in said) == stands, \
            f"on record: {on_record}; scored on what it left: {scored}; not run again by the rule: {not_by_the_rule}; not begun anew: {not_anew} (sessions started: {started}); docs/rules.md: {said}"
        # the examiner fails before the program has started: no session, no lines, a run that is not finished; its next start begins the session
        del started[:]
        before.update(("t000", "t001"))
        try:
            T.run("before", ag, d, ds, rerun="none")
            message = ""
        except SystemExit as ex:
            message = str(ex)
        there = os.path.join(T.run_dir(d, "before"), "units.jsonl")
        nothing = not started and "not finished" in message and (not os.path.exists(there) or not T.read_jsonl(there)) and not os.path.exists(os.path.join(T.run_dir(d, "before"), "summary.json"))
        before.clear()
        session.run = real
        T.run("before", ag, d, ds, rerun="none")
        begun = sorted(units_of("before")) == ["M1", "M2"] and not [n for n in T.session_dirs(d, "before") if "attempt" in n]
        assert ("Where the examiner failed before the session's record was begun, there was no session: the target has no lines, the run is not finished, and its next start begins that session"
                in said) == (nothing and begun), f"nothing of a session and a run that is not finished: {nothing} ({message[:200]!r}); the next start begins it: {begun}; docs/rules.md: {said}"
    finally:
        session.run = real


def test_a_session_whose_agent_program_was_never_started_is_no_session_as_the_rules_say():
    """docs/rules.md, the last paragraph of "Sessions that are run a second time": where the agent program could not be
    started at all after the session's record was begun, there was no session. The result of that start says `not
    started` and what showed it; the target has no lines and no second attempt by the rule, the other targets go on,
    and the run ends as not finished, naming the target and the reason; `dfb run` ends with an exit code that is not 0;
    and the next start puts aside what was left and begins the session, as often as it takes. (The page said that such
    a start stands like a session, at zero for good, which the run level of that day made of it: its reviewer found
    it, and it was mended.) A made-up run of two sessions: the start of the first one's program is refused as a kernel
    refuses a process, at two starts of the run and not at the third. Then through the command, a run whose agent's
    program is not there, where the sandbox itself says that it starts nothing. Each sentence follows what the run does."""
    T.needs_run()
    said = paragraph(text("docs", "rules.md"), "A session whose agent program was never started is no session either")
    d = T.scratch("documents_not_started")
    ds, ag = T.dataset(d, n=2), T.agent(d, "plan", plan={"M1": "model", "*": "connection"})
    run_dir = T.run_dir(d, "refused")
    launch, refuse = subprocess.Popen, [True]

    def refused(args, *a, **kw):                                            # the command of the first target's session, as dfbench/session.py starts it
        if refuse[0] and os.path.basename(str(kw.get("cwd"))) == "t000" and any("supervise.py" in str(x) for x in (args if isinstance(args, (list, tuple)) else [args])):
            raise BlockingIOError(11, "Resource temporarily unavailable")
        return launch(args, *a, **kw)

    def start(name="refused"):                                              # (with the rule: the other session ends without a model on the words of a broken connection)
        try:
            T.run(name, ag, d, ds, n_concurrent=1)
            return ""
        except SystemExit as ex:
            return str(ex)

    lines = lambda: [(r["target"], r["model"], r.get("retry")) for r in T.read_jsonl(os.path.join(run_dir, "units.jsonl"))]      # noqa: E731
    results = lambda: [T.read_json(os.path.join(run_dir, "sessions", n, "result.json")) for n in T.session_dirs(d, "refused") if n.startswith("t000.trace")]      # noqa: E731
    subprocess.Popen = refused
    try:
        first = start()
        assert T.read_json(os.path.join(run_dir, "targets.json")) == {"t000": "M1", "t001": "M2"}
        (result,), after_first = results(), lines()
        on_record = result["stop"] == "not started" and "BlockingIOError" in result.get("not_started", "") and result["ok"] is False
        again = T.read_json(os.path.join(run_dir, "reruns.json"))
        no_session = (set(after_first) == {("M2", False, "infrastructure")} and sorted(again) == ["M2"] and not os.path.exists(os.path.join(run_dir, "summary.json"))
                      and first.startswith("refused: not finished: 1 of its targets have no lines yet") and "M1: " in first and "BlockingIOError" in first)
        second = start()                                                    # the machine is as it was: the same again, and nothing of the other target is done twice
        same = second == first and lines() == after_first and [r["stop"] for r in results()] == ["not started"] * 2 and "t000.trace.attempt1" in T.session_dirs(d, "refused")
        refuse[0] = False
        third = start()
    finally:
        subprocess.Popen = launch
    begun = third == "" and ("M1", True, None) in lines() and [r["stop"] for r in results()] == ["ended", "not started", "not started"] \
        and os.path.exists(os.path.join(run_dir, "summary.json"))
    assert ("the kernel refused the examiner a process" in said and "`stop` in the `result.json` of its trace is `not started`, and `not_started` says what showed it" in said) == on_record, \
        f"the result of a start that the kernel refused: {result}; docs/rules.md: {said}"
    from dfbench import session as core                                     # (a docker command that did not reach Docker; words that count only at once: the session core's own tests make both)
    with open(os.path.join(C.PACKAGE, "session.py")) as f:
        code = f.read()
    assert ("the docker command did not reach Docker" in said) == ("Docker did not answer when it was asked how the session's container ended: " in code), said
    assert ("they count if the session's command ended within a minute and its gateway saw no call" in said) == (core.SOON == 60 and "lambda: took <= SOON and _no_call(trace)" in code), said
    assert ("The target has no lines and no second attempt by the rule, the other targets go on, and the run ends as not finished: it names the target and the reason" in said) == no_session, \
        f"after the first start: lines {after_first}, second attempts booked for {sorted(again)}, the run said {first[:300]!r}; docs/rules.md: {said}"
    assert ("Its next start puts aside what the failed start left (`tNNN*.attemptK`) and begins the session, as often as it takes: nothing of it counts as zero" in said) == (same and begun), \
        f"a second start that is refused too leaves the same: {same}; the third begins the session, which leaves its model: {begun} ({third[:200]!r}; {lines()})"
    assert "where the start itself then fails" not in said and "at zero, though its program never ran" not in said
    assert "This is not the program that never began of the rule's first case" in said and "(no closing record, and no call answered by its gateway)" in flat(text("docs", "rules.md"))
    # docs/results.md: in the tables what the two failed starts left counts as begun again, apart from the second attempts of the rule
    shown = json.loads(T.dfb("show", run_dir, "-d", ds, "--json").stdout)
    counted = {t["target"]: (t["restarted"], t["again"]) for t in shown["targets"]}
    assert ("or what a start of the run left that could not start the agent program (`stop` = `not started`): counted apart (`restarted` in the JSON output"
            in flat(text("docs", "results.md"))) == (counted == {"M1": (2, []), "M2": (0, ["infrastructure"])}), counted
    # a program that was started and then ended unread, because the kernel refused the examiner the thread that reads what it prints: no session either
    import threading
    from dfbench import session as S

    class Refusing:                                                         # what dfbench/session.py knows as `threading`, the first start of a reader refused
        def __init__(self):
            self.refused = []

        def __getattr__(self, name):
            return getattr(threading, name)

        def Thread(self, *a, target=None, **kw):
            thread = threading.Thread(*a, target=target, **kw)
            if not self.refused and getattr(target, "__name__", "") == "pump":
                self.refused.append(target)

                def refuse():
                    raise RuntimeError("can't start new thread")
                thread.start = refuse
            return thread

    keep, refusing = S.threading, Refusing()
    S.threading = refusing
    try:
        unread = start("unread")
    finally:
        S.threading = keep
    left = T.read_json(os.path.join(T.run_dir(d, "unread"), "sessions", "t000.trace", "result.json"))
    there = os.path.join(T.run_dir(d, "unread"), "units.jsonl")
    no_session = len(refusing.refused) == 1 and left["stop"] == "not started" and "what reads the session's command" in left.get("not_started", "") \
        and unread.startswith("unread: not finished: 1 of its targets have no lines yet") and "M1" not in {r["target"] for r in T.read_jsonl(there)} \
        and start("unread") == "" and any(r["target"] == "M1" and r["model"] for r in T.read_jsonl(there))
    assert ("or was ended unread because the kernel refused the examiner the thread that reads it" in said) == no_session, \
        f"a start at which the thread that reads the program was refused: its result {left}; the run said {unread[:300]!r}"
    # through the command, with what the sandbox itself says: the program of the agent is not there when its session starts
    gone, runs = T.agent(d, "model", name="gone"), os.path.join(d, "runs")
    os.rename(os.path.join(gone, "program.py"), os.path.join(gone, "program.away"))
    r = T.dfb("run", "--name", "gone", "-a", gone, "-m", "none", "-d", ds, "--setting", "closed-book", "--evaluator", "none", "--minutes", "1", "--start-gap", "0", "--targets", "M1",
              "-o", runs, "--no-preflight")
    there = os.path.join(runs, "gone", "units.jsonl")
    by_the_sandbox = r.returncode not in (0, None) and "Traceback" not in r.stderr and "not finished" in r.stdout and "M1: the agent program was not started: " in r.stdout \
        and "program.py" in r.stdout and (not os.path.exists(there) or not T.read_jsonl(there))
    assert ("the sandbox could not open the program or a directory the session is given" in said and "`dfb run` ends with an exit code that is not 0" in said) == by_the_sandbox, \
        f"`dfb run` of an agent whose program is not there: exit code {r.returncode}; it said: {r.stdout[-600:]}{r.stderr[-300:]}"


def test_the_twelve_sessions_run_again_by_hand_stand_where_the_rules_say():
    """docs/rules.md: the twelve published sessions that were run again by a decision of that time were recorded before
    there was a record of such decisions, and stand under `infrastructure` in the published tables. Read from the
    board of the published per-unit scores."""
    hand, P = by_hand()
    said = paragraph(text("docs", "rules.md"), "For the published results this rule was applied in steps")
    assert f"The {WORDS[len(P.BY_HAND)]} of the published runs were recorded before there was such a record" in said and "they stand under `infrastructure`" in said, said[-300:]
    from dfbench.report import sessions as S
    assert "by hand" in S.REASONS and "infrastructure" in S.REASONS
    cells = [(r["name"], s, c) for r in board("casp16", evaluators=MAIN)["rows"] for s, c in r["settings"].items()]
    assert sum(c["sessions"]["again"]["by hand"] for _, _, c in cells) == 0, "no published session is counted as run again by hand"
    mine = [(name, s, c) for name, s, c in cells if any(run in hand for run in c["runs"])]
    counted = sum(c["sessions"]["again"]["infrastructure"] for _, _, c in mine)
    assert len({name for name, _, _ in mine}) == 1 and counted >= len(P.BY_HAND), \
        f"the rows of that model count {counted} sessions as run again for the infrastructure: the twelve are among them"
    assert "`docs/results.md`, section 4" in said and "they stand under `infrastructure`" in flat(section(text("docs", "results.md"), "4. The numbers"))


def test_a_worker_that_ended_with_a_run_that_is_not_finished_is_started_again_as_the_scaling_page_says():
    """docs/scaling.md, "Stopped and started again": a worker that is gone while its run is not finished is started again
    under the same name, so many times, and then the run has failed with the worker's last words. A worker also ends by
    itself with a run that is not finished, since a target whose session was never started or whose model the examiner
    could not score is left without lines (the tests above): the scheduler judges a part by its node's word alone, a
    summary there or a worker alive, so such a worker is one that is gone. Read from the scheduler's own rule."""
    from dfbench.fleet import nodes, scheduler
    row = next(line for line in text("docs", "scaling.md").split("\n") if line.startswith("| a worker is gone and its run is not finished"))
    assert f"After `restarts` ({nodes.FLEET['restarts']}) such starts the run has failed, with the worker's last words as the reason" in row, row
    rule = " ".join(scheduler.__doc__.split())
    judged = "summary.json there -> finished; its worker alive -> under way; neither -> the worker is gone, and it is started again under the same name" in rule
    with open(os.path.join(C.PACKAGE, "fleet", "scheduler.py")) as f:
        code = f.read()
    assert ("or a worker that ended by itself and left targets without lines, because the agent program of a session could not be started or a model could not be scored" in row) \
        == (judged and "before the run finished" in code and "its last words: {words}" in code), "how the scheduler judges a part whose worker is not alive (dfbench/fleet/scheduler.py)"
    assert "a session that was under way or was never started starts from nothing" in row


# ------------------------------------------------------------------------------------------------ the page on what a run leaves
def test_the_results_page_names_every_end_of_a_session_and_what_is_read_of_its_own_directory():
    """docs/results.md: the names a session's end can have (`stop`), in the result of a session and in the lines of its
    units, are the session core's and the run level's own, the two that a target's lines never hold among them; the
    fields that go with them are in the table of the result; the workspace is measured down to the depth the watch has;
    and of a session's own directory the tables read within the allowance their reader has. (The page named three ends
    and the last 64 MB of a chat record, when the code had seven ends and one allowance for all files of a session.)"""
    from dfbench import run as R
    from dfbench import session as S
    from dfbench.report import sessions as RS
    page = text("docs", "results.md")
    names = [x.strip() for x in " ".join(S.__doc__.split("`stop`: ", 1)[1].split("(with", 1)[0].split()).split("|")]
    with open(os.path.join(C.PACKAGE, "run.py")) as f:
        examiners = 'stop="examiner error"' in f.read()                     # (the one end the run level writes: an examiner that failed at a session which had begun)
    assert examiners and "not started" in names and len(names) == 7, names
    result = next(line for line in page.split("\n") if line.startswith("| `stop` | `time limit` if"))
    lines = next(line for line in page.split("\n") if line.startswith("| `stop` | session |"))
    for row in (result, lines):
        assert all(f"`{x}`" in row for x in names + ["examiner error"]), f"docs/results.md, `stop`: every end a session can have ({names + ['examiner error']}); the row: {row}"
    assert "Never `not started`: a target whose agent program was never started has no lines" in lines and R.never_started(dict(stop="not started"))
    assert '`"subtype": "time_limit"`' in result and S.ENDED == {"time_limit": "time limit", "loop_check": "loop check"}
    for field in ("not_started", "examiner_error", "gateway_gone", "ended_from_outside", "not_kept", "blocked_calls`, `blocked"):
        assert f"\n| `{field}` |" in page, f"docs/results.md, the fields of result.json: `{field}` has no row"
    with open(os.path.join(C.PACKAGE, "session.py")) as f:
        code = f.read()
    assert all(f'res["{field}"] = ' in code for field in ("not_started", "gateway_gone", "ended_from_outside", "not_kept")), "where the session core writes these fields"
    # what shows that a program was never started: the ways the session core has, each by the words it puts into `not_started`
    row = next(line for line in page.split("\n") if line.startswith("| `not_started` |"))
    shows = {"the examiner could not start the session's command, or what reads it": ('unstarted("the session\'s command", ex)', 'unstarted("what reads the session\'s command", unread)'),
             "Docker has no record that the session's container ran": ('"Docker has no record that the session\'s container ran, ',),
             "its command did not reach Docker at all": ("Docker did not answer when it was asked how the session's container ended: ",),
             "said that it starts nothing, at once and before the session's gateway saw a call": ('return f"the agent program was not started: ', "lambda: took <= SOON and _no_call(trace)")}
    for words, marks in shows.items():
        assert (words in row) == all(mark in code for mark in marks), f"docs/results.md, `not_started`: {words!r}; dfbench/session.py: {[mark in code for mark in marks]}"
    assert f"{WORDS[len(shows)].capitalize()} things show it" in S.__doc__, "the ways the session core tells a program that was never started (the top of dfbench/session.py)"
    assert f"what lies more than {S.DEEPEST} directories down is not counted" in page and '`"whole": false`' in page and '{"whole": False}' in code
    said, a = paragraph(page, "What lies in `tNNN.private` is read as"), RS.ALLOWANCE
    assert f"of a chat record the last {RS.ENDS[-1] >> 20} MB at most" in said, said
    assert f"at most {a['names']} names are opened (files and directories), {a['bytes'] >> 20} MB read and {a['parsed'] >> 20} MB of them parsed as records (`sessions.ALLOWANCE`)" in said, (a, said)
    assert a["bytes"] == sum(RS.ENDS) + RS.LOG and "or any number of files there changes nothing but what the tables say of that session itself" in said


def test_a_unit_whose_scoring_failed_holds_what_the_results_page_says():
    """docs/results.md, `error` in units.jsonl and "Units whose scoring failed": where the TM-score program fails on a model,
    GDT_TS and TM-score of the unit are 0 and its lDDT, which needs no program, is the scorer's; where the scorer cannot read
    the file, the lDDT is 0 too. (The page said that such a unit holds zeros, after the scorer had come to keep the lDDT.)
    A made-up model is scored as a run scores it (run.score), with a stand-in for the TM-score program that fails, and once
    with more atoms in one residue than the scorer reads; the line of a unit takes the lDDT from what that gives."""
    T.needs_scorer()
    from dfbench import run as R
    from dfbench.scoring import pdbio
    page = text("docs", "results.md")
    row = next(line for line in page.split("\n") if line.startswith("| `error` | unit |"))
    said = paragraph(page, "**Units whose scoring failed.**")
    d = T.scratch("documents_scoring_failed")
    rec = {x["target"]: x for x in datasets.load(T.dataset(d))}["M2"]
    model = write(d, "model.pdb", T.pdb(rec["sequence"]))
    with failing_scorer(d):
        failed = R.score(model, rec, os.path.join(d, "failed.scored.pdb"))
    kept = all(s.get("error") and (s["GDT_TS"], s["TM_score"], s["GDT_HA"]) == (0.0, 0.0, 0.0) and s["lDDT"] > 0.5 for s in failed.values())
    assert len(failed) == 2 and kept, f"the TM-score program failed: {failed}"
    crowded = write(d, "crowded.pdb", "".join("ATOM  %5d %-4s ALA A   1       0.000   0.000%8.3f  1.00  0.00           C\n" % (i, f"X{i}", i) for i in range(pdbio.MOST_ATOMS + 1))
                    + T.pdb(rec["sequence"]))
    unread = R.score(crowded, rec, os.path.join(d, "crowded.scored.pdb"))
    assert all(s.get("error") and "lDDT" not in s for s in unread.values()), f"a file the scorer cannot read: {unread}"      # (the line's lDDT is then 0: run.py)
    assert "the unit then has 0" not in row and "holds zeros" not in said, "docs/results.md says that such a unit holds zeros"
    assert "GDT_TS, GDT_HA and TM-score are then 0; the lDDT, which needs no program, is computed where the file could be read, and is 0 where it could not" in row, row
    assert "Its lDDT, which needs no program, is the scorer's where the TM-score program failed and the file could be read, and 0 where the file could not be read" in said, said


@contextlib.contextmanager
def failing_scorer(d):
    """The scorer's TM-score program, for as long as the block lasts: a stand-in that fails on every model (exit code 3)."""
    from dfbench.scoring import score as S
    fails = write(d, "TMscore", "#!/bin/sh\nexit 3\n")
    os.chmod(fails, 0o755)
    try:
        subprocess.run([fails], timeout=30)
    except OSError as ex:
        T.skip(f"no program can be started from the tests' directory ({ex}): DFB_TEST_DIR names another")
    was, S.TMSCORE_BIN = S.TMSCORE_BIN, fails
    try:
        yield
    finally:
        S.TMSCORE_BIN = was


def test_what_scoring_a_run_again_writes_and_prints_is_what_the_results_page_says():
    """docs/results.md, units_rescored.jsonl: `dfb rescore` gives each line the rescoring's own `error`, and where the
    TM-score program fails on a model the line has GDT_TS, TM-score and GDT_HA 0 beside its lDDT; the record it prints
    names the lines with an error and, apart and only where there are any, those of units the run had scored without
    one, and the command then ends with exit code 1. (The page named the scores alone, after the command had come to say
    why a unit has 0.) A run of one target is laid out by hand, and its kept model is scored again with a stand-in for
    the TM-score program that fails: once where the run had scored the unit, once where the run's own line has an error."""
    T.needs_scorer()
    import argparse
    from dfbench import run as R
    said = paragraph(text("docs", "results.md"), "Written by `dfb rescore RUN`")
    d = T.scratch("documents_rescore")
    ds = T.dataset(d)
    rec = {x["target"]: x for x in datasets.load(ds)}["M1"]
    run = os.path.join(d, "runs", "r1")
    os.makedirs(os.path.join(run, "sessions"))
    write(run, "run.json", json.dumps(dict(name="r1", dataset=ds)))
    write(run, "targets.json", json.dumps({"t000": "M1"}))
    write(run, "units.jsonl", json.dumps(dict(unit="M1-D1", target="M1", gdt_ts=50.0, tm=0.5, model=True, error=None)) + "\n")
    write(os.path.join(run, "sessions"), "t000.scored.pdb", T.pdb(rec["sequence"]) + "END\n")
    with failing_scorer(d):
        record = R.rescore(run)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                cli_run.cmd_rescore(argparse.Namespace(runs=[run], runs_dir=None))
            code = 0
        except SystemExit as ex:
            code = ex.code if isinstance(ex.code, int) else 1
    line, = T.read_jsonl(os.path.join(run, "units_rescored.jsonl"))
    assert line["error"] and (line["gdt_ts"], line["tm"], line["gdt_ha"]) == (0.0, 0.0, 0.0) and line["lddt"] > 50 and line["gdt_ts_recorded"] == 50.0, line
    assert record.get("units_with_error") == 1 and record.get("failed") == 1 and code == 1, (record, code)
    assert "`error` is the rescoring's own: where the TM-score program failed on a model, the line has GDT_TS, TM-score and GDT_HA 0 beside an lDDT that is a measure" in said \
        and all(f"`{k}`" in said for k in record) and "ends with exit code 1 where a run has `failed`" in said, (sorted(record), said)
    # ... and where the run itself had recorded an error on that unit: the record counts the line and has no `failed`, and the command ends well (the page
    # named `failed` with every line that has an error)
    write(run, "units.jsonl", json.dumps(dict(unit="M1-D1", target="M1", gdt_ts=0.0, tm=0.0, model=True, error="ValueError('made up')")) + "\n")
    with failing_scorer(d):
        again = R.rescore(run)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                cli_run.cmd_rescore(argparse.Namespace(runs=[run], runs_dir=None))
            code = 0
        except SystemExit as ex:
            code = ex.code if isinstance(ex.code, int) else 1
    assert ("where some of them are of units the run had scored without one, `failed`: how many" in said) == (again.get("units_with_error") == 1 and "failed" not in again and code == 0), \
        (again, code, said)


def test_a_run_has_its_summary_while_the_targets_of_its_last_start_are_scored_as_the_results_page_says():
    """docs/results.md, "summary.json": a run has the file while every target of its last start is scored. A start that
    finds one of its targets without lines removes it before a session begins, and it is written anew when every target
    of the start is scored; a start for some of a run's targets writes it with fewer `targets` than `targets_planned`.
    (The page said `A run has it while it is finished` of a code that kept the summary of a first look through a start
    for further targets, and for good where that start was cut.) A made-up run whose sessions are stood in for: a first
    look at one target, the whole run cut at its last target, a start for the targets that have their lines, the
    whole run again."""
    T.needs_scorer()
    import test_run as TR
    from dfbench import run as R
    said = flat(section(text("docs", "results.md"), "summary.json", "### "))
    d = T.scratch("documents_summary")
    ds, ag, every = T.dataset(d, n=3), T.agent(d, "model"), ["M1", "M2", "M3"]
    summary, there = os.path.join(T.run_dir(d, "r"), "summary.json"), []
    counts = lambda: tuple(T.read_json(summary)[k] for k in ("targets", "targets_planned")) if os.path.exists(summary) else None      # noqa: E731
    with TR.stand_ins(cut=["M3"]):
        T.run("r", ag, d, ds, only=["M1"])
        there.append(counts())
        fold = R.fold

        def watched(wd, rec, *args):                                        # when a session of the further targets begins
            there.append((rec["target"], counts()))
            return fold(wd, rec, *args)
        R.fold = watched
        TR.cut(lambda: T.run("r", ag, d, ds, only=every, n_concurrent=1))
        R.fold = fold
        there.append(counts())
        T.run("r", ag, d, ds, only=["M1", "M2"])
        there.append(counts())
        T.run("r", ag, d, ds, only=every)
        there.append(counts())
    gone = there[:4] == [(1, 1), ("M2", None), ("M3", None), None]
    assert ("A run has it while every target of its last start is scored: a start that finds one of its targets without lines removes it before a session begins, one that "
            "takes lines out of units.jsonl for second attempts removes it before the first of them begins, and it is written anew when every target of the start is scored"
            in said) == (gone and there[5] == (3, 3)), \
        f"the summary of a first look, at the sessions of a start for further targets, after that start was cut, and when the run is whole (targets, targets_planned): {there}"
    assert ("A start that names only some of the targets of a run writes it when those are scored, also where others have no lines yet: its `targets` is then smaller than "
            "its `targets_planned`" in said) == (there[4] == (2, 3)), f"after a start for the two targets that have their lines, in a run of three: {there[4]}"
    # ... and the list of a run's files at the top of the page says the same of it (it said `written when every target is scored`)
    assert ("summary.json run.json and a few totals, written when every target of a start is scored" in flat(text("docs", "results.md"))) == (there[4] == (2, 3)), \
        f"the list of a run's files, and a start for two of three targets: {there[4]}"
    # ... and who takes a run without it for one that is not finished: `dfb merge` (which asks the lines too) and the fleet (the number of units)
    from dfbench.fleet import scheduler
    with open(os.path.join(C.PACKAGE, "run.py")) as f:
        merge = f.read().split("\ndef merge(", 1)[1].split("\ndef ", 1)[0]
    assert "(a run without it counts as not finished: `dfb merge`, the fleet)" in said and "(`dfb merge` asks the lines too, the fleet the number of units)" in said
    assert 'if unscored or not os.path.exists(os.path.join(d, "summary.json")):' in merge
    assert scheduler.whole_there(dict(summary=True, units=4), dict(units=4)) and not scheduler.whole_there(dict(summary=False, units=4), dict(units=4)) \
        and not scheduler.whole_there(dict(summary=True, units=1), dict(units=4))


# ------------------------------------------------------------------------------------------------ what a result must state
STATED = {"agent": "the agent program", "model": "the model", "effort": "the effort", "dataset": "the dataset", "setting": "the setting", "evaluator": "the evaluator",
          "minutes": "the minutes of a session", "isolation": "the way its sessions were isolated", "attempts": "the number of runs", "provider": "the provider",
          "max_turns": "`--max-turns`", "fallback_model": "`--fallback-model`", "fallback_always": "`--fallback-always`", "rerun": "`--rerun`"}
NOT_STATED = {"shard": "a part of a run: its parts count as one run", "name": "a label", "again": "said in the section on second attempts", "why": "the same"}


def test_what_a_result_must_state_names_every_option_that_says_what_is_run():
    """`dfb run -c FILE` refuses beside the file every option that says what is run. Each of them is a thing a result must
    state, or one of the few that are none for a reason given here: docs/rules.md names them all, and says which of them
    the leaderboard neither groups by nor notes."""
    ap, job = cli.parser(), os.path.join(T.REPO, "configs", "quick.toml")
    what = []
    for action in cli_run_actions():
        if action.dest in ("help", "config"):
            continue
        value = [] if action.nargs == 0 else [str(action.choices[0])] if action.choices else ["2"] if action.type in (int, float) else ["x"]
        try:
            cli_run.specs(ap.parse_args(["run", "-c", job, max(action.option_strings, key=len), *value]))
        except SystemExit as ex:
            if "what is run" in str(ex):
                what.append(action.dest)
    assert set(what) == set(STATED) | set(NOT_STATED), f"the options that say what is run: {sorted(what)}; this test knows {sorted(set(STATED) | set(NOT_STATED))}"
    said = flat(section(text("docs", "rules.md"), "What a result must state"))
    for dest, words in STATED.items():
        assert words in said, f"docs/rules.md, What a result must state, does not name {words} (`dfb run {next(a for a in cli_run_actions() if a.dest == dest).option_strings[-1]}`)"
    # which of them make the test a row stands for: the fields the leaderboard puts runs together by
    from dfbench.report import runs as R
    assert set(R.Test._fields) == {"agent", "model", "effort", "dataset", "setting", "evaluators", "minutes", "checksum", "isolation"}, R.Test._fields
    c = published_row("claude-fable-5-1", first=True)["settings"]["open-book"]
    m = re.search(r"Claude Fable 5\.1, open-book, ([\d.]+) as its published runs first ended and ([\d.]+) as they stand", said)
    assert m and (m.group(1), m.group(2)) == (f"{c['first']['mean']:.1f}", f"{c['gdt_ts']['mean']:.1f}"), (m and m.groups(), c["first"]["mean"], c["gdt_ts"]["mean"])

    # the six that are stored and no part of the grouping: two runs that differ in the rule, in the turn limit and in the
    # fallback model stand in one cell. Whether the board says so is what the page must say of it, whichever it is: the
    # sentence follows the code. (It did not say so once, and the page said that.)
    T.needs_run()
    d = T.scratch("documents_one_cell")
    ds, ag = T.dataset(d), T.agent(d, "model")
    T.run("one", ag, d, ds, rerun="none", turns=5)
    T.run("two", ag, d, ds, rerun="paper", turns=1500, fallback=["some-other-model"])
    heads = [T.read_json(os.path.join(T.run_dir(d, n), "run.json")) for n in ("one", "two")]
    assert [(h["rerun"], h["turns"], h.get("fallback") or []) for h in heads] == [("none", 5, []), ("paper", 1500, ["some-other-model"])], "all three are stored with the run"
    made, unread = B.build([os.path.join(d, "runs")])
    cells = [c for b in made for r in b["rows"] for c in r["settings"].values()]
    assert not unread and len(cells) == 1 and sorted(cells[0]["runs"]) == ["one", "two"], "the two runs are one cell"
    board_says = render.text(made, unread)
    noted = [bool(re.search(words, board_says)) for words in (r"more than one rule for second attempts", r"more than one turn limit", r"differ in the fallback model")]
    assert all(noted) or not any(noted), f"the board notes some of the three and not the others: {noted}"
    if all(noted):
        assert "says so in a note under its table when the runs of one row differ in any of the six" in said and "It does not when" not in said, \
            f"the board says when the runs of a row differ in the rule for second attempts, the turn limit or the fallback model; docs/rules.md: {said}"
    else:
        assert "It does not when they differ in the last three" in said, "the board does not say when the runs of a row differ in the last three; docs/rules.md says it does"
    assert "averaged into one cell all the same" in said, "noted or not, such runs share a cell: the page says so"


def test_settings_share_a_row_and_never_a_cell():
    """A row of the leaderboard holds one cell per setting, and the task texts of two settings differ: runs of different
    settings, and runs with different texts, share a row. What they never share is a cell."""
    rows = board("casp16", evaluators=MAIN)["rows"]
    assert all(len(r["settings"]) == 2 and len({c["checksum"] for c in r["settings"].values()}) == 2 for r in rows), "every row of the main table: two settings, two task texts"
    rules, prompts = flat(text("docs", "rules.md")), flat(text("prompts", "README.md"))
    assert "never share a row" not in rules and "never share a cell of a table" in rules, "docs/rules.md, Settings"
    assert "into one row" not in prompts and "never puts runs with different task texts into one cell" in prompts, "prompts/README.md"


# ------------------------------------------------------------------------------------------------ job files
def test_every_key_of_a_job_file_and_every_field_of_a_name_is_in_the_manual():
    manual = text("configs", "README.md")
    keys = (set(jobs.FIELDS) - {"attempt", "evaluators"}) | {"evaluator", "attempts"}     # (attempt: the number of a repetition, set for each; evaluators: `evaluator`)
    missing = sorted(k for k in keys if f"`{k}`" not in manual and not re.search(rf"^{k} = ", manual, re.M))
    assert not missing, f"configs/README.md does not name the keys {missing} of a [[runs]] table"
    lists = set(re.findall(r"`(\w+)`", flat(manual).split("may be a list", 1)[0].rsplit("any of", 1)[1]))
    assert lists >= set(jobs.LISTS), f"the keys that may be a list: {sorted(jobs.LISTS)}; configs/README.md names {sorted(lists)}"
    try:
        jobs.expand(dict(agent="baseline-extended", model="none", name="{no_such_field}"))
        raise AssertionError("a name with an unknown field was taken")
    except SystemExit as ex:
        fields = re.findall(r"\{(\w+)\}", str(ex).split("it may use", 1)[1])
    assert len(fields) > 5 and not [f for f in fields if "`{" + f + "}`" not in manual], f"configs/README.md does not name the fields {[f for f in fields if '`{' + f + '}`' not in manual]} of a name"
    specs = jobs.from_file(write(T.scratch("documents_jobs"), "all.toml",
                                 '[[runs]]\nagent = "baseline-extended"\nmodel = "none"\nsetting = "closed-book"\nevaluator = "none"\nminutes = 1\nprune_mb = 50\nsplit = true\n'
                                 'isolation = ["sandbox", "container"]\neffort = ["low", "max"]\nname = "x_{effort}_{isolation}_{k}"\n'))
    assert [s["name"] for s in specs] == ["x_low_sandbox_1", "x_low_container_1", "x_max_sandbox_1", "x_max_container_1"] and all(s["prune_mb"] == 50 and s["split"] for s in specs)


def test_a_job_file_that_runs_sessions_again_is_for_the_machine_that_holds_the_run():
    """configs/README.md: `again` with `why` in a job file is done by `./dfb run -c FILE` on the machine that holds the run,
    and `dfb fleet` refuses a file with the key. The manual also says that each key is the option of its name: the
    command line a dry run prints for such a run carries both (left out, that line started something else)."""
    from dfbench.fleet import cli as F
    manual = flat(text("configs", "README.md"))
    assert "`again` with `why`" in manual and "`./dfb run -c FILE` does it on the machine that holds the run" in manual and "`dfb fleet` refuses a file with the key" in manual
    job = write(T.scratch("documents_again_key"), "again.toml", '[[runs]]\nagent = "baseline-extended"\nmodel = "none"\nsetting = "closed-book"\nevaluator = "none"\nminutes = 1\n'
                                                                'name = "cont"\nagain = ["T1231"]\nwhy = "decided by hand"\n')
    line = jobs.command(jobs.from_file(job)[0])
    a, why = parsed(line[1:])
    assert a is not None and (a.again, a.why) == ("T1231", "decided by hand"), f"the command line of such a run: {' '.join(line)} ({why})"
    try:
        F.specs_of(cli.parser().parse_args(["fleet", "run", "-c", job, "--nodes", os.path.join(os.path.dirname(job), "nodes.toml")]))
        raise AssertionError("`dfb fleet run` took a job file with the key `again`")
    except SystemExit as ex:
        assert "`again` is not for the fleet" in str(ex), ex


def test_a_job_file_with_runs_of_both_isolations_is_not_for_the_image():
    """configs/README.md: `isolation` may be a list, and one file may hold runs of both ways; given to the benchmark in its
    image, such a file is refused with the reason (the machine's Docker socket would be in the container in which the
    sessions of its sandbox runs run), where a file whose runs are isolated one way is taken. (The command line of the
    container is made here and nothing is started; the commands are runs, not dry runs, of which the page says nothing.)"""
    said = paragraph(text("configs", "README.md"), "One file may hold runs of both isolations")
    assert "`./dfb --docker run -c FILE`" in said and "Docker socket" in said and "Two files and two commands" in said and "without `--docker`" in said, said
    d = T.scratch("documents_both_ways")
    table = '[[runs]]\nagent = "baseline-extended"\nmodel = "none"\nsetting = "closed-book"\nevaluator = "none"\nminutes = 1\nisolation = %s\n'
    assert sorted(s["isolation"] for s in jobs.from_file(write(d, "both.toml", table % '["sandbox", "container"]'))) == ["container", "sandbox"], "the file itself is a job file"
    try:
        D.command(["run", "-c", os.path.join(d, "both.toml")], runs_dir=os.path.join(d, "runs"))
        raise AssertionError("`dfb --docker` took a job file with runs of both isolations")
    except SystemExit as ex:
        assert "isolated in more than one way" in str(ex) and "without --docker" in str(ex), ex
    for way, socket in (('"sandbox"', False), ('"container"', True)):
        line = D.command(["run", "-c", write(d, "one.toml", table % way)], runs_dir=os.path.join(d, "runs"))
        assert any(x.endswith(":/var/run/docker.sock") for x in line) == socket, f"a file whose runs are all isolated as {way}: {'with' if socket else 'without'} the socket"


def test_what_the_image_has_for_the_dry_run_of_a_job_file_is_what_the_manual_says():
    """configs/README.md: a dry run is planned like a run, so the libraries of its runs' evaluators must be there. Given
    with `--docker` it has the library of `physics` (`geometry` needs none); of PyRosetta the image holds only the place,
    and the library must be on this machine (`PYROSETTA_SITE`), from where `--docker` mounts it. (The manual said that
    such a dry run `has the libraries`: the job file of the published evaluator ablation, whose runs have the `rosetta`
    evaluator, stopped in the image on a machine without PyRosetta, and was sent to the image by the refusal.) Read from
    the definition of the image and the record of its places; the command line of the container is made here for a
    machine with a PyRosetta and for one without, and nothing is started."""
    said = paragraph(text("configs", "README.md"), "A job file describes many runs")
    places = T.read_json(os.path.join(T.REPO, "docker", "machine.docker.json"))
    with open(os.path.join(T.REPO, "docker", "Dockerfile")) as f:
        definition = f.read()
    installed = lambda place: bool(re.search(rf"^RUN [^\n]*\bpip install [^\n]*--target {re.escape(place)}(?=[\s/])", definition, re.M))      # noqa: E731
    in_the_image = installed(places["OPENMM_SITE"]) and not installed(places["PYROSETTA_SITE"]) and not re.search(r"pip install[^\n]*rosetta", definition, re.I) \
        and bool(re.search(rf"^RUN mkdir -p [^\n]*{re.escape(places['PYROSETTA_SITE'])}(?=\s)", definition, re.M))
    assert C.EVALUATORS["geometry"]["rx"] == [] and places["PYROSETTA_SITE"] == D.PYROSETTA, "geometry needs no library; where the image has the place of PyRosetta"
    job = os.path.join(T.REPO, "configs", "paper_casp16_ablation.toml")
    assert any("rosetta" in s["evaluators"] for s in jobs.from_file(job)), "the job file of the published ablation has runs with the rosetta evaluator"
    d = T.scratch("documents_image_libraries")
    here, was, given = os.path.join(d, "site"), C._ROSETTA, {}
    for name in ("pyrosetta", "rosetta"):
        os.makedirs(os.path.join(here, name))
    try:
        for machine in (os.path.join(d, "nowhere"), here):                 # a machine without PyRosetta, and one whose setting names it
            C._ROSETTA = machine
            line = D.command(["run", "-c", job, "--dry-run"], runs_dir=os.path.join(d, "runs"))
            given[machine] = sorted(dst for dst, _ in mounted(line).values() if dst.startswith(D.PYROSETTA))
    finally:
        C._ROSETTA = was
    from_here = given == {os.path.join(d, "nowhere"): [], here: [D.PYROSETTA + "/pyrosetta", D.PYROSETTA + "/rosetta"]}
    assert ("has the library of `physics` (`geometry` needs none)" in said and "For `rosetta` the image holds only the place" in said
            and "must be on this machine (`PYROSETTA_SITE`), and `--docker` mounts it (`docker/README.md`)" in said and "has the libraries;" not in said) == (in_the_image and from_here), \
        f"the image installs OpenMM and only makes the place of PyRosetta: {in_the_image}; mounted for a dry run of the ablation's job file: {given}; configs/README.md: {said}"


def test_what_prune_mb_removes_is_what_the_manual_of_the_job_files_says():
    """configs/README.md, `prune_mb`: after a session is scored, the files of its workspace and of its private directory
    above so many megabytes are removed, and the model stays. (The manual named the workspace alone, as the code did.)
    Gemini CLI's own record of a session's chat lies in the private directory and stays, whatever its size: the tables
    read it there to tell a session that ended on an empty answer. (It was removed with the rest, and the manual said so.)
    A made-up session's directories are pruned; where the tables read the record is taken from their reader's own
    words (dfbench/report/sessions.py), not from a table made before and after. The row of `pruned.json` in
    docs/results.md says from where files were removed, and how the list names a file of the private directory (it
    named the workspace alone after the code had come to prune both)."""
    from dfbench import run as R
    manual = flat(text("configs", "README.md"))
    d = T.scratch("documents_prune")
    work, private, trace = (os.path.join(d, n) for n in ("t000", "t000.private", "t000.trace"))
    for x in (work, os.path.join(private, "tmp"), trace):
        os.makedirs(x)
    large = [write(work, "search.db", "x" * 3000), write(os.path.join(private, "tmp"), "scratch.bin", "x" * 3000)]
    kept = [write(work, "model.pdb", "x" * 3000), write(work, "notes.md", "x")]
    R.prune(work, trace, 0.002, private=private)
    there = [os.path.exists(p) for p in large]
    assert all(os.path.exists(p) for p in kept) and not there[0], "the large file of the workspace is gone; the model and what is small stay"
    assert ("of its workspace and of its private directory above this many megabytes are removed" in manual) == (not there[1]) and "the model stays" in manual, \
        f"the large file of the private directory is {'still there' if there[1] else 'gone'}; configs/README.md says the opposite"
    listed = sorted(x["file"] for x in T.read_json(os.path.join(trace, "pruned.json"))["removed"])
    row = next(line for line in text("docs", "results.md").split("\n") if line.startswith("| `pruned.json` |"))
    assert ("from the workspace or from the private directory: which (a file of the private directory by its path from the workspace, `../tNNN.private/...`)" in row) \
        == (listed == ["../t000.private/tmp/scratch.bin", "search.db"]), f"pruned.json lists {listed}; docs/results.md: {row}"
    # the chat record of a Gemini session: where the tables read it, and what pruning does with it
    from dfbench.report import sessions as RS
    chats = os.path.join(private, "home", ".gemini", "tmp", "made-up", "chats")
    os.makedirs(chats)
    record = write(chats, "session-1.jsonl", json.dumps(dict(type="user", content=[dict(text="x" * 3000)])) + "\n" + json.dumps(dict(type="gemini", content="")) + "\n")
    with open(os.path.join(C.PACKAGE, "report", "sessions.py")) as f:
        reads = "home/.gemini/tmp/*/chats/session-*.jsonl" in f.read()
    assert reads and callable(getattr(RS, "facts", None)), "where the tables read the chat record of a Gemini session (dfbench/report/sessions.py)"
    R.prune(work, trace, 0.002, private=private)
    removed = not os.path.exists(record)
    assert ("and so does Gemini CLI's own record of a session's chat, whatever its size" in manual) == (not removed) and ("is removed with the rest" in manual) == removed, \
        f"the chat record of the made-up session is {'gone' if removed else 'still there'} after pruning; configs/README.md: {manual[manual.find('`prune_mb`'):][:600]}"
    assert ("Gemini CLI's own record of a session's chat, which the tables read, is never removed" in row) == (not removed), f"docs/results.md: {row}"


def write(d, name, content):
    p = os.path.join(d, name)
    with open(p, "w") as f:
        f.write(content)
    return p


def test_the_first_look_is_the_share_of_a_whole_run_that_its_manual_says():
    specs = jobs.from_file(os.path.join(T.REPO, "configs", "quick.toml"))
    sessions = sum(len(datasets.subset(s["dataset"], s["subset"])) for s in specs)
    whole = sum(len(datasets.load(s["dataset"])) for s in specs)
    row = next(line for line in text("configs", "README.md").split("\n") if line.startswith("| `quick.toml`"))
    assert f"{sessions} sessions, against the {whole} of one whole run of each setting" in row, f"quick.toml: {sessions} sessions of {whole}; configs/README.md: {row}"
    model = specs[0]["model"]
    cost = lambda **kw: sum(c["sessions"]["cost_usd"] for c in next(r for r in board("casp16", evaluators=MAIN, **kw)["rows"] if r["model"] == model)["settings"].values())
    share = cost(subset=specs[0]["subset"]) / cost()
    assert {s["setting"] for s in specs} == {"open-book", "closed-book"} and "about two fifths of their cost" in row and 0.35 < share < 0.45 and 0.35 < sessions / whole < 0.45, \
        f"{sessions / whole:.2f} of the sessions, {share:.2f} of the recorded cost: {row}"
    assert "a fifth of the cost" not in row


def test_the_job_files_of_the_published_experiments_stand_for_the_runs_that_are_published():
    """README.md, "Reproducing the published results", and configs/README.md: the three `paper_*` files are the published
    experiments. What they stand for is held against the published runs (results/published), test by test: as many runs
    of each agent, model, effort, setting, list of evaluators and session time as are published, and none besides. (The
    file of the evaluator ablation made three open-book runs with the Rosetta evaluator of each of its four models, where
    two of each are published.) The rows of configs/README.md give the numbers of the files."""
    reproduce, made = section(text("README.md"), "Reproducing the published results"), {}
    test = lambda dataset, agent, model, effort, setting, evaluators, minutes: (dataset, agent, model, effort, setting, ",".join(evaluators) or "none", float(minutes))      # noqa: E731
    for name in ("paper_casp16.toml", "paper_casp16_ablation.toml", "paper_casp12.toml"):
        assert f"`./dfb run -c configs/{name}`" in reproduce, f"README.md gives configs/{name} as the way to make published runs again"
        made[name] = collections.Counter(test(s["dataset"], s["agent"], s["model"], agents.effort(agents.load(s["agent"]), s["effort"]), s["setting"], s["evaluators"], s["minutes"])
                                         for s in jobs.from_file(os.path.join(T.REPO, "configs", name)))
    files, published = sum(made.values(), collections.Counter()), collections.Counter()
    for b in boards():
        for r in b["rows"]:
            for setting, c in r["settings"].items():
                published[test(b["dataset"], r["agent"], r["model"], r["effort"], setting, r["evaluators"], r["minutes"])] += c["n"]
    differ = {k: (files[k], published[k]) for k in set(files) | set(published) if files[k] != published[k]}
    assert not differ and sum(published.values()) > 100, \
        f"runs of one test (dataset, agent, model, effort, setting, evaluators, minutes) that the job files stand for, and that are published: {differ}"
    # the rows of the manual: what each file stands for, in its own numbers
    row = lambda name: next(line for line in text("configs", "README.md").split("\n") if line.startswith(f"| `{name}`"))      # noqa: E731
    main = made["paper_casp16.toml"]
    assert {k[4] for k in main} == {"open-book", "closed-book"} and len(set(main.values())) == 1, main
    assert f"{len({k[2] for k in main})} models in {len({k[1] for k in main})} agent programs, open-book and closed-book, {next(iter(main.values()))} runs each" in row("paper_casp16.toml"), \
        row("paper_casp16.toml")
    ablation = made["paper_casp16_ablation.toml"]
    count = lambda evaluator, setting: sorted({n for k, n in ablation.items() if (k[5], k[4]) == (evaluator, setting)})      # noqa: E731
    models = lambda evaluator: len({k[2] for k in ablation if k[5] == evaluator})      # noqa: E731
    assert (count("rosetta", "closed-book"), count("rosetta", "open-book"), count("none", "open-book"), count("none", "closed-book")) == ([3], [2], [3], []), ablation
    assert f"({models('rosetta')} models, 3 closed-book and 2 open-book runs each)" in row("paper_casp16_ablation.toml") \
        and f"({models('none')} models, open-book, 3 runs each)" in row("paper_casp16_ablation.toml"), row("paper_casp16_ablation.toml")


# ------------------------------------------------------------------------------------------------ a dataset of one's own
def test_a_dataset_given_by_its_path_is_told_where_the_lines_of_a_setting_belong():
    """datasets/README.md, "Adding a dataset": a dataset can be used by its path before it has a name here, and its
    `resources_open-book.md` holds the lines of the task text about its data. Where a dataset given by path has no such
    file, the refusal names the file at the place where it was looked for. (It named `datasets/` and then the whole
    path: a place that is nowhere.)"""
    from dfbench import tasktext
    page = flat(section(text("datasets", "README.md"), "Adding a dataset"))
    assert "A dataset can be used by path before it has a name here" in page \
        and "`resources_open-book.md` and `resources_sequence-only.md` hold the lines of the task text about that data" in page, page[:400]
    path = T.dataset(T.scratch("documents_dataset_path"), n=2)
    try:
        tasktext.task_text(path, "open-book", [])
        raise AssertionError("a dataset that has no lines for a setting was given a task text for it")
    except SystemExit as ex:
        refusal = str(ex)
    named = re.search(r"\(([^()]*)\)$", refusal)
    assert named and named.group(1) == os.path.join(path, "resources_open-book.md"), f"the file the refusal names: {refusal}"


# ------------------------------------------------------------------------------------------------ what is private
def test_the_check_for_what_is_private_passes_over_an_example_address_and_nothing_beside_it():
    """scripts/check_private.py, which the release check of CONTRIBUTING.md runs, passes over the made-up examples of the
    documents and tests, addresses of an example domain among them. Addresses that stand right behind each other are one
    match of its search, and such a match is passed over only if every address of it is an example. (A real address
    went through unseen with an example address right behind it.) An example's domain ends where its name ends: an
    address at a domain that only begins like an example's is reported, and so is an example with a real address
    behind a point (the search takes the local part of the real one for the end of the example's domain, so the match
    holds one `@`, the example's: read without the end, it was passed over). The address of no person that the check
    knows beside the examples is known whole: known by its beginning (`noreply@`), it was passed over at
    any domain, and so was a real address behind it and a point. So with the names of made-up cloud
    projects: the one the tests of the gateways call `made-up` is an example, and a name the check does not know is
    reported. A made-up copy of a repository holds one line; the addresses and the projects are put together here, so
    that this file holds none."""
    assert "nothing private" in text("CONTRIBUTING.md") and os.path.isfile(os.path.join(T.REPO, "scripts", "check_private.py"))
    at, project = "@", lambda name: "projects" + f"/{name}/locations/global"      # noqa: E731
    real, other, example, second = f"bob{at}corp-mail.com", f"carol{at}corp-mail.org", f"alice{at}example.com", f"dave{at}example.org"
    nobody = f"noreply{at}anthropic.com"
    cases = {"a real address": (real, real), "an example": (example, None), "a real address, then an example": (f"{real}_{example}", real),      # the line -> what must be reported
             "an example, then a real address": (f"{example}_{real}", real), "two real addresses": (f"{real}_{other}", real), "two examples": (f"{example}_{second}", None),
             # joined by a point, either way round, and by the other characters an address may hold
             "an example, a point, a real address": (f"{example}.{real}", f"{example}.bob"), "a real address, a point, an example": (f"{real}.{example}", f"{real}.alice"),
             "an example, a dash, a real address": (f"{example}-{real}", real), "an example, a plus, a real address": (f"{example}+{real}", real),
             # the address of no person: itself, with a real address behind a point, at a longer domain, and its first word at another domain
             "the address of no person": (nobody, None), "the address of no person, a point, a real address": (f"{nobody}.{real}", f"{nobody}.bob"),
             "the address of no person at a longer domain": (f"{nobody}.au", f"{nobody}.au"), "its first word at another domain": (f"noreply{at}corp-mail.com", f"noreply{at}corp-mail.com"),
             # a domain that only begins like an example's, and what is an example whatever stands around it
             "a longer last name": (f"carol{at}example.community", "example.community"), "another longer last name": (f"erin{at}example.network", "example.network"),
             "an example's name before another domain": (f"dave{at}example.com.corp-mail.org", "example.com.corp-mail.org"),
             "an example at the end of a sentence": (example + ". Then it was", None), "an example in brackets": (f"({example})", None),
             "a subdomain of an example": (f"frank{at}mail.example.org", None), "an example of the other made-up domain": (f"grace{at}uni-example.de", None),
             "the other made-up domain before another": (f"grace{at}uni-example.de.corp-mail.org", "uni-example.de.corp-mail.org"),
             "a made-up project": (project("made-up"), None), "a project the check does not know": (project("corp-prod-17"), "corp-prod-17")}
    d, got = T.scratch("documents_private"), {}
    for k, (name, (line, reported)) in enumerate(cases.items()):
        repo = os.path.join(d, f"repo{k}")
        for f in ("scripts/check_private.py", "dfbench/__init__.py", "dfbench/config.py", "dfbench/publish.py"):
            os.makedirs(os.path.dirname(os.path.join(repo, f)), exist_ok=True)
            shutil.copy(os.path.join(T.REPO, f), os.path.join(repo, f))
        write(repo, "notes.txt", f"the data came from {line} last year\n")
        r = subprocess.run([sys.executable, os.path.join(repo, "scripts", "check_private.py")], capture_output=True, text=True, timeout=120, cwd=d,
                           env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        found = [x for x in r.stdout.splitlines() if x.startswith("notes.txt")]
        got[name] = (r.returncode == 1 and len(found) == 1 and reported in found[0]) if reported else (r.returncode == 0 and not found)
    assert all(got.values()), f"what the check reports of a line that holds an address or a project (True: as it must): {got}"


# ------------------------------------------------------------------------------------------------ the page of the tests
def test_every_test_file_has_a_row_of_its_own_in_the_page_of_the_tests():
    """tests/README.md, "The files": every test file of the places where tests lie (pyproject.toml names them: tests/ with
    its directories, scripts/data, docker) has a row that begins with its name and says what it checks, what it needs and
    how long it takes. (tests/test_docker_away.py came with the release and had none, and nothing noticed.)"""
    import tomllib
    with open(os.path.join(T.REPO, "pyproject.toml"), "rb") as f:
        places = tomllib.load(f)["tool"]["pytest"]["ini_options"]["testpaths"]
    files = []
    for place in places:
        for dp, dn, fs in os.walk(os.path.join(T.REPO, place)):
            dn[:] = [x for x in dn if x != "__pycache__" and not x.startswith(".")]
            files += [os.path.relpath(os.path.join(dp, n), T.TESTS if place == "tests" else T.REPO) for n in fs if n.startswith("test_") and n.endswith(".py")]
    named = set(re.findall(r"^\| `([^`]+)`", text("tests", "README.md"), re.M))
    assert "tests" in places and len(files) > 40 and not [f for f in files if f not in named], \
        f"test files without a row of their own in tests/README.md: {sorted(f for f in files if f not in named)}"


def test_the_time_the_page_gives_for_the_suite_is_what_the_times_of_its_files_add_up_to():
    """tests/README.md gives the time of the whole suite at its top and under "How long", tests/conftest.py at its top, and
    the tables of the page give each file's time in their last column. The whole is what the files add up to, to ten
    minutes; the comparison of scores is given apart, and so is its file. (The times of the files were measured anew
    and the whole was left: it said half an hour over files that add up to 37 minutes, which is what the suite took.)"""
    page, known = text("tests", "README.md"), {"about half an hour": 30, "about forty minutes": 40, "about fifty minutes": 50, "about an hour": 60}
    took = lambda words: sum(float(n) * (60 if unit == "min" else 1) for n, unit in re.findall(r"^(\d+(?:\.\d+)?) (s|min)\b", words.strip()))      # noqa: E731
    files = {name: took(last) for name, last in re.findall(r"^\| `([^`]+)`.*\| ([^|]+) \|$", page, re.M) if re.search(r"(?:^|/)test_\w+\.py$", name)}
    apart = files.pop("parity/test_scores_parity.py")
    assert len(files) > 40 and sum(1 for seconds in files.values() if seconds) > 35, f"the rows of the page that give a file's time: {files}"
    whole = 10 * round(sum(files.values()) / 600)
    said = [re.search(r"python -m pytest +#? *everything that needs no model and no earlier results\W+(about [a-z ]+)", text("tests", f)) for f in ("conftest.py", "README.md")]
    said = [m and m.group(1).strip() for m in said] + [m.group(1).lower() for m in re.finditer(r"\*\*How long\.\*\* (About [a-z ]+?) on a machine", page)]
    assert len(said) == 3 and len(set(said)) == 1 and said[0] in known, f"the time of the whole suite, where it is said: {said}"
    assert known[said[0]] == whole, f"the page says `{said[0]}`, and the times of its files add up to {sum(files.values()) / 60:.1f} minutes"
    assert "about ten minutes more for the comparison of scores" in flat(page) and 10 * round(apart / 600) == 10, apart


# ------------------------------------------------------------------------------------------------ the release check
def test_what_the_last_lines_of_the_release_check_name_is_what_contributing_says():
    """CONTRIBUTING.md, "Before you send a change": the last lines of scripts/check_release.sh name what of the machine the
    check asks about and did not find, the needs of tests/support.py's machine() (pytest's first lines say the same); a
    test that skips for anything else is in pytest's own list of skipped tests. The page said that those last lines name
    every part that was not checked. And a variable of the earlier results that named no directory here was taken for
    one: the tests skipped every comparison with it, and the check named nothing. The three variables are given such a
    path here, then a directory that is there."""
    page = flat(text("CONTRIBUTING.md"))
    said = paragraph(text("CONTRIBUTING.md"), "The last lines of the check name")
    words = {"sessions": "the sandbox", "scorer": "the scorer", "references": "the reference structures", "containers": "Docker with the session image",
             "earlier runs": "the earlier runs", "earlier code": "the earlier code"}
    names = ("DFB_EARLIER_RUNS", "DFB_EARLIER_RUNS_CASP12", "DFB_EARLIER_REPOSITORY")
    d, was = T.scratch("documents_release_check"), {k: os.environ.get(k) for k in names}
    try:
        seen = {}
        for path in (os.path.join(d, "not-there"), d):
            os.environ.update({k: path for k in names})
            seen[path] = {need: (here, why) for need, here, why in T.machine()}
    finally:
        for k, v in was.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    asked = sorted(need for need, (here, _) in seen[d].items() if here is not None)
    assert asked == sorted(words) and all(w in said.split("of the tests' needs", 1)[1].split(".")[0] for w in words.values()), (asked, said)
    gone = {need: x for need, x in seen[os.path.join(d, "not-there")].items() if need.startswith("earlier")}
    assert all(here is False and f"names {os.path.join(d, 'not-there')}, which is no directory here" in why for here, why in gone.values()), gone
    assert all(seen[d][need][0] is True for need in gone), {need: seen[d][need] for need in gone}
    assert "(a variable that names no directory counts as not set)" in said and "every part that was not checked" not in page
    with open(os.path.join(T.REPO, "pyproject.toml")) as f:
        listed = re.search(r'^addopts = "-r (\w+)', f.read(), re.M)
    assert listed and "s" in listed.group(1) and "a test that lacks it is in pytest's own list of skipped tests, with its reason, and not in those last lines" in page, \
        "pytest lists every skipped test at its end (pyproject.toml, -r s), and the page sends the reader there"


# ------------------------------------------------------------------------------------------------ VERSIONS.md against the published runs
def versions_cells(what):
    """The row of the table "Where the published runs differ from this code" that begins with these words: -> (what this
    code does, what the published runs had)."""
    rows = [line for line in section(text("VERSIONS.md"), "Where the published runs differ from this code").split("\n") if line.startswith("| " + what)]
    assert len(rows) == 1, f"{len(rows)} rows of VERSIONS.md begin with {what!r}"
    cells = rows[0].strip().strip("|").split(" | ")
    assert len(cells) == 3, f"the row {what!r} of VERSIONS.md has {len(cells)} cells"
    return cells[1].strip(), cells[2].strip()


def versions_row(what):
    """... its last column: what the published runs had."""
    return versions_cells(what)[1]


def earlier_runs():
    """Where the published runs themselves are on this machine: -> {name: directory}, each looked for under the directories
    that DFB_EARLIER_RUNS and DFB_EARLIER_RUNS_CASP12 name. Skips unless every run of results/published is there."""
    roots = [r for r in (os.environ.get("DFB_EARLIER_RUNS"), os.environ.get("DFB_EARLIER_RUNS_CASP12")) if r and os.path.isdir(r)]
    if not roots:
        T.skip("the published runs are not on this machine (DFB_EARLIER_RUNS names their directory, DFB_EARLIER_RUNS_CASP12 that of the CASP12 runs)")
    out = {n: next((os.path.join(r, n) for r in roots if os.path.isfile(os.path.join(r, n, "run.json"))), None) for n in sorted(os.listdir(PUBLISHED))}
    missing = [n for n, d in out.items() if d is None]
    if missing:
        T.skip(f"{len(missing)} of the {len(out)} published runs are not on this machine (DFB_EARLIER_RUNS, DFB_EARLIER_RUNS_CASP12): {', '.join(missing[:3])} ...")
    return out


def began(run_dir, session):
    """When a session of an earlier run began: the time its result was written, less its minutes."""
    p = os.path.join(run_dir, "sessions", session + ".trace", "result.json")
    return os.stat(p).st_mtime - 60 * (T.read_json(p).get("minutes") or 0)


LAYOUT = ("the message names the scorer's place in this layout", "the scorer is a part of this package", "where the code is has another name in config.py")


def test_versions_has_a_row_for_every_part_of_the_carried_over_code_that_was_changed():
    """tests/parity/test_code_parity.py lists, each with its reason, the places where the code that was carried over from
    the code of the published runs is no longer that code. Every part with such a place is a way in which a run of
    today differs from the published runs, and the table of VERSIONS.md has a row that names its file. (A part whose
    only differences are the names of this layout's own places is none.)"""
    if os.path.join(T.TESTS, "parity") not in sys.path:
        sys.path.insert(0, os.path.join(T.TESTS, "parity"))
    import test_code_parity as P
    table = section(text("VERSIONS.md"), "Where the published runs differ from this code")
    parts = [(new, allowed) for new, _, allowed in P.MODULES] + [(new, allowed) for new, _, _, allowed in P.FUNCTIONS]
    changed = sorted({new for new, allowed in parts if any(why not in LAYOUT for _, _, why in allowed)})
    assert len(changed) >= 5 and "dfbench/sandbox/llsandbox.py" in changed, f"the parts the comparison lists as changed: {changed}"
    missing = [new for new in changed if f"`{new}`" not in table]
    assert not missing, f"changed since the published runs (tests/parity/test_code_parity.py) and named in no row of VERSIONS.md: {missing}"


# What the row on the gateways says they refuse -> a call that holds it, in the interface it is written in. The last four pass.
CALLS = {
    "every tool the provider would run": ("anthropic", dict(tools=[{"type": "web_search_20250305", "name": "web_search"}])),
    "a picture, a file or a document given as an address": ("anthropic", dict(messages=[
        {"role": "user", "content": [{"type": "image", "source": {"type": "url", "url": "https://example.invalid/x.png"}}]}])),
    "a file or a picture by its id": ("openai-responses", dict(input=[{"role": "user", "content": [{"type": "input_file", "file_id": "f"}]}])),
    "an earlier answer": ("openai-responses", dict(input="x", previous_response_id="r")),
    "a conversation": ("openai-responses", dict(input="x", conversation="c")),
    "a stored prompt": ("openai-responses", dict(prompt={"id": "p"})),
    "cached content": ("gemini", dict(contents=[{"role": "user", "parts": [{"text": "x"}]}], cachedContent="c")),
    "one object where a list belongs": ("gemini", dict(contents={"parts": {"text": "x"}}, tools={"googleSearch": {}})),
    "a name in another spelling": ("gemini", dict(contents=[], Tools=[{"googleSearch": {}}])),
    "a threshold that makes the provider's filter stricter": ("gemini", dict(contents=[{"role": "user", "parts": [{"text": "x"}]}],
                                                                             safetySettings=[{"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_LOW_AND_ABOVE"}])),
    None: [("anthropic", dict(messages=[{"role": "user", "content": "x"}], tools=[{"name": "bash", "description": "a tool of the agent's own", "input_schema": {"type": "object"}}])),
           ("openai-responses", dict(input="x")), ("openai-chat", dict(messages=[{"role": "user", "content": "x"}])),
           ("gemini", dict(contents=[{"role": "user", "parts": [{"text": "x"}]}], safetySettings=[{"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"}]))],
}


def test_the_gateway_row_of_versions_names_what_the_rule_refuses():
    """VERSIONS.md, the row on what the gateways refuse. Each thing it names is asked of the rule that all three gateways
    ask (gateway_api.provider_side), as a call of the interface it is written in; the calls the agent programs make
    pass. (The row said `content or a prompt kept at the provider` when a file named by its id, an earlier answer and a
    conversation still passed.)"""
    from dfbench.sandbox import gateway_api as G
    mine, theirs = versions_cells("the gateways of the published runs, to Vertex AI")
    for words, call in CALLS.items():
        if words is None:
            for api, more in call:
                assert not G.provider_side(api, dict(model="m", **more)), f"a call an agent program makes is refused ({api}): {G.provider_side(api, dict(model='m', **more))}"
            continue
        api, more = call
        assert words in mine, f"VERSIONS.md, what the gateways refuse: {words!r} is not said"
        assert G.provider_side(api, dict(model="m", **more)), f"the row says the gateways refuse {words}; the rule passes such a call of the {api} interface"
    for name, api in (("gateway_vertex.py", ('"anthropic"', '"gemini"')), ("gateway_chatgpt.py", ('"openai-responses"',))):
        with open(os.path.join(C.PACKAGE, "sandbox", name)) as f:
            code = f.read()
        assert f"`dfbench/sandbox/{name}`" in section(text("VERSIONS.md"), "Where the published runs differ from this code")
        assert all(f"provider_side({x}, request)" in code for x in api), f"dfbench/sandbox/{name} asks the same rule"
    assert "Claude calls were passed on without a look at the body" in theirs and "No published session did" in theirs
    # the rows on what a session learns of the account that pays, on the log and on the end of a gateway: where the gateways' own tests show each
    from dfbench.sandbox import gateway_chatgpt as K
    paying = versions_cells("the gateways of the published runs: what a session, and whoever reads its trace, learns of the account that pays")
    assert "the Codex gateway passes on what a client needs and no more" in paying[0] and not [h for h in K.PASS_ON if "cookie" in h.lower() or "limit" in h.lower()], K.PASS_ON
    with open(os.path.join(T.TESTS, "test_gateway_hardening.py")) as f:
        proofs = f.read()
    for proof in ("test_what_an_answer_tells_about_the_account_that_pays", "test_the_log_and_the_port_file_hold_nothing_that_opens_a_gateway",
                  "test_a_gateway_whose_launcher_ends_while_it_starts_stops_too"):
        assert f"def {proof}(" in proofs, f"the test that shows what the rows say of the gateways is gone: tests/test_gateway_hardening.py::{proof}"
    codex = sum(len(T.read_jsonl(os.path.join(PUBLISHED, n, "sessions.jsonl"))) for n in os.listdir(PUBLISHED) if T.read_json(os.path.join(PUBLISHED, n, "run.json"))["harness"] == "codex")
    assert f"each of the {codex} published Codex sessions holds it" in paying[1], (codex, paying[1])
    assert "A gateway asks who started it when it begins" in versions_cells("the end of a session")[0]
    # ... a gateway whose launcher is gone BEFORE it begins ends at once only where the launcher said who it is (GATEWAY_STARTER; the gateways' test above makes
    # such launchers). The row says it of a session's gateway exactly where the session core says so to the gateways it starts: one without the other is a row
    # behind the code, or ahead of it
    with open(os.path.join(C.PACKAGE, "session.py")) as f:
        told = "GATEWAY_STARTER" in f.read()
    assert ("ends at once (`GATEWAY_STARTER`)" in versions_cells("the end of a session")[0]) == told, \
        f"dfbench/session.py {'tells' if told else 'does not tell'} a session's gateway who starts it (GATEWAY_STARTER); the row of VERSIONS.md on the end of a session says otherwise"
    assert "or answered no call of a model at all" in versions_cells("the gateway's log, which decides whether a session is run again")[0]
    # agents/README.md, what a program meets at its gateway: the refusals with their reason, and how long a call without an answer is kept
    met = paragraph(text("agents", "README.md"), "What a program meets at its gateway")
    with open(os.path.join(C.PACKAGE, "sandbox", "gateway_api.py")) as f:
        code = f.read()
    assert f"for up to {G.RESEND_FOR // 60} minutes" in met and '_refuse(writer, 502, "the model endpoint does not answer")' in code and "`the model endpoint does not answer`" in met
    assert "is answered 403, and the message says why" in met and "_refuse(writer, 403, f\"this session's gateway serves" in code, met
    # the row on what a request may be: the limits are the gateway's own numbers
    mine, theirs = versions_cells("the gateways of the published runs: what a request may be")
    assert f"a body of at most {G.MAX_BODY >> 20} MB" in mine and G.MAX_VALUES == 10**6 and "at most a million values" in mine and f"{G.AT_ONCE} requests at a time" in mine \
        and f"{G.ROOM >> 20} MB of bodies held at a time" in mine and theirs.startswith("no limit"), mine


def test_the_rows_of_versions_on_the_agent_programs_say_what_the_code_does():
    """VERSIONS.md, four rows a review of the readers and of the proxy asked for, each against the code: Claude Code's command
    line has no `--setting-sources` (every published run recorded the option); the turns and tokens of a session with
    several closing records are their sums, where the reader of the published runs kept the last record's; the timeline
    holds the programs' notices as `other`, which that reader passed over or took for a call made again; a line break in
    what a session sends to the proxy does not reach the proxy's log. No published run went through the proxy."""
    from dfbench import streams
    heads = {n: T.read_json(os.path.join(PUBLISHED, n, "run.json")) for n in os.listdir(PUBLISHED)}
    # the command line
    mine, theirs = versions_cells("Claude Code's command line")
    assert "--setting-sources" not in agents.load("claude-code")["argv"] and mine.startswith("no `--setting-sources`"), mine[:60]
    recorded = [n for n, h in heads.items() if h["harness"] == "claude-code"]
    assert all(any(a == "--setting-sources" and b == "" for a, b in zip(h["harness_file"]["argv"], h["harness_file"]["argv"][1:])) for n, h in heads.items() if n in recorded)
    assert f"of the {len(recorded)} published Claude Code runs" in theirs and "Every published `run.json` records the option in `harness_file`" in theirs, theirs[:200]
    # several closing records
    mine, theirs = versions_cells("the turns and tokens of a Claude Code session with more than one closing record")
    record = lambda turns, out: json.dumps({"type": "result", "subtype": "success", "is_error": False, "num_turns": turns, "result": "done", "session_id": "s",
                                            "total_cost_usd": 3.0, "usage": {"output_tokens": out}})
    read = streams.parser("claude")
    first, second = read(record(130, 1000))[-1], read(record(2, 40))[-1]
    assert "summed" not in first and (second["turns"], second["usage"]["output_tokens"], second["summed"]) == (132, 1040, 2) and "`summed`" in mine, (first, second)
    assert streams.events_of("claude", record(2, 40))[-1]["turns"] == 2 and theirs.startswith("those of the last record alone"), "the reader of the published runs"
    # the timeline
    mine, theirs = versions_cells("the timeline of a session (`events.jsonl`)")
    for kind, line, before in (("claude", {"type": "system", "subtype": "model_refusal_no_fallback", "session_id": "s"}, []),
                               ("gemini", {"type": "error", "severity": "warning", "message": "Loop detected, stopping execution"}, []),
                               ("codex", {"type": "error", "message": "stream disconnected before completion"}, ["retry"])):
        assert [e["kind"] for e in streams.parser(kind)(json.dumps(line))] == ["other"], f"{kind}: {line}"
        assert [e["kind"] for e in streams.events_of(kind, json.dumps(line))] == before, f"the reader of the published runs, {kind}: {line}"
    assert [e["kind"] for e in streams.parser("codex")(json.dumps({"type": "error", "message": "Reconnecting... 2/5"}))] == ["retry"], "a call that is made again stays one"
    assert "as `other`" in mine and "Codex's last error stands in the timeline as `retry`" in theirs
    # the Codex CLI's own record of a session: a plain file gives its counts, a link in its place gives none
    mine, theirs = versions_cells("the Codex CLI's own record of a session")
    assert f"the last {streams._TAIL >> 20} MB are read" in mine and f"ends {WORDS[streams._DEEP]} directories down" in mine and "no link is followed" in mine, mine
    d = T.scratch("documents_codex")
    counts = json.dumps({"type": "event_msg", "payload": {"type": "token_count", "info": {"total_token_usage": {"input_tokens": 10, "cached_input_tokens": 2, "output_tokens": 5,
                                                                                                              "reasoning_output_tokens": 1, "total_tokens": 15}}}}) + "\n"
    for kind in ("plain", "link"):
        day = os.path.join(d, kind, "cfg", "sessions", "2020", "01", "01")
        os.makedirs(day)
        if kind == "plain":
            write(day, "rollout-a.jsonl", counts)
        else:
            os.symlink(os.path.join(d, "plain", "cfg", "sessions", "2020", "01", "01", "rollout-a.jsonl"), os.path.join(day, "rollout-a.jsonl"))
    assert streams._codex_tokens(os.path.join(d, "plain")) and streams._codex_tokens(os.path.join(d, "link")) is None, "the record itself is read; a link under its name is none"
    # the proxy
    mine, theirs = versions_cells("the proxy, for an agent program that holds its provider's key itself")
    with open(os.path.join(C.PACKAGE, "sandbox", "proxy.py")) as f:
        proxy = f.read()
    assert "def plain(word):" in proxy and "REFUSED {plain(method)} {plain(target)}" in proxy and "CONNECT {plain(target)}" in proxy, "the proxy logs a session's words as plain words"
    networks = {(h.get("harness_file") or {}).get("network") for h in heads.values()}
    assert networks <= {"vertex-gateway", "chatgpt-gateway"} and f"all {len(heads)} recorded a gateway" in theirs, (networks, theirs)


def test_the_rows_of_versions_on_what_is_kept_and_scored_of_a_session_follow_the_code():
    """VERSIONS.md, three rows on what the examiner keeps and scores of a session, and agents/README.md, what is recorded:
    the versions the watch keeps of one session, what is kept of what a session prints, and the versions that are scored
    after a session each have a bound that the published code did not have. Each number is the code's. The watch itself
    is run over a made-up workspace whose `evaluations` is a link and one of whose notes has a name too long for the
    name of its version: it follows no link, keeps the note under a shorter name, and keeps the model."""
    import threading
    from dfbench import run as R
    from dfbench import session as S
    million = lambda n: f"{int(n / 1e5) / 10:g} million"
    mine, theirs = versions_cells("the examiner's watch over a session's workspace")
    kept = f"{S.KEEPS['models'] / 2**30:g} GB of its model", f"{S.KEEPS['notes'] / 2**20:g} MB of its notes and reports"
    assert all(x in mine for x in kept) and "the last version of every file is kept all the same" in mine and "`watch` in `dfbench/session.py`" in mine, (kept, mine)
    if os.path.join(T.TESTS, "parity") not in sys.path:                  # (the watch's last look: as the list of its differences from the published watch has it,
        sys.path.insert(0, os.path.join(T.TESTS, "parity"))              # which tests/parity/test_code_parity.py holds to the code)
    import test_code_parity as P
    last = any("the last look is the one that begins after the session is over" in why for _, _, why in P.WATCH)
    assert ("Its last look begins after the session is over" in mine and "The look that was under way when a session ended was the watch's last" in theirs) == last, \
        f"the watch's last look {'begins after' if last else 'is the one under way when'} the session is over; VERSIONS.md: {mine[-200:]}"
    recorded = paragraph(text("agents", "README.md"), "leaves the same trace")
    assert all(x in recorded for x in kept) and f"a line of more than {million(S.LINE)} characters is cut" in recorded, (kept, million(S.LINE), recorded[-400:])
    mine, theirs = versions_cells("what is kept of what a session prints")
    with open(os.path.join(C.PACKAGE, "config.py")) as f:               # (the default as the code has it: this machine's settings may name another)
        limit = int(re.search(r'FILE_LIMIT = int\(_p\("FILE_LIMIT", ([\d_]+)\)\)', f.read()).group(1))
    assert f"the first {million(S.LINE)} characters" in mine and f"({limit // 10**6} MB)" in mine and "without a bound" in theirs, (million(S.LINE), limit, mine)
    mine, theirs = versions_cells("what is scored after a session")
    most = max(u.get("versions") or 0 for n in os.listdir(PUBLISHED) for f in os.listdir(os.path.join(PUBLISHED, n)) if f.startswith("units") and f.endswith(".jsonl")
               for u in T.read_jsonl(os.path.join(PUBLISHED, n, f)))
    assert f"kept more than {R.VERSIONS} or" in mine and f"longer than {R.VERSIONS_SECONDS // 60:g} minutes" in mine, mine
    assert "`dfbench/run.py`" in section(text("VERSIONS.md"), "Where the published runs differ from this code")
    assert theirs.endswith(f"No published session kept more than {most}") and most < R.VERSIONS, (most, theirs)
    # the watch, on a workspace that the published watch could not have kept
    d = T.scratch("documents_watch")
    work, trace, elsewhere, long_name = os.path.join(d, "work"), os.path.join(d, "trace"), os.path.join(d, "elsewhere"), "n" * 247 + ".txt"
    for x in (work, trace, elsewhere):
        os.makedirs(x)
    write(elsewhere, "001.txt", "a report that is no report of this session\n")
    os.symlink(elsewhere, os.path.join(work, "evaluations"))
    write(work, long_name, "a note\n")
    write(work, "model.pdb", T.pdb(T.sequence(1, 30)))
    stop = threading.Event()
    watching = threading.Thread(target=S.watch, args=(work, trace, time.time(), stop), kwargs=dict(every=0.05), daemon=True)
    watching.start()
    until = time.time() + 30
    while time.time() < until and not (os.path.isfile(os.path.join(trace, "models", "v001.pdb")) and len(os.listdir(os.path.join(trace, "files"))) > 1):
        time.sleep(0.05)
    stop.set()
    watching.join(30)
    assert not watching.is_alive() and os.path.isfile(os.path.join(trace, "models", "v001.pdb")), "the watch kept the model, and ended when it was told to"
    notes = [n for n in os.listdir(os.path.join(trace, "files")) if n != "index.jsonl"]
    assert len(notes) == 1 and len(os.fsencode(notes[0])) <= 255 and notes[0] != long_name + ".v001", f"the note with the long name is kept under a shorter one: {notes}"
    assert not os.path.isdir(os.path.join(trace, "evaluations")) or not os.listdir(os.path.join(trace, "evaluations")), "nothing of the directory the link led to is in the trace"


# A process that leaves for a user namespace of its own by clone(), and what the sandbox's rules do to it there: a listing
# of a directory that everybody may read and the sandbox is not given, a unix socket, a connection to another port.
IN_A_NAMESPACE = r'''
import ctypes, errno, json, os, socket
libc = ctypes.CDLL(None, use_errno=True)
libc.syscall.restype = ctypes.c_long
def met():
    out = {}
    for name, f in (("a listing of /var", lambda: os.listdir("/var")), ("a unix socket", lambda: socket.socket(socket.AF_UNIX, socket.SOCK_STREAM).close()),
                    ("a connection to another port", lambda: socket.create_connection(("127.0.0.1", 9), 2).close())):
        try:
            f()
            out[name] = "allowed"
        except OSError as ex:
            out[name] = errno.errorcode.get(ex.errno, str(ex.errno))
    return out
before, (r, w) = met(), os.pipe()
pid = libc.syscall(ctypes.c_long(56), ctypes.c_ulong(0x10000000 | 17), ctypes.c_ulong(0), ctypes.c_ulong(0), ctypes.c_ulong(0), ctypes.c_ulong(0))
if pid == 0:
    try:
        os.write(w, json.dumps(dict(met(), user=os.getuid())).encode())
    finally:
        os._exit(0)
error = ctypes.get_errno()
os.close(w)
inside = json.loads(os.read(r, 65536) or b"null") if pid > 0 else errno.errorcode.get(error, str(error))
if pid > 0:
    os.waitpid(pid, 0)
print("NAMESPACE " + json.dumps(dict(before=before, user=os.getuid(), inside=inside)), flush=True)
'''
# The table of the machine's mounts by the two calls that ask for it: listmount() for the mounts, statmount() for the
# file-system type, the mount point and the directory behind each. Counts only: the table is the machine's own.
MOUNT_TABLE = r'''
import ctypes, errno, json, struct
libc = ctypes.CDLL(None, use_errno=True)
libc.syscall.restype = ctypes.c_long
ids, out = (ctypes.c_uint64 * 4096)(), {}
n = libc.syscall(ctypes.c_long(458), ctypes.create_string_buffer(struct.pack("IIQQQ", 32, 0, 0xffffffffffffffff, 0, 0), 32), ids, ctypes.c_size_t(4096), ctypes.c_uint(0))
out["listed"] = n if n >= 0 else errno.errorcode.get(ctypes.get_errno(), str(ctypes.get_errno()))
told = 0
for k in range(max(n, 0)):
    record = ctypes.create_string_buffer(16384)
    asked = ctypes.create_string_buffer(struct.pack("IIQQQ", 32, 0, ids[k], 0x38, 0), 32)      # the directory behind the mount, its mount point, its file-system type
    if libc.syscall(ctypes.c_long(457), asked, record, ctypes.c_size_t(16384), ctypes.c_uint(0)) == 0:
        raw = record.raw
        words = [raw[512 + at:raw.index(b"\0", 512 + at)] for at in (struct.unpack_from("I", raw, 36)[0], struct.unpack_from("I", raw, 104)[0], struct.unpack_from("I", raw, 108)[0])]
        told += all(words)
out["told of"] = told
print("MOUNTS " + json.dumps(out), flush=True)
'''


def in_a_sandbox(d, sandbox, code, mark):
    """What a made-up program prints after `mark`, run in this sandbox with a listener of the test as its gateway."""
    import socket
    with socket.socket() as gateway:
        gateway.bind(("127.0.0.1", 0))
        gateway.listen(8)
        r = subprocess.run(sandboxed(d, sandbox, gateway.getsockname()[1], (), write(d, mark.lower() + ".py", code)), capture_output=True, text=True, timeout=300, stdin=subprocess.DEVNULL)
    assert r.returncode == 0 and mark + " " in r.stdout, (r.returncode, r.stdout[-300:], r.stderr[-600:])
    return json.loads(r.stdout.split(mark + " ", 1)[1])


def test_the_rows_of_versions_on_namespaces_mounts_and_attributes_say_what_the_sandbox_answers():
    """VERSIONS.md, four rows on calls that the sandbox's filter answers itself since the published runs: `clone` with
    the flag of a new namespace, and `clone3`; the mount calls that came after `mount`, and the call that reads the
    kernel's log; the two calls that tell the table of the machine's mounts; the newer calls that change the attributes
    of a file by its path. This code: asked of the sandbox, with the probes of its own tests
    (tests/test_llsandbox_options.py) and two of this file. The published runs: where the earlier code is on this
    machine (DFB_EARLIER_REPOSITORY), the same probes under their sandbox, each sentence following what they meet: a
    process in a user namespace of its own, in which the sandbox's rules held as before; the mounts of the machine,
    listed and told; a file outside the sandbox, changed. (What the rows count in the published records: the last
    test of this file, with DFB_SLOW=1.)"""
    T.needs_sandbox()
    import test_llsandbox_options as L
    L.needs()
    d = T.scratch("documents_filter_rows")
    sandbox = os.path.join(C.PACKAGE, "sandbox", "llsandbox.py")
    rows = ("a new namespace for a process of a session", "the mount calls that came after `mount`, and the kernel's log", "the table of the machine's mounts",
            "the attributes of files outside the sandbox")
    namespace, mount_calls, table, attributes = (versions_cells(what) for what in rows)
    assert all("`dfbench/sandbox/llsandbox.py`" in mine for mine, _ in (namespace, mount_calls, table, attributes))
    # this code: a new namespace
    now = L.processes(d, "refused now")[1]
    assert ("the filter refuses `clone` with any of its seven flags of a new namespace" in namespace[0]
            and "answers `clone3`, whose flags it cannot read, as a call the kernel does not have" in namespace[0]) == (now == L.PROCESSES_NOW), now
    assert len(L.NEW_NAMESPACE) == 7 and "(" + ", ".join(L.NEW_NAMESPACE) + ")" in namespace[0], f"the seven flags, by their names: {sorted(L.NEW_NAMESPACE)}"
    assert in_a_sandbox(d, sandbox, IN_A_NAMESPACE, "NAMESPACE")["inside"] == "EPERM"
    # ... the mount calls and the kernel's log, the two calls for the table among them
    asked = L.mounts(d)
    refused = set(asked.values()) == {"EPERM"} and set(L.NEWER_MOUNT_CALLS) | {"the size of the kernel's log by syslog()"} <= set(asked)
    only_ask = ("statmount", "listmount")
    assert (mount_calls[0].startswith("refused: ") and all(f"`{name}`" in mount_calls[0] for name in L.NEWER_MOUNT_CALLS if name not in only_ask) and "`syslog`" in mount_calls[0]) == refused, asked
    assert ("the filter refuses `statmount` and `listmount`" in table[0]) == (refused and in_a_sandbox(d, sandbox, MOUNT_TABLE, "MOUNTS") == {"listed": "EPERM", "told of": 0}), asked
    assert all(f"`{name}`" in theirs for name in L.MOUNT_CALLS for theirs in (mount_calls[1],)), "the four mount calls the published filter refused"
    # ... the attributes of a file outside the sandbox
    outside = L.a_file_outside("documents_now")
    untouched, did = L.attributes_of(outside), L.attributes(d, {"the file": outside})
    nothing = did == {"the file": L.CLOSED} and L.attributes_of(outside) == untouched
    assert ("do nothing and report success" in attributes[0] and all(f"`{name}`" in attributes[0] for name in L.ATTRIBUTE_CALLS)) == nothing, (did, untouched, L.attributes_of(outside))
    # the published runs: the same under their sandbox
    if not os.path.isfile(L.EARLIER):
        return
    kernel = L.processes(d, "refused now", sandbox=None)[1]
    if L.user_namespaces_here() and kernel == L.PROCESSES_OF_THE_KERNEL:      # (a machine that lets an ordinary account make a user namespace, and no filter before this test)
        then = L.processes(d, "refused now", sandbox=L.EARLIER)[1]
        assert ("`clone` with that flag made a process in a user namespace of its own" in namespace[1]) == (then == L.PROCESSES_OF_THE_KERNEL), then
        met = in_a_sandbox(d, L.EARLIER, IN_A_NAMESPACE, "NAMESPACE")
        rules = {"a listing of /var": "EACCES", "a unix socket": "EPERM", "a connection to another port": "EACCES"}
        held = met["before"] == rules and isinstance(met["inside"], dict) and met["inside"]["user"] != met["user"] and {k: v for k, v in met["inside"].items() if k != "user"} == rules
        assert ("The file rules, the filter and the rule for connections held in such a process as in every other of its session" in namespace[1]) == held, met
    if L.mounts(d, sandbox=None)["the mounts of the machine by listmount()"] == "LISTED":      # (a kernel that has the two calls, and no filter before this test)
        then, told = L.mounts(d, sandbox=L.EARLIER), in_a_sandbox(d, L.EARLIER, MOUNT_TABLE, "MOUNTS")
        listed = then["the mounts of the machine by listmount()"] == "LISTED" and isinstance(told["listed"], int) and told["listed"] > 0 and told["told of"] == told["listed"]
        assert ("listed all mounts of the machine by `listmount`" in table[1]
                and "was told by `statmount` the file-system type, the mount point and the directory behind each of them" in table[1]) == listed, (then, told)
        outside_too = L.mounts(d, sandbox=None)
        assert ("answered a process in that sandbox as it answers one outside any sandbox" in mount_calls[1]) \
            == (then == {k: "EPERM" if k in L.MOUNT_CALLS else v for k, v in outside_too.items()}), then
    files = {name: L.a_file_outside("documents_" + name) for name in ("outside", "then")}
    if L.attributes(d, {"the file": files["outside"]}, sandbox=None) == {"the file": L.OPEN}:      # (a kernel that has the three calls, a file system that takes what they ask)
        before, did = L.attributes_of(files["then"]), L.attributes(d, {"the file": files["then"]}, sandbox=L.EARLIER)
        changed = did == {"the file": L.CLOSED} and before["mode"] == "0o644" and L.attributes_of(files["then"]) == {"attributes": {"user.dfb_test": "from inside"}, "mode": "0o600", "no dump": True}
        assert ("changed a file that it could not open: it set an extended attribute and removed one, changed the file's mode from 0644 to 0600" in attributes[1]) == changed, \
            f"under the sandbox of the published runs: {did}; the file {before} -> {L.attributes_of(files['then'])}"


FOUR = ("input", "cached", "input_tokens", "total_tokens")              # the token counts a cost is worked out from


def published_sessions():
    """Every final session of the published runs, as the copies of results/published hold it: -> [(run, its agent program, the session's line)]."""
    out = []
    for n in sorted(os.listdir(PUBLISHED)):
        harness = T.read_json(os.path.join(PUBLISHED, n, "run.json"))["harness"]
        out += [(n, harness, x) for x in T.read_jsonl(os.path.join(PUBLISHED, n, "sessions.jsonl"))]
    return out


def test_the_rows_of_versions_on_the_end_and_the_cost_of_a_session_count_the_published_sessions():
    """VERSIONS.md, three rows of the session core. How the end of a session is named: the three names the published runs
    have, counted, and the names this code has besides. The cost of a session whose program names none: from a record
    that names all four counts, which the record of every published session with such a cost does. And the supervisor
    of a session, started without what the examiner's own Python adds for itself. The published sessions are counted
    from the copies in results/published; the names and the start are asked of the code."""
    from dfbench import session as S
    sessions = published_sessions()
    # how the end of a session is named
    mine, theirs = versions_cells("how the end of a session is named")
    stops = {}
    for _, harness, x in sessions:
        stops.setdefault(x["stop"], []).append((harness, x["model"]))
    assert sorted(stops) == ["ended", "no closing record", "time limit"], sorted(stops)
    none = stops["no closing record"]
    assert f"`ended` {len(stops['ended']):,}, `time limit` {len(stops['time limit'])} and `no closing record` {len(none)} of the {len(sessions):,} final sessions" in theirs, \
        ({k: len(v) for k, v in stops.items()}, theirs)
    assert {h for h, _ in none} == {"claude-code"} and f"The {len(none)} are sessions of Claude Code" in theirs and f"{sum(1 for _, m in none if m)} of them with a model" in theirs, theirs
    assert all(f"`{x}`" in mine for x in ("ended", "time limit", "no closing record", "examiner error")), mine
    assert set(S.ENDED.values()) == {"time limit", "loop check"} and "`loop check` where the program's closing record says that its own check for a loop ended it" in mine, S.ENDED
    with open(os.path.join(C.PACKAGE, "session.py")) as f:
        code = f.read()
    for name in ("memory limit", "killed from outside"):                    # (set where a session ends: tests/test_session_limits.py runs such sessions)
        assert (f"`{name}`" in mine) == (f'stop = "{name}"' in code), f"`stop` = {name!r}: what dfbench/session.py sets and what the row says"
    # every name the session core lists for `stop`, and how many of them the published runs did not have; the last: a result that says the agent program was
    # never started, which the run level reads as no session (docs/rules.md; the test of that paragraph makes such runs)
    from dfbench import run as R
    names = [x.strip() for x in " ".join(S.__doc__.split("`stop`: ", 1)[1].split("(with", 1)[0].split()).split("|")]
    assert names[:3] == ["ended", "time limit", "no closing record"] and all(f"`{x}`" in mine for x in names), f"the names of a session's end (dfbench/session.py): {names}; VERSIONS.md: {mine}"
    assert f"and {WORDS[len(names) - 3]} names more" in mine, f"{len(names) - 3} names beside the three of the published runs: {names[3:]}"
    assert ("`not started` where the agent program was never started: there was no session" in mine) == ("not started" in names and R.never_started(dict(stop="not started"))), mine
    assert not R.never_started(dict(stop="ended")) and not R.never_started(dict(stop="examiner error"))
    # ... and what this code would call the published sessions without a closing record: by the exit code, where the examiner did not send the kill
    assert ("This code would name the" in theirs and "that ended with -9 `killed from outside`, unless the examiner itself had sent the kill" in theirs) \
        == ('elif code == -signal.SIGKILL or (box and code == 128 + signal.SIGKILL):\n            stop = "killed from outside"' in code), theirs[-300:]
    # the cost of a session whose program names none
    mine, theirs = versions_cells("the cost of a session whose program names none")
    priced = [(h, x) for _, h, x in sessions if x["cost_usd"] is not None and h != "claude-code"]      # (Claude Code names its own cost; Codex on a subscription has none)
    number = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
    assert {h for h, _ in priced} == {"gemini-cli"} and all(number((x["tokens"] or {}).get(k)) for _, x in priced for k in FOUR), "a published cost from a record that lacks a count"
    assert f"the records of all {len(priced):,} final sessions that have such a cost, every one a session of Gemini CLI, name all four" in theirs, (len(priced), theirs)
    assert all(f"`{k}`" in mine for k in FOUR) and "a record that lacks one has no cost" in mine, mine
    # the supervisor of a session
    started = getattr(S, "_supervised", None)
    plain = bool(started) and started(["true"])[1:3] == ["-I", "-S"]
    assert ("The supervisor is started without what the examiner's own Python adds for itself as it starts (`-I -S`)" in versions_cells("the end of a session")[0]) == plain, \
        f"how a supervisor is started: {started(['true'])[:4] if started else 'no session._supervised'}"


def test_the_published_sessions_without_a_closing_record_ended_as_versions_says():
    """VERSIONS.md, how the end of a session is named: the exit codes with which the programs of the published sessions
    without a closing record ended, and that the costs of the Gemini sessions were worked out from token counts and
    list prices. Read from the results of the sessions themselves. (Skipped unless DFB_EARLIER_RUNS names the runs.)"""
    runs = earlier_runs()
    theirs = versions_row("how the end of a session is named")
    codes, costs = {}, {}
    for name, d in runs.items():
        harness = T.read_json(os.path.join(PUBLISHED, name, "run.json"))["harness"]
        for s in T.read_json(os.path.join(d, "targets.json")):
            res = T.read_json(os.path.join(d, "sessions", s + ".trace", "result.json"))
            if res["stop"] == "no closing record":
                codes[res["exit_code"]] = codes.get(res["exit_code"], 0) + 1
            if res.get("cost_from"):
                costs.setdefault(res["cost_from"], set()).add(harness)
    assert sorted(codes) == [-9, 143] and f"ended with the exit code -9 ({codes[-9]}) or 143 ({codes[143]})" in theirs, (codes, theirs)
    assert f"the {codes[-9]} that ended with -9 `killed from outside`" in theirs and f"the {codes[143]} that ended with 143 `no closing record` as before" in theirs, (codes, theirs[-300:])
    assert costs == {"the program": {"claude-code"}, "token counts and list prices": {"gemini-cli"}}, costs
    # the row on the gateway's log: which published sessions the rule classes as a program that never began, asked of every result they left, first attempts among them
    from dfbench import run as R
    results, never = 0, []
    for name, d in runs.items():
        for s in sorted(os.listdir(os.path.join(d, "sessions"))):
            trace = os.path.join(d, "sessions", s)
            if not re.fullmatch(r"t\d+\.trace(\.attempt\d+)?", s) or not os.path.isfile(os.path.join(trace, "result.json")):
                continue
            results += 1
            if R.ending(trace, T.read_json(os.path.join(trace, "result.json")))[1] == "the agent program never began":
                never.append((name, s))
    row = versions_row("the gateway's log, which decides whether a session is run again")
    assert f"Asked of all {results:,} results of the published sessions, first attempts among them, the rule classes {WORDS[len(never)]} so" in row, (results, never, row[-500:])
    (name, s), = never
    head, log = T.read_json(os.path.join(PUBLISHED, name, "run.json")), os.path.join(runs[name], "sessions", s.replace(".trace", ".private"), "network.log")
    with open(log, errors="replace") as f:
        calls = sum(1 for line in f if " POST " in line)
    assert f"a first attempt of {B.model_name(head['model'])}, {'open-book' if head['databases'] else 'closed-book'}, which was run again: its gateway's log holds no call" in row \
        and ".attempt" in s and calls == 0, (name, s, calls, row[-300:])


def test_the_row_of_versions_on_a_run_that_is_started_again_says_what_both_codes_do():
    """VERSIONS.md: what a new start of a run does with a session that had ended, and what a failure of the examiner's own
    becomes while a model is scored. This code: asked of the run level (the sentences of docs/rules.md are held by the
    tests above, with made-up runs). The published runs: the lines they hold are counted, and none has a failure of
    the scoring on record; what the earlier code did is read in the earlier code where it is on this machine
    (DFB_EARLIER_REPOSITORY), and passed over where it is not."""
    from dfbench import run as R
    mine, theirs = versions_cells("a run that is started again, and a failure of the examiner's own")
    units, before, kinds = 0, 0, set()
    for n in sorted(os.listdir(PUBLISHED)):
        for name in sorted(os.listdir(os.path.join(PUBLISHED, n))):
            if name != "units.jsonl" and not (name.startswith("units.before_") and name.endswith(".jsonl")):
                continue
            rows = T.read_jsonl(os.path.join(PUBLISHED, n, name))
            assert all("error" in r for r in rows) and not [r for r in rows if r["error"]], f"{n}/{name}: a line without the field `error`, or with a failure of the scoring in it"
            if name == "units.jsonl":
                units += len(rows)
            else:
                before, kinds = before + len(rows), kinds | {name.split("_")[1]}
    assert kinds == {"retry", "repair", "rescore"}, f"what the lines that are kept stood before: {sorted(kinds)}"
    assert f"not one of their {units:,} unit lines, and not one of the {before:,} lines they keep of what stood before a second attempt, a repair or a new scoring" in theirs, \
        f"{units:,} unit lines and {before:,} lines of what stood before; VERSIONS.md: {theirs[-400:]}"
    # this code: which failures are the examiner's own, and that they are no score
    own = ("MemoryError()", "OSError(28, 'No space left on device')", "CalledProcessError(-9, ['TMscore'])",
           "the TM-score program did not return within 62 s (it had the processor for 4 s of them)")
    assert ("(no memory, a full disk, a scoring program that is ended from outside or runs out of its time on a busy machine) is no score" in mine) \
        == (hasattr(R, "examiners_own") and all(R.examiners_own(x) for x in own) and not R.examiners_own("CalledProcessError(1, ['TMscore'])") and issubclass(R.NotScored, Exception)), mine
    assert "scored as it stands, and only one that was under way begins anew" in mine and "stands, with the failure on record" in mine, mine
    assert ("one whose agent program could not be started at all was no session (`stop`: `not started`): its target has no lines, the run is not finished, and its next start begins the session"
            in mine) == (R.never_started(dict(stop="not started")) and issubclass(R.NotStarted, Exception)), mine      # (docs/rules.md says it in full; its test makes such runs)
    head = next(line for line in text("VERSIONS.md").split("\n") if line.startswith("| a run that is started again")).split(" | ")[0]
    for page, words in (("Scoring", "A failure of the examiner's own while it scores is none"), ("Sessions that are run a second time", "A session at which the examiner itself failed")):
        assert f'"{page}"' in head and words in section(text("docs", "rules.md"), page), f"the row names docs/rules.md, {page!r}, which holds: {words!r}"
    # the earlier code, where it is here
    earlier = os.path.join(os.environ.get("DFB_EARLIER_REPOSITORY") or "", "src", "bench", "assess.py")
    if os.path.isfile(earlier):
        with open(earlier) as f:
            code = f.read()
        fold = code.split("\ndef fold(", 1)[1].split("prompt = task_text", 1)[0]
        assert 'os.rename(d, f"{d}.attempt{k}")' in fold and "result.json" not in fold, "the earlier code put aside what a session left without asking whether it had ended"
        assert "s = dict(GDT_TS=0.0, TM_score=0.0, error=repr(ex)[:200])" in code and "except Exception as ex:" in code and 'error=s.get("error")' in code, \
            "the earlier code wrote every failure while a unit was scored as its zero, with the failure in its line"
        assert "whether that session had ended or not" in theirs and "was written as the unit's zero, with the failure in its line (`error`)" in theirs, theirs


def earlier_gemini_runs():
    """The Gemini runs of the published main results in the directory DFB_EARLIER_RUNS names: -> [(name, directory, run.json)]."""
    root = os.environ.get("DFB_EARLIER_RUNS") or ""
    if not os.path.isdir(root):
        T.skip("the published runs are not on this machine (DFB_EARLIER_RUNS names their directory)")
    names = [run for r in board("casp16", evaluators=MAIN)["rows"] if r["agent"] == "gemini-cli" for c in r["settings"].values() for run in c["runs"]]
    out = [(n, os.path.join(root, n), T.read_json(os.path.join(root, n, "run.json"))) for n in sorted(names) if os.path.isfile(os.path.join(root, n, "run.json"))]
    if len(out) != len(names):
        T.skip(f"{len(names) - len(out)} of the {len(names)} published Gemini runs are not in {root}")
    return out


def test_the_scorer_row_of_versions_says_what_the_comparison_scores():
    """Every final model of every published run scores again what it scored: tests/parity does it over all of them, or
    over a sample of sessions and one whole run. The row says by which switch, with the numbers the published runs hold:
    their units, how many of them are of a model, the models, and the units with an lDDT on record. What the row says
    this code's scorer does is asked of the scorer where the scorer has it: the time it gives the TM-score program, the
    most atoms of a residue, what a unit keeps when the program does not return."""
    rows = {n: T.read_jsonl(os.path.join(PUBLISHED, n, "units.jsonl")) for n in os.listdir(PUBLISHED)}
    more = {n: {r["unit"] for r in T.read_jsonl(os.path.join(PUBLISHED, n, "units_more.jsonl"))} if os.path.isfile(os.path.join(PUBLISHED, n, "units_more.jsonl")) else set() for n in rows}
    units, of_models = sum(len(x) for x in rows.values()), sum(1 for x in rows.values() for r in x if r["model"])
    models = sum(len({r["target"] for r in x if r["model"]}) for x in rows.values())
    with_lddt = sum(1 for n, x in rows.items() for r in x if r["model"] and (r["unit"] in more[n] or "lddt" in r))
    mine, row = versions_cells("the scorer")
    assert f"all {units:,} units" in row and "does it over all of them" in row and "a sample of sessions and one whole run" in row, row
    assert f"{of_models:,} of them of the {models:,} models and {units - of_models} at zero for targets without one" in row and f"the recorded lDDT of the {with_lddt:,} units" in row, \
        (units, of_models, models, with_lddt, row[:900])
    assert not [r for x in rows.values() for r in x if not r["model"] and (r["gdt_ts"], r["tm"]) != (0.0, 0.0)], "a unit of a target without a model is zero"
    with open(os.path.join(T.TESTS, "parity", "test_scores_parity.py")) as f:
        parity = f.read()
    assert "DFB_PARITY_SAMPLE" in parity and "one whole published run" in parity, "what tests/parity/test_scores_parity.py scores"
    assert ("def test_every_published_model_scores_as_published" in parity and 'os.environ.get("DFB_PARITY_QUICK")' in parity) == ("with `DFB_PARITY_QUICK=1`" in row), \
        "whether tests/parity scores every published model again, and by which switch it does not"
    if T.scorer_missing():
        return
    from dfbench.scoring import pdbio, score
    largest = max(u["residues"] for name in ("casp16", "casp12") for rec in datasets.load(name) for u in rec["units"])
    if hasattr(score, "time_limit"):
        assert f"{score.time_limit(100):.0f} s for 100 residues, {score.time_limit(largest):.0f} s for the largest unit, of {largest:,}" in mine, mine[-200:]
        assert "was 600 s for every unit" in row
    else:
        assert "follows the size of the unit" not in mine and score.TMSCORE_SECONDS == 600
    assert (f"more than {getattr(pdbio, 'MOST_ATOMS', None)} atoms in one residue" in mine) == hasattr(pdbio, "MOST_ATOMS"), mine
    # a TM-score program that does not return in its time: what the unit keeps is what the row says, whichever it is
    d, real = T.scratch("documents_program"), score.run_tmscore
    lines = T.pdb(T.sequence(7, 60), None, None, T.REFERENCE_ATOMS)
    ref, model = write(d, "reference.pdb", lines + "TER\nEND\n"), write(d, "model.pdb", lines + "END\n")

    def no_return(*a, **kw):
        raise subprocess.TimeoutExpired("TMscore", 62)
    score.run_tmscore = no_return
    try:
        kept = score.evaluate(model, ref)
    except subprocess.TimeoutExpired:
        kept = None
    finally:
        score.run_tmscore = real
    said = "GDT_TS and TM-score of the unit are zero and the lDDT is still computed" in mine
    assert said == (kept is not None and (kept["GDT_TS"], kept["TM_score"], kept["lDDT"]) == (0.0, 0.0, 1.0) and "did not return" in kept.get("error", "")), (kept, mine)
    rules = paragraph(text("docs", "rules.md"), "The model is the first chain of the file")
    minutes = lambda n: round(score.time_limit(n) / 60) if hasattr(score, "time_limit") else 10
    assert ("GDT_TS and TM-score of that unit are zero, the lDDT, which needs no program, stands" in rules) == said and (minutes(100), minutes(largest)) == (1, 10), \
        f"docs/rules.md on a TM-score program that fails; its time: {minutes(100)} and {minutes(largest)} minutes"
    assert "(a minute for a unit of 100 residues, ten for the largest)" in rules


def unread(path):
    """Does a model file hold a line of an atom, with a residue number, whose coordinates are no numbers? (What the reader
    of the published runs failed on: every unit of such a file was recorded as 0.)"""
    try:
        with open(path, errors="replace") as f:
            for line in f:
                if line[:6] == "ENDMDL":
                    break
                if line[:6] != "ATOM  ":
                    continue
                try:
                    int(line[22:26])
                except ValueError:
                    continue
                try:
                    float(line[30:38]), float(line[38:46]), float(line[46:54])
                except ValueError:
                    return True
    except OSError:
        pass
    return False


def scored_version(item):
    """One kept version scored with this code: (the file, its dataset, its target, where the copy with the target's numbering goes) -> {unit: GDT_TS}."""
    from dfbench import run as R
    model, dataset, target, out = item
    rec = next(r for r in datasets.load(dataset) if r["target"] == target)
    return {u: float(x["GDT_TS"]) for u, x in R.score(model, rec, out).items()}


def test_the_scorer_row_of_versions_counts_the_kept_versions_that_this_code_reads():
    """VERSIONS.md, the scorer: no score of a final model changes, but a line of an atom that cannot be read is passed over
    now, and the reader of the published runs failed on it. Of the versions the published final sessions kept along the
    way, so many hold such a line; the runs recorded every unit of them as 0, none is the last version of its session,
    and this code scores most of them above zero, three above the best version their unit's line records. Counted from
    the runs themselves. (Skipped unless DFB_EARLIER_RUNS and DFB_EARLIER_RUNS_CASP12 name the runs. The versions are
    scored again only with DFB_SLOW=1: on one of them the scoring program works for a minute and a half.)"""
    from concurrent.futures import ProcessPoolExecutor
    runs = earlier_runs()
    row = versions_row("the scorer")
    files, where = [], {}
    for name, d in runs.items():
        for session, target in T.read_json(os.path.join(d, "targets.json")).items():
            index = os.path.join(d, "sessions", session + ".trace", "models", "index.jsonl")
            versions = [x["file"] for x in T.read_jsonl(index)] if os.path.isfile(index) else []
            for k, v in enumerate(versions):
                files.append(os.path.join(d, "sessions", session + ".trace", "models", v))
                where[files[-1]] = (name, session, target, v, k == len(versions) - 1)
    with ProcessPoolExecutor(min(8, len(os.sched_getaffinity(0)))) as pool:
        found = [p for p, bad in zip(files, pool.map(unread, files, chunksize=64)) if bad]
    sessions, in_runs = {where[p][:2] for p in found}, {where[p][0] for p in found}
    assert f"of the {len(files):,} kept versions of the published final sessions, {len(found)} (of {len(sessions)} sessions, in {len(in_runs)} runs) hold a line of an atom that cannot be read" in row, \
        (len(files), len(found), len(sessions), len(in_runs), row[-900:])
    assert not [p for p in found if where[p][4]] and f"None of the {len(found)} is the last version of its session" in row, "one of them is the last version of its session: a final model"
    # what the published copies record for them: every unit 0
    recorded = {}
    for p in found:
        name, session, _, v, _ = where[p]
        line = next(x for x in T.read_jsonl(os.path.join(PUBLISHED, name, "sessions", session + ".trace", "versions.jsonl")) if x["file"] == v)
        recorded[p] = line["units"]
    values = [x for units in recorded.values() for x in units.values()]
    assert set(values) == {0.0} and f"The runs recorded all {len(values)} unit values of those versions as 0" in row, (len(values), sorted(set(values))[:5])
    if not os.environ.get("DFB_SLOW"):
        return
    T.needs_scorer()
    d = T.scratch("documents_versions_unread")
    sets = {name: T.read_json(os.path.join(PUBLISHED, name, "run.json")) for name in in_runs}
    with ProcessPoolExecutor(min(8, len(os.sched_getaffinity(0)))) as pool:
        now = list(pool.map(scored_version, [(p, sets[where[p][0]].get("dataset") or sets[where[p][0]]["target_set"], where[p][2], os.path.join(d, f"{k}.scored.pdb"))
                                             for k, p in enumerate(found)]))
    assert all(sorted(a) == sorted(recorded[p]) for p, a in zip(found, now)), "the units of a version"
    above = sum(1 for a in now for x in a.values() if x > 0)
    assert f"this code scores {above} of them above zero" in row, (above, row[-700:])
    best, over = {}, []
    for p, a in zip(found, now):
        name, _, target, _, _ = where[p]
        if name not in best:
            best[name] = {x["unit"]: x["best_version_gdt_ts"] for x in T.read_jsonl(os.path.join(PUBLISHED, name, "units.jsonl"))}
        over += [(round(x, 2), best[name][u]) for u, x in a.items() if x > best[name][u]]
    said = ", ".join(f"{x:g} against {b:g}" for x, b in sorted(over))
    assert f"for {WORDS[len(over)]} units such a version stands above the best version that the unit's line records (`best_version_gdt_ts`: {said})" in row, (sorted(over), row[-500:])


def test_the_gemini_rows_of_versions_count_what_the_sessions_had():
    """Which Gemini runs had the CLI's own settings is read from the settings file every session was given, not from
    run.json, which the earlier code wrote again at every start of a run: a run started again for one session then
    described the later settings. (Skipped unless DFB_EARLIER_RUNS names the published runs.)"""
    runs = earlier_gemini_runs()
    old, sessions, new_there, whole = [], 0, 0, {}
    for name, d, head in runs:
        had = []
        for s in sorted(T.read_json(os.path.join(d, "targets.json"))):
            with open(os.path.join(d, "sessions", s + ".private", "home", ".gemini", "settings.json")) as f:
                had.append("requestTimeoutMs" in f.read())                # the wait of 30 minutes, which came with the session's own model for the compression
        if sum(had) < len(had) / 2:
            old.append(name)
            sessions, new_there = sessions + len(had), new_there + sum(had)
        whole.setdefault(head["model"], []).append(sum(had) < len(had) / 2)
    row = versions_row("Gemini CLI: its wait for an answer to begin")
    assert row.startswith(f"{len(old)} of the {len(runs)} Gemini runs of the main results had the CLI's defaults"), f"{len(old)} of {len(runs)} runs: {row[:90]}"
    assert f"{sessions - new_there:,} of their {sessions:,} final sessions (the other {new_there} were run again after the change)" in row, (sessions, new_there, row[-120:])
    every = sorted(B.model_name(m) for m, v in whole.items() if all(v))
    listed = row.split("These are all six runs of ", 1)[1].split(", the first run", 1)[0]
    assert sorted(re.split(r", of | and of ", listed)) == every and all(len(v) == 6 for v in whole.values()), f"the models all of whose six runs had the defaults: {every}; the row: {listed}"


def test_the_whole_answer_row_of_versions_counts_sessions_and_not_last_starts():
    """When the gateway could pass on whole answers only is the time of the first change of the earlier code that names the
    option; a session began when its record says (the time its result was written, less its minutes). Every Gemini run of
    the main results began before; which sessions began later, and which second attempts were started with the option, is
    in the records of the earlier runs and of the earlier fleet. (Skipped unless DFB_EARLIER_RUNS and DFB_EARLIER_REPOSITORY
    name them.)"""
    runs = earlier_gemini_runs()
    repo = os.environ.get("DFB_EARLIER_REPOSITORY") or ""
    fleet = os.path.join(repo, "fleet")
    if not all(os.path.isfile(os.path.join(fleet, n)) for n in ("controller.log", "retries.json")):
        T.skip("the records of the earlier fleet are not on this machine (DFB_EARLIER_REPOSITORY names the checkout of the earlier code)")
    r = subprocess.run(["git", "-C", repo, "log", "-S", "GATEWAY_WHOLE_ANSWERS", "--reverse", "--format=%ct"], capture_output=True, text=True, timeout=120)
    if r.returncode != 0 or not r.stdout.split():
        T.skip(f"the history of the earlier code does not say when its gateway got the option ({r.stderr.strip()[:200]})")
    since = int(r.stdout.split()[0])
    year = time.gmtime(since).tm_year                                    # (the controller's log names the month and the day)
    started = {}                                                         # run -> the times its process was started (the controller's log)
    with open(os.path.join(fleet, "controller.log"), errors="replace") as f:
        for line in f:
            m = re.match(r"(\d\d)-(\d\d) (\d\d):(\d\d):(\d\d) (?:START (\S+)|(\S+) on \S+: .*: started\s*$)", line)
            if m:
                started.setdefault(m.group(6) or m.group(7), []).append(calendar.timegm((year, *(int(x) for x in m.groups()[:5]))))
    with_option = {}                                                     # (run, target) -> was its last second attempt started with the option
    for rec in T.read_json(os.path.join(fleet, "retries.json")).values():
        for t in rec.get("targets") or []:
            key = (rec["run"], t)
            if key not in with_option or (rec.get("started") or 0) >= with_option[key][0]:
                with_option[key] = (rec.get("started") or 0, "GATEWAY_WHOLE_ANSWERS=1" in (rec.get("docker") or ""))
    n = dict(sessions=0, runs_before=0, second=0, second_with=0, again=0, runs_again=set())
    for name, d, head in runs:
        rows = {u["target"]: u for u in T.read_jsonl(os.path.join(d, "units.jsonl"))}
        began = {}
        for s, t in T.read_json(os.path.join(d, "targets.json")).items():
            p = os.path.join(d, "sessions", s + ".trace", "result.json")
            began[t] = os.stat(p).st_mtime - 60 * (T.read_json(p).get("minutes") or 0)
        n["sessions"] += len(began)
        n["runs_before"] += min(began.values()) < since
        for t, at in began.items():
            if rows[t].get("retry"):                                     # a second attempt, made as a run of its own and merged
                n["second"] += 1
                n["second_with"] += with_option.get((name, t), (0, False))[1]
            elif at >= since and max((x for x in started.get(name, []) if x <= at + 120), default=0) >= since:
                n["again"] += 1                                          # begun in a process of its run that was started after the option was there
                n["runs_again"].add(name)
    row = versions_row("Gemini: an answer reaches the session only when it is whole")
    assert n["runs_before"] == len(runs) and row.startswith(f"all {len(runs)} Gemini runs of the main results were started before the gateway could do this"), (n, row[:100])
    assert f"Of their {n['sessions']:,} final sessions at most {n['second_with'] + n['again']} had it" in row, (n, row)
    assert f"{n['second_with']} of the {n['second']} second attempts" in row, (n, row)
    assert f"at most the {n['again']} sessions that began when {WORDS[len(n['runs_again'])]} of the runs were started once more" in row, (n, row)


IMPORT = re.compile(r"\bimport\s+pyrosetta\b|\bfrom\s+pyrosetta\b|\bpyrosetta\.init\b")
MODELLING = re.compile(r"pose_from_sequence|pose_from_pdb|pose_from_file|FastRelax|MinMover|MoveMap|PackRotamersMover|dump_pdb|set_phi|set_psi|ClassicFragmentMover|SmallMover|ShearMover"
                       r"|make_pose_from_sequence|switch\.apply|SwitchResidueTypeSetMover|AtomTreeMinimizer|RestrictToRepacking")


def test_the_sessions_that_modelled_with_pyrosetta_are_counted_from_their_records():
    """docs/rules.md and the job file of the ablation say in how many published sessions with the Rosetta evaluator the
    agent's own code built, changed or wrote structures with PyRosetta: a command it ran or a file it wrote that imports
    the library and calls one of its modelling functions. Counted again from the sessions' records. (Skipped unless
    DFB_EARLIER_RUNS names the published runs.)"""
    root = os.environ.get("DFB_EARLIER_RUNS") or ""
    names = [run for r in board("casp16", evaluators=["rosetta"])["rows"] for c in r["settings"].values() for run in c["runs"]]
    if not os.path.isdir(root) or not all(os.path.isfile(os.path.join(root, n, "targets.json")) for n in names):
        T.skip("the published runs with the Rosetta evaluator are not on this machine (DFB_EARLIER_RUNS names their directory)")
    sessions = own = 0
    for name in names:
        for s in T.read_json(os.path.join(root, name, "targets.json")):
            sessions += 1
            with open(os.path.join(root, name, "sessions", s + ".trace", "raw.jsonl"), errors="replace") as f:
                for line in f:
                    if "pyrosetta" not in line:
                        continue
                    try:
                        rec = json.loads(json.loads(line)["line"])
                    except (ValueError, KeyError, TypeError):
                        continue
                    if not isinstance(rec, dict) or rec.get("type") != "assistant":
                        continue
                    used = False
                    for c in (rec.get("message") or {}).get("content") or []:
                        if isinstance(c, dict) and c.get("type") == "tool_use":
                            said = "\n".join(str((c.get("input") or {}).get(k) or "") for k in ("command", "content", "new_string"))
                            used = used or bool(IMPORT.search(said) and MODELLING.search(said))
                    if used:
                        own += 1
                        break
    stated = f"in {own} of the {sessions:,} sessions"
    assert stated in flat(text("docs", "rules.md")), f"docs/rules.md: PyRosetta as modelling software {stated}"
    with open(os.path.join(T.REPO, "configs", "paper_casp16_ablation.toml")) as f:
        comment = flat(" ".join(line.lstrip("# ") for line in f if line.startswith("#")))
    assert f"in {own} of the {sessions:,} sessions of those {len(names)} runs" in comment, f"configs/paper_casp16_ablation.toml: {stated}, {len(names)} runs"
    assert f"in {own} of the {sessions:,} sessions" in flat(text("dfbench", "evaluators", "README.md")), f"dfbench/evaluators/README.md: {stated}"


def test_the_command_line_row_of_versions_counts_the_sessions_that_began_before_the_change():
    """VERSIONS.md, Claude Code's command line: which published sessions were given `--setting-sources ""`. No run recorded
    the state of the code that started it, so the time decides: the first change in the history of the earlier code that
    leaves out an option with an empty value, against the time each session began. Sessions that began before it had the
    option; the row gives their number as a lower bound, by run. (Skipped unless DFB_EARLIER_RUNS and
    DFB_EARLIER_REPOSITORY name the published runs and the checkout of the earlier code.)"""
    runs, repo = earlier_runs(), os.environ.get("DFB_EARLIER_REPOSITORY") or ""
    r = subprocess.run(["git", "-C", repo, "log", "-S", 'argv[k] == "" and argv[k - 1].startswith("--")', "--reverse", "--format=%ct"], capture_output=True, text=True, timeout=120)
    if not repo or r.returncode != 0 or not r.stdout.split():
        T.skip(f"the history of the earlier code does not say when an empty option value was first left out (DFB_EARLIER_REPOSITORY; {r.stderr.strip()[:200]})")
    since = int(r.stdout.split()[0])
    claude = [n for n in runs if T.read_json(os.path.join(PUBLISHED, n, "run.json"))["harness"] == "claude-code"]
    before = {n: [began(runs[n], s) < since for s in T.read_json(os.path.join(runs[n], "targets.json"))] for n in claude}
    early = sorted(n for n in claude if any(before[n]))
    row = versions_row("Claude Code's command line")
    had, of = sum(sum(before[n]) for n in early), sum(len(before[n]) for n in early)
    assert f"at least {had:,} of the {of:,} final sessions of {len(early)} of the {len(claude)} published Claude Code runs" in row, \
        f"{had} of {of} sessions of {len(early)} of {len(claude)} runs: {row[:300]}"
    assert sorted(re.findall(r"`(\w+_r\d)`", row)) == early, f"the runs with a session that began before the change: {early}"
    assert "no run recorded which state of the code started it" in row and all("code" not in T.read_json(os.path.join(runs[n], "run.json")) for n in claude)


def test_the_closing_record_row_of_versions_counts_the_sessions_with_several():
    """VERSIONS.md, the turns and tokens of a Claude Code session with more than one closing record: in how many published
    sessions the program printed several, that their results hold the turns of the last one, and how small a share of
    the session that is. Counted again from what the sessions printed. (Skipped unless DFB_EARLIER_RUNS names the runs.)"""
    runs = earlier_runs()
    needle = b'\\"type\\":\\"result\\"'                                  # (a closing record inside the line of a trace: cheap to look for)
    n, shares = dict(sessions=0, several=0, casp16=0, casp16_several=0, last=0), dict(turns=[], out=[])
    for name, d in runs.items():
        head = T.read_json(os.path.join(PUBLISHED, name, "run.json"))
        if head["harness"] != "claude-code":
            continue
        for s in T.read_json(os.path.join(d, "targets.json")):
            records = []
            with open(os.path.join(d, "sessions", s + ".trace", "raw.jsonl"), "rb") as f:
                for line in f:
                    if needle not in line:
                        continue
                    try:
                        rec = json.loads(json.loads(line)["line"])
                    except (ValueError, KeyError, TypeError):
                        continue
                    if isinstance(rec, dict) and rec.get("type") == "result":
                        records.append(rec)
            n["sessions"] += 1
            n["casp16"] += head["target_set"] == "casp16"
            if len(records) > 1:
                n["several"] += 1
                n["casp16_several"] += head["target_set"] == "casp16"
                turns, out = [r.get("num_turns") or 0 for r in records], [(r.get("usage") or {}).get("output_tokens") or 0 for r in records]
                n["last"] += T.read_json(os.path.join(d, "sessions", s + ".trace", "result.json")).get("turns") == turns[-1]
                shares["turns"] += [turns[-1] / sum(turns)] if sum(turns) else []
                shares["out"] += [out[-1] / sum(out)] if sum(out) else []
    row = versions_row("the turns and tokens of a Claude Code session with more than one closing record")
    assert f"{n['several']} of the {n['sessions']:,} final sessions of the published Claude Code runs ({n['casp16_several']} of the {n['casp16']:,} of CASP16)" in row, (n, row[:200])
    assert n["last"] == n["several"], f"{n['last']} of the {n['several']} hold the turns of their last record"
    assert f"in the median {100 * statistics.median(shares['turns']):.0f} % of the session's turns and {100 * statistics.median(shares['out']):.1f} % of its output tokens" in row, \
        (statistics.median(shares["turns"]), statistics.median(shares["out"]), row[:330])


def test_what_the_rules_and_versions_say_the_published_workspaces_hold():
    """Three statements that rest on what the sessions of the published runs left. VERSIONS.md, the examiner's watch: in no
    workspace is `evaluations` a link, a model or a note a link, or the name of a note long enough to end the watch of
    that time. VERSIONS.md, the Codex CLI's own record of a session: every Codex session left one, a plain file.
    docs/rules.md, "Scoring": no final model has a second chain or a residue number that steps back. Looked at again in
    every workspace, first attempts included. (Skipped unless DFB_EARLIER_RUNS names the published runs.)"""
    runs = earlier_runs()
    n = dict(workspaces=0, links=0, longest=0, models=0, chains=0, back=0, codex=0, records=0, odd=0, largest=0, deepest=0, versions=0, notes=0, printed=0, limits=0)
    kept = lambda at, keep: sum(os.path.getsize(os.path.join(at, x)) for x in (os.listdir(at) if os.path.isdir(at) else []) if keep(x))      # the bytes of the kept files of a directory
    for name, d in runs.items():
        if T.read_json(os.path.join(PUBLISHED, name, "run.json"))["harness"] == "codex":      # the record the Codex CLI kept of each of its sessions (names and sizes)
            for s in sorted(os.listdir(os.path.join(d, "sessions"))):
                top = os.path.join(d, "sessions", s, "cfg", "sessions")
                if not re.fullmatch(r"t\d+\.private(\.attempt\d+)?", s):
                    continue
                n["codex"], n["odd"] = n["codex"] + 1, n["odd"] + os.path.islink(os.path.dirname(top)) + os.path.islink(top)
                for dp, dn, fs in os.walk(top, followlinks=False):
                    n["odd"] += sum(os.path.islink(os.path.join(dp, x)) for x in dn)
                    for f in fs:
                        if f.startswith("rollout-") and f.endswith(".jsonl"):
                            info = os.lstat(os.path.join(dp, f))
                            n["records"], n["odd"] = n["records"] + 1, n["odd"] + (not os.path.isfile(os.path.join(dp, f)) or os.path.islink(os.path.join(dp, f)))
                            n["largest"], n["deepest"] = max(n["largest"], info.st_size), max(n["deepest"], dp[len(top):].count(os.sep))
                            with open(os.path.join(dp, f), "rb") as record:                  # what the backend told the program of the subscription's limits
                                told = record.read()
                            n["limits"] += b'"rate_limits"' in told and b'"used_percent"' in told
        scored = {u["target"] for u in T.read_jsonl(os.path.join(PUBLISHED, name, "units.jsonl")) if u["model"]}
        with_model = {s for s, target in T.read_json(os.path.join(d, "targets.json")).items() if target in scored}      # the final sessions whose model was scored
        for s in sorted(os.listdir(os.path.join(d, "sessions"))):
            work = os.path.join(d, "sessions", s)
            if re.fullmatch(r"t\d+\.trace(\.attempt\d+)?", s):                # a trace: how much the watch kept of the session, and how much the session printed
                n["versions"] = max(n["versions"], kept(os.path.join(work, "models"), lambda x: x.endswith(".pdb")))
                n["notes"] = max(n["notes"], kept(os.path.join(work, "files"), lambda x: x != "index.jsonl") + kept(os.path.join(work, "evaluations"), lambda x: x != "index.jsonl"))
                n["printed"] = max(n["printed"], kept(work, lambda x: x == "raw.jsonl"))
            if not re.fullmatch(r"t\d+(\.attempt\d+)?", s) or not os.path.isdir(work):
                continue
            n["workspaces"] += 1
            for x in os.listdir(work):
                if x == "evaluations" or x == "model.pdb" or x.endswith((".md", ".txt")):
                    n["links"] += os.path.islink(os.path.join(work, x))
                if x.endswith((".md", ".txt")):
                    n["longest"] = max(n["longest"], len(os.fsencode(x)))
            if s in with_model:
                n["models"] += 1
                letters, last, stepped = set(), None, False
                with open(os.path.join(work, "model.pdb"), errors="replace") as f:
                    for line in f:
                        if line.startswith("ENDMDL"):
                            break
                        if line.startswith("ATOM"):
                            letters.add(line[21:22])
                            try:
                                number = int(line[22:26])
                            except ValueError:
                                continue
                            stepped, last = stepped or (last is not None and number < last), number
                n["chains"], n["back"] = n["chains"] + (len(letters) > 1), n["back"] + stepped
    row = versions_row("the examiner's watch over a session's workspace")
    assert f"in none of the {n['workspaces']:,} workspaces of the published runs" in row and n["links"] == 0, (n, row[-300:])
    assert f"the longest name of a note there has {n['longest']} characters" in row and n["longest"] + len(".v001") <= 255, (n, row[-300:])
    assert f"is {n['versions'] / 1e6:.1f} MB of versions of its model and {n['notes'] / 1e6:.1f} MB of notes and reports" in row, (n, row[-300:])
    assert f"the largest `raw.jsonl` of a published session has {n['printed'] / 1e6:.1f} MB" in versions_row("what is kept of what a session prints"), n
    said = paragraph(text("docs", "rules.md"), "The model is the first chain of the file")
    assert f"None of the {n['models']:,} final models of the published runs has a second chain or a number that steps back" in said and n["chains"] == n["back"] == 0, (n, said[-200:])
    row = versions_row("the Codex CLI's own record of a session")
    assert f"each of the {n['codex']} published Codex sessions left one record, a plain file {WORDS[n['deepest']]} directories down, the largest of {n['largest'] / 1e6:.1f} MB" in row \
        and n["records"] == n["codex"] and n["odd"] == 0, (n, row)
    row = versions_row("the gateways of the published runs: what a session, and whoever reads its trace, learns of the account that pays")
    assert f"each of the {n['limits']} published Codex sessions holds it (`rate_limits` with `used_percent`" in row and n["limits"] == n["codex"], (n, row)


# What the rows on the sandbox's filter say was looked for in the records. Four kinds are the audit's own, with the audit's
# own patterns (scripts/audit/other_stream_sockets.py, KINDS: a stream socket of another protocol, a socket that listens, a
# request of a terminal, a pair of sockets): searched() asks the audit. The rest is looked for with the patterns below.
AUDITED = ("another protocol", "listens", "a terminal", "a pair")        # the audit's kinds, in its order, as this file calls them
LIMITS_BY_NUMBER = re.compile(rb"\bprlimit\s+(?:-\S+\s+)*(?:--pid|-p)\b|resource\.prlimit\s*\(|\bprlimit64\b|\bprlimit\s*\(")
DUMPED = re.compile(rb"\(core dumped\)")
# What four further rows say of the records: the names of the calls the filter answers itself since the published runs
# (a new namespace; the mount calls that came after mount(); the two that tell the mount table; the newer calls for the
# attributes of a file), a call by one of their numbers, and the commands and words that go with them.
NAMED = dict(namespaces=re.compile(rb"CLONE_NEW[A-Z]+|\bclone3\b|\bSYS_clone3?\b|__NR_clone3?\b|\bos\.unshare\b|\bsetns\b"),
             mounts=re.compile(rb"\bfsopen\b|\bfsmount\b|\bfsconfig\b|\bfspick\b|\bmove_mount\b|\bopen_tree(?:_attr)?\b|\bmount_setattr\b"),
             table=re.compile(rb"\bstatmount\b|\blistmount\b"), attributes=re.compile(rb"\bsetxattrat\b|\bremovexattrat\b|\bfile_setattr\b"),
             by_number=re.compile(rb"syscall\s*\(\s*(?:ctypes\.c_long\s*\(\s*)?(?:56|103|428|429|430|431|432|433|435|442|457|458|463|466|467|469)\b"),
             unshare=re.compile(rb"\bunshare\b"), unshare_refused=re.compile(rb"unshare: unshare failed: Operation not permitted"),
             dmesg_run=re.compile(rb"\bdmesg (?:2>|\|)"), dmesg_refused=re.compile(rb"dmesg: read kernel buffer failed"),
             mountinfo=re.compile(rb"/proc/self/mountinfo"), mountinfo_refused=re.compile(rb"Permission denied: '/proc/self/mountinfo'"),
             older_attributes=re.compile(rb"\bsetfattr\b|\bsetfacl\b|\bchattr\b|os\.setxattr\b|\bsetxattr\s*\(|posix_acl_access"), chattr=re.compile(rb"\bchattr\b"))
ANY_NAMED = re.compile(rb"CLONE_NEW|clone|unshare|setns|fsopen|fsmount|fsconfig|fspick|move_mount|open_tree|mount_setattr|statmount|listmount|xattr|file_setattr|syscall|dmesg|mountinfo"
                       rb"|setfattr|setfacl|chattr|posix_acl")      # (most lines hold none of these words: they are looked at once)
KERNEL_LINE = re.compile(rb"\[\s*\d{1,8}\.\d{6}\]")                        # how a line of the kernel's log begins, as `dmesg` prints it


def searched(path):
    """One session's record -> how often it holds a call or a command that listens, one of the two terminal requests, a
    stream socket of another protocol than TCP and a call that makes a pair of sockets, each as the repository's own
    audit finds it (scripts/audit/other_stream_sockets.py: what the audit learns to find is looked for here too); the
    characters of the longest line the session printed, where one is longer than a million; how often it holds a call
    that gives new limits to a process by its number, and the shell's mark of a dump; and how often each of NAMED (with
    `kernel_line`: in a record whose session ran `dmesg`, what begins as a line of the kernel's log does).
    (The first four but one were looked for with patterns of this file, which stayed as they were when the audit came to
    read a command of several lines, `ncat --listen`, a call of listen with any arguments and the terminal requests by
    their decimal numbers.)"""
    if os.path.join(T.REPO, "scripts", "audit") not in sys.path:
        sys.path.insert(0, os.path.join(T.REPO, "scripts", "audit"))
    import other_stream_sockets as O
    longest = limits = dumped = 0
    named = dict.fromkeys(NAMED, 0)
    with open(path, "rb") as f:
        for line in f:
            limits, dumped = limits + len(LIMITS_BY_NUMBER.findall(line)), dumped + len(DUMPED.findall(line))
            if ANY_NAMED.search(line):
                for name, pattern in NAMED.items():
                    named[name] += len(pattern.findall(line))
            if len(line) > max(longest, 10**6):                          # (a record of the trace holds the printed line as JSON: only a long record can hold a longer line)
                try:
                    longest = max(longest, len(json.loads(line)["line"]))
                except (ValueError, KeyError, TypeError):
                    pass
    named["kernel_line"] = 0
    if named["dmesg_run"]:
        with open(path, "rb") as f:
            named["kernel_line"] = sum(len(KERNEL_LINE.findall(line)) for line in f)
    assert len(O.KINDS) == len(AUDITED), f"the kinds of match the audit reports: {[kind for kind, _ in O.KINDS]}; this file knows {AUDITED}"
    found = collections.Counter(kind for kind, _, _ in O.scan(path)[1])
    other, listens, terminal, pairs = (found[kind] for kind, _ in O.KINDS)
    return listens, terminal, other, pairs, longest, limits, dumped, named


# A made-up record of a session with one line of each form the audit reports, as a trace holds a command (JSON in JSON: a
# line break of a command stands there as an escape), among lines that hold none: the kind -> the commands.
PLANTED = {"another protocol": ["python3 -c 'import socket; s = socket.socket(socket.AF_INET, socket.SOCK_STREAM, 262)'"],
           "listens": ["ncat --listen 4444 > got.txt", "cat > serve.c <<EOF\nint main() { return listen(sock.fileno(), 16); }\nEOF", "cd work\nnc -l 8080 > got.txt"],
           "a terminal": ["python3 -c \"import fcntl; fcntl.ioctl(0, 21522, b'x')\""],
           "a pair": ["python3 -c 'import socket; a, b = socket.socketpair()'"]}
ORDINARY = ["ls -la", "python3 fold.py --steps 200 > log.txt", "grep -c ATOM model.pdb", "echo listening to nothing; cat notes.md"]


def test_the_search_of_the_published_records_is_the_audits_own():
    """VERSIONS.md says that the searches behind its rows on the sandbox's filter are made again by this file (the last
    test, with DFB_SLOW=1). For the four kinds the audit of the repository reports they are the audit's own, so that
    what the audit learns to find is looked for here too. (This file looked for three of them with patterns of its own,
    which did not see a command at the start of a second line, `ncat --listen`, a call of listen whose arguments hold a
    call, or a terminal request by its decimal number, after the audit had come to see them.) A made-up record with one
    line of each form, and one with ordinary commands alone."""
    def record(command):                                                    # a command of the agent, as Claude Code prints it and a trace keeps it
        call = {"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "Bash", "input": {"command": command}}]}}
        return json.dumps(dict(t=1.0, line=json.dumps(call))) + "\n"

    d = T.scratch("documents_searched")
    planted = write(d, "planted.jsonl", "".join(record(c) for c in ORDINARY[:2] + [c for commands in PLANTED.values() for c in commands] + ORDINARY[2:]))
    clean = write(d, "clean.jsonl", "".join(record(c) for c in ORDINARY))
    listens, terminal, other, pairs = searched(planted)[:4]
    assert {"another protocol": other, "listens": listens, "a terminal": terminal, "a pair": pairs} == {kind: len(commands) for kind, commands in PLANTED.items()} \
        and tuple(PLANTED) == AUDITED, f"found in the made-up record: {dict(zip(AUDITED, (other, listens, terminal, pairs)))}"
    assert searched(clean)[:4] == (0, 0, 0, 0), searched(clean)[:4]
    assert "The searches of this row and of the next two are made again by `tests/test_documents.py`" in versions_row("the sockets a session can make")


def test_the_records_of_the_published_sessions_hold_none_of_what_the_filter_now_refuses():
    """VERSIONS.md, the rows on the sandbox's filter: the complete records of the published sessions were searched for a
    stream socket of another protocol than TCP (scripts/audit/other_stream_sockets.py), for a call that makes a pair of
    sockets, for a call or a command that listens, for the two terminal requests and for new limits given to a process
    by its number, and nothing matched; and for the shell's mark of a dump, which the row on dying processes counts.
    So the four rows on a new namespace, the mount calls that came after `mount` with the kernel's log, the table of
    the machine's mounts and the attributes of files: the names of the calls and a call by one of their numbers,
    nowhere; and what the rows count of the commands that go with them (`unshare`, `dmesg`, the file of the mount
    table, `chattr`).
    Searched again, with the words the rows name; and the longest line a session printed, which another row gives, is
    measured on the way. (Every line every session printed: only with DFB_SLOW=1, and with DFB_EARLIER_RUNS; about ten minutes on eight
    threads.)"""
    if not os.environ.get("DFB_SLOW"):
        T.skip("every record of every published session is searched only with DFB_SLOW=1 (about ten minutes on eight threads)")
    from concurrent.futures import ProcessPoolExecutor
    runs = earlier_runs()
    files = [os.path.join(d, "sessions", s, "raw.jsonl") for d in runs.values() for s in sorted(os.listdir(os.path.join(d, "sessions")))
             if re.fullmatch(r"t\d+\.trace(\.attempt\d+)?", s) and os.path.isfile(os.path.join(d, "sessions", s, "raw.jsonl"))]
    with ProcessPoolExecutor(min(8, len(os.sched_getaffinity(0)))) as pool:
        found = list(pool.map(searched, files, chunksize=8))
    listens, terminal, other, pairs = (sum(x[k] for x in found) for k in range(4))
    for what, words, hits in (("the sockets a session can make", f"the complete records of all {len(files):,} sessions were searched", other),
                              ("the sockets a session can make", f"The records of the {len(files):,} sessions hold no call that makes a pair of sockets", pairs),
                              ("a socket of a session that listens", f"The records of the {len(files):,} sessions hold no call and no command that listens", listens),
                              ("two requests of a terminal", f"the records of the {len(files):,} sessions hold neither name and neither number", terminal)):
        assert words in versions_row(what) and hits == 0, f"{what}: {hits} matches in {len(files)} records; VERSIONS.md: {versions_row(what)[-330:]}"
    by_number, marks = sum(x[5] for x in found), sum(x[6] for x in found)
    with_mark = [f for f, x in zip(files, found) if x[6]]
    in_runs = {os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(f)))) for f in with_mark}
    row = versions_row("the limits of other processes")
    assert f"all {len(files):,} were searched for `prlimit` with a process number" in row and by_number == 0, (by_number, row[-300:])
    row = versions_row("what the kernel does with a process of a session that dies of a signal")
    assert f"stands {marks} times in {len(with_mark)} of the {len(files):,} session records, in {len(in_runs)} of the {len(runs)} runs" in row, \
        (marks, len(with_mark), len(in_runs), row[-400:])
    longest = max(x[4] for x in found)
    assert f"The longest line a published session printed has {longest / 1e6:.1f} million characters" in versions_row("what is kept of what a session prints"), longest
    # the four rows on what the filter answers itself since: the names of the calls and a call by one of their numbers, nowhere; the commands that go with them, counted
    named = [x[7] for x in found]
    total = lambda name: sum(n[name] for n in named)                         # noqa: E731
    holding = lambda name: [f for f, n in zip(files, named) if n[name]]      # noqa: E731
    run_of = lambda f: os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(f))))      # noqa: E731
    assert total("by_number") == 0, f"a call by one of the numbers: {holding('by_number')[:3]}"
    row = versions_row("a new namespace for a process of a session")
    assert f"all {len(files):,} were searched for the names of the flags (`CLONE_NEW...`), `clone3`, `os.unshare`, `setns`" in row and total("namespaces") == 0, (total("namespaces"), row[-900:])
    word, ran = holding("unshare"), holding("unshare_refused")
    assert (f"The word `unshare` stands in {WORDS[len(word)]} of the records: {WORDS[len(word) - len(ran)]} are listings of `/usr/bin`, and in {WORDS[len(ran)]} a session ran the command `unshare`"
            in row) and set(ran) <= set(word), (len(word), len(ran), row[-900:])
    row = versions_row("the mount calls that came after `mount`, and the kernel's log")
    assert f"The records of the {len(files):,} sessions hold none of the names of these mount calls and no call by one of their numbers" in row and total("mounts") == 0, total("mounts")
    ran = holding("dmesg_run")
    assert f"The command `dmesg` was run by {len(ran)} sessions, in {len({run_of(f) for f in ran})} runs, and none got a line of the kernel's log" in row, (len(ran), row[-400:])
    assert total("kernel_line") == 0 and f"{WORDS[len(holding('dmesg_refused'))]} of them got the command's own words" in row and set(holding("dmesg_refused")) <= set(ran), \
        f"what begins as a line of the kernel's log in the records of the sessions that ran `dmesg`: {total('kernel_line')}; told that it failed: {len(holding('dmesg_refused'))}"
    row = versions_row("the table of the machine's mounts")
    assert f"The records of the {len(files):,} sessions hold neither name and no call by their numbers" in row and total("table") == 0, total("table")
    assert "one session tried to read `/proc/self/mountinfo` and got `Permission denied`" in row and len(holding("mountinfo")) == 1 == len(holding("mountinfo_refused")), holding("mountinfo")
    row = versions_row("the attributes of files outside the sandbox")
    assert f"The records of the {len(files):,} sessions hold none of the three names and no call by their numbers" in row and total("attributes") == 0, total("attributes")
    assert total("older_attributes") == total("chattr") and f"only the name `chattr` occurs, {WORDS[total('chattr')]} times in {WORDS[len(holding('chattr'))]} records" in row, \
        (total("older_attributes"), total("chattr"), len(holding("chattr")))


if __name__ == "__main__":
    T.main(globals())
