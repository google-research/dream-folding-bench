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
"""The agent programs of the published results, each in one real session with a real model. COSTS MONEY.

    DFB_E2E=1 python -m pytest tests/e2e/test_published_agents_e2e.py -s
    DFB_E2E=1 python tests/e2e/test_published_agents_e2e.py [WORD ...]         (claude, gemini, open: one of the three)

Skipped unless DFB_E2E=1. Three sessions on target T1231 of CASP16 through `dfb run`, with models on Vertex AI
(application-default credentials; no key):

    Claude Code + claude-fable-5-2, effort low      closed-book, evaluator geometry,physics, 8 minutes
    Gemini CLI  + gemini-4-neon                     closed-book, evaluator geometry,physics, 8 minutes
    Claude Code + claude-fable-5-2, effort low      open-book,   evaluator geometry,physics, 10 minutes

Each session must make tool calls, end by itself with a closing record (a trace with what it said, the tools it ran,
what came back, and its end) and leave a model that is scored. The closed-book sessions must call the evaluator or the
viewer at least once; the open-book session must be seen to use what that setting gives: a search program, the
sequence databases or `pdb/`. What a model does with eight minutes is its own choice: a session that leaves one of
these out fails the check, and the check is not made again for it. The Codex CLI is not run here: it needs a ChatGPT
login.

Claude Code runs at the effort `low`, the cheapest (DFB_E2E_EFFORT names another). Every session is made once: with
DFB_TEST_DIR set to a directory that stays, a later call finds the session there and only checks it again. The scores,
minutes and cost are printed and kept in <DFB_TEST_DIR>/e2e_published/report.json.
"""
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import support as T  # noqa: E402

from dfbench import agents, datasets, providers  # noqa: E402
from dfbench import config as C  # noqa: E402

TARGET, EVALUATORS = "T1231", "geometry,physics"
EFFORT = os.environ.get("DFB_E2E_EFFORT") or "low"                       # of Claude Code; a run at another effort is another run
NAMED = "" if EFFORT == "low" else "_" + EFFORT
USES_DATA = re.compile(r"hhblits|hhsearch|hhmake|hhalign|mmseqs|pyhmmer|jackhmmer|phmmer|seqdb/|\bpdb/")


def what_is_missing(agent, setting):
    """-> why this machine cannot make the session ('' if it can)."""
    if os.environ.get("DFB_E2E") != "1":
        return "DFB_E2E is not 1: this test calls a real model and costs money"
    if T.sandbox_missing() or T.scorer_missing():
        return T.sandbox_missing() or T.scorer_missing()
    a = agents.load(agent)
    if not agents.there(a):
        return f"the agent program {agent} is not on this machine ({a['program']})"
    ok, what = providers.credentials(providers.load()["vertex"])
    if not ok:
        return f"no credentials for Vertex AI on this machine ({what})"
    if datasets.missing_references("casp16"):
        return "the reference structures of casp16 are not on this machine"
    absent = [d for n in EVALUATORS.split(",") for d in C.EVALUATORS[n]["rx"] if not os.path.isdir(d)]
    if absent:
        return f"the evaluators {EVALUATORS} need {', '.join(absent)}"
    if setting == "open-book":
        rec = [r for r in datasets.load("casp16") if r["target"] == TARGET][0]
        lacking = [p for p in list(datasets.seqdb("casp16").values()) + [datasets.pdb_view("casp16", rec["release_date"]), C.SEARCH_TOOLS] if not os.path.isdir(p)]
        if lacking:
            return f"the data of the open-book setting is not on this machine: {', '.join(lacking)}"
    return ""


def reports(trace):
    """How many reports the evaluator gave the session (the trace keeps each: a call that was only written down, or that failed before the evaluator ran, leaves none)."""
    index = os.path.join(trace, "evaluations", "index.jsonl")
    return len({x["file"] for x in T.read_jsonl(index)}) if os.path.isfile(index) else 0


def pictures(wd):
    """How many pictures the viewer left in the workspace (it saves one for every structure it is shown)."""
    n = 0
    for dp, dn, fs in os.walk(wd):
        dn[:] = [d for d in dn if not os.path.islink(os.path.join(dp, d))]
        n += sum(1 for f in fs if f.lower().endswith(".png"))
    return n


def session(name, agent, model, setting, minutes, effort=None):
    """Make the session (unless it is there already) and check what holds for every session. -> (what is reported of it,
    its workspace, the tool calls it made)"""
    if what_is_missing(agent, setting):
        T.skip(what_is_missing(agent, setting))
    runs = os.path.join(T.base(), "e2e_published")
    os.makedirs(runs, exist_ok=True)
    rd = os.path.join(runs, name)
    if not os.path.isfile(os.path.join(rd, "summary.json")):
        r = T.dfb("run", "--name", name, "-a", agent, "-m", model, "-d", "casp16", "--setting", setting, "--evaluator", EVALUATORS, "--targets", TARGET, "--minutes", minutes,
                  "--start-gap", "0", "--rerun", "none", "-o", runs, *(["--effort", effort] if effort else []), timeout=minutes * 60 + 900)
        assert r.returncode == 0, f"`dfb run` failed:\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}"
    head, rows = T.read_json(os.path.join(rd, "run.json")), T.read_jsonl(os.path.join(rd, "units.jsonl"))
    s = [k for k, t in T.read_json(os.path.join(rd, "targets.json")).items() if t == TARGET][0]
    wd, trace = os.path.join(rd, "sessions", s), os.path.join(rd, "sessions", s + ".trace")
    res, events = T.read_json(os.path.join(trace, "result.json")), T.read_jsonl(os.path.join(trace, "events.jsonl"))
    tools = [e for e in events if e["kind"] == "tool"]
    report = dict(agent=agent, model=head["model"], effort=head["effort"], setting=setting, minutes_given=minutes, target=TARGET, gdt_ts=[r["gdt_ts"] for r in rows], tm=[r["tm"] for r in rows],
                  lddt=[r.get("lddt") for r in rows], minutes=res["minutes"], turns=res["turns"], tool_calls=len(tools), cost_usd=res["cost_usd"], cost_from=res.get("cost_from"),
                  stop=res["stop"], versions=rows[0]["versions"], atoms_per_residue=rows[0]["atoms_per_residue"], agent_version=head["harness_version"],
                  evaluator_reports=reports(trace), viewer_pictures=pictures(wd), data_calls=sum(1 for e in tools if USES_DATA.search(e["input"])))
    path = os.path.join(runs, "report.json")
    everything = T.read_json(path) if os.path.isfile(path) else {}
    everything[name] = report
    with open(path, "w") as f:
        json.dump(everything, f, indent=1)
    print(f"{name}: {agent} + {head['model']} (effort {head['effort']}), {setting}: GDT_TS {report['gdt_ts']}, TM-score {report['tm']}, lDDT {report['lddt']}; {res['minutes']} of {minutes} minutes, "
          f"{len(tools)} tool calls, {report['evaluator_reports']} reports of the evaluator, {report['viewer_pictures']} pictures of the viewer, {report['versions']} versions of the model; "
          f"cost {('$%.2f' % res['cost_usd']) if res['cost_usd'] is not None else 'not reported'} ({res.get('cost_from') or 'no price known'}); stop: {res['stop']}")

    assert (head["harness"], head["provider"], head["api"], head["setting"], head["evaluators"]) == (agent, "vertex", "vertex", setting, EVALUATORS.split(",")), head
    assert {"say", "tool", "result", "end"} <= {e["kind"] for e in events}, f"the trace has events of the kinds {sorted({e['kind'] for e in events})}; say, tool, result and end are expected"
    assert len(tools) >= 1 and res["turns"], "the session made no tool call"
    assert res["stop"] == "ended" and res["ok"], f"the session did not end by itself and well: {res['stop']}, {res['final'][:300]!r}"
    assert res["minutes"] <= minutes + 3.5, f"the session took {res['minutes']} minutes of {minutes}"
    assert os.path.isfile(os.path.join(wd, "model.pdb")) and os.path.isfile(wd + ".scored.pdb") and report["versions"] >= 1, "the session left no model"
    assert rows and all(r["target"] == TARGET and r["model"] and r["error"] is None and 0 <= r["gdt_ts"] <= 100 and 0 <= r["tm"] <= 1 and r.get("lddt") is not None for r in rows), rows
    assert all(r["ending"] == "model" and r["provider"] == "vertex" and r["setting"] == setting for r in rows), rows
    return report, wd, tools


def used_its_feedback(report):
    assert report["evaluator_reports"] + report["viewer_pictures"] >= 1, \
        "the session called neither the evaluator nor the viewer (what a model does with its minutes is its own choice; everything else of the session was as it must be)"


def test_claude_code_closed_book():
    used_its_feedback(session("claude_closed" + NAMED, "claude-code", "vertex/claude-fable-5-2", "closed-book", 8, EFFORT)[0])


def test_gemini_cli_closed_book():
    used_its_feedback(session("gemini_closed", "gemini-cli", "vertex/gemini-4-neon", "closed-book", 8)[0])


def test_claude_code_open_book():
    report, wd, tools = session("claude_open" + NAMED, "claude-code", "vertex/claude-fable-5-2", "open-book", 10, EFFORT)
    rec = [r for r in datasets.load("casp16") if r["target"] == TARGET][0]
    assert os.path.realpath(os.path.join(wd, "pdb")) == os.path.realpath(datasets.pdb_view("casp16", rec["release_date"])), "`pdb/` of the session is the PDB as released before its target's date"
    assert sorted(os.listdir(os.path.join(wd, "seqdb"))) == sorted(k.split("/", 1)[1] for k in datasets.seqdb("casp16")), "the sequence databases of the dataset are in the session's `seqdb/`"
    assert report["data_calls"] >= 1, "no tool call of the open-book session names a search program, `seqdb/` or `pdb/`:\n" + "\n".join(e["input"][:200] for e in tools[:40])


if __name__ == "__main__":
    T.main(globals())
