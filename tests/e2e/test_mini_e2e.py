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
"""Real sessions of the minimal agent (agents/mini) with real models, one for each interface it speaks. COSTS MONEY.

    DFB_E2E=1 python -m pytest tests/e2e/test_mini_e2e.py -s        or: DFB_E2E=1 python tests/e2e/test_mini_e2e.py [anthropic|chat]

Skipped unless DFB_E2E=1. Two sessions on target T1231 of CASP16, closed-book, eight minutes each, with models on
Vertex AI behind the gateway for the public interfaces (application-default credentials; no key anywhere):

    claude-fable-5-2    through the Anthropic Messages interface    (provider vertex-anthropic of providers_mini.json)
    gemini-4-neon       through the OpenAI chat interface           (provider vertex-openai-chat; Vertex AI's own OpenAI-compatible endpoint)

Each test starts the run a person would start,

    DFB_PROVIDERS=tests/e2e/providers_mini.json ./dfb run -a mini -m vertex-anthropic/claude-fable-5-2 --effort low
        -d casp16 --setting closed-book --evaluator geometry --targets T1231 --minutes 8 --start-gap 0 --rerun none -o DIR

and then reads what it left: the model was offered one tool and called nothing else, the session ended by the agent's own
closing record (by the model's last word or by the agent's clock, never ended from outside), it left a model.pdb that was
scored, its tokens were counted, and the gateway answered every call and refused none. What a model does with eight
minutes at its lowest effort is its own choice. They need what a run needs (`dfb doctor`): the sandbox, the scorer, the
references of casp16, application-default credentials for Vertex AI and its project (GOOGLE_CLOUD_PROJECT).

Every session is made once: with DFB_TEST_DIR set to a directory that stays, a later call finds the session there and
only checks it again. What happened is printed and kept in <DFB_TEST_DIR>/e2e_mini/report.json. DFB_E2E_EFFORT names
another effort than `low`, the cheapest.
"""
import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))      # tests/, for the file run as a program
import support as T  # noqa: E402
from dfbench import datasets, providers  # noqa: E402
from dfbench import config as C  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PROVIDERS = os.path.join(HERE, "providers_mini.json")
TARGET, MINUTES = "T1231", 8
EFFORT = os.environ.get("DFB_E2E_EFFORT") or "low"


def session(name, provider, model, api, path):
    """Make the session (unless it is there already) and check what holds for every session of the agent. -> what is reported of it."""
    if os.environ.get("DFB_E2E") != "1":
        T.skip("DFB_E2E is not 1: this test calls a real model and costs money")
    T.needs_sandbox()
    if not os.path.isfile(os.path.join(C.PACKAGE, "scoring", "bin", "TMscore")):          # (the run is another process, which finds a Python with the scorer's libraries itself)
        T.skip("the scorer is not built (dfbench/scoring/build.sh)")
    if not providers.credentials({"credentials": "adc"})[0]:
        T.skip("no application-default credentials for Vertex AI on this machine (`gcloud auth application-default login`)")
    if datasets.missing_references("casp16"):
        T.skip("the references of casp16 are not on this machine (datasets/casp16/README.md)")
    runs = os.path.join(T.base(), "e2e_mini")
    os.makedirs(runs, exist_ok=True)
    name += "" if EFFORT == "low" else "_" + EFFORT
    run = os.path.join(runs, name)
    if not os.path.isfile(os.path.join(run, "summary.json")):
        r = T.dfb("run", "--name", name, "-a", "mini", "-m", f"{provider}/{model}", "--effort", EFFORT, "-d", "casp16", "--setting", "closed-book", "--evaluator", "geometry",
                  "--targets", TARGET, "--minutes", MINUTES, "--start-gap", "0", "--rerun", "none", "-o", runs, env={"DFB_PROVIDERS": PROVIDERS}, timeout=MINUTES * 60 + 900)
        assert r.returncode == 0, f"`dfb run` ended with {r.returncode}:\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}"
    head, rows = T.read_json(os.path.join(run, "run.json")), T.read_jsonl(os.path.join(run, "units.jsonl"))
    (number, target), = T.read_json(os.path.join(run, "targets.json")).items()
    wd = os.path.join(run, "sessions", number)
    res, events = T.read_json(wd + ".trace/result.json"), T.read_jsonl(wd + ".trace/events.jsonl")
    raw = [json.loads(x["line"]) for x in T.read_jsonl(wd + ".trace/raw.jsonl") if x["line"].startswith("{")]
    closing = raw[-1] if raw and raw[-1].get("type") == "result" else {}
    called = collections.Counter(e["name"] for e in events if e["kind"] == "tool")
    where = wd + ".trace/network.log"                                    # the gateway's log (a session kept from before it was moved there has it in its private directory)
    log = [ln for ln in open(where if os.path.isfile(where) else wd + ".private/network.log", errors="replace").read().split("\n") if ln]
    calls = [ln for ln in log if " POST " in ln and " -> " in ln]
    statuses = collections.Counter(ln.split(" -> ", 1)[1].split(",")[0].strip() for ln in calls)
    tokens = res.get("tokens") or {}
    report = dict(agent="mini", model=head["model"], provider=head["provider"], api=head["api"], effort_asked=head["effort"], effort_sent=closing.get("effort"), target=target,
                  gdt_ts=[r["gdt_ts"] for r in rows], tm=[r["tm"] for r in rows], lddt=[r.get("lddt") for r in rows], model_written=all(r["model"] for r in rows),
                  atoms_per_residue=rows[0]["atoms_per_residue"], versions=rows[0]["versions"], minutes=res["minutes"], turns=res["turns"], tool_calls=sum(called.values()),
                  ended=closing.get("subtype"), stop=res["stop"], tokens=tokens, cost_usd=res["cost_usd"], cost_from=res.get("cost_from"), calls_by_status=dict(statuses),
                  notices=[x["note"] for x in raw if x.get("type") == "notice"], retries=sum(1 for e in events if e["kind"] == "retry"),
                  events=dict(collections.Counter(e["kind"] for e in events)), last_words=(res.get("final") or "")[:300])
    everything = T.read_json(os.path.join(runs, "report.json")) if os.path.isfile(os.path.join(runs, "report.json")) else {}
    everything[name] = report
    with open(os.path.join(runs, "report.json"), "w") as f:
        json.dump(everything, f, indent=1)
    print(f"\n{name}: mini + {head['model']} through the {api} interface of the gateway to Vertex AI (effort {head['effort']} asked, {closing.get('effort')} sent): "
          f"{sum(called.values())} tool calls in {res['turns']} turns; GDT_TS {report['gdt_ts']}, TM-score {report['tm']}, lDDT {report['lddt']}; {report['versions']} versions of the model, "
          f"{report['atoms_per_residue']} atoms a residue; {res['minutes']} of {MINUTES} minutes, ended: {closing.get('subtype')}; tokens {json.dumps(tokens)}; "
          f"cost {('$%.2f' % res['cost_usd']) if res['cost_usd'] is not None else 'not known'} ({res.get('cost_from') or 'no price for this model in dfbench/prices.json'}); "
          f"calls by status {dict(statuses)}; notices {report['notices']}; {run}")

    assert (head["harness"], head["provider"], head["api"], head["model"], head["setting"], head["evaluators"]) == ("mini", provider, api, model, "closed-book", ["geometry"]), head
    assert raw and raw[0].get("type") == "init" and raw[0]["tools"] == ["shell"] and raw[0]["api"] == api, "the first record says what the model was offered: one tool"
    assert called and set(called) == {"shell"}, f"the agent's tool calls: {dict(called)}; its last words: {res.get('final')!r:.600}"
    # (a model may never write a word beside its tool calls: `say` is asked for only of a session that the model ended with its last message)
    assert {"tool", "result", "end"} <= {e["kind"] for e in events}, f"the trace has events of the kinds {sorted({e['kind'] for e in events})}"
    # it ended by the agent's own closing record: by the model's last word, or by the agent's clock at the end of the session's time
    # (then it is recorded as a session at its time limit, like one that was ended from outside)
    assert closing.get("subtype") in ("success", "time_limit") and res["stop"] == ("time limit" if closing["subtype"] == "time_limit" else "ended") and res["exit_code"] == 0, \
        f"how the session ended: {closing.get('subtype')}, {res['stop']}, {res.get('final')!r:.600}"
    assert res["minutes"] <= MINUTES + 0.5, f"the session took {res['minutes']} minutes of {MINUTES}"
    assert tokens.get("calls", 0) >= 2 and tokens["total_tokens"] > tokens["output_tokens"] > 0 and tokens["input_tokens"] == tokens["input"] + tokens["cached"], tokens
    assert os.path.isfile(os.path.join(wd, "model.pdb")) and os.path.isfile(wd + ".scored.pdb"), "the session left no model.pdb"
    assert rows and all(u["target"] == target == TARGET and u["model"] and u["error"] is None and u["gdt_ts"] > 0 and u["tm"] > 0 and u["ending"] == "model" for u in rows), rows
    # the gateway: every answered call was a call of the session's model on the interface in question, and nothing was refused
    assert calls and all(f" POST {path} [{model}] -> " in ln for ln in calls), [ln[17:] for ln in calls if f" POST {path} [{model}] -> " not in ln]
    assert statuses.get("200", 0) >= 2 and not [ln[17:] for ln in log if "!!" in ln or "[refused" in ln], [ln[17:] for ln in log if "!!" in ln or "[refused" in ln]
    return report


def test_a_claude_model_through_the_anthropic_interface():
    session("mini_anthropic", "vertex-anthropic", "claude-fable-5-2", "anthropic", "/v1/messages")


def test_a_gemini_model_through_the_openai_chat_interface():
    session("mini_chat", "vertex-openai-chat", "gemini-4-neon", "openai-chat", "/v1/chat/completions")


if __name__ == "__main__":
    T.main(globals())
