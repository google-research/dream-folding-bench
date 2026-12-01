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
"""Real sessions through the gateway for the public model interfaces: Claude Code as a program of the Anthropic interface
and Gemini CLI as a program of the Gemini interface, both against Vertex AI, with no key anywhere.

    DFB_E2E=1 python -m pytest tests/e2e/test_endpoints_e2e.py -s        or: DFB_E2E=1 python tests/e2e/test_endpoints_e2e.py [claude|gemini]

THESE TESTS CALL REAL MODELS AND COST MONEY (each is one session of at most 8 minutes at the lowest effort: about a
dollar), so they are skipped unless DFB_E2E=1. They need what a run needs (`dfb doctor`): the sandbox, the scorer, the
references of casp16, the two agent programs, and application-default credentials for Vertex AI with its project
(GOOGLE_CLOUD_PROJECT). Each test starts the run a person would start,

    DFB_PROVIDERS=tests/e2e/providers_vertex_only.json ./dfb run -a claude-code -m vertex-anthropic/claude-fable-5-2 --effort low
        -d casp16 --setting closed-book --evaluator geometry --targets T1231 --minutes 8 --start-gap 0 --rerun none -o DIR

and then reads what it left: the session went through gateway_api.py (not through the program's own Vertex AI mode), the
agent made tool calls and left a model.pdb that was scored, every answered call was a call of the session's model, and the
gateway refused nothing but calls for other models (which the programs make on their own account and do without).
DFB_E2E_RUNS names the directory the runs are written to (default: the tests' own, removed at the end unless DFB_TEST_KEEP is set).
"""
import collections
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))      # tests/, for the file run as a program
import support as T  # noqa: E402
from dfbench import agents, datasets, providers  # noqa: E402
from dfbench import config as C  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PROVIDERS = os.path.join(HERE, "providers_vertex_only.json")
TARGET = "T1231"


def session_through_the_gateway(agent, provider, model, effort, api, tools):
    """Run one real session and check what it left. tools: the tools the agent may have been offered; a call of any other is a failure."""
    if os.environ.get("DFB_E2E") != "1":
        T.skip("DFB_E2E is not 1: this test calls a real model and costs money")
    T.needs_sandbox()
    if not os.path.isfile(os.path.join(C.PACKAGE, "scoring", "bin", "TMscore")):          # the run is another process, which finds a Python with the scorer's libraries itself
        T.skip("the scorer is not built (dfbench/scoring/build.sh)")
    a = agents.load(agent)
    if not agents.there(a):
        T.skip(f"the agent program {a['program']} is not on this machine")
    if not providers.credentials({"credentials": "adc"})[0]:
        T.skip("no application-default credentials for Vertex AI on this machine (`gcloud auth application-default login`)")
    if datasets.missing_references("casp16"):
        T.skip("the references of casp16 are not on this machine (datasets/casp16/README.md)")
    runs = os.environ.get("DFB_E2E_RUNS") or T.scratch(f"e2e_{agent}")
    name = f"e2e_{agent}_{api}_{time.strftime('%Y%m%d_%H%M%S')}"          # a new run every time: a run of the same name would only be continued
    r = T.dfb("run", "-a", agent, "-m", f"{provider}/{model}", "--effort", effort, "-d", "casp16", "--setting", "closed-book", "--evaluator", "geometry", "--targets", TARGET,
              "--minutes", "8", "--start-gap", "0", "--rerun", "none", "--name", name, "-o", runs, env={"DFB_PROVIDERS": PROVIDERS}, timeout=1500)
    assert r.returncode == 0, f"dfb run ended with {r.returncode}:\n{r.stdout[-1500:]}\n{r.stderr[-1500:]}"
    run = os.path.join(runs, name)
    head = T.read_json(os.path.join(run, "run.json"))
    assert (head["provider"], head["api"], head["harness"], head["model"]) == (provider, api, agent, model), head
    (number, target), = T.read_json(os.path.join(run, "targets.json")).items()
    session_dir = os.path.join(run, "sessions", number)
    result = T.read_json(session_dir + ".trace/result.json")
    assert (result["provider"], result["api"]) == (provider, api), result
    # the agent worked: tool calls, and a model at the top of its directory that was scored
    events = T.read_jsonl(session_dir + ".trace/events.jsonl")
    called = collections.Counter(e["name"] for e in events if e["kind"] == "tool")
    assert called, f"the agent made no tool call; its last words: {result.get('final')!r:.600}"      # one may be all: a model at low effort writes and runs its program in one command
    assert not set(called) - set(tools), f"the agent called tools it should not have been offered: {sorted(set(called) - set(tools))}"
    assert os.path.isfile(os.path.join(session_dir, "model.pdb")) and os.path.isfile(session_dir + ".scored.pdb"), "the session left no model.pdb"
    rows = T.read_jsonl(os.path.join(run, "units.jsonl"))
    assert rows and all(u["target"] == target == TARGET and u["model"] and u["error"] is None and u["gdt_ts"] > 0 and u["tm"] > 0 for u in rows), rows
    # the gateway: every answered call was a call of the session's model; nothing was refused but calls for other models
    log = [ln for ln in open(session_dir + ".trace/network.log", errors="replace").read().split("\n") if ln]
    calls = [ln for ln in log if " POST " in ln and " -> " in ln]
    assert any(" -> 200, " in ln for ln in calls), "no call was answered"
    names = f" [{model}] " if api != "gemini" else f"/models/{model}:"
    assert all(names in ln and "[fallback model]" not in ln for ln in calls), [ln[17:] for ln in calls if names not in ln]
    assert not any("!! provider tool" in ln for ln in log), "the program asked for a tool of the provider"
    other = [ln for ln in log if (" POST " in ln or " GET " in ln) and " -> " not in ln]
    assert not [ln[17:] for ln in other if "[refused" in ln or "!! body not readable" in ln], "the program asked the gateway for something that is no model call"
    statuses = collections.Counter(ln.split(" -> ", 1)[1].split(",")[0].strip() for ln in calls)
    refused = collections.Counter(m.group(1) if m else "?" for m in (re.search(r"(?:/models/|\[)([A-Za-z0-9@._-]+)[:\]]", ln) for ln in other if "!! model not served" in ln))
    print(f"\n{agent} through the {api} interface of the gateway to Vertex AI: {dict(called)} tool calls; GDT_TS {[u['gdt_ts'] for u in rows]}; {result.get('minutes')} min; "
          f"cost {result.get('cost_usd')}; calls by status {dict(statuses)}; refused calls for other models {dict(refused)}; {run}")
    return result, log


def test_claude_code_as_an_anthropic_program_through_the_gateway_to_vertex_ai():
    session_through_the_gateway("claude-code", "vertex-anthropic", "claude-fable-5-2", "low", "anthropic", ("Bash", "Read", "Write", "Edit", "Glob", "Grep"))


def test_gemini_cli_as_a_gemini_program_through_the_gateway_to_vertex_ai():
    session_through_the_gateway("gemini-cli", "vertex-gemini", "gemini-4-neon", "LOW", "gemini",
                                ("run_shell_command", "read_file", "write_file", "replace", "glob", "grep_search", "list_directory", "list_background_processes",
                                 "read_background_output", "update_topic"))


if __name__ == "__main__":
    T.main(globals())
