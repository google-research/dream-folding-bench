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
"""opencode in sessions of the benchmark: does the program start there, a whole session against a stand-in for a
provider, and one session with a real model.

    python tests/e2e/test_opencode_e2e.py [WORD ...]            or: python -m pytest tests/e2e/test_opencode_e2e.py -s
    DFB_E2E=1 python tests/e2e/test_opencode_e2e.py real        the session with a real model too (costs money: one
                                                                session of at most 8 minutes at the lowest effort)

opencode runs under container isolation only: its runtime reads /proc/self/maps at its start, which a session of the
benchmark may not read, and only in a container of its own is a session given that container's /proc
(agents/opencode/README.md). So everything but the first test needs Docker (DFB_DOCKER) and a session image that was
built with the program (docker/build.sh --agents opencode; DFB_SESSION_IMAGE names an image of another tag), and is
skipped without. Nothing but the last test calls a model.

  - under the sandbox a run of the description is refused before anything is made, with the way it does run;
  - the program starts in a session's container, as the doctor asks it, and says the version the description was
    written for;
  - a whole session through `dfb run --isolation container` against a stand-in behind the benchmark's own gateway, for
    the Anthropic interface and for chat completions: the task text reaches the model unchanged; the model is offered
    opencode's own seven tools and no other; every one of them that the stand-in asks for works in the session's
    container (the two search tools with the ripgrep of the image); a picture the viewer drew reaches the model; the
    run's effort is in the request; the model is written, kept in versions, evaluated and scored; the session's record
    says what it was given beyond the rules;
  - with DFB_E2E=1: the same with claude-fable-5-2 on Vertex AI behind the gateway's Anthropic interface (application-
    default credentials, no key): tool calls, a model that is scored, every call of the gateway answered and for the
    session's model, nothing refused, no tool of the provider and no web tool in any request.
DFB_E2E_RUNS names the directory the run with the real model is written to (default: the tests' own); a finished run
that is there is checked again and not made again.
"""
import collections
import glob
import http.server
import json
import os
import re
import subprocess
import sys
import threading

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))      # tests/, for the file run as a program
import support as T  # noqa: E402

from dfbench import agents, container, datasets, doctor, providers, session, tasktext  # noqa: E402
from dfbench import config as C  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PROVIDERS = os.path.join(HERE, "providers_opencode.json")
TOOLS = {"bash", "edit", "glob", "grep", "read", "todowrite", "write"}  # what the description leaves the model: all run by opencode itself, in the sandbox
GIVEN = dict(exceptions=["proc"])                                       # what a session of the description is given beyond the rules, as its record says it


# ------------------------------------------------------------------------------------------------ what the tests need
def shipped():
    return agents.load(os.path.join(C.AGENTS, "opencode"))


def needs_opencode(scorer=False):
    """Skip unless this machine can run a session of opencode: a session's container can be started here, and the session
    image was built with the program. -> the description as shipped."""
    if scorer and not os.path.isfile(os.path.join(C.PACKAGE, "scoring", "bin", "TMscore")):          # (a run is another process, which finds a Python with the scorer's libraries itself)
        T.skip("the scorer is not built (dfbench/scoring/build.sh)")
    ok, why = container.available()
    if not ok:
        T.skip(f"no session can run in a container of its own here: {why}")
    r = subprocess.run(container.docker() + ["image", "inspect", "--format", '{{index .Config.Labels "dfb.agents"}}', C.SESSION_IMAGE], capture_output=True, text=True, timeout=60,
                       stdin=subprocess.DEVNULL)
    if "opencode" not in r.stdout.strip().split(","):                    # the image says which agents' programs it was built to hold
        T.skip(f"the session image {C.SESSION_IMAGE} was built without the opencode program: docker/build.sh --agents opencode builds one with it "
               "(DFB_SESSION_IMAGE names an image of another tag)")
    return shipped()


def gateway_log(session_dir):
    """The calls a session made, as its gateway logged them, one line each. The log is kept with the trace; a run that
    was made before that has it in the session's private directory."""
    for place in (".trace", ".private"):
        path = os.path.join(session_dir + place, "network.log")
        if os.path.isfile(path):
            with open(path, errors="replace") as f:
                return [ln for ln in f.read().split("\n") if " POST " in ln or " GET " in ln]
    raise AssertionError(f"the session {session_dir} has no log of its gateway")


# ------------------------------------------------------------------------------------------------ does it start
def test_under_the_sandbox_a_run_of_opencode_is_refused_with_the_way_it_runs():
    """Needs neither Docker nor the program: the description says how it runs, and the run is refused before anything is made."""
    d = T.scratch("opencode_sandbox")
    ds = T.dataset(d, n=1)
    with open(os.path.join(d, "providers.json"), "w") as f:
        json.dump({"standin": {"about": "nobody listens there", "apis": ["anthropic"], "url": "http://127.0.0.1:9"}}, f)
    r = T.dfb("run", "-a", "opencode", "-m", "standin/the-model", "-d", ds, "--setting", "closed-book", "--evaluator", "none", "--minutes", "1", "--start-gap", "0",
              "--isolation", "sandbox", "--no-preflight", "-o", os.path.join(d, "runs"), env={"DFB_PROVIDERS": os.path.join(d, "providers.json")})
    said = r.stdout + r.stderr
    assert r.returncode != 0 and "opencode" in said and "--isolation container" in said, f"exit code {r.returncode}; it said:\n{said[-1500:]}"
    assert not os.path.isdir(os.path.join(d, "runs")) or not os.listdir(os.path.join(d, "runs")), "nothing of a run was made"


def test_opencode_starts_in_a_session_container_and_says_its_version():
    a = needs_opencode()
    ok, said = doctor.starts_in_a_container(a, runs_dir=T.scratch("opencode_starts"))
    assert ok and said == a["version"], f"`opencode --version` in a session's container: {said!r}; the description was written for {a['version']}"
    where = session.layout("container")
    assert session.program_of(a, where)[0] == "/opt/dfb/agents/extra/opencode/bin/opencode", "the program is the session image's, where its record names it"


# ------------------------------------------------------------------------------------------------ a stand-in for a provider
THREE = dict(A="ALA", R="ARG", N="ASN", D="ASP", C="CYS", Q="GLN", E="GLU", G="GLY", H="HIS", I="ILE", L="LEU", K="LYS", M="MET", F="PHE", P="PRO", S="SER",
             T="THR", W="TRP", Y="TYR", V="VAL")


def steps(task):
    """What the stand-in has the agent do, one tool call per answer: look, write a straight chain as model.pdb, ask the
    evaluator, have the viewer draw it, look at the picture, find the model with each search tool, keep a list and notes.
    Every tool the description leaves the model is called once at least. -> [(tool, input)]"""
    seq = max((x.strip() for x in task.split("\n") if re.fullmatch(r"[A-Z]{10,}", x.strip())), key=len, default="")
    atom = "ATOM  %5d  CA  %3s A%4d    %8.3f%8.3f%8.3f  1.00  0.00           C\n"
    pdb = "".join(atom % (i + 1, THREE.get(x, "UNK"), i + 1, 3.3 * i, 1.4 * (i % 2), 0.0) for i, x in enumerate(seq)) + "TER\nEND\n"
    return [("bash", {"command": "ls -la; time_left", "description": "look"}),
            ("write", {"filePath": "model.pdb", "content": pdb}),
            ("bash", {"command": "python evaluate/evaluate.py model.pdb | tail -n 3", "description": "evaluate"}),
            ("bash", {"command": "python view/view.py model.pdb --out model.png | tail -n 2", "description": "draw"}),
            ("read", {"filePath": "model.png"}),
            ("glob", {"pattern": "*.pdb"}),
            ("grep", {"pattern": "^TER", "include": "*.pdb"}),
            ("todowrite", {"todos": [{"content": "keep notes", "status": "in_progress", "priority": "high"}]}),
            ("write", {"filePath": "notes.md", "content": "# Notes\n\na straight chain\n"}),
            ("edit", {"filePath": "notes.md", "oldString": "a straight chain", "newString": "a straight chain, evaluated"})]


def first_text(request):
    """The text of the first user message in a request of either interface."""
    first = [m for m in request["messages"] if m.get("role") == "user"][0]["content"]
    return first if isinstance(first, str) else "".join(x.get("text", "") for x in first if isinstance(x, dict) and x.get("type") == "text")


class StandIn(http.server.BaseHTTPRequestHandler):
    """Answers the model calls of the Anthropic interface and of chat completions with the scripted session, and keeps every request."""
    protocol_version = "HTTP/1.1"
    seen = []

    def log_message(self, *a):
        pass

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        StandIn.seen.append(dict(path=self.path, headers={k.lower(): v for k, v in self.headers.items()}, body=request))
        done = sum(1 for m in request.get("messages", []) if m.get("role") == "assistant")
        plan = steps(first_text(request))
        tool, args = plan[done] if done < len(plan) else (None, None)
        text = "I look at what is here." if done == 0 else "" if tool else "The model is in model.pdb: a straight chain."
        if self.path.split("?")[0].endswith("/v1/messages"):
            ev = [("message_start", {"type": "message_start", "message": {"id": f"msg_{done}", "type": "message", "role": "assistant", "model": request.get("model"), "content": [],
                                                                            "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 100, "output_tokens": 1}}})]
            if text:
                ev += [("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
                       ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}}),
                       ("content_block_stop", {"type": "content_block_stop", "index": 0})]
            if tool:
                k = 1 if text else 0
                ev += [("content_block_start", {"type": "content_block_start", "index": k, "content_block": {"type": "tool_use", "id": f"toolu_{done}", "name": tool, "input": {}}}),
                       ("content_block_delta", {"type": "content_block_delta", "index": k, "delta": {"type": "input_json_delta", "partial_json": json.dumps(args)}}),
                       ("content_block_stop", {"type": "content_block_stop", "index": k})]
            ev += [("message_delta", {"type": "message_delta", "delta": {"stop_reason": "tool_use" if tool else "end_turn", "stop_sequence": None}, "usage": {"output_tokens": 20}}),
                   ("message_stop", {"type": "message_stop"})]
            body = "".join(f"event: {n}\ndata: {json.dumps(d)}\n\n" for n, d in ev).encode()
        else:
            base = {"id": f"chatcmpl-{done}", "object": "chat.completion.chunk", "created": 0, "model": request.get("model")}
            chunks = [dict(base, choices=[{"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": None}])]
            if tool:
                call = {"index": 0, "id": f"call_{done}", "type": "function", "function": {"name": tool, "arguments": json.dumps(args)}}
                chunks.append(dict(base, choices=[{"index": 0, "delta": {"tool_calls": [call]}, "finish_reason": None}]))
            chunks.append(dict(base, choices=[{"index": 0, "delta": {}, "finish_reason": "tool_calls" if tool else "stop"}],
                               usage={"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}))
            body = ("".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n").encode()
        self.send_response(200)
        for k, v in (("Content-Type", "text/event-stream"), ("Content-Length", str(len(body))), ("Connection", "close")):
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)
        self.close_connection = True


def session_against_the_stand_in(api, model, effort):
    """One session of opencode through `dfb run --isolation container`, against the stand-in behind the benchmark's
    gateway. -> (the requests the stand-in got, the run's directory, the session's number, the task text)"""
    needs_opencode(scorer=True)
    d = T.scratch(f"opencode_standin_{api}")
    StandIn.seen = []
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), StandIn)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        with open(os.path.join(d, "providers.json"), "w") as f:              # a model server of one's own, without a key
            json.dump({"standin": {"about": "a stand-in for a provider, on this machine", "apis": [api], "url": f"http://127.0.0.1:{server.server_address[1]}"}}, f)
        ds = T.dataset(d, n=1)
        r = T.dfb("run", "-a", "opencode", "-m", f"standin/{model}", "--effort", effort, "-d", ds, "--setting", "closed-book", "--evaluator", "geometry", "--isolation", "container",
                  "--minutes", "3", "--start-gap", "0", "--rerun", "none", "--name", "standin", "-o", os.path.join(d, "runs"), env={"DFB_PROVIDERS": os.path.join(d, "providers.json")},
                  timeout=600)
    finally:
        server.shutdown()
        server.server_close()
    assert r.returncode == 0, f"dfb run ended with {r.returncode}:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}"
    run = os.path.join(d, "runs", "standin")
    (number, target), = T.read_json(os.path.join(run, "targets.json")).items()
    rec = [x for x in datasets.load(ds) if x["target"] == target][0]
    task = tasktext.fill(tasktext.task_text(ds, "closed-book", ["geometry"]), rec, 3, C.CORES)
    return list(StandIn.seen), run, number, task


def whole_session(api, model, effort):
    seen, run, number, task = session_against_the_stand_in(api, model, effort)
    sd = os.path.join(run, "sessions", number)
    result, events = T.read_json(sd + ".trace/result.json"), T.read_jsonl(sd + ".trace/events.jsonl")
    plan = steps(task)
    # the session: in a container of its own, with that container's /proc readable and nothing else beyond the rules, as its record and the run's say
    assert result["isolation"] == "container" and {k: result["container"][k] for k in GIVEN} == GIVEN, (result.get("isolation"), result.get("container"))
    head = T.read_json(os.path.join(run, "run.json"))
    assert head["isolation"] == "container" and {k: head["container"][k] for k in GIVEN} == GIVEN and head["harness_version"] == shipped()["version"], \
        {k: head.get(k) for k in ("isolation", "container", "harness_version")}
    # every tool the stand-in asked for ran in the sandbox and gave an answer that is no error
    called = [e["name"] for e in events if e["kind"] == "tool"]
    assert called == [t for t, _ in plan], f"the agent ran {called}; the stand-in asked for {[t for t, _ in plan]}"
    failed = [e["text"][:300] for e in events if e["kind"] == "result" and e["error"]]
    assert not failed, f"tools that failed in the sandbox: {failed}"
    assert (result["ok"], result["stop"], result["exit_code"], result["turns"], result["harness"], result["api"], result["effort"]) == \
        (True, "ended", 0, len(plan), "opencode", api, effort), result
    assert result["tokens"]["model_calls"] == len(plan) + 1 == len(seen) and result["tokens"]["total_tokens"] == 120 * len(seen), result["tokens"]
    assert result["final"] == "The model is in model.pdb: a straight chain." and {"say", "tool", "result", "end"} <= {e["kind"] for e in events}
    back = {name: e["text"] for name, e in zip(called, [e for e in events if e["kind"] == "result"])}
    assert "model.pdb" in back["glob"] and "TER" in back["grep"], f"the search tools found the model: {back['glob'][:200]!r}, {back['grep'][:200]!r}"
    assert set(called) == TOOLS and open(os.path.join(sd, "notes.md")).read() == "# Notes\n\na straight chain, evaluated\n", "every tool was called, and the edit tool changed the notes"
    kept = sorted(glob.glob(sd + ".trace/files/notes.md.v*"))               # (written and changed within a second: the trace may hold one version or two)
    assert kept and open(kept[-1]).read() == "# Notes\n\na straight chain, evaluated\n", "the session's notes are kept in the trace, as for every agent program"
    # the model: written by opencode's write tool, kept as a version, evaluated in the session, scored
    (row,) = T.read_jsonl(os.path.join(run, "units.jsonl"))
    assert row["model"] and row["error"] is None and row["versions"] == 1 and row["ending"] == "model" and row["gdt_ts"] > 0 and row["harness"] == "opencode", row
    assert os.path.isfile(os.path.join(sd, "model.pdb")) and os.path.isfile(os.path.join(sd, "model.png")) and os.path.isfile(sd + ".trace/evaluations/001.txt")
    # the requests: the task text unchanged, opencode's own tools and no other, the session's model
    assert first_text(seen[0]["body"]) == task, "the first user message is the task text of the run, unchanged"
    assert all(q["body"]["model"] == seen[0]["body"]["model"] for q in seen) and len({q["path"].split("?")[0] for q in seen}) == 1, [q["path"] for q in seen]
    # the gateway of the session: every call answered, every call for the session's model, nothing refused
    log = gateway_log(sd)
    assert len(log) == len(seen) and all(" -> 200, " in ln and " !! " not in ln and f" [{seen[0]['body']['model']}] " in ln for ln in log), [ln[17:] for ln in log]
    return seen, result


def test_a_whole_session_through_the_anthropic_interface_against_a_stand_in():
    seen, result = whole_session("anthropic", "claude-fable-5-2", "low")
    for q in seen:
        body = q["body"]
        assert q["path"].split("?")[0] == "/v1/messages" and {t["name"] for t in body["tools"]} == TOOLS, [t.get("name") for t in body["tools"]]
        assert not [t for t in body["tools"] if t.get("type") not in (None, "custom")] and "mcp_servers" not in body and "container" not in body, "no tool the provider would run"
        assert body["thinking"]["type"] == "adaptive" and body["output_config"] == {"effort": "low"}, "the run's effort, as the interface takes it for this model"
        assert "temperature" not in body and "top_p" not in body and body["tool_choice"] == {"type": "auto"} and body["stream"] is True
    answer = [b for m in seen[5]["body"]["messages"] if m["role"] == "user" and isinstance(m["content"], list) for b in m["content"] if b.get("type") == "tool_result"][-1]
    kinds = [(p.get("type"), (p.get("source") or {}).get("media_type")) for p in answer["content"]] if isinstance(answer["content"], list) else []
    assert ("image", "image/png") in kinds, f"the picture the viewer drew is in the answer of the read tool: {kinds}"
    print(f"\nopencode against a stand-in, Anthropic interface: {len(seen)} model calls, {result['turns']} tool calls, {result['minutes']} min; "
          "the picture reached the model inside the tool's answer")


def test_a_whole_session_through_chat_completions_against_a_stand_in():
    seen, result = whole_session("openai-chat", "the-model", "medium")
    for q in seen:
        body = q["body"]
        assert q["path"].split("?")[0] == "/v1/chat/completions" and {t["function"]["name"] for t in body["tools"]} == TOOLS, body["tools"]
        assert all(t["type"] == "function" for t in body["tools"]) and not any(k in body for k in ("web_search_options", "plugins", "search_parameters")), "no tool the provider would run"
        assert body["reasoning_effort"] == "medium" and "temperature" not in body and body["stream"] is True, {k: v for k, v in body.items() if k not in ("messages", "tools")}
    parts = [p for m in seen[5]["body"]["messages"] if m["role"] == "user" and isinstance(m["content"], list) for p in m["content"]]
    assert any(p.get("type") == "image_url" and p["image_url"]["url"].startswith("data:image/png;base64,") for p in parts), \
        f"the picture the viewer drew is given to the model as data, in a user message: {[p.get('type') for p in parts]}"
    print(f"\nopencode against a stand-in, chat completions: {len(seen)} model calls, {result['turns']} tool calls, {result['minutes']} min; "
          "the picture reached the model as a data address")


# ------------------------------------------------------------------------------------------------ a real model
def test_opencode_folds_a_target_with_a_real_model_through_the_gateway_to_vertex_ai():
    if os.environ.get("DFB_E2E") != "1":
        T.skip("DFB_E2E is not 1: this test calls a real model and costs money")
    needs_opencode(scorer=True)
    if not providers.credentials({"credentials": "adc"})[0]:
        T.skip("no application-default credentials for Vertex AI on this machine (`gcloud auth application-default login`)")
    if datasets.missing_references("casp16"):
        T.skip("the references of casp16 are not on this machine (datasets/casp16/README.md)")
    provider, model, target, name = "vertex-anthropic", "claude-fable-5-2", "T1231", "e2e_opencode_container"
    runs = os.environ.get("DFB_E2E_RUNS") or os.path.join(T.base(), "e2e_opencode")
    run, dump = os.path.join(runs, name), os.path.join(runs, name + ".requests")
    if not os.path.isfile(os.path.join(run, "summary.json")):               # made once: a run that is there is checked again
        os.makedirs(dump, exist_ok=True)
        r = T.dfb("run", "-a", "opencode", "-m", f"{provider}/{model}", "--effort", "low", "-d", "casp16", "--isolation", "container",
                  "--setting", "closed-book", "--evaluator", "geometry", "--targets", target, "--minutes", "8", "--start-gap", "0", "--rerun", "none", "--name", name, "-o", runs,
                  env={"DFB_PROVIDERS": PROVIDERS, "GATEWAY_DUMP": dump}, timeout=1500)
        assert r.returncode == 0, f"dfb run ended with {r.returncode}:\n{r.stdout[-1500:]}\n{r.stderr[-1500:]}"
    head = T.read_json(os.path.join(run, "run.json"))
    assert (head["provider"], head["api"], head["harness"], head["model"], head["effort"]) == (provider, "anthropic", "opencode", model, "low"), head
    assert head["isolation"] == "container" and {k: head["container"][k] for k in GIVEN} == GIVEN, "the run's record says how its sessions were isolated and what they were given beyond the rules"
    assert head["harness_file"]["container"] == {"proc": True} and head["harness_file"]["isolation"] == "container", "... and holds the description it was made with"
    (number, t), = T.read_json(os.path.join(run, "targets.json")).items()
    sd = os.path.join(run, "sessions", number)
    result, events = T.read_json(sd + ".trace/result.json"), T.read_jsonl(sd + ".trace/events.jsonl")
    # the agent worked: tool calls, of opencode's own tools only, and a model at the top of its directory that was scored
    called = collections.Counter(e["name"] for e in events if e["kind"] == "tool")
    assert called and not set(called) - TOOLS, f"the agent made no tool call, or called tools it was not offered: {dict(called)}; its last words: {result.get('final')!r:.400}"
    assert result["stop"] == "ended" and result["tokens"]["total_tokens"] > 0 and result["minutes"] <= 11.5, {k: result[k] for k in ("stop", "ok", "minutes", "exit_code")}
    rows = T.read_jsonl(os.path.join(run, "units.jsonl"))
    assert rows and all(u["target"] == t == target and u["model"] and u["error"] is None and u["gdt_ts"] > 0 and u["tm"] > 0 for u in rows), rows
    assert os.path.isfile(os.path.join(sd, "model.pdb")) and os.path.isfile(sd + ".scored.pdb")
    # the gateway's log, by status only: every answered call was a call of the session's model, and nothing was refused
    log = gateway_log(sd)
    calls = [ln for ln in log if " -> " in ln and " !! " not in ln]
    statuses = collections.Counter(ln.split(" -> ", 1)[1].split(",")[0].strip() for ln in calls)
    assert calls and set(statuses) == {"200"}, f"calls by status: {dict(statuses)}"
    assert all(" POST /v1/messages" in ln and f" [{model}] " in ln and "[fallback model]" not in ln and "[also model]" not in ln for ln in calls), \
        "a call that was not a call of the session's model"
    refused = collections.Counter("provider tool" if "provider tool" in ln else "model not served" if "model not served" in ln else "refused" if "[refused" in ln else "failed"
                                  for ln in log if ln not in calls)
    assert not refused, f"calls the gateway refused or that failed: {dict(refused)}"
    # what the model was offered, from the requests themselves (the gateway kept them): opencode's own tools, no tool of the provider, no web tool
    requests = [T.read_json(p) for p in sorted(glob.glob(os.path.join(dump, "*.request.json")))]
    assert len(requests) == len(calls), f"{len(requests)} requests were kept for {len(calls)} answered calls"
    for body in requests:
        assert {x["name"] for x in body["tools"]} == TOOLS, sorted(x["name"] for x in body["tools"])
        assert not [x for x in body["tools"] if x.get("type") not in (None, "custom")] and "mcp_servers" not in body and "container" not in body, "a tool the provider would run"
        assert not [x["name"] for x in body["tools"] if re.search(r"web|search|fetch|browse|url", x["name"], re.I)], "a web tool"
        assert body["thinking"]["type"] == "adaptive" and body["output_config"] == {"effort": "low"}, (body.get("thinking"), body.get("output_config"))
    rec = [x for x in datasets.load("casp16") if x["target"] == target][0]
    assert first_text(requests[0]) == tasktext.fill(tasktext.task_text("casp16", "closed-book", ["geometry"]), rec, 8, C.CORES), "the model got the task text of the run, unchanged"
    tokens = result["tokens"]
    print(f"\nopencode {head['harness_version']} + {model} (effort low) through the Anthropic interface of the gateway to Vertex AI, in a container of its own with its /proc readable: "
          f"{dict(called)} tool calls; GDT_TS {[u['gdt_ts'] for u in rows]}, TM-score {[u['tm'] for u in rows]}, lDDT {[u.get('lddt') for u in rows]}; {result['minutes']} of 8 min; "
          f"{len(calls)} model calls, all answered 200, none refused; tokens: {tokens['input']} not from the cache, {tokens['cached']} from it, {tokens['output_tokens']} out; "
          f"cost {result.get('cost_usd')} ({result.get('cost_from') or 'no price known for this model'}); {run}")


if __name__ == "__main__":
    T.main(globals())
