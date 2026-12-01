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
"""Gemini CLI with one model: agents/gemini-cli-one-model.json beside the published agents/gemini-cli/agent.json.

    python -m pytest tests/test_gemini_one_model.py        or        python tests/test_gemini_one_model.py [WORD ...]

Gemini CLI makes model calls of its own beside the agent's (is the conversation a loop? compress it), each under an alias of
its settings, and most aliases name small models. A session's gateway serves the model under test only, so with the
published description those calls are refused. The second description names the session's model in every alias of the
program's own uses, so that every call of a session is answered by the model under test, at the run's thinking level.

Checked, in three steps that need more and more of the machine:
  nothing but the two files     they are equal but for `about` and the aliases; the published aliases are kept; every alias
                                names the session's model and none sets a thinking level or budget of its own; every use
                                the program has (USES: read from the code of 0.71.1) is covered.
  the program's files and node  the program's own code resolves the settings a session gets: every alias of its table that
  (no session, no model)        is a use of its own, and every name its code asks a model by, comes out as the session's
                                model with the run's thinking level and the use's own other settings, for two levels; with
                                the published description they come out as other models.
  sessions against a stand-in   the program itself, in the sandbox, through its gateway, against a local server that plays
  (the sandbox, the program;    the model's endpoint, in the program's Vertex AI mode (the way of the published results) and
  no model)                     through the Gemini interface: a session of the new description sends no call for another
                                model and one of the published description still does; the program's own calls carry the
                                run's thinking level, at two levels; and a loop check that is answered can end a session,
                                which the program's closing record then calls a success.

Skipped with the reason where the program, node or the sandbox is not on the machine. No test calls a model.
"""
import collections
import http.server
import json
import os
import re
import shutil
import subprocess
import sys
import threading

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import support as T  # noqa: E402

from dfbench import agents, session  # noqa: E402
from dfbench import config as C  # noqa: E402

ONE, PUBLISHED = "gemini-cli-one-model", "gemini-cli"
MODEL = "gemini-4-neon"                              # a model of the published results: the program treats a model by its name
LEVELS = ("LOW", "XHIGH")                            # two levels, so that a level that is always the same would be found out
SETTINGS = "{PRIVATE}/home/.gemini/settings.json"
# The program's own uses of a model, as its code has them in 0.71.1 (bundle/: the table DEFAULT_MODEL_CONFIGS and the places
# that name an alias), and what each is for. THROUGH: the uses that take their model from the alias `gemini-3-flash-base`.
THROUGH = ("loop-detection", "llm-edit-fixer", "next-speaker-checker", "context-snapshotter", "web-search", "web-fetch", "web-fetch-fallback")
USES = {
    "loop-detection": "is the conversation an unproductive loop? Asked at a session's 30th model call and then every 5 to 15 calls",
    "loop-detection-double-check": "the same question once more, after an answer of 0.9 or more; confirmed twice in a session, the program ends it",
    "chat-compression-default": "the older part of a conversation that reaches half the context window is replaced by a summary (two calls)",
    "chat-compression-3-pro": "the same, for a model the program knows by name", "chat-compression-3-flash": "the same", "chat-compression-3.1-flash-lite": "the same",
    "chat-compression-2.5-pro": "the same", "chat-compression-2.5-flash": "the same", "chat-compression-2.5-flash-lite": "the same",
    "llm-edit-fixer": "mends an edit whose text was not found (only with tools.disableLLMCorrection = false)",
    "edit-corrector": "rewrites the escaping of a file's content (only with tools.disableLLMCorrection = false)",
    "next-speaker-checker": "should the program go on by itself after an answer without a tool call? (only with model.skipNextSpeakerCheck = false)",
    "summarizer-shell": "gives the agent a summary in place of a long output of a command (only with model.summarizeToolOutput)",
    "summarizer-default": "a line about the last session, for the list of sessions (not in a headless session)",
    "classifier": "chooses between two models for a prompt (only when a run names no model)",
    "prompt-completion": "completes what a person types (the interactive program)",
    "fast-ack-helper": "a short acknowledgement of a person's hint (the interactive program)",
    "web-search": "the web search tool (excluded by the description)", "web-fetch": "the tool that reads a web address (excluded)", "web-fetch-fallback": "the same",
    "context-snapshotter": "experimental context management (off)", "agent-history-provider-summarizer": "experimental context management (off)",
    "context-calibrator": "experimental context management (off); a name the code asks by that its table does not hold",
    "gemini-3-flash-base": "the base of seven uses; asked by name by the experimental context management",
    "gemini-2.5-flash-base": "a base of the table that no use takes", "gemini-3.5-flash-base": "a base of the table that no use takes",
}


def raw(name):
    """A description as its file has it (what is stored with a run), and its settings file."""
    a = agents.load(name)
    d = agents.record(a)
    return a, d, d["files"][SETTINGS]


def settings_of(a, api, level):
    """The settings file a session of this description gets, with the model and the level filled in."""
    _, _, files = session.plan(a, api, a["endpoints"][api], MODEL, "the task text", "/w/t000", {}, 180, agents.effort(a, level), 400, [4, 68], "t000", False, [], {}, "45678",
                               "SECRETSECRET", 0.0)
    (path, text), = files.items()
    assert path == "/w/t000.private/home/.gemini/settings.json", path
    return json.loads(text)


# ------------------------------------------------------------------------------------------------ the two files
def test_the_two_descriptions_are_equal_but_for_the_aliases():
    one, d1, s1 = raw(ONE)
    _, d0, s0 = raw(PUBLISHED)
    assert one["name"] == ONE and agents.check(one) == [], agents.check(one)
    assert "agents/gemini-cli/agent.json" in d1["about"] and "one difference" in d1["about"], "`about` says which description this is, and that it differs in one thing"
    a1, a0 = s1["modelConfigs"].pop("customAliases"), s0["modelConfigs"].pop("customAliases")
    assert d1.pop("about") != d0.pop("about")
    for d in (d1, d0):                               # what an endpoint says about itself is `about` too: the published one tells of the refused calls
        for endpoint in d["endpoints"].values():
            endpoint.pop("about", None)
    assert d1 == d0, "the two descriptions differ in more than `about` and the aliases: " + ", ".join(sorted(k for k in set(d1) | set(d0) if d1.get(k) != d0.get(k)))
    assert all(a1.get(k) == v for k, v in a0.items()), "an alias of the published description was changed"
    assert len(a1) > len(a0), "the second description has the aliases of the published one: nothing differs"
    for api in ("vertex", "gemini"):                 # and so are the settings files of a session, for both kinds of endpoint
        f1, f0 = settings_of(one, api, "HIGH"), settings_of(agents.load(PUBLISHED), api, "HIGH")
        f1["modelConfigs"].pop("customAliases"), f0["modelConfigs"].pop("customAliases")
        assert f1 == f0, f"the settings file of a session with the {api} endpoint differs in more than the aliases"


def test_every_alias_names_the_sessions_model_and_leaves_the_thinking_level_to_the_run():
    _, _, s = raw(ONE)
    aliases, overrides = s["modelConfigs"]["customAliases"], s["modelConfigs"]["customOverrides"]
    # One rule sets the thinking level, for every call of the session's model: the agent's own and the program's.
    assert overrides == [{"match": {"model": "{MODEL}"}, "modelConfig": {"generateContentConfig": {"thinkingConfig": {"thinkingLevel": "{EFFORT}"}}}}], overrides
    for name, alias in aliases.items():
        assert alias["modelConfig"]["model"] == "{MODEL}", f"{name} names {alias['modelConfig'].get('model')!r}"
        # A custom alias takes the place of the program's own of that name, whole: one that had `extends` must say it again.
        assert set(alias) <= {"extends", "modelConfig"} and alias.get("extends") in (None, "base"), f"{name}: {alias}"
        own = alias["modelConfig"].get("generateContentConfig", {})
        # A budget of its own would be sent beside the run's level, in one call; a level of its own is what the run's level
        # replaces. Neither belongs here: the one rule above is all that says how much a call thinks.
        assert "thinkingConfig" not in own and set(own) <= {"temperature", "maxOutputTokens"}, f"{name} sets {sorted(own)}"
    for use in USES:
        assert use in aliases or (use in THROUGH and "gemini-3-flash-base" in aliases), f"the program's use {use} ({USES[use]}) still names another model"
    assert set(aliases) <= set(USES), f"aliases that are no use of the program: {sorted(set(aliases) - set(USES))}"


# ------------------------------------------------------------------------------------------------ the program's own code
RESOLVE = r"""
import fs from "node:fs";
const [dist, namesFile, ...settingsFiles] = process.argv.slice(1);
const m = await import(dist);
if (!m.ModelConfigService || !m.DEFAULT_MODEL_CONFIGS) { console.log(JSON.stringify({missing: true})); process.exit(0); }
const D = m.DEFAULT_MODEL_CONFIGS, names = JSON.parse(fs.readFileSync(namesFile, "utf8"));
const chain = (n) => { const out = []; for (let a = n; a && D.aliases[a] && out.length < 50; a = D.aliases[a].extends) out.push(a); return out; };
const table = Object.fromEntries(Object.keys(D.aliases).map((n) => [n, chain(n)]));
const sessions = settingsFiles.map((f) => {
  const mc = JSON.parse(fs.readFileSync(f, "utf8")).modelConfigs || {};
  const service = new m.ModelConfigService({...D, ...mc, aliases: D.aliases, overrides: D.overrides});      // as the program's Config lays a settings file over its own table
  const out = {};
  for (const n of new Set([...Object.keys(D.aliases), ...Object.keys(mc.customAliases || {}), ...names.asked])) {
    try { out[n] = service.getResolvedConfig({model: n}); } catch (e) { out[n] = null; }
  }
  return {uses: out, agent: service.getResolvedConfig({model: names.model, isChatModel: true})};
});
console.log(JSON.stringify({table, sessions}));
"""
ASKED = (re.compile(r'\{ model: "([A-Za-z0-9.-]+)" \}'), re.compile(r'queryLoopDetectionModel\("([A-Za-z0-9.-]+)"'), re.compile(r'_MODEL_ALIAS = "([A-Za-z0-9.-]+)"'),
         re.compile(r'return "(chat-compression-[A-Za-z0-9.-]+)"'))


def program():
    """-> the description of the published agent, whose program both descriptions run; skips where the program is not."""
    a = agents.load(PUBLISHED)
    if not agents.there(a):
        T.skip(f"Gemini CLI is not on this machine ({a['program']}; HARNESS_GEMINI_CLI says where it is)")
    return a


def program_code():
    """-> (node, the directory of the program's files), or skips."""
    a = program()
    where = shutil.which(a["program"]) if os.path.sep not in a["program"] else a["program"]
    bundle = os.path.dirname(os.path.realpath(where))
    node = os.path.join(os.path.dirname(os.path.abspath(where)), "node")
    node = node if os.path.isfile(node) else shutil.which("node")
    if not node or not os.path.isfile(os.path.join(bundle, "gemini.js")):
        T.skip("Gemini CLI is not here as its npm package with node: its own code cannot be asked what it makes of the settings")
    return node, bundle


def resolved(levels):
    """What the program's own code makes of the settings of a session, for both descriptions and each level:
    -> (the chains of the program's table {alias: [alias, what it extends, ...]}, the names its code asks a model by,
    {(description, level): {"uses": {name: what the name resolves to}, "agent": what the session's model resolves to for the agent's own calls}})."""
    node, bundle = program_code()
    with open(os.path.join(bundle, "gemini.js")) as f:
        dist = re.search(r'import\("\./(dist-[A-Z0-9]+\.js)"\)', f.read())
    if not dist:
        T.skip("this version of Gemini CLI is built another way than 0.71.1: the test does not find the module with its settings code")
    with open(os.path.join(bundle, dist.group(1))) as f:
        chunks = sorted(set(re.findall(r'from "\./(chunk-[A-Z0-9]+\.js)"', f.read())))
    asked = set()
    for name in chunks:                              # every name the program's code asks a model by
        with open(os.path.join(bundle, name), errors="replace") as f:
            text = f.read()
        asked |= {x for rx in ASKED for x in rx.findall(text)}
    d = T.scratch("gemini_one_model_resolve")
    with open(os.path.join(d, "names.json"), "w") as f:
        json.dump(dict(asked=sorted(asked), model=MODEL), f)
    keys = [(name, level) for name in (ONE, PUBLISHED) for level in levels]
    for k, (name, level) in enumerate(keys):
        with open(os.path.join(d, f"settings{k}.json"), "w") as f:
            json.dump(settings_of(agents.load(name), "vertex", level), f)
    # (in a home of its own, like every question to an agent program: nothing of the program is to appear in the home of whoever runs the tests)
    r = subprocess.run([node, "--input-type=module", "-e", RESOLVE, os.path.join(bundle, dist.group(1)), os.path.join(d, "names.json")]
                       + [os.path.join(d, f"settings{k}.json") for k in range(len(keys))], capture_output=True, text=True, timeout=120, cwd=d,
                       env=dict(os.environ, HOME=d, GEMINI_CLI_HOME=d))
    assert r.returncode == 0, r.stderr[-2000:]
    out = json.loads(r.stdout.strip().split("\n")[-1])
    if out.get("missing"):
        T.skip("this version of Gemini CLI does not hand out its settings code (ModelConfigService, DEFAULT_MODEL_CONFIGS) as 0.71.1 does")
    assert asked >= {"loop-detection", "loop-detection-double-check", "chat-compression-default"}, sorted(asked)
    return out["table"], asked, dict(zip(keys, out["sessions"]))


def own_uses(table, asked, uses):
    """The names that are uses of the program's own, of all that were resolved: every name its code asks a model by, every
    custom alias, and every alias of its table but the ones a person names a chat model by (they take their settings from
    `chat-base`) and the base that names no model."""
    return sorted(n for n in uses if n in asked or n in USES or (n in table and "chat-base" not in table[n] and n != "base"))


def but_thinking(config):
    return {k: v for k, v in config["generateContentConfig"].items() if k != "thinkingConfig"}


def test_the_programs_own_code_resolves_every_use_to_the_sessions_model_at_the_runs_level():
    table, asked, sessions = resolved(LEVELS)
    for level in LEVELS:
        one, pub = sessions[(ONE, level)], sessions[(PUBLISHED, level)]
        uses = own_uses(table, asked, one["uses"])
        new = [n for n in uses if n not in USES]
        assert not new, f"this version of the program has uses the description does not know: {new} (read what they are for, and add them to USES and to the aliases)"
        assert set(USES) <= set(uses), sorted(set(USES) - set(uses))
        assert one["agent"] == pub["agent"] and one["agent"]["model"] == MODEL, "the agent's own calls are the published ones"
        assert one["agent"]["generateContentConfig"]["thinkingConfig"] == {"includeThoughts": True, "thinkingLevel": level}, one["agent"]
        for n in uses:
            got, was = one["uses"][n], pub["uses"][n]
            assert got and got["model"] == MODEL, f"{n} at {level}: {got and got['model']}"
            # The run's level and nothing else: no budget (the program's own setting of four uses), no level of the use's own
            # (context-snapshotter names HIGH). `includeThoughts`, which the agent's calls carry besides, asks for the
            # summaries of the thoughts and sets no level; the program's own calls do not ask for them and are left so.
            assert got["generateContentConfig"].get("thinkingConfig") == {"thinkingLevel": level}, f"{n} at {level}: {got['generateContentConfig'].get('thinkingConfig')}"
            assert but_thinking(got) == but_thinking(was), f"{n}: the use's own request settings changed: {but_thinking(was)} -> {but_thinking(got)}"
        # ... and with the published description the uses name other models: the difference this description makes
        other = {n: pub["uses"][n]["model"] for n in uses if pub["uses"][n]["model"] != MODEL}
        assert other.get("loop-detection") and other.get("loop-detection-double-check") and "chat-compression-default" not in other, other
        assert not [n for n in uses if n.startswith("chat-compression-") and n in other], "the published description compresses with the session's model"


# ------------------------------------------------------------------------------------------------ sessions against a stand-in
CALL = re.compile(r"^/(?:v1beta1|v1beta|v1)/(projects/[A-Za-z0-9._-]+/locations/[a-z0-9-]+/publishers/google/)?models/([A-Za-z0-9@._-]+)"
                  r":(streamGenerateContent|generateContent|countTokens)(?:\?.*)?$")
LOG = re.compile(r" POST \S*/models/([A-Za-z0-9@._-]+):(streamGenerateContent|generateContent|countTokens)\S*(.*)$")
# What turns the connections of the Vertex AI gateway to the stand-in (it connects to the hosts of Vertex AI by name, over
# TLS); read by every Python that is started meanwhile, and only the gateway is touched (as in tests/test_gateway_vertex.py).
TURN = ("import sys\nif any('gateway_vertex.py' in x for x in getattr(sys, 'orig_argv', sys.argv)):\n"
        "    import asyncio\n    _open = asyncio.open_connection\n"
        "    asyncio.open_connection = lambda host, port, ssl=None, **kw: _open('127.0.0.1', {port}, **kw)\n")


def words(content):
    return " ".join(str(p.get("text") or "") for p in (content or {}).get("parts") or [] if isinstance(p, dict))


class StandIn(http.server.BaseHTTPRequestHandler):
    """The Gemini interface as far as Gemini CLI uses it, at the paths of the Gemini API and of Vertex AI (with the server
    that issues Vertex AI's access tokens). The agent's own calls are streamed (`streamGenerateContent`) and are answered
    from the script: a shell command per call, then a last word. The program's own calls are not streamed
    (`generateContent`) and are answered by what they ask for. Every request is kept (`server.seen`)."""
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def answer(self, status, data, kind="application/json"):
        self.send_response(status)
        for k, v in (("Content-Type", kind), ("Content-Length", str(len(data))), ("Connection", "close")):
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)
        self.close_connection = True

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        m, s = CALL.match(self.path), self.server
        if self.path == "/token":
            return self.answer(200, b'{"access_token": "MADE-UP-ACCESS-TOKEN", "expires_in": 3600}')
        if not m:
            return self.answer(404, b'{"error": {"message": "the stand-in answers model calls only"}}')
        body = json.loads(body)
        config = body.get("generationConfig") or {}
        asks = set(((config.get("responseJsonSchema") or config.get("responseSchema") or {}).get("properties") or {}))
        use = ("agent" if m.group(3) == "streamGenerateContent" else "count" if m.group(3) == "countTokens" else "loop" if "unproductive_state_confidence" in asks
               else "compression" if "state_snapshot" in words(body.get("systemInstruction")) else "other")
        with s.lock:
            n = s.count[use] = s.count.get(use, 0) + 1
            s.seen.append(dict(use=use, n=n, model=m.group(2), vertex=bool(m.group(1)), thinking=config.get("thinkingConfig"), last=words((body.get("contents") or [{}])[-1])[:300],
                               config={k: v for k, v in config.items() if k not in ("thinkingConfig", "responseJsonSchema", "responseMimeType")}))
        usage = {"promptTokenCount": 1000, "candidatesTokenCount": 10, "totalTokenCount": 1010}

        def said(part):
            return {"candidates": [{"content": {"role": "model", "parts": [part]}, "finishReason": "STOP", "index": 0}], "usageMetadata": usage, "modelVersion": m.group(2)}

        if use == "count":
            return self.answer(200, b'{"totalTokens": 100}')
        if use == "agent":
            if n == s.script.get("full_at"):         # the conversation is said to fill more than half the context window: a compression comes before the next call
                usage.update(promptTokenCount=600000, totalTokenCount=600010)
            step = {"functionCall": {"name": "run_shell_command", "args": {"command": f"echo step-{n}", "description": "a step of the stand-in"}}}
            data = said(step if n <= s.script["steps"] else {"text": "The work is done."})
            return self.answer(200, ("data: " + json.dumps(data) + "\r\n\r\n").encode(), "text/event-stream")
        if use == "loop":
            text = json.dumps({"unproductive_state_analysis": "the made-up analysis of the stand-in", "unproductive_state_confidence": s.script.get("confidence", 0.0)})
        else:
            text = "<state_snapshot>a made-up snapshot of the stand-in</state_snapshot>"
        self.answer(200, json.dumps(said({"text": text})).encode())


def sessions_against_stand_ins(d, plans):
    """Run one session per plan {name: (description, level, kind of endpoint, script)} side by side, each through `dfb run`
    (the sandbox, the program, its gateway) against a stand-in of its own. Kind of endpoint: "vertex", the program's own
    Vertex AI mode behind gateway_vertex.py, the way of the published results; or "gemini", the Gemini interface behind
    gateway_api.py. -> {name: (what the stand-in was asked, the model calls of the gateway's log as (model, outcome), the
    records the program printed)}."""
    T.needs_sandbox()
    if not os.path.isfile(os.path.join(C.PACKAGE, "scoring", "bin", "TMscore")):          # (a run scores what a session leaves; it is another process, with a Python of its own)
        T.skip("the scorer is not built (dfbench/scoring/build.sh)")
    a = program()
    ds = T.dataset(d)
    started = {}
    for name, (description, level, api, script) in plans.items():
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), StandIn)
        server.seen, server.count, server.lock, server.script, server.daemon_threads = [], {}, threading.Lock(), script, True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        port = server.server_address[1]
        # Both descriptions run the same program: the second one has no setting of its own for where the program is.
        env = {"HARNESS_GEMINI_CLI_ONE_MODEL": a["program"], "HARNESS_GEMINI_CLI": a["program"]}
        if api == "gemini":                          # a provider of the test's own, at the stand-in's address
            with open(os.path.join(d, name + ".providers.json"), "w") as f:
                json.dump({"stand-in": {"about": "The test's stand-in for the Gemini interface.", "apis": ["gemini"], "url": f"http://127.0.0.1:{port}"}}, f)
            env.update(DFB_PROVIDERS=os.path.join(d, name + ".providers.json"))
        else:
            # The provider `vertex` with made-up credentials that name the stand-in as the server of access tokens, and a
            # gateway whose connections are turned to the stand-in. The location is none that exists: a gateway that was
            # not turned would find no host to send anything to.
            os.makedirs(os.path.join(d, name + ".turned"))
            with open(os.path.join(d, name + ".turned", "sitecustomize.py"), "w") as f:
                f.write(TURN.format(port=port))
            with open(os.path.join(d, name + ".credentials.json"), "w") as f:
                json.dump(dict(type="authorized_user", client_id="made-up-client", client_secret="made-up-client-secret", refresh_token="MADE-UP-REFRESH-TOKEN",
                               quota_project_id="made-up-project", token_uri=f"http://127.0.0.1:{port}/token"), f)
            env.update(PYTHONPATH=os.path.join(d, name + ".turned") + os.pathsep + T.REPO, GOOGLE_APPLICATION_CREDENTIALS=os.path.join(d, name + ".credentials.json"),
                       GOOGLE_CLOUD_PROJECT="made-up-project", GOOGLE_CLOUD_LOCATION="nowhere", ANTHROPIC_VERTEX_PROJECT_ID="", CLOUD_ML_REGION="", GATEWAY_GOOGLE_TIER="",
                       GATEWAY_DUMP="", DFB_PROVIDERS="")
        provider = "stand-in" if api == "gemini" else "vertex"
        started[name] = (server, T.dfb("run", "-a", description, "-m", f"{provider}/{MODEL}", "--effort", level, "-d", ds, "--setting", "closed-book", "--evaluator", "none",
                                       "--targets", "M1", "--minutes", "3", "--start-gap", "0", "--rerun", "none", "--name", name, "-o", os.path.join(d, "runs"),
                                       env=env, wait=False))
    out = {}
    try:
        for name, (server, process) in started.items():
            said, _ = process.communicate(timeout=600)
            assert process.returncode == 0, f"{name}: dfb run ended with {process.returncode}:\n{said[-2500:]}"
            head = T.read_json(os.path.join(T.run_dir(d, name), "run.json"))
            assert (head["api"], head["effort"], head["model"]) == (plans[name][2], plans[name][1], MODEL), head
            trace = os.path.join(T.run_dir(d, name), "sessions", "t000.trace")
            with open(os.path.join(trace, "network.log"), errors="replace") as f:      # (never shown whole: a line holds the address of the session's gateway)
                calls = [(m.group(1), "not served" if "!! model not served" in m.group(3) else m.group(3).split("->")[-1].split(",")[0].strip())
                         for m in map(LOG.search, f) if m]
            records = [json.loads(x["line"]) for x in T.read_jsonl(os.path.join(trace, "raw.jsonl")) if x["line"].startswith("{")]
            assert {x["vertex"] for x in server.seen} == {plans[name][2] == "vertex"}, "the calls came at the paths of the other kind of endpoint"
            out[name] = (list(server.seen), calls, records)
    finally:
        for server, process in started.values():
            if process.poll() is None:
                process.kill()
            server.shutdown()
            server.server_close()
    return out


def test_a_session_of_the_new_description_calls_one_model_and_one_of_the_published_calls_another():
    # 31 commands: the program's loop check comes with the 30th call of a session. After the third call the conversation is
    # said to be more than half the context window: the two calls of a compression.
    script = dict(steps=31, full_at=3)
    plans = {"one_low": (ONE, "LOW", "gemini", script), "one_xhigh": (ONE, "XHIGH", "vertex", script), "published": (PUBLISHED, "XHIGH", "vertex", script)}
    got = sessions_against_stand_ins(T.scratch("gemini_one_model"), plans)
    for name, level in (("one_low", "LOW"), ("one_xhigh", "XHIGH")):
        seen, calls, records = got[name]
        by = collections.Counter(x["use"] for x in seen)
        assert by == {"agent": 32, "loop": 1, "compression": 2}, f"{name}: the stand-in was asked {dict(by)}"
        assert records[-1]["type"] == "result" and records[-1]["status"] == "success" and sum(r["type"] == "tool_use" for r in records) == 31, records[-1]
        # every call the session made, as its gateway saw it: the session's model, answered; none refused
        assert len(calls) == 35 and set(calls) == {(MODEL, "200")}, f"{name}: {collections.Counter(calls)}"
        assert {x["model"] for x in seen} == {MODEL}
        # one thinking level for every call of the session: the agent's and the program's own
        agent, own = [x for x in seen if x["use"] == "agent"], [x for x in seen if x["use"] != "agent"]
        assert all(x["thinking"] == {"includeThoughts": True, "thinkingLevel": level} for x in agent), [x["thinking"] for x in agent][:2]
        assert all(x["thinking"] == {"thinkingLevel": level} for x in own), [(x["use"], x["thinking"]) for x in own]
        # the loop check keeps its own other settings (the program asks it at temperature 0), a compression has none
        settings = sorted(((x["use"], x["config"]) for x in own), key=str)
        assert settings == [("compression", {}), ("compression", {}), ("loop", {"temperature": 0, "topP": 1})], settings
    seen, calls, records = got["published"]
    by = collections.Counter(x["use"] for x in seen)
    assert by == {"agent": 32, "compression": 2}, f"published: the stand-in was asked {dict(by)}"
    refused = [model for model, outcome in calls if outcome == "not served"]
    assert len(refused) == 1 and refused[0] != MODEL, f"the published description's loop check asks for another model, which the gateway refuses: {collections.Counter(calls)}"
    assert collections.Counter(calls)[(MODEL, "200")] == 34 and records[-1]["status"] == "success", "and the session goes on without the check"
    assert all(x["thinking"] == {"thinkingLevel": "XHIGH"} for x in seen if x["use"] == "compression"), "the published compression carries the run's level too"


def test_a_loop_check_that_is_answered_can_end_a_session_and_the_closing_record_calls_it_a_success():
    """What the new description brings with it: the loop check is answered, so it can do what it is for. A check that says
    'a loop' (0.9 or more) is asked once more; confirmed, the program first puts a notice into the conversation, with the
    checker's words, and at the second time ends the session. Its records say so one line before the closing record,
    which has the status of a session that ended by itself."""
    got = sessions_against_stand_ins(T.scratch("gemini_one_model_loop"), {"loop": (ONE, "HIGH", "vertex", dict(steps=60, confidence=0.95))})
    seen, calls, records = got["loop"]
    by = collections.Counter(x["use"] for x in seen)
    assert by == {"agent": 38, "loop": 4}, f"the check and its confirmation, at the 30th call and ten calls later: {dict(by)}"
    assert set(calls) == {(MODEL, "200")} and all(x["thinking"] == {"thinkingLevel": "HIGH"} for x in seen if x["use"] == "loop")
    notice = [x for x in seen if x["use"] == "agent"][29]["last"]
    assert notice.startswith("System: Potential loop detected. Details: the made-up analysis of the stand-in"), f"the 30th call of the agent ends with: {notice!r}"
    assert sum(r["type"] == "tool_use" for r in records) == 38, "the session ended with 22 of the model's 60 steps undone"
    warning = {"type": "error", "severity": "warning", "message": "Loop detected, stopping execution"}
    assert {k: records[-2].get(k) for k in warning} == warning, records[-2]
    assert records[-1]["type"] == "result" and records[-1]["status"] == "success", records[-1]


if __name__ == "__main__":
    T.main(globals())
