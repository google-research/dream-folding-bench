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
"""The gateway of a session whose model is on Vertex AI, against stand-ins: no credentials and no network are needed.

    python -m pytest tests/test_gateway_vertex.py        or        python tests/test_gateway_vertex.py

A local server plays Vertex AI and the server that issues access tokens; the credentials are a made-up file of the
test. The gateway is the benchmark's own, unchanged: only where it connects to is turned to the stand-in, and its waits
are shortened. Checked: it serves the session's model and nothing else (another model, a tool the provider would run, a
request that is no model call, a wrong address are refused and never sent on); the call goes on with the credentials
of the examiner's side and without what the session sent as a key; the project and the location are the gateway's,
whatever a call names, and the location decides the host; an endpoint that is busy, silent or breaks an answer off is
asked again without the session noticing; the log has the form the session's result and the reports read (calls, a
refusal by the provider's filter, calls to a fallback model).

Then a whole session through its gateway (the last test): a made-up agent program in the sandbox calls its model
through the one port it has; the filter's refusal of its last call, and a safeguard's stop of an answer followed by the
gateway's refusal of the program's own fallback model, are found in the gateway's log, the sessions are run again by
the rule, and the fallback model is served in the second attempt only; a session that ends with the same words after
the same refused call, but whose answer no safeguard ended, is not run again. And a failed connection: a session whose
answer the endpoint broke off is run again, one that only closes with the words of a failed connection is not. (What a
session could send by hand in other ways of writing a request is in test_gateway_hardening.py, for the three gateways
alike.)
"""
import http.server
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import support as T  # noqa: E402

from dfbench import config as C  # noqa: E402

SANDBOX = os.path.join(C.PACKAGE, "sandbox")
ACCESS, REFRESH, QUOTA = "TEST-ACCESS-TOKEN-0123456789", "TEST-REFRESH-TOKEN-9876543210", "made-up-quota-project"
SEEN, COUNT, TOKENS = [], {}, []
LINE = re.compile(r"^\d\d:\d\d:\d\d +\d+\.\ds POST /\S+( \[[^\]]+\])* -> \d{3}, \d+ bytes")       # a call that was answered, as the reports count it
# what turns the gateway's connections to the stand-in (it connects to the hosts of Vertex AI by name, over TLS) and shortens its waits
TURN = ("import asyncio\n_open, _nap = asyncio.open_connection, asyncio.sleep\n"
        "asyncio.open_connection = lambda host, port, ssl=None, **kw: _open('127.0.0.1', {port}, **kw)\n"
        "asyncio.sleep = lambda seconds, *a: _nap(min(seconds, 0.2), *a)\n")


def answer_of(text="OK", finish="STOP", more=""):
    return ('{"candidates": [{"content": {"role": "model", "parts": [{"text": "%s"}]}, "finishReason": "%s"}], "usageMetadata": {"totalTokenCount": 7, "trafficType": "ON_DEMAND"}%s}'
            % (text, finish, more)).encode()


class Backend(http.server.BaseHTTPRequestHandler):
    """Vertex AI and the token server, as far as the gateway talks to them."""
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def answer(self, status, body, kind="application/json"):
        self.send_response(status)
        for k, v in (("Content-Type", kind), ("Content-Length", str(len(body))), ("Connection", "close")):
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def chunked(self, body, whole=True):
        self.send_response(200)
        for k, v in (("Content-Type", "application/json"), ("Transfer-Encoding", "chunked"), ("Connection", "close")):
            self.send_header(k, v)
        self.end_headers()
        half = len(body) // 2
        for piece in (body[:half], body[half:]) if whole else (body[:half],):
            self.wfile.write(b"%x\r\n%s\r\n" % (len(piece), piece))
        if whole:
            self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()
        self.close_connection = True

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if self.path == "/token":
            TOKENS.append(raw.decode())
            return self.answer(200, json.dumps({"access_token": ACCESS, "expires_in": 3600}).encode())
        try:
            body = json.loads(raw)
        except ValueError:
            body = {}
        case = body.get("case", "ok")
        n = COUNT[case] = COUNT.get(case, 0) + 1
        SEEN.append(dict(path=self.path, host=self.headers.get("Host"), auth=self.headers.get("Authorization"), quota=self.headers.get("x-goog-user-project"),
                         key=self.headers.get("x-goog-api-key"), cookie=self.headers.get("Cookie"), kind=self.headers.get("X-Vertex-AI-LLM-Request-Type"),
                         tier=self.headers.get("X-Vertex-AI-LLM-Shared-Request-Type"), mark=self.headers.get("x-made-up-header"), case=case, n=n, body=body))
        if case == "busy" and n == 1:
            self.answer(429, b'{"error": {"code": 429, "message": "Resource exhausted"}}')
        elif case == "always-busy":
            self.answer(429, b'{"error": {"code": 429, "message": "Resource exhausted"}}')
        elif case == "drop" and n == 1:
            self.close_connection = True
            self.connection.close()
        elif case == "blocked":
            self.answer(200, b'{"promptFeedback": {"blockReason": "PROHIBITED_CONTENT"}, "usageMetadata": {"trafficType": "ON_DEMAND"}}')
        elif case == "long":
            self.answer(200, answer_of("part of an answer", "MAX_TOKENS"))
        elif case == "safeguard":                                        # the provider's safeguard ends the answer, and the answer says so where its interface does
            self.answer(200, answer_of("the beginning of an answer", "SAFETY"))
        elif case == "words":                                            # an ordinary answer whose text holds a safeguard's words: the provider stopped nothing
            self.answer(200, answer_of("API Error: The model's safeguards flagged this message. (made-up text of a provider's safeguard)"))
        elif case == "cut":
            self.chunked(answer_of("a whole answer"), whole=n > 1)
        else:
            self.answer(200, answer_of())


def call(url, body=None, method="POST", raw=None):
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json", "x-goog-api-key": "what-the-session-holds", "Authorization": "Bearer what-the-session-holds",
                                                                         "x-made-up-header": "passed on"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, r.read().decode(errors="replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(errors="replace")
    except Exception as e:
        return 0, type(e).__name__


class StandIn:
    """The stand-in for Vertex AI and its token server, with made-up credentials that name it. `environment` is what a
    gateway needs to use them: where its credentials are, and nothing of this machine's own settings."""

    def __enter__(self):
        del SEEN[:], TOKENS[:]
        COUNT.clear()
        self.dir = T.scratch("gateway_vertex")
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Backend)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.port = self.server.server_address[1]
        self.credentials = os.path.join(self.dir, "credentials.json")
        with open(self.credentials, "w") as f:
            json.dump(dict(type="authorized_user", client_id="made-up-client", client_secret="made-up-client-secret", refresh_token=REFRESH, quota_project_id=QUOTA,
                           token_uri=f"http://127.0.0.1:{self.port}/token"), f)
        self.environment = {k: v for k, v in os.environ.items() if k not in ("GOOGLE_CLOUD_PROJECT", "ANTHROPIC_VERTEX_PROJECT_ID", "GOOGLE_CLOUD_LOCATION", "CLOUD_ML_REGION",
                                                                             "GATEWAY_GOOGLE_TIER", "GATEWAY_DUMP", "GATEWAY_FALLBACK_MODELS", "GATEWAY_WHOLE_ANSWERS")}
        self.environment.update(GOOGLE_APPLICATION_CREDENTIALS=self.credentials, PYTHONDONTWRITEBYTECODE="1")
        self.gateways = []
        return self

    def gateway(self, name="gateway", models="model-a", env=None, *options):
        """A gateway as a session starts it. -> (its address with the session's secret, its port, the path of its log)"""
        pf, log = os.path.join(self.dir, name + ".port"), os.path.join(self.dir, name + ".log")
        start = TURN.format(port=self.port) + f"import sys\nsys.path.insert(0, {SANDBOX!r})\nimport gateway_vertex as g\nasyncio.run(g.main())\n"
        p = subprocess.Popen([sys.executable, "-c", start, "--port-file", pf, "--log", log, "--models", models, *options], env=dict(self.environment, **(env or {})))
        self.gateways.append(p)
        for _ in range(300):
            if os.path.exists(pf) or p.poll() is not None:
                break
            time.sleep(0.1)
        assert os.path.exists(pf), "the gateway did not start"
        with open(pf) as f:
            port, secret = f.read().split()
        return f"http://127.0.0.1:{port}/{secret}", port, log

    def stop(self):
        for p in self.gateways:
            p.terminate()
        for p in self.gateways:
            p.wait(30)
        self.gateways = []

    def __exit__(self, *a):
        self.stop()
        self.server.shutdown()
        self.server.server_close()


def gemini(model="model-a", verb="generateContent", where=""):
    return f"/v1beta1/{where}publishers/google/models/{model}:{verb}"


def claude(model="model-a", verb="streamRawPredict", location="global", project="the-sessions-project"):
    return f"/v1/projects/{project}/locations/{location}/publishers/anthropic/models/{model}:{verb}"


ASK = {"contents": [{"role": "user", "parts": [{"text": "Reply with the single word OK."}]}], "generationConfig": {"maxOutputTokens": 64}}


def test_the_gateway_serves_the_sessions_model_and_nothing_else():
    with StandIn() as s:
        base, port, log = s.gateway()
        status, text = call(base + gemini(), ASK)
        assert status == 200 and '"text": "OK"' in text, f"the session's own model is served: {status} {text[:200]}"
        got = SEEN[-1]
        assert got["path"] == f"/v1beta1/projects/{QUOTA}/locations/global/publishers/google/models/model-a:generateContent", f"a call that names no project goes to the gateway's: {got['path']}"
        assert got["host"] == "aiplatform.googleapis.com" and got["auth"] == "Bearer " + ACCESS and got["quota"] == QUOTA, f"with the credentials of the examiner's side: {got}"
        assert got["key"] is None and got["mark"] == "passed on" and got["body"] == ASK, "what the session sent as a key is not sent on; the call itself is unchanged"
        assert len(TOKENS) == 1 and REFRESH in TOKENS[0], "the access token is asked for with the credentials' refresh token"
        refused = [
            ("another model of the same provider", call(base + gemini("model-b"), ASK), 403),
            ("a model of another provider", call(base + claude("claude-model"), {}), 403),
            ("the provider's web search as a tool", call(base + gemini(), dict(ASK, tools=[{"googleSearch": {}}])), 403),
            ("the provider's URL reading as a tool", call(base + gemini(), dict(ASK, tools=[{"urlContext": {}}])), 403),
            ("the provider's code execution as a tool", call(base + gemini(), dict(ASK, tools=[{"codeExecution": {}}])), 403),
            ("a provider's tool beside the program's own", call(base + gemini(), dict(ASK, tools=[{"functionDeclarations": [{"name": "run"}]}, {"googleSearchRetrieval": {}}])), 403),
            ("an embedding call", call(base + gemini(verb="embedContent"), ASK), 403),
            ("a request that is no model call (GET)", call(base + "/v1beta1/publishers/google/models", method="GET"), 403),
            ("the list of models of the project", call(base + "/v1beta1/projects/p/locations/global/publishers/google/models", {}), 403),
            ("the right path without the session's secret", call(f"http://127.0.0.1:{port}/wrong" + gemini(), ASK), 403),
            ("a model call that is not JSON", call(base + gemini(), raw=b"not json"), 400),
        ]
        wrong = [f"{what}: {status}, expected {want}: {text[:160]!r}" for what, (status, text), want in refused if status != want]
        assert not wrong, "\n".join(wrong)
        assert len(SEEN) == 1, f"what the gateway refuses is not sent on: {[x['path'] for x in SEEN[1:]]}"
        assert not [what for what, (status, text), _ in refused if ACCESS in text], "the token is in no answer"

        # what a session may send
        assert call(base + gemini(), dict(ASK, tools=[{"functionDeclarations": [{"name": "run_shell_command"}]}]))[0] == 200, "tools the agent program runs itself are passed"
        assert call(base + gemini(verb="streamGenerateContent") + "?alt=sse", ASK)[0] == 200 and SEEN[-1]["path"].endswith(":streamGenerateContent?alt=sse"), "the query of a call is passed"
        assert call(base + gemini(verb="countTokens"), ASK)[0] == 200
        # the project and the location are the gateway's, whatever a call names: a session does not choose who pays for a call, or where it is served
        assert call(base + gemini(where="projects/another-project/locations/europe-west4/"), ASK)[0] == 200
        assert SEEN[-1]["path"] == f"/v1beta1/projects/{QUOTA}/locations/global/publishers/google/models/model-a:generateContent" and SEEN[-1]["host"] == "aiplatform.googleapis.com", \
            f"a Gemini call that names a project and a location goes to the gateway's all the same: {SEEN[-1]}"
        status, text = call(base + claude(location="europe-west4"), {"anthropic_version": "vertex-2023-10-16", "messages": []})
        assert status == 200 and SEEN[-1]["path"] == claude(project=QUOTA) and SEEN[-1]["host"] == "aiplatform.googleapis.com" and SEEN[-1]["auth"] == "Bearer " + ACCESS, \
            f"a Claude model on Vertex AI, in the gateway's project and location: {status} {SEEN[-1]}"
        assert call(base + claude("model-a@20990101", "rawPredict"), {})[0] == 200, "a model named with its version is the session's model"
        assert len(TOKENS) == 1, "the access token is kept while it is valid"

        # the location decides the host, whatever location the program itself names
        us, _, us_log = s.gateway("us", "model-a", None, "--location", "us", "--project", "the-gateways-project")
        assert call(us + gemini(), ASK)[0] == 200 and SEEN[-1]["host"] == "aiplatform.us.rep.googleapis.com" and "/projects/the-gateways-project/locations/us/" in SEEN[-1]["path"], SEEN[-1]
        assert call(us + claude(location="global"), {})[0] == 200 and SEEN[-1]["path"] == claude(location="us", project="the-gateways-project") \
            and SEEN[-1]["host"] == "aiplatform.us.rep.googleapis.com", SEEN[-1]
        assert call(us + gemini(where="projects/another-project/locations/europe-west4/"), ASK)[0] == 200 and "/projects/the-gateways-project/locations/us/" in SEEN[-1]["path"] \
            and SEEN[-1]["host"] == "aiplatform.us.rep.googleapis.com", f"a Gemini call that names another project and location: {SEEN[-1]}"
        # a Claude call goes where the examiner's own settings for Claude Code say (the variables the program itself is given), where the gateway has no location of its own
        own, _, _ = s.gateway("claude_settings", "model-a", {"ANTHROPIC_VERTEX_PROJECT_ID": "the-project-for-claude", "CLOUD_ML_REGION": "us-east5", "GOOGLE_CLOUD_PROJECT": "the-project-for-gemini"})
        assert call(own + claude(location="europe-west4", project="another-project"), {})[0] == 200 and SEEN[-1]["path"] == claude(location="us-east5", project="the-project-for-claude") \
            and SEEN[-1]["host"] == "us-east5-aiplatform.googleapis.com", SEEN[-1]
        assert call(own + gemini(), ASK)[0] == 200 and "/projects/the-project-for-gemini/locations/us-east5/" in SEEN[-1]["path"], SEEN[-1]
        region, _, _ = s.gateway("region", "model-a", {"GOOGLE_CLOUD_LOCATION": "europe-west4"})
        assert call(region + gemini(), ASK)[0] == 200 and SEEN[-1]["host"] == "europe-west4-aiplatform.googleapis.com", f"a region, given by the environment: {SEEN[-1]['host']}"
        assert (SEEN[-1]["kind"], SEEN[-1]["tier"]) == (None, None)
        tier, _, _ = s.gateway("tier", "model-a", {"GATEWAY_GOOGLE_TIER": "priority"})
        assert call(tier + gemini(), ASK)[0] == 200 and (SEEN[-1]["kind"], SEEN[-1]["tier"]) == ("shared", "priority"), "the pay-as-you-go tier that was asked for"
        time.sleep(0.3)
        with open(us_log) as f:
            assert "[sent to us]" in f.read(), "the log says when a call went to another location than the program named"
        with open(log) as f:
            text = f.read()
        assert "!! model not served" in text and "!! provider tool ['googleSearch']" in text and ACCESS not in text and REFRESH not in text


def test_the_three_refusals_added_after_the_published_runs():
    """What a session could have asked its own gateway for by hand (the top of gateway_vertex.py, the first three of what
    was added): a tool the provider runs in a Claude call, a file the provider would fetch or has kept, thresholds that
    make the provider's filter stricter in a Gemini call, a body two parsers read differently, and a line of its own in
    the log."""
    with StandIn() as s:
        base, port, log = s.gateway()
        seen = len(SEEN)
        claude_call = {"anthropic_version": "vertex-2023-10-16", "messages": []}
        refused = [
            ("Claude: the provider's web search", call(base + claude(), dict(claude_call, tools=[{"type": "web_search_20250305", "name": "web_search"}])), 403),
            ("Claude: the provider's code execution beside the program's own tool",
             call(base + claude(), dict(claude_call, tools=[{"name": "Bash", "description": "run", "input_schema": {}}, {"type": "code_execution_20250825", "name": "code_execution"}])), 403),
            ("Claude: a remote MCP server", call(base + claude(), dict(claude_call, mcp_servers=[{"type": "url", "url": "https://example.org/mcp", "name": "m"}])), 403),
            ("Claude: a picture given as a web address",
             call(base + claude(), dict(claude_call, messages=[{"role": "user", "content": [{"type": "image", "source": {"type": "url", "url": "https://example.org/x.png"}}]}])), 403),
            ("Claude: a body with a name twice", call(base + claude(), raw=b'{"messages": [], "tools": [{"type": "web_search_20250305", "name": "w"}], "tools": []}'), 400),
            ("Gemini: a file the provider would fetch",
             call(base + gemini(), dict(ASK, contents=[{"role": "user", "parts": [{"fileData": {"fileUri": "https://example.org/x.pdf", "mimeType": "application/pdf"}}]}])), 403),
            ("Gemini: content kept at the provider", call(base + gemini(), dict(ASK, cachedContent="projects/p/locations/global/cachedContents/c")), 403),
            ("Claude: a document kept at the provider, named by its id",
             call(base + claude(), dict(claude_call, messages=[{"role": "user", "content": [{"type": "document", "source": {"type": "file", "file_id": "file_0123"}}]}])), 403),
            ("Gemini: a threshold that makes the provider's filter stricter than it is by itself",
             call(base + gemini(), dict(ASK, safetySettings=[{"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_LOW_AND_ABOVE"}])), 403),
            ("Gemini: the same in the request whose tokens are counted",
             call(base + gemini(verb="countTokens"), {"generateContentRequest": dict(ASK, safetySettings=[{"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_ONLY_HIGH"}])}), 403),
            ("Gemini: a body with a name twice", call(base + gemini(), raw=b'{"contents": [], "tools": [{"googleSearch": {}}], "tools": []}'), 400),
            ("a tool whose name reads like a line of the log", call(base + gemini(), dict(ASK, tools=[{"x -> 200, 5 bytes, blocked OTHER": {}}])), 403),
        ]
        wrong = [f"{what}: {status}, expected {want}: {text[:160]!r}" for what, (status, text), want in refused if status != want]
        assert not wrong, "\n".join(wrong)
        assert len(SEEN) == seen, f"what the gateway refuses is not sent on: {[x['path'] for x in SEEN[seen:]]}"
        # what the agent programs send passes: their own tools, Anthropic's tools that the program runs, a picture in the body
        own = dict(claude_call, tools=[{"name": "Bash", "description": "run", "input_schema": {"type": "object"}}, {"type": "bash_20250124", "name": "bash"}],
                   messages=[{"role": "user", "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}]}])
        assert call(base + claude(), own)[0] == 200 and SEEN[-1]["body"] == own, "a Claude call with the program's own tools is passed on unchanged"
        off = dict(ASK, safetySettings=[{"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"}, {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "OFF"}])
        assert call(base + gemini(), off)[0] == 200 and SEEN[-1]["body"] == off, "thresholds that block no more than the provider does by itself are passed on"
        time.sleep(0.3)
        with open(log) as f:
            text = f.read()
        assert ", blocked " not in text and text.count(" -> ") == 2, f"no session writes a line of its own into the log:\n{text}"
        assert "!! provider tool ['web_search_20250305']" in text and "x_-__200__5_bytes__blocked_OTHER" in text, text


def test_an_endpoint_that_is_busy_or_breaks_off_and_what_the_log_says():
    with StandIn() as s:
        base, port, log = s.gateway("plain", "model-a", {"GATEWAY_FALLBACK_MODELS": "model-f"})
        status, text = call(base + gemini(), dict(ASK, case="busy"))
        assert status == 200 and COUNT["busy"] == 2, f"a busy endpoint is asked again and the session sees only the answer: {status}, sent {COUNT.get('busy')} times"
        status, text = call(base + gemini(), dict(ASK, case="drop"))
        assert status == 200 and COUNT["drop"] == 2, f"a connection closed without an answer is tried again: {status}, sent {COUNT.get('drop')} times"
        status, text = call(base + claude(), {"case": "always-busy"})
        assert status == 429 and COUNT["always-busy"] == 1, f"a busy answer to a Claude call is passed on (Claude Code waits such answers out itself): {status}, sent {COUNT.get('always-busy')} times"
        status, text = call(base + gemini(), dict(ASK, case="blocked"))
        assert status == 200 and "PROHIBITED_CONTENT" in text and COUNT["blocked"] == 1, "a refusal by the provider's filter is passed on as it is, and never asked again"
        assert call(base + gemini(), dict(ASK, case="long"))[0] == 200
        status, text = call(base + gemini("model-f"), ASK)
        assert status == 200, f"a fallback model the gateway was given is served: {status} {text[:200]}"
        picture = {"contents": [{"role": "user", "parts": [{"functionResponse": {"name": "read_file", "response": {"output": "a picture"}}}, {"inlineData": {"mimeType": "image/png", "data": "AAAA"}}]}]}
        assert call(base + gemini(), picture)[0] == 200
        assert SEEN[-1]["body"]["contents"][0]["parts"] == [{"functionResponse": {"name": "read_file", "response": {"output": "a picture"}, "parts": [{"inlineData": {"mimeType": "image/png", "data": "AAAA"}}]}}], \
            "a picture a tool read is sent inside the tool's answer, where the endpoint takes it"

        whole, _, whole_log = s.gateway("whole", "model-a", {"GATEWAY_WHOLE_ANSWERS": "1"})
        status, text = call(whole + gemini(), dict(ASK, case="cut"))
        assert status == 200 and '"text": "a whole answer"' in text and COUNT["cut"] == 2, f"an answer that broke off on its way is asked for again, and the session gets it whole: {status} {text[:200]!r}"
        none, _, _ = s.gateway("no_fallback")
        assert call(none + gemini("model-f"), ASK)[0] == 403, "without that setting the fallback model is another model"
        s.stop()                                                         # the gateways write their closing line

        with open(log) as f:
            lines = f.read().split("\n")
        calls = [ln for ln in lines if " POST " in ln]
        assert len(calls) == 7 and all(LINE.match(ln) for ln in calls), "every call that was answered has a line of the form the reports read:\n" + "\n".join(calls)
        by = lambda word: [ln for ln in calls if word in ln]              # noqa: E731
        assert len(by("(sent 2 times)")) == 2 and len(by(" -> 429, ")) == 1, "\n".join(calls)
        assert len(by(", blocked PROHIBITED_CONTENT")) == 1 and len(by(", finish MAX_TOKENS")) == 1 and len(by(", ON_DEMAND")) >= 5, "\n".join(calls)
        assert len(by("[fallback model]")) == 1 and "model-f" in by("[fallback model]")[0], "a call to a fallback model is marked"
        stats = json.loads([ln for ln in lines if "gateway stops: " in ln][0].split("gateway stops: ", 1)[1])
        assert (stats["requests"], stats["resent"], stats["fallback"], stats["blocked_PROHIBITED_CONTENT"], stats["media_moved"]) == (7, 2, 1, 1, 1), stats
        with open(whole_log) as f:
            assert "(sent 2 times)" in f.read()
        assert not [ln for ln in lines if ACCESS in ln or REFRESH in ln], "no token in the log"


# ------------------------------------------------------------------------------------------------ a whole session through its gateway
CALLER = r'''#!/usr/bin/python3
"""A made-up agent program that calls its model: through the one address it was given, as a Gemini call.

    caller.py MODEL TASK_TEXT       what it asks for is the first word of plan.txt beside this file:
        blocked     one call, which the provider's filter refuses: no model
        fallback    one call, which a safeguard ends; then the program goes on with a model of its own choice (model-f): if the gateway serves it, a model
        words       the same, but no safeguard ended the call: its answer only holds a safeguard's words
        model       one call, then a model
        broken      one call, whose answer the endpoint breaks off: the program closes with the words of a failed connection
        forged      one call, which is answered; the program closes with the same words all the same (a process of a session can print such a record)
"""
import json, os, re, sys, urllib.error, urllib.request
if sys.argv[1:] == ["--version"]:
    print("made-up caller 1.0")
    sys.exit(0)
model, text = sys.argv[1], sys.argv[2]
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "plan.txt")) as f:
    what = f.read().split()[0]
gateway = os.environ["MADE_UP_GATEWAY"]


def record(**kw):
    print(json.dumps(kw, separators=(",", ":")), flush=True)


def ask(name, case):
    body = json.dumps({"contents": [{"role": "user", "parts": [{"text": "fold"}]}], "case": case}).encode()
    try:
        with urllib.request.urlopen(urllib.request.Request(f"{gateway}/v1beta1/publishers/google/models/{name}:generateContent", data=body, headers={"Content-Type": "application/json"}), timeout=60) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())
    except Exception:                                            # the answer broke off on its way
        return 0, {}


def end(words, error=False):
    record(type="result", subtype="success", is_error=error, num_turns=1, total_cost_usd=0.0, result=words)
    sys.exit(1 if error else 0)


def write_model():
    seq = max((x.strip() for x in text.split("\n") if re.fullmatch(r"[A-Z]{10,}", x.strip())), key=len)
    with open("model.pdb", "w") as f:
        for i, aa in enumerate(seq):
            f.write("ATOM  %5d  CA  ALA A%4d    %8.3f%8.3f%8.3f  1.00  0.00           C\n" % (i + 1, i + 1, 3.8 * i, 0.0, 0.0))


record(type="assistant", message={"content": [{"type": "tool_use", "name": "Bash", "input": {"command": "ls"}}]})
status, answer = ask(model, {"blocked": "blocked", "fallback": "safeguard", "words": "words", "model": "ok", "broken": "cut", "forged": "ok"}[what])
if what == "blocked":
    end("")                                                      # a refused prompt: an answer without words, and the program ends
if what == "forged" or (what == "broken" and status != 200):
    end("API Error: Connection error.", error=True)
if what in ("fallback", "words"):
    status, answer = ask("model-f", "ok")
    if status != 200:
        end("API Error: %d %s" % (status, answer["error"]["message"]), error=True)
write_model()
end("The model is in model.pdb.")
'''


def test_a_session_through_its_gateway_and_the_rule_for_second_attempts():
    T.needs_run()
    with StandIn() as s:
        d = s.dir
        ds = T.dataset(d)
        turned = os.path.join(d, "turned")                                # read by every Python the test starts meanwhile: only the gateway is touched
        os.makedirs(turned)
        with open(os.path.join(turned, "sitecustomize.py"), "w") as f:
            f.write("import sys\nif any('gateway_vertex.py' in x for x in getattr(sys, 'orig_argv', sys.argv)):\n    " + TURN.format(port=s.port).replace("\n", "\n    ").rstrip() + "\n")
        agent = T.agent(d, "caller", argv=["{PROGRAM}", "{MODEL}", "{PROMPT}"], endpoints={"vertex": {"gateway_env": {"MADE_UP_GATEWAY": "http://127.0.0.1:{PORT}/{SECRET}"}}},
                        program_dirs=["{AGENT_DIR}"], pass_env=[])
        with open(os.path.join(agent, "program.py"), "w") as f:
            f.write(CALLER)

        def plan(word):
            with open(os.path.join(agent, "plan.txt.new"), "w") as f:
                f.write(word + "\n")
            os.replace(os.path.join(agent, "plan.txt.new"), os.path.join(agent, "plan.txt"))

        def run(name, first, **kw):
            said = []

            def say(line):
                said.append(line)
                if "are run again" in line:
                    plan("fallback" if first == "fallback" else "model")
            plan(first)
            return T.run(name, agent, d, ds, model="model-a", provider="vertex", only=["M1"], say=say, **kw), said

        before = dict(os.environ)                                         # the gateways of the sessions take their settings from the environment of the run
        os.environ.clear()
        os.environ.update(s.environment, PYTHONPATH=turned + (os.pathsep + before["PYTHONPATH"] if before.get("PYTHONPATH") else ""))
        try:
            # 1. the provider's filter refuses the session's last call: run again, and the second result stands
            summary, said = run("filter", "blocked")
            first = T.read_json(os.path.join(T.run_dir(d, "filter"), "sessions", "t000.trace.attempt1", "result.json"))
            assert (first["blocked"], first["blocked_calls"], first["provider"], first["api"]) == ("PROHIBITED_CONTENT", 1, "vertex", "vertex"), f"the session's result says what the gateway's log says: {first}"
            row = T.units(d, "filter")["M1-D1"]
            assert any("M1: filter" in x for x in said) and (row["model"], row["retry"]) == (True, "filter") and summary["sessions_run_again"] == ["M1"], said
            assert T.units(d, "filter", "units.before_retry_1.jsonl")["M1-D1"]["safeguard"] is True
            with open(os.path.join(T.run_dir(d, "filter"), "sessions", "t000.trace.attempt1", "network.log")) as f:
                log = f.read()
            assert ", blocked PROHIBITED_CONTENT" in log and ACCESS not in log and LINE.match([x for x in log.split("\n") if " POST " in x][0]), log
            assert [x["path"] for x in SEEN] == [f"/v1beta1/projects/{QUOTA}/locations/global/publishers/google/models/model-a:generateContent"] * 2, "both calls came through the session's port to the stand-in"

            # 2. a safeguard ends an answer and the program goes on with a model of its own: refused in the first attempt, served in the second
            del SEEN[:]
            summary, said = run("fallback", "fallback", fallback=("model-f",))
            first = T.read_json(os.path.join(T.run_dir(d, "fallback"), "sessions", "t000.trace.attempt1", "result.json"))
            assert "gateway serves model-a only" in first["final"] and not first.get("fallback_calls"), f"in the first attempt the gateway serves the model under test only: {first['final']!r}"
            row = T.units(d, "fallback")["M1-D1"]
            assert any("M1: safeguard" in x for x in said) and (row["model"], row["retry"]) == (True, "safeguard"), said
            assert (row["fallback_calls"], row["model_calls"]) == (1, 2), f"the share of calls that went to the fallback model is on record: {row}"
            assert [x["path"].split("/models/")[1] for x in SEEN] == ["model-a:generateContent", "model-a:generateContent", "model-f:generateContent"], "the fallback model was reached in the second attempt only"

            # 3. without a fallback model the second attempt ends like the first, and that stands
            del SEEN[:]
            summary, said = run("no_fallback", "fallback")
            row = T.units(d, "no_fallback")["M1-D1"]
            assert (row["model"], row["retry"], row["ending"]) == (False, "safeguard", "safeguard") and summary["targets_without_model"] == 1 and len(SEEN) == 2

            # 4. the same words and the same refused call, but the provider ended no answer: the gateway's log says so, and the
            #    session is not run again (its words are its own; what the gateway saw decides)
            del SEEN[:]
            summary, said = run("words", "words", fallback=("model-f",))
            first = T.read_json(os.path.join(T.run_dir(d, "words"), "sessions", "t000.trace", "result.json"))
            assert "gateway serves model-a only" in first["final"], first
            with open(os.path.join(T.run_dir(d, "words"), "sessions", "t000.trace", "network.log")) as f:
                log = f.read()
            assert "!! model not served" in log and ", finish " not in log and json.loads(log.split("\n")[0].split("gateway starts: ", 1)[1])["log"] == 2, "the gateway's log of the present form"
            row = T.units(d, "words")["M1-D1"]
            assert (row["model"], row.get("retry"), row["ending"]) == (False, None, "agent") and not summary.get("sessions_run_again") and len(SEEN) == 1, (row, summary, said)

            # 5. the endpoint breaks an answer off, and the program gives up with the words of a failed connection: the gateway's log says
            #    that the endpoint failed the call, and the session is run again
            del SEEN[:]
            summary, said = run("broken", "broken")
            row = T.units(d, "broken")["M1-D1"]
            assert any("M1: infrastructure" in x for x in said) and (row["model"], row["retry"]) == (True, "infrastructure") and summary["sessions_run_again"] == ["M1"], (row, said)
            with open(os.path.join(T.run_dir(d, "broken"), "sessions", "t000.trace.attempt1", "network.log")) as f:
                call_ = [x for x in f.read().split("\n") if " POST " in x]
            assert len(call_) == 1 and " !! the answer ended early after " in call_[0] and call_[0].endswith(" bytes of the answer") and " -> " not in call_[0], call_
            assert T.read_json(os.path.join(T.run_dir(d, "broken"), "sessions", "t000.trace.attempt1", "result.json"))["final"] == "API Error: Connection error."

            # 6. the same closing words after a call that was answered: the gateway saw no call fail, and the session is not run again
            #    (the words are the session's own: a command of the session can print such a record after its program's)
            del SEEN[:]
            summary, said = run("forged", "forged")
            row = T.units(d, "forged")["M1-D1"]
            assert (row["model"], row.get("retry"), row["ending"]) == (False, None, "agent") and not summary.get("sessions_run_again") and len(SEEN) == 1, (row, summary, said)
            with open(os.path.join(T.run_dir(d, "forged"), "sessions", "t000.trace", "network.log")) as f:
                assert " -> 200, " in f.read()
        finally:
            os.environ.clear()
            os.environ.update(before)


if __name__ == "__main__":
    T.main(globals())
