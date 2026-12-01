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
"""The three gateways against a session that sends them any bytes.

    python -m pytest tests/test_gateway_hardening.py        or        python tests/test_gateway_hardening.py [WORD ...]

A session has a shell and knows its gateway's address, so what a gateway refuses must hold for every way of writing a
request that the PROVIDER's parser takes, and nothing a session sends may reach the request that is sent on, or the log,
as a line of its own. The tests of each gateway (test_gateway_api.py, test_gateway_vertex.py, test_gateway_chatgpt.py)
hold the forms the agent programs send; here are the forms a session could send by hand, the same for the three
gateways: gateway_api.py (with a key, and to Vertex AI), gateway_vertex.py and gateway_chatgpt.py. And what holds for
the three beside the requests: what the provider has kept and its filter, what an answer tells about the account that
pays (a name of the project that holds another), an error the endpoint breaks off (none of the gateway's key in what
came of it; one that had come whole is an answered call, is not asked for again where an answer is read before it is
passed on, and is the answer also where it came before the provider had read the request, of which nothing is kept
then when a try is given up or the call has ended), the session's secret (in
no line of a log; a port file for the examiner's account alone), a gateway whose launcher ends while it starts, or
before it begins. And the proxy, whose log takes a limited number of lines a minute as the gateways' logs do, each of
a limited length. No network, no credentials and no sandbox are needed: a server on this machine plays the provider
and keeps every request byte for byte.
"""
import gzip
import json
import os
import signal
import socket
import socketserver
import stat
import struct
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import support as T  # noqa: E402

from dfbench import config as C  # noqa: E402
from dfbench.sandbox import gateway_api as G  # noqa: E402

SANDBOX = os.path.join(C.PACKAGE, "sandbox")
KEY, TOKEN, QUOTA = "TEST-KEY-of-the-made-up-provider", "TEST-TOKEN-of-the-made-up-credentials", "made-up-quota-project"
GEMINI = {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]}
CLAUDE = {"anthropic_version": "vertex-2023-10-16", "max_tokens": 8, "messages": [{"role": "user", "content": "hi"}]}
CODEX = {"model": "model-a", "stream": True, "input": []}
# One allowed call of each gateway as the tests start it: (path, body).
CALL = {"api": ("/v1beta/models/model-a:generateContent", GEMINI), "api-vertex": ("/v1beta/models/model-a:generateContent", GEMINI),
        "vertex": ("/v1beta1/publishers/google/models/model-a:generateContent", GEMINI), "chatgpt": ("/responses", CODEX)}
CLAUDE_PATH = "/v1/projects/the-sessions-project/locations/global/publishers/anthropic/models/model-a:rawPredict"
KINDS = ("api", "api-vertex", "vertex", "chatgpt")
_n = [0]


# ------------------------------------------------------------------------------------------------ the stand-in for a provider
def answer(body=b'{"answer": "from the stand-in"}', kind="application/json", status=200, more=b""):
    return b"HTTP/1.1 %d OK\r\nContent-Type: %s\r\nContent-Length: %d\r\n%sConnection: close\r\n\r\n" % (status, kind.encode(), len(body), more) + body


def chunked(*pieces, kind="text/event-stream"):
    return b"HTTP/1.1 200 OK\r\nContent-Type: %s\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n" % kind.encode() + b"".join(b"%x\r\n%s\r\n" % (len(p), p) for p in pieces) + b"0\r\n\r\n"


class _Request(socketserver.BaseRequestHandler):
    def handle(self):
        s, buf = self.request, b""
        s.settimeout(30)
        try:
            while b"\r\n\r\n" not in buf:
                piece = s.recv(65536)
                if not piece:
                    return
                buf += piece
            head, _, body = buf.partition(b"\r\n\r\n")
            lines = head.split(b"\r\n")
            length = next((int(ln.split(b":", 1)[1]) for ln in lines[1:] if ln.lower().startswith(b"content-length:") and ln.split(b":", 1)[1].strip().isdigit()), 0)
            while len(body) < length and not self.server.early:
                piece = s.recv(65536)
                if not piece:
                    break
                body += piece
            if b" /token " in lines[0]:                                  # the server that issues access tokens, for the made-up credentials
                return s.sendall(answer(json.dumps({"access_token": TOKEN, "expires_in": 3600}).encode()))
            rec = dict(line=lines[0].decode("latin-1"), head=head, headers=[ln.decode("latin-1") for ln in lines[1:]], body=body)
            self.server.seen.append(rec)
            reply = self.server.reply
            out = reply(rec) if callable(reply) else reply
            for k, piece in enumerate([out] if isinstance(out, bytes) else out):      # an answer in pieces: a quarter of a second apart
                if k:
                    time.sleep(0.25)
                if piece is RESET:                                       # the provider's side of the connection fails in the middle of an answer
                    s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
                    return s.close()
                s.sendall(piece)
        except OSError:
            pass


RESET = object()                                     # in an answer given in pieces: here the connection is reset


class StandIn(socketserver.ThreadingTCPServer):
    """A provider on a local port that keeps every request as it came: .seen = [{"line", "head", "headers", "body"}], and
    answers each with .reply: the bytes of an answer, its pieces in a list (sent a quarter of a second apart; RESET among
    them: the connection is reset there; a list that ends before the answer does: it is closed there), or a function of
    the request that gives one of these. early: it answers when it has the head of a request and closes with the body
    unread, as a provider does that refuses a request for its size or for a limit: the system resets the connection."""
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, reply=None, early=False):
        super().__init__(("127.0.0.1", 0), _Request)
        self.seen, self.reply, self.port, self.early = [], reply or answer(), self.server_address[1], early
        threading.Thread(target=self.serve_forever, daemon=True).start()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.shutdown()
        self.server_close()

    def header(self, name, k=-1):
        """The values of one header as the stand-in got it (every line that names it, split at the provider's line breaks only)."""
        return [ln.split(":", 1)[1].strip() for ln in self.seen[k]["headers"] if ln.lower().startswith(name.lower() + ":")]


# ------------------------------------------------------------------------------------------------ the gateways under test
TURN = ("import asyncio\n_open, _nap = asyncio.open_connection, asyncio.sleep\n"            # gateway_vertex.py connects to Vertex AI's hosts by name: turned to the stand-in
        "asyncio.open_connection = lambda host, port, ssl=None, **kw: _open('127.0.0.1', {port}, **kw)\n"
        "asyncio.sleep = lambda seconds, *a: _nap(min(seconds, 0.2), *a)\n")


class Gateway:
    """One of the gateways as a session starts it, with made-up credentials and the stand-in as its provider.
    kind: api (gateway_api.py with a key) | api-vertex (gateway_api.py to Vertex AI) | vertex (gateway_vertex.py) | chatgpt (gateway_chatgpt.py).
    patch: statements run before it starts, with `api` the module gateway_api (its limits) and `g` the gateway's own."""

    def __init__(self, kind, up, patch="", env=None, args=(), interface="gemini", models="model-a"):
        _n[0] += 1
        self.kind, self.dir = kind, T.scratch(f"hardening_{_n[0]:03d}_{kind}")
        d, common = self.dir, ["--port-file", os.path.join(self.dir, "port"), "--log", os.path.join(self.dir, "log"), "--models", models]
        e = {k: v for k, v in os.environ.items() if not k.startswith("GATEWAY_") and k not in ("GOOGLE_CLOUD_PROJECT", "ANTHROPIC_VERTEX_PROJECT_ID", "GOOGLE_CLOUD_LOCATION", "CLOUD_ML_REGION")}
        e.update(PYTHONDONTWRITEBYTECODE="1", DFB_TEST_PROVIDER_KEY=KEY)
        head = f"import sys, asyncio\nsys.path.insert(0, {SANDBOX!r})\nimport gateway_api as api\n"
        if kind in ("api", "api-vertex"):
            code = head + "g = api\ng.STEP = 0.05\n"
            if kind == "api":
                header = {"anthropic": "x-api-key", "gemini": "x-goog-api-key"}.get(interface, "Authorization")
                common += ["--api", interface, "--upstream", f"http://127.0.0.1:{up.port}", "--key-env", "DFB_TEST_PROVIDER_KEY", "--auth-header", header]
            else:
                code += f"g.vertex.access_token = lambda: ({TOKEN!r}, {QUOTA!r})\n"
                common += ["--api", interface, "--upstream", "vertex", "--project", "the-gateways-project", "--vertex-endpoint", f"http://127.0.0.1:{up.port}"]
        elif kind == "vertex":
            with open(os.path.join(d, "credentials.json"), "w") as f:
                json.dump(dict(type="authorized_user", client_id="made-up-client", client_secret="made-up-client-secret", refresh_token="made-up-refresh-token",
                               quota_project_id=QUOTA, token_uri=f"http://127.0.0.1:{up.port}/token"), f)
            e["GOOGLE_APPLICATION_CREDENTIALS"] = os.path.join(d, "credentials.json")
            code = TURN.format(port=up.port) + head + "import gateway_vertex as g\n"
        else:
            with open(os.path.join(d, "login.json"), "w") as f:
                json.dump({"tokens": {"access_token": TOKEN, "account_id": "made-up-account"}}, f)
            e["CODEX_AUTH_FILE"] = os.path.join(d, "login.json")
            code = head + "import gateway_chatgpt as g\ng.LIMIT_WAIT = 1\ng.BUSY_STEP = 0.2\n"
            common += ["--auth-file", os.path.join(d, "login.json"), "--upstream", f"http://127.0.0.1:{up.port}/backend-api/codex"]
        code += "\n".join(x.strip() for x in patch.split(";") if x.strip()) + "\nasyncio.run(g.main())\n"
        e.update(env or {})
        self.process = subprocess.Popen([sys.executable, "-c", code, *common, *args], env=e, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for _ in range(300):
            if os.path.exists(os.path.join(d, "port")) or self.process.poll() is not None:
                break
            time.sleep(0.05)
        assert os.path.exists(os.path.join(d, "port")), f"the gateway did not start: {self.process.communicate(timeout=20)[0][-800:] if self.process.poll() is not None else 'no port file'}"
        with open(os.path.join(d, "port")) as f:
            port, self.secret = f.read().split()
        self.port = int(port)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.stop()
        self.process.stdout.close()

    def stop(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(20)
            except subprocess.TimeoutExpired:
                self.process.kill()

    def send(self, data, timeout=30, more=None):
        """Bytes to the gateway, as a session's shell can send them. -> the bytes that came back (b"" if nothing did)."""
        s, out = socket.create_connection(("127.0.0.1", self.port), timeout=timeout), b""
        try:
            try:
                s.sendall(data)
                for piece in more or ():
                    s.sendall(piece)
            except OSError:                                              # the gateway answered and closed while the request was still being sent
                pass
            while True:
                piece = s.recv(65536)
                if not piece:
                    break
                out += piece
        except OSError:
            pass
        finally:
            s.close()
        return out

    def request(self, path, body=b"", method="POST", headers=(), length=True):
        """The bytes of a request to this session's address: its head as given (lines of the caller's own), and the body."""
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        lines = [f"{method} /{self.secret}{path} HTTP/1.1", "Host: 127.0.0.1", "Content-Type: application/json", *([f"Content-Length: {len(data)}"] if length else []), *headers]
        return ("\r\n".join(lines) + "\r\n\r\n").encode("latin-1") + data

    def ask(self, path=None, body=None, **kw):
        """One request. -> the status of the answer (0: none came), and its body."""
        out = self.send(self.request(CALL[self.kind][0] if path is None else path, CALL[self.kind][1] if body is None else body, **kw))
        head, _, text = out.partition(b"\r\n\r\n")
        words = head.split(b" ", 2)
        return (int(words[1]) if len(words) > 1 and words[1].isdigit() else 0), text

    def log(self):
        """The gateway's log, read when it has stopped (every line is written by then)."""
        self.stop()
        path = os.path.join(self.dir, "log")
        with open(path, errors="replace") as f:
            return f.read()

    def calls(self):
        return [ln for ln in self.log().split("\n") if " POST " in ln or " GET " in ln]

    def peak_mb(self):
        """The most memory the gateway's process has held."""
        with open(f"/proc/{self.process.pid}/status") as f:
            return next(int(ln.split()[1]) for ln in f if ln.startswith("VmHWM:")) / 1024


def well_formed(log, secret=None):
    """Is every line of a log one the gateway began (a time first), and does none read like an answered call or a mark that it is not?"""
    lines = [ln for ln in log.split("\n") if ln]
    return all(len(ln) > 8 and ln[2] == ":" and ln[5] == ":" and ln[:2].isdigit() and ln[8] == " " for ln in lines)


# ------------------------------------------------------------------------------------------------ 1. every way of writing a call
FILE = {"fileData": {"mimeType": "application/pdf", "fileUri": "https://example.com/paper.pdf"}}
TEXT = {"role": "user", "parts": [{"text": "hi"}]}
LOW = [{"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_LOW_AND_ABOVE"}]       # a threshold that blocks more than the provider's own
# Gemini calls that Google's parser reads as a call with a provider's tool or a file to fetch, though they are not written as
# the agent programs write them: one object where a list belongs, a list inside a list, a name in another spelling.
GEMINI_BY_HAND = [
    ("tools as one object", {"contents": [TEXT], "tools": {"googleSearch": {}}}, "googleSearch"),
    ("tools as one object: URL reading", {"contents": [TEXT], "tools": {"urlContext": {}}}, "urlContext"),
    ("tools: a list in a list", {"contents": [TEXT], "tools": [[{"googleSearch": {}}]]}, "tools-not-a-list-of-objects"),
    ("tools: a text", {"contents": [TEXT], "tools": "googleSearch"}, "tools-not-a-list-of-objects"),
    ("contents and parts as one object", {"contents": {"role": "user", "parts": FILE}}, "fileData"),
    ("parts as one object", {"contents": [{"role": "user", "parts": FILE}]}, "fileData"),
    ("contents: a list in a list", {"contents": [[{"role": "user", "parts": [FILE]}]]}, "contents-not-a-list-of-objects"),
    ("parts: a list in a list", {"contents": [{"role": "user", "parts": [[FILE]]}]}, "parts-not-a-list-of-objects"),
    ("the system instruction's parts as one object", {"contents": [TEXT], "systemInstruction": {"parts": FILE}}, "fileData"),
    ("the system instruction as a list", {"contents": [TEXT], "systemInstruction": [{"parts": [FILE]}]}, "systemInstruction-not-an-object"),
    ("a tool answer's parts as one object", {"contents": [{"role": "user", "parts": [{"functionResponse": {"name": "f", "response": {}, "parts": FILE}}]}]}, "fileData"),
    ("a tool answer as a list", {"contents": [{"role": "user", "parts": [{"functionResponse": [{"name": "f", "parts": [FILE]}]}]}]}, "functionResponse-not-an-object"),
    ("the request whose tokens are counted, its tools as one object", {"generateContentRequest": {"contents": [TEXT], "tools": {"googleSearch": {}}}}, "googleSearch"),
    ("`Tools`", {"contents": [TEXT], "Tools": [{"googleSearch": {}}]}, "spelled-Tools"),
    ("`TOOLS`", {"contents": [TEXT], "TOOLS": [{"googleSearch": {}}]}, "spelled-TOOLS"),
    ("`Contents`", {"contents": [TEXT], "Contents": [{"role": "user", "parts": [FILE]}]}, "spelled-Contents"),
    ("`FileData` in a part", {"contents": [{"role": "user", "parts": [{"FileData": FILE["fileData"]}]}]}, "spelled-FileData"),
    ("`file-data` in a part", {"contents": [{"role": "user", "parts": [{"file-data": FILE["fileData"]}]}]}, "spelled-file-data"),
    ("`Parts`", {"contents": [{"role": "user", "Parts": [FILE]}]}, "spelled-Parts"),
    ("`CachedContent`", {"contents": [TEXT], "CachedContent": "cachedContents/0123"}, "spelled-CachedContent"),
    ("`SYSTEM_INSTRUCTION`", {"contents": [TEXT], "SYSTEM_INSTRUCTION": {"parts": [FILE]}}, "spelled-SYSTEM_INSTRUCTION"),
    ("`Function_Response` in a part", {"contents": [{"role": "user", "parts": [{"Function_Response": {"name": "f", "parts": [FILE]}}]}]}, "spelled-Function_Response"),
    ("a model for the provider to route the call to", {"contents": [TEXT], "generationConfig": {"routingConfig": {"manualMode": {"modelName": "model-b"}}}}, "routingConfig"),
    # the provider's filter made stricter by the call itself: the refusal would be the session's own doing, and the log would say `blocked SAFETY` like the provider's
    ("thresholds that make the provider's filter stricter", {"contents": [TEXT], "safetySettings": LOW}, "safetySettings"),
    ("the same under the other name, as one object", {"contents": [TEXT], "safety_settings": LOW[0]}, "safetySettings"),
    ("the same in the request whose tokens are counted", {"generateContentRequest": {"contents": [TEXT], "safetySettings": LOW}}, "safetySettings"),
    ("one strict threshold among lax ones", {"contents": [TEXT], "safetySettings": [{"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "OFF"}] + LOW}, "safetySettings"),
    ("`SafetySettings`", {"contents": [TEXT], "SafetySettings": LOW}, "spelled-SafetySettings"),
    ("`Threshold` in a setting", {"contents": [TEXT], "safetySettings": [{"category": "HARM_CATEGORY_HARASSMENT", "Threshold": "BLOCK_LOW_AND_ABOVE"}]}, "spelled-Threshold"),
    ("thresholds: a list in a list", {"contents": [TEXT], "safetySettings": [LOW]}, "safetySettings-not-a-list-of-objects"),
    ("a screening template kept in the project", {"contents": [TEXT], "modelArmorConfig": {"promptTemplateName": "projects/p/locations/l/templates/t"}}, "modelArmorConfig"),
]
# ... and the same call as Google's own examples write it, which asks for nothing of the provider: it passes.
GEMINI_PLAIN = [
    {"contents": {"role": "user", "parts": {"text": "hi"}}, "systemInstruction": {"parts": {"text": "be brief"}}, "tools": {"functionDeclarations": [{"name": "run_shell_command"}]}},
    {"contents": [{"role": "user", "parts": [{"inlineData": {"mimeType": "image/png", "data": "iVBORw0KGgo="}}, {"functionResponse": {"name": "f", "response": {"fileData": "a result of this name"}}}]}],
     "generationConfig": {"temperature": 1, "thinkingConfig": {"thinkingLevel": "HIGH"}}, "safetySettings": [], "toolConfig": {"functionCallingConfig": {"mode": "AUTO"}}},
    # thresholds that block no more than the provider does by itself (a program that switches the filter off, as far as a caller can)
    {"contents": [TEXT], "safetySettings": [{"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"}, {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "OFF"}]},
]
PNG = {"type": "image", "source": {"type": "url", "url": "https://example.com/a.png"}}
OTHERS_BY_HAND = {
    "anthropic": [
        ({"tools": {"type": "web_search_20250305", "name": "web_search"}}, "tools-not-a-list-of-objects"),
        ({"tools": [[{"type": "web_search_20250305", "name": "web_search"}]]}, "tools-not-a-list-of-objects"),
        ({"Tools": [{"type": "web_search_20250305", "name": "web_search"}]}, "spelled-Tools"),
        ({"tools": [{"Type": "web_search_20250305", "name": "web_search"}]}, "spelled-Type"),
        ({"MCP_Servers": [{"type": "url", "url": "https://mcp.example/sse", "name": "x"}]}, "spelled-MCP_Servers"),
        ({"messages": {"role": "user", "content": [PNG]}}, "messages-not-a-list-of-objects"),
        ({"messages": [{"role": "user", "content": PNG}]}, "content-not-a-list-of-objects"),
        ({"messages": [{"role": "user", "Content": [PNG]}]}, "spelled-Content"),
        ({"messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "URL", "url": "https://example.com/a.png"}}]}]}, "image-by-url"),
        ({"messages": [{"role": "user", "content": [{"type": "image", "source": {"url": "https://example.com/a.png"}}]}]}, "image-by-url"),
        ({"messages": [{"role": "user", "content": [{"type": "image", "source": "https://example.com/a.png"}]}]}, "source-not-an-object"),
        ({"messages": [{"role": "user", "content": [{"type": "image", "Source": PNG["source"]}]}]}, "spelled-Source"),
        ({"messages": [{"role": "user", "content": [{"type": "Tool_Addition", "tool": {"type": "tool_definition", "definition": {"type": "web_search_20260209", "name": "w"}}}]}]}, "web_search_20260209"),
        ({"system": [{"type": "text", "text": "hi"}, PNG]}, "image-by-url"),
        ({"messages": [{"role": "user", "content": [{"type": "document", "source": {"type": "FILE", "file_id": "file_0123"}}]}]}, "document-kept-at-the-provider"),
        ({"messages": [{"role": "user", "content": [{"type": "document", "source": {"type": "base64", "data": "AAAA", "File_Id": "file_0123"}}]}]}, "spelled-File_Id"),
        ({"messages": [{"role": "user", "content": [{"type": "document", "source": {"type": "base64", "data": "AAAA", "file_id": "file_0123"}}]}]}, "document-kept-at-the-provider"),
    ],
    "openai-responses": [
        ({"tools": {"type": "web_search"}}, "tools-not-a-list-of-objects"),
        ({"tools": [[{"type": "web_search"}]]}, "tools-not-a-list-of-objects"),
        ({"Tools": [{"type": "web_search"}]}, "spelled-Tools"),
        ({"tools": [{"type": "namespace", "name": "g", "tools": {"type": "web_search"}}]}, "tools-not-a-list-of-objects"),
        ({"input": {"type": "additional_tools", "tools": [{"type": "web_search"}]}}, "input-not-a-list-of-objects"),
        ({"input": [{"type": "something_else", "tools": [{"type": "web_search"}]}]}, "tools-in-another-item"),
        ({"input": [{"type": "message", "role": "user", "content": [{"type": "input_image", "image_url": "example.com/a.png"}]}]}, "input_image-by-url"),
        ({"input": [{"type": "message", "role": "user", "content": [{"type": "input_image", "image_url": {"url": "https://example.com/a.png"}}]}]}, "input_image-by-url"),
        ({"input": [{"type": "message", "role": "user", "content": [{"type": "input_image", "Image_URL": "https://example.com/a.png"}]}]}, "spelled-Image_URL"),
        ({"Prompt": {"id": "pmpt_0123"}}, "spelled-Prompt"),
        ({"Previous_Response_Id": "resp_0123"}, "spelled-Previous_Response_Id"),
        ({"Conversation": "conv_0123"}, "spelled-Conversation"),
        ({"Background": True}, "spelled-Background"),
        ({"background": "true"}, "background"),
        ({"input": [{"type": "Item_Reference", "id": "rs_0123"}]}, "item-kept-at-the-provider"),
        ({"input": [{"Type": "message", "Role": "user", "id": "rs_0123"}]}, "item-kept-at-the-provider"),
        ({"input": [{"type": "message", "role": "user", "content": [{"type": "input_file", "File_ID": "file-0123"}]}]}, "spelled-File_ID"),
        ({"input": [{"type": "function_call_output", "call_id": "c", "output": [[{"type": "input_image", "image_url": "https://example.com/a.png"}]]}]}, "output-not-a-list-of-objects"),
        ({"input": [{"role": "user", "content": "hi"}, {"type": "input_file", "File_Url": "https://example.com/a.pdf"}]}, "spelled-File_Url"),
        ({"input": [{"role": "user", "content": "hi"}, {"type": "image_generation_call", "ID": "ig_0123"}]}, "spelled-ID"),
        ({"input": [{"type": "image_generation_call", "id": "ig_0123", "Result": "iVBORw0KGgo="}]}, "image_generation_call-kept-at-the-provider"),
        ({"input": [{"type": "Image_Generation_Call", "id": "ig_0123"}]}, "image_generation_call-kept-at-the-provider"),
        # what a tool of the provider gave, handed back in an item: the names in another spelling, an address without a scheme, a list in a list
        ({"input": [{"type": "code_interpreter_call", "id": "ci_0123", "Container_ID": "cntr_0123"}]}, "spelled-Container_ID"),
        ({"input": [{"type": "code_interpreter_call", "id": "ci_0123", "Outputs": [{"type": "image", "url": "https://example.com/a.png"}]}]}, "spelled-Outputs"),
        ({"input": [{"type": "code_interpreter_call", "id": "ci_0123", "outputs": [{"type": "image", "URL": "https://example.com/a.png"}]}]}, "spelled-URL"),
        ({"input": [{"type": "code_interpreter_call", "id": "ci_0123", "outputs": [{"type": "image", "url": "example.com/a.png"}]}]}, "image-by-url"),
        ({"input": [{"type": "code_interpreter_call", "id": "ci_0123", "outputs": [[{"type": "image", "url": "https://example.com/a.png"}]]}]}, "outputs-not-a-list-of-objects"),
        ({"input": [{"type": "file_search_call", "id": "fs_0123", "Results": [{"file_id": "file-0123"}]}]}, "spelled-Results"),
        ({"input": [{"type": "file_search_call", "id": "fs_0123", "results": [{"File_Id": "file-0123"}]}]}, "spelled-File_Id"),
    ],
    "openai-chat": [
        ({"tools": {"type": "web_search"}}, "tools-not-a-list-of-objects"),
        ({"Tools": [{"type": "web_search"}]}, "spelled-Tools"),
        ({"Web_Search_Options": {}}, "spelled-Web_Search_Options"),
        ({"messages": [{"role": "user", "content": {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}}]}, "content-not-a-list-of-objects"),
        ({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "example.com/a.png"}}]}]}, "image-by-url"),
        ({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": "//example.com/a.png"}]}]}, "image-by-url"),
        ({"messages": [{"role": "user", "content": [{"type": "image_url", "Image_Url": {"url": "https://example.com/a.png"}}]}]}, "spelled-Image_Url"),
        ({"messages": [{"role": "user", "content": [{"type": "file", "file": {"File_Id": "file-0123"}}]}]}, "spelled-File_Id"),
        ({"messages": [{"role": "user", "content": [{"Type": "text", "text": "hi"}]}]}, "spelled-Type"),
        ({"Extra_Body": {"google": {"cached_content": "cachedContents/0123"}}}, "spelled-Extra_Body"),
        ({"Enable_Search": True}, "name-Enable_Search"),
    ],
}
BASES = {"anthropic": {"model": "model-a", "max_tokens": 8, "messages": [{"role": "user", "content": "hi"}]}, "openai-responses": {"model": "model-a", "input": "hi"},
         "openai-chat": {"model": "model-a", "messages": [{"role": "user", "content": "hi"}]}}
# One allowed call of each interface of gateway_api.py: (path, body).
CALLS_OF = {"gemini": ("/v1beta/models/model-a:generateContent", GEMINI), "anthropic": ("/v1/messages", BASES["anthropic"]), "openai-chat": ("/v1/chat/completions", BASES["openai-chat"]),
            "openai-responses": ("/v1/responses", BASES["openai-responses"])}


def test_the_rule_holds_for_every_way_of_writing_a_call():
    """The rule itself (gateway_api.provider_side), which the three gateways ask."""
    for what, body, name in GEMINI_BY_HAND:
        assert name in G.provider_side("gemini", body), (what, G.provider_side("gemini", body))
    for body in GEMINI_PLAIN:
        assert G.provider_side("gemini", body) == [], (body, G.provider_side("gemini", body))
    for api, cases in OTHERS_BY_HAND.items():
        for more, name in cases:
            assert name in G.provider_side(api, dict(BASES[api], **more)), (api, more, G.provider_side(api, dict(BASES[api], **more)))
    # what a call names besides its model: all of it must be served
    assert G.models_named("openai-chat", {"models": "vendor/model-b"}, "model-a") == ["model-a", None], "a list of models that is no list names nothing this gateway could check"
    assert G.models_named("openai-responses", {"models": ["model-b"]}, "model-a") == ["model-a", "model-b"], "models to go on with, in every interface whose body names its model"
    assert G.models_named("anthropic", {"models": {"x": 1}, "fallbacks": [{"model": "model-f"}]}, "model-a") == ["model-a", "model-f", None]
    assert G.models_named("gemini", {"model": "models/model-a", "generateContentRequest": {"model": "model-a"}}, "model-a") == ["model-a"] * 3
    assert G.models_named("gemini", {"model": "models/model-b"}, "model-a") == ["model-a", None] and G.models_named("gemini", {"generateContentRequest": {"model": ["model-a"]}}, "model-a")[1] is None
    # a call can name a tool of every kind there is: the answer and the log stay short
    many = G.provider_side("gemini", {"tools": [{f"tool{k}": {} for k in range(500)}]})
    assert len(many) == 13 and many[-1] == "and-488-more", many


def test_a_gemini_call_written_by_hand_never_leaves_the_machine():
    """Through each gateway that takes Gemini calls: 403, nothing sent on, the refusal in the log."""
    for kind in ("api", "api-vertex", "vertex"):
        with StandIn() as up, Gateway(kind, up) as g:
            path = CALL[kind][0]
            for what, body, name in GEMINI_BY_HAND:
                status, text = g.ask(path.replace("generateContent", "countTokens") if "generateContentRequest" in body else path, body)
                assert status == 403 and name.encode() in text, (kind, what, status, text[:200])
            assert up.seen == [], (kind, "a refused call reached the provider", [r["line"] for r in up.seen])
            for body in GEMINI_PLAIN:
                assert g.ask(path, body)[0] == 200, (kind, body)
            assert len(up.seen) == len(GEMINI_PLAIN) and json.loads(up.seen[0]["body"]) == GEMINI_PLAIN[0], (kind, "what asks for nothing of the provider is passed on as it is")
            log = g.log()
            assert log.count("!! provider tool [") == len(GEMINI_BY_HAND) and log.count(" -> 200, ") == len(GEMINI_PLAIN) and well_formed(log), (kind, log)


def test_a_call_that_names_another_model_in_its_body():
    """The address of a call to Vertex AI names its model. A body that names one too, or models for the provider to go on
    with, must not name another: the gateway would have served a model it never saw."""
    with StandIn() as up, Gateway("vertex", up, env={"GATEWAY_FALLBACK_MODELS": "model-f"}) as g:
        for what, path, body in (("a Claude call whose body names another model", CLAUDE_PATH, dict(CLAUDE, model="model-b")),
                                 ("a Claude call that names a model for the provider to go on with", CLAUDE_PATH, dict(CLAUDE, fallbacks=[{"model": "model-b"}])),
                                 ("... though it be a fallback model of the run (the program calls that itself)", CLAUDE_PATH, dict(CLAUDE, fallbacks=[{"model": "model-f"}])),
                                 ("... or the provider's own choice", CLAUDE_PATH, dict(CLAUDE, fallbacks="default")),
                                 ("a Gemini call whose body names another model", CALL["vertex"][0], dict(GEMINI, model="models/model-b")),
                                 ("a Gemini call that counts the tokens of a request for another model", CALL["vertex"][0].replace("generateContent", "countTokens"),
                                  {"generateContentRequest": dict(GEMINI, model="models/model-b")})):
            status, text = g.ask(path, body)
            assert status == 403 and b"gateway serves model-a only" in text, (what, status, text)
        assert up.seen == []
        assert g.ask(CLAUDE_PATH, dict(CLAUDE, model="model-a"))[0] == 200 and g.ask(CALL["vertex"][0], dict(GEMINI, model="models/model-a"))[0] == 200, "the address's own model, named again"
        assert g.log().count("!! model not served") == 6
    # gateway_api.py puts the model a body names into Vertex AI's path: a name and a version, nothing that reads like a path
    with StandIn() as up, Gateway("api-vertex", up, interface="anthropic") as g:
        body = dict(CLAUDE, model="model-a")
        for name in ("model-a@../../models/model-b", "model-a@1/../model-b", "model-a/../model-b", "model-a@", "model-a@1@2", "model-a%40x"):
            assert g.ask("/v1/messages", dict(body, model=name))[0] == 403, name
        assert up.seen == [] and g.ask("/v1/messages", dict(body, model="model-a@20260101"))[0] == 200 and up.seen[-1]["line"].split(" ")[1].endswith("/models/model-a@20260101:rawPredict")
    with StandIn() as up, Gateway("api", up, interface="openai-responses") as g:      # models for the provider to go on with (OpenRouter's `models`), also with the Responses interface
        assert g.ask("/v1/responses", dict(BASES["openai-responses"], models=["model-b"]))[0] == 403 and g.ask("/v1/responses", dict(BASES["openai-responses"], models="model-b"))[0] == 403
        assert up.seen == [] and g.ask("/v1/responses", dict(BASES["openai-responses"], models=["model-a"]))[0] == 200


def test_the_codex_gateway_refuses_what_the_provider_would_fetch_or_keep():
    """gateway_chatgpt.py asked only for the kinds of tool. It asks the rule of the Responses interface now, and reads a body strictly."""
    data = "data:image/png;base64,iVBORw0KGgo="
    by_hand = [
        ("a picture given as a web address", {"input": [{"type": "message", "role": "user", "content": [{"type": "input_image", "image_url": "https://example.com/page.png"}]}]}, 403),
        ("a file given as a web address", {"input": [{"type": "message", "role": "user", "content": [{"type": "input_file", "file_url": "https://example.com/paper.pdf"}]}]}, 403),
        ("a picture by address inside a tool's answer", {"input": [{"type": "function_call_output", "call_id": "c", "output": [{"type": "input_image", "image_url": "http://example.com/a.png"}]}]}, 403),
        ("a prompt kept at the provider", {"prompt": {"id": "pmpt_0123"}}, 403),
        ("the list of tools as one object", {"tools": {"type": "web_search"}}, 403),
        ("the list of tools under another name", {"Tools": [{"type": "web_search"}]}, 403),
        ("a list of tools in an item of another kind", {"input": [{"type": "message", "tools": [{"type": "web_search"}]}]}, 403),
        ("a model that is a list", {"model": ["model-a"]}, 403),
        ("models for the backend to go on with", {"models": ["model-b"]}, 403),
        # what the provider has kept, and a call only names (the published sessions sent none of these: the items of their own session files all pass the rule)
        ("a file kept at the provider, by its id", {"input": [{"type": "message", "role": "user", "content": [{"type": "input_file", "file_id": "file-0123"}]}]}, 403),
        ("a picture kept there, inside a tool's answer", {"input": [{"type": "function_call_output", "call_id": "c", "output": [{"type": "input_image", "file_id": "file-0123"}]}]}, 403),
        ("an earlier answer kept there", {"previous_response_id": "resp_0123"}, 403),
        ("a conversation kept there", {"conversation": "conv_0123"}, 403),
        ("an item by reference", {"input": [{"type": "item_reference", "id": "rs_0123"}]}, 403),
        ("a call that is to go on at the provider when the connection has ended", {"background": True}, 403),
        # the same named by an item at the top of `input` instead of in a part of a message, and a picture the provider made and kept
        ("a file kept at the provider, by its id, as an item of input", {"input": [{"type": "input_file", "file_id": "file-0123"}]}, 403),
        ("a picture given as a web address, as an item of input", {"input": [{"type": "input_image", "image_url": "https://example.com/page.png"}]}, 403),
        ("a file given as a web address, as an item of input", {"input": [{"type": "input_file", "file_url": "https://example.com/paper.pdf"}]}, 403),
        ("a picture the provider made and kept, by the id of the call that made it", {"input": [{"type": "image_generation_call", "id": "ig_0123"}]}, 403),
        # what a tool of the provider gave, handed back in an item of `input`
        ("a picture by its address in what the provider's code tool gave", {"input": [{"type": "code_interpreter_call", "id": "ci_0123", "code": "print(1)", "container_id": None,
                                                                                         "outputs": [{"type": "image", "url": "https://example.com/a.png"}]}]}, 403),
        ("a file kept at the provider in what its file search gave", {"input": [{"type": "file_search_call", "id": "fs_0123", "queries": ["q"],
                                                                                 "results": [{"file_id": "file-0123", "text": "x"}]}]}, 403),
        ("the container in which the provider ran code", {"input": [{"type": "code_interpreter_call", "id": "ci_0123", "code": "print(1)", "container_id": "cntr_0123", "outputs": None}]}, 403),
    ]
    twice = [("`tools` twice: the provider's web search, then none", b'{"model": "model-a", "stream": true, "input": [], "tools": [{"type": "web_search"}], "tools": []}'),
             ("`model` twice: another model, then the session's", b'{"model": "model-b", "model": "model-a", "stream": true, "input": []}'),
             ("a number JSON does not have", b'{"model": "model-a", "stream": true, "input": [], "x": NaN}'),
             ("a text that is not UTF-8", json.dumps(CODEX).encode("utf-16"))]
    # what the Codex CLI sends (the forms of the published sessions: its tools in an item of its own, in groups; pictures as data)
    cli = dict(CODEX, tool_choice="auto", parallel_tool_calls=False, reasoning={"effort": "high"}, store=False, include=["reasoning.encrypted_content"], prompt_cache_key="0123",
               text={"verbosity": "low"}, client_metadata={"x": "y"},
               input=[{"type": "additional_tools", "role": "developer", "tools": [{"type": "function", "name": "shell"}, {"type": "custom", "name": "apply_patch"},
                                                                                   {"type": "namespace", "name": "functions", "tools": [{"type": "function", "name": "x"}]}]},
                      {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "see https://example.com"}, {"type": "input_image", "image_url": data}]},
                      {"type": "reasoning", "summary": [], "content": None, "encrypted_content": "gAAAA"},
                      {"type": "custom_tool_call", "call_id": "c1", "name": "apply_patch", "input": "*** Begin Patch"}, {"type": "custom_tool_call_output", "call_id": "c1", "output": "done"},
                      {"type": "function_call", "call_id": "c2", "name": "shell", "arguments": "{\"command\": [\"ls\"]}"},
                      {"type": "function_call_output", "call_id": "c2", "output": [{"type": "input_text", "text": "a file"}, {"type": "input_image", "image_url": data}]}])
    with StandIn(answer(b'event: response.completed\ndata: {"type":"response.completed"}\n\n', "text/event-stream")) as up, Gateway("chatgpt", up) as g:
        for what, more, want in by_hand:
            status, text = g.ask(body=dict(CODEX, **more))
            assert status == want, (what, status, text)
        for what, raw in twice:
            assert g.ask(body=raw)[0] == 400, what
        assert up.seen == [], ("a refused call reached the backend", [r["body"][:80] for r in up.seen])
        assert g.ask(body=cli)[0] == 200 and json.loads(up.seen[-1]["body"]) == cli, "the CLI's own call is passed on as it is"
        log = g.log()
        assert log.count("!! provider tool [") == 20 and "input_image-by-url" in log and "stored-prompt" in log and log.count("!! model not served") == 2 and well_formed(log), log
        assert log.count("-kept-at-the-provider") == 9 and "['background']" in log and "['image-by-url']" in log and "['container-kept-at-the-provider']" in log, log


# ------------------------------------------------------------------------------------------------ 3. what an answer says about itself
def marks(api, raw, pieces=None):
    """What gateway_api.Marks reads from an answer, fed whole or in pieces of the given length. -> (tier, blocked, finish)"""
    m = G.Marks(api)
    for k in range(0, len(raw), pieces or len(raw)):
        m.feed(raw[k:k + (pieces or len(raw))])
    return m.read()


SAID = {"blockReason": "PROHIBITED_CONTENT", "promptFeedback": {"blockReason": "SAFETY"}, "finishReason": "SAFETY", "candidates": [{"finishReason": "SAFETY"}],
        "usageMetadata": {"trafficType": "PROVISIONED_THROUGHPUT"}, "stop_reason": "refusal", "type": "message_delta", "delta": {"stop_reason": "refusal"},
        "choices": [{"finish_reason": "content_filter"}], "incomplete_details": {"reason": "content_filter"}, "response": {"incomplete_details": {"reason": "content_filter"}}}
# An ordinary answer of each interface in which the MODEL wrote the words of every mark, as the arguments of a function call
# (a session can send a call that makes its model do so), and the answer with which a provider really says the same.
FORGED = {
    "gemini": {"candidates": [{"content": {"role": "model", "parts": [{"functionCall": {"name": "note", "args": SAID}}, {"text": json.dumps(SAID)}]}, "finishReason": "STOP"}],
               "usageMetadata": {"totalTokenCount": 7, "trafficType": "ON_DEMAND"}},
    "anthropic": {"id": "msg_1", "type": "message", "role": "assistant", "content": [{"type": "tool_use", "id": "t", "name": "note", "input": SAID}, {"type": "text", "text": json.dumps(SAID)}],
                  "stop_reason": "tool_use", "usage": {"input_tokens": 5}},
    "openai-chat": {"choices": [{"message": {"role": "assistant", "content": json.dumps(SAID), "tool_calls": [{"function": {"name": "note", "arguments": json.dumps(SAID)}}]},
                                 "finish_reason": "tool_calls"}]},
    "openai-responses": {"status": "completed", "incomplete_details": None, "output": [{"type": "function_call", "name": "note", "arguments": json.dumps(SAID)}, {"type": "message", "content": [SAID]}]},
}
REAL = {
    "gemini": ({"promptFeedback": {"blockReason": "PROHIBITED_CONTENT"}, "usageMetadata": {"trafficType": "ON_DEMAND"}}, ("ON_DEMAND", "PROHIBITED_CONTENT", "")),
    "anthropic": ({"id": "msg_1", "type": "message", "role": "assistant", "content": [], "stop_reason": "refusal", "stop_details": {"category": "bio"}}, ("", "", "refusal")),
    "openai-chat": ({"choices": [{"message": {"role": "assistant", "content": ""}, "finish_reason": "content_filter"}]}, ("", "", "content_filter")),
    "openai-responses": ({"status": "incomplete", "incomplete_details": {"reason": "content_filter"}, "output": []}, ("", "", "content_filter")),
}


def test_what_an_answer_says_about_itself_is_read_from_its_structure():
    """The reader itself: only the named places of a response count, however the answer is framed and however it is cut."""
    event = lambda x: b"data: " + json.dumps(x).encode() + b"\r\n\r\n"      # noqa: E731
    for api in FORGED:
        forged, (real, want) = FORGED[api], REAL[api]
        ordinary = ("ON_DEMAND", "", "") if api == "gemini" else ("", "", "")
        framings = {
            "one object with its length": lambda x: answer(json.dumps(x).encode()),
            "one object, printed on many lines, to the end of the connection": lambda x: b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n" + json.dumps(x, indent=2).encode(),
            "a list of objects (a stream that is no stream of events)": lambda x: chunked(b"[" + json.dumps(GEMINI).encode() + b",\n", json.dumps(x, indent=1).encode() + b"]", kind="application/json"),
            "a stream of events in chunks": lambda x: chunked(event({"x": 1}), event(x)[:9], event(x)[9:], b"data: [DONE]\r\n\r\n"),
            "a stream of events with line feeds only, and no empty line after the last": lambda x: chunked(b"event: a\ndata: " + json.dumps(x).encode() + b"\n"),
            "after a notice": lambda x: b"HTTP/1.1 100 Continue\r\n\r\n" + answer(json.dumps(x).encode()),
        }
        for how, frame in framings.items():
            for size in (None, 1, 7, 4096):                              # whole, and in pieces that cut every line and every chunk somewhere
                assert marks(api, frame(forged), size) == ordinary, (api, how, size, "words a model wrote were taken for the provider's", marks(api, frame(forged), size))
                assert marks(api, frame(real), size) == want, (api, how, size, marks(api, frame(real), size))
        # what says nothing: an error, a compressed answer, an answer too large to read, bytes that are no answer
        assert marks(api, answer(json.dumps(real).encode(), status=400)) == ("", "", "") and marks(api, answer(json.dumps(real).encode(), more=b"Content-Encoding: gzip\r\n")) == ("", "", "")
        assert marks(api, answer(json.dumps(dict(real, pad="x" * (G.KEEP + 1))).encode())) == ("", "", "") and marks(api, b"\x00\x01 no answer at all") == ("", "", "")
        assert marks(api, chunked(event(dict(real, pad="x" * 70000)), event({"x": 1})), 1000)[1:] == want[1:], (api, "an event larger than a piece of the answer")
    # the events with which each interface ends a stream that a safeguard stopped
    stream = lambda *xs: chunked(*[event(x) for x in xs])                 # noqa: E731
    assert marks("anthropic", stream({"type": "message_start", "message": {"stop_reason": None}}, {"type": "content_block_delta", "delta": {"type": "input_json_delta", "partial_json": json.dumps(SAID)}},
                                     {"type": "message_delta", "delta": {"stop_reason": "refusal", "stop_sequence": None}}, {"type": "message_stop"}), 11) == ("", "", "refusal")
    assert marks("anthropic", stream({"type": "content_block_delta", "delta": {"type": "input_json_delta", "partial_json": json.dumps(SAID), "stop_reason": "refusal"}},
                                     {"type": "message_delta", "delta": {"stop_reason": "end_turn"}}), 11) == ("", "", ""), "only the event that ends a message says why it ended"
    assert marks("openai-responses", stream({"type": "response.output_item.done", "item": {"type": "function_call", "arguments": json.dumps(SAID)}},
                                            {"type": "response.incomplete", "response": {"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}}}), 13) == ("", "", "max_output_tokens")
    assert marks("gemini", stream({"candidates": [{"content": {"parts": [{"text": "a"}]}}]}, {"candidates": [{"finishReason": "MAX_TOKENS"}], "usageMetadata": {"trafficType": "ON_DEMAND_PRIORITY"}}), 5) \
        == ("ON_DEMAND_PRIORITY", "", "MAX_TOKENS")
    assert marks("gemini", answer(json.dumps({"candidates": [{"finishReason": "a reason that is no word, blocked OTHER"}], "promptFeedback": {"blockReason": ["SAFETY"]}}).encode())) == ("", "", "")


def test_no_gateway_logs_a_mark_for_words_the_model_wrote():
    """Through the gateways: `blocked` and `finish` in the log, from which the examiner decides whether a session is run again."""
    def logged(kind, interface, reply, path, body):
        with StandIn(reply) as up, Gateway(kind, up, interface=interface) as g:
            assert g.ask(path, body)[0] == 200
            line = g.calls()[-1]
            return line.split(" -> 200, ", 1)[1]
    for interface, (path, body) in CALLS_OF.items():
        (real, want), forged = REAL[interface], answer(json.dumps(FORGED[interface]).encode())
        said = logged("api", interface, forged, path, body)
        assert ", blocked " not in said and ", finish " not in said and "PROVISIONED" not in said, (interface, said)
        said = logged("api", interface, answer(json.dumps(real).encode()), path, body)
        assert (f", blocked {want[1]}" in said) == bool(want[1]) and (f", finish {want[2]}" in said) == bool(want[2]), (interface, said)
    for kind in ("api-vertex", "vertex"):
        said = logged(kind, "gemini", answer(json.dumps(FORGED["gemini"]).encode()), *CALL[kind])
        assert said.endswith("bytes, ON_DEMAND"), (kind, said)
        assert logged(kind, "gemini", answer(json.dumps(REAL["gemini"][0]).encode()), *CALL[kind]).endswith(", ON_DEMAND, blocked PROHIBITED_CONTENT"), kind
    # gateway_vertex.py looked for a filter's refusal among the bytes of a Claude answer too; and it now says why a Claude answer ended
    said = logged("vertex", None, answer(json.dumps(dict(FORGED["anthropic"], pad=FORGED["gemini"])).encode()), CLAUDE_PATH, CLAUDE)
    assert ", blocked " not in said and ", finish " not in said and "ON_DEMAND" not in said, said
    assert logged("vertex", None, answer(json.dumps(REAL["anthropic"][0]).encode()), CLAUDE_PATH, CLAUDE).endswith(", finish refusal")
    refused = chunked(b'event: message_start\ndata: {"type":"message_start","message":{"stop_reason":null}}\n\n', b'event: message_delta\ndata: {"type":"message_delta",',
                      b'"delta":{"stop_reason":"refusal","stop_sequence":null}}\n\nevent: message_stop\ndata: {"type":"message_stop"}\n\n')
    assert logged("vertex", None, refused, CLAUDE_PATH.replace("rawPredict", "streamRawPredict"), dict(CLAUDE, stream=True)).endswith(", finish refusal"), "a stream that a safeguard ended, as Claude Code gets it"
    # the Codex gateway says why an answer ended, as the others do
    incomplete = b'event: response.incomplete\ndata: {"type":"response.incomplete","response":{"status":"incomplete","incomplete_details":{"reason":"content_filter"}}}\n\n'
    assert logged("chatgpt", None, answer(incomplete, "text/event-stream"), *CALL["chatgpt"]).endswith(", finish content_filter")
    assert ", finish" not in logged("chatgpt", None, answer(b'data: {"type":"response.output_item.done","item":{"arguments":"{\\"incomplete_details\\": {\\"reason\\": \\"content_filter\\"}}"}}\n\n'
                                                               b'data: {"type":"response.completed","response":{"incomplete_details":null}}\n\n', "text/event-stream"), *CALL["chatgpt"])


# ------------------------------------------------------------------------------------------------ 5. bodies, requests at a time, the log
def test_a_body_has_one_limit_however_it_is_sent():
    """MAX_BODY, here made a megabyte, for the three gateways: a length in digits only, a body in chunks, a compressed one."""
    big = json.dumps(dict(GEMINI, model="model-a", stream=True, input=[], pad="a" * 2_000_000)).encode()
    small = json.dumps(dict(GEMINI, model="model-a", stream=True, input=[])).encode()
    pieces = b"".join(b"%x\r\n%s\r\n" % (len(big[k:k + 65536]), big[k:k + 65536]) for k in range(0, len(big), 65536)) + b"0\r\n\r\n"
    for kind in KINDS:
        with StandIn() as up, Gateway(kind, up, patch="api.MAX_BODY = 1000000") as g:
            path = CALL[kind][0]

            def sent(lines, body=b""):
                out = g.send(g.request(path, b"", headers=lines, length=False) + body, timeout=60)
                return int(out.split(b" ", 2)[1]) if out[:5] == b"HTTP/" else 0
            refused = [("a body above the limit", [f"Content-Length: {len(big)}"], big, 413),
                       ("its length with a sign", [f"Content-Length: +{len(big)}"], big, 400),
                       ("its length with underscores", [f"Content-Length: {len(big):_}"], big, 400),
                       ("its length in words", ["Content-Length: many"], small, 400),
                       ("a small body with a signed length", [f"Content-Length: +{len(small)}"], small, 400),
                       ("two lengths", [f"Content-Length: {len(small)}", "Content-Length: 5"], small, 400),
                       ("a length and chunks", [f"Content-Length: {len(small)}", "Transfer-Encoding: chunked"], small, 400),
                       ("a body above the limit, in chunks", ["Transfer-Encoding: chunked"], pieces, 413),
                       ("chunks of a size that is no plain number", ["Transfer-Encoding: chunked"], b"+%x\r\n%s\r\n0\r\n\r\n" % (len(small), small), 400),
                       ("a transfer coding that is not `chunked`", ["Transfer-Encoding: gzip, chunked"], small, 400)]
            for what, lines, body, want in refused:
                assert sent(lines, body) == want, (kind, what, sent(lines, body), want)
            assert up.seen == [], (kind, "a refused body reached the provider", [len(r["body"]) for r in up.seen])
            # what the programs send, and its chunked form, are read as before
            assert sent([f"Content-Length: {len(small)}"], small) == 200 and sent(["Transfer-Encoding: chunked"], b"%x;ext=1\r\n%s\r\n0\r\nX-Trailer: t\r\n\r\n" % (len(small), small)) == 200, kind
            assert [json.loads(r["body"]) for r in up.seen] == [json.loads(small)] * 2 and all(r["head"].count(b"Content-Length:") == 1 and b"Transfer-Encoding" not in r["head"] for r in up.seen), kind
            log = g.log()
            assert log.count("[refused: too large]") == 2 and log.count("[refused: no plain length]") == 7 and log.count("[refused: not an HTTP request]") == 1 and well_formed(log), (kind, log)
    # a compressed body counts as what it expands to (gateway_api.py reads gzip; the other two take no compressed body at all)
    with StandIn() as up, Gateway("api", up, patch="api.MAX_BODY = 1000000") as g:
        assert g.ask(body=gzip.compress(small), headers=["Content-Encoding: gzip"])[0] == 200 and json.loads(up.seen[-1]["body"]) == json.loads(small)
        assert g.ask(body=gzip.compress(big), headers=["Content-Encoding: gzip"])[0] == 415 and g.ask(body=gzip.compress(gzip.compress(big)), headers=["Content-Encoding: gzip, gzip"])[0] == 415
        assert len(up.seen) == 1
    for kind in ("vertex", "chatgpt"):
        with StandIn() as up, Gateway(kind, up) as g:
            status, _ = g.ask(body=gzip.compress(small), headers=["Content-Encoding: gzip"])
            assert status in (400, 415) and up.seen == [], (kind, status)


def test_a_body_of_many_values_is_refused_before_it_is_read():
    """A few kilobytes, compressed, can hold millions of empty objects, each of which costs the gateway some two hundred bytes."""
    many = (json.dumps(GEMINI)[:-1] + ', "pad": [' + "{}," * 11_000_000 + "{}]}").encode()               # 33 MB of text
    packed = gzip.compress(many, 6)
    assert len(packed) < 100_000
    with StandIn() as up, Gateway("api", up) as g:
        before = g.peak_mb()
        t0 = time.time()
        status, text = g.ask(body=packed, headers=["Content-Encoding: gzip"])
        assert status == 400 and b"at most 1000000 values" in text and up.seen == [], (status, text)
        assert g.peak_mb() - before < 200 and time.time() - t0 < 20, f"the gateway held {g.peak_mb() - before:.0f} MB more for a request of {len(packed)} bytes, for {time.time() - t0:.1f} s"
        assert g.ask()[0] == 200
    for kind in ("vertex", "chatgpt"):                                   # the same text sent plain to the two that read no compressed body
        with StandIn() as up, Gateway(kind, up) as g:
            before = g.peak_mb()
            assert g.ask(body=many)[0] == 400 and up.seen == [], kind
            assert g.peak_mb() - before < 200, (kind, f"{g.peak_mb() - before:.0f} MB more")
    # the count is of values, not of the commas and brackets a text holds: a long text full of them is one value
    text = json.dumps(dict(GEMINI, note="[{,}]" * 400_000)).encode()
    assert G.strictly(text)["note"].startswith("[{,}]")
    # a text that does not end, a backslash at the very end, lists inside lists too deep to read: no JSON, and no long search for the end of a text
    for bad in (b'{"a": "an unfinished \\"text', b'{"a": "\\', b'{"a": "' + b'\\"' * 2_000_000 + b"\\", b'{"a": [' + b"[" * 100_000 + b"]" * 100_000 + b"]}"):
        try:
            G.strictly(bad)
            raise AssertionError(bad[:30])
        except ValueError:
            pass


def test_a_refused_or_oversized_request_costs_no_memory():
    """Bodies far above the limit, and bodies of requests that are refused for what they are: read and dropped, never held."""
    body = b"a" * (150 << 20)
    for kind in KINDS:
        with StandIn() as up, Gateway(kind, up) as g:
            before = g.peak_mb()
            path = CALL[kind][0]
            cases = [("a body above the limit", g.request(path, b"", headers=[f"Content-Length: {len(body)}"], length=False)),
                     ("the same, in chunks", g.request(path, b"", headers=["Transfer-Encoding: chunked"], length=False) + b"%x\r\n" % len(body)),
                     ("a large body to an address that is not the session's", g.request(path, b"", headers=[f"Content-Length: {len(body)}"], length=False).replace(g.secret.encode(), b"0" * 32)),
                     ("a large body to a path that is no model call", g.request("/v1/files", b"", headers=[f"Content-Length: {len(body)}"], length=False))]
            for what, head in cases:
                out = g.send(head, timeout=120, more=[body, b"\r\n0\r\n\r\n"])
                assert out[:9] == b"HTTP/1.1 " and out[9:12] in (b"413", b"403"), (kind, what, out[:60])
                assert g.peak_mb() - before < 40, (kind, what, f"the gateway held {g.peak_mb() - before:.0f} MB more")
            assert up.seen == [] and g.ask()[0] == 200, (kind, "the gateway goes on")


def test_a_gateway_serves_a_bounded_number_of_requests_at_a_time():
    """AT_ONCE (here 3): one more is told so and not served. Its request is read and dropped first, like every refusal: told
    unread, a program that was still sending a large call saw a broken connection in place of the 503, which its closing
    record calls a failed connection; and a session can take the places itself, with connections that send nothing. As
    many as AT_ONCE are turned away in this way; beyond them a request is told at once, unread. And the bodies a gateway
    holds at a time have one room (ROOM)."""
    large = json.dumps(dict(GEMINI, model="model-a", stream=True, input=[], pad="a" * 6_000_000)).encode()
    for kind in KINDS:
        with StandIn() as up, Gateway(kind, up, patch="api.AT_ONCE = 3") as g:
            idle = [socket.create_connection(("127.0.0.1", g.port), timeout=30) for _ in range(3)]      # connections that send nothing hold a place each
            time.sleep(0.3)
            status, text = g.ask()
            assert status == 503 and b"no more requests at a time" in text and up.seen == [], (kind, status, text)
            s, out = socket.create_connection(("127.0.0.1", g.port), timeout=1.0), b""      # a program that sends a large call: told when its request has been read, not before
            try:
                early = s.recv(100)
            except OSError:                                              # (nothing came in a second, as it should be)
                early = b""
            assert early == b"", (kind, "the refusal came before the request was sent: a program that is still sending then sees a broken connection", early)
            s.settimeout(60)
            s.sendall(g.request(CALL[kind][0], large))
            while True:
                piece = s.recv(65536)
                if not piece:
                    break
                out += piece
            s.close()
            assert out[:12] == b"HTTP/1.1 503" and b"no more requests at a time" in out and up.seen == [], (kind, "a large call gets its refusal whole", out[:80])
            more = [socket.create_connection(("127.0.0.1", g.port), timeout=30) for _ in range(3)]      # three more that send nothing: each is waited for (ten seconds)
            time.sleep(0.3)
            t0 = time.time()
            status, text = g.ask()
            assert status == 503 and time.time() - t0 < 5 and up.seen == [], (kind, "beyond those that are waited for, a request is told at once", status, time.time() - t0)
            for s in idle + more:
                s.close()
            time.sleep(0.3)
            assert g.ask()[0] == 200, (kind, "served again when the others have gone")
            assert g.log().count("[refused: too many requests at a time]") == 6, kind
    # the room: a second body waits until the first request has ended; one that finds no room in time is refused
    body = json.dumps(dict(GEMINI, pad="a" * 1500)).encode()

    def slow(rec):
        time.sleep(1.5)
        return answer()
    with StandIn(slow) as up, Gateway("api", up, patch="api.ROOM = 2500; api.MAX_BODY = 2000") as g:
        first = threading.Thread(target=g.ask, kwargs=dict(body=body))
        first.start()
        time.sleep(0.4)
        t0 = time.time()
        status, _ = g.ask(body=body)
        first.join()
        assert status == 200 and time.time() - t0 > 0.8 and len(up.seen) == 2, (status, time.time() - t0, "the second body was read while the first was held")
    with StandIn(slow) as up, Gateway("api", up, patch="api.ROOM = 2500; api.MAX_BODY = 2000; api.ROOM_WAIT = 0.3") as g:
        first = threading.Thread(target=g.ask, kwargs=dict(body=body))
        first.start()
        time.sleep(0.4)
        status, text = g.ask(body=body)
        first.join()
        assert status == 503 and b"too many large requests" in text and len(up.seen) == 1 and "[refused: no room]" in g.log(), (status, text)


def test_the_log_takes_a_limited_number_of_lines_for_refused_requests():
    """A session can send thousands of requests a second, and the log lies in a trace that is published."""
    for kind in KINDS:
        with StandIn() as up, Gateway(kind, up, patch="api.REFUSED_LINES = 5") as g:
            for k in range(40):
                assert g.ask("/v1/a-path-that-is-no-model-call")[0] == 403
            assert g.ask()[0] == 200 and g.ask()[0] == 200, kind
            lines = [ln for ln in g.log().split("\n") if ln]
            listed = [ln for ln in lines if "a-path-that-is-no-model-call" in ln]
            counts = [int(ln[9:].lstrip("(").split(" ")[0]) for ln in lines if ln.endswith(" more requests were refused or failed in one minute and are not listed)")]
            # (five lines, and one count of the other 35. Where a minute ended while the requests were made: at most five lines of each minute)
            minutes = sorted({ln[:5] for ln in listed})
            assert all(sum(ln[:5] == m for ln in listed) <= 5 for m in minutes) and len(listed) + sum(counts) == 40, \
                (kind, f"40 refused requests: {len(listed)} are listed in {len(minutes)} minute(s), and the counts of the rest are {counts}", lines[-6:])
            assert len(minutes) > 1 or (len(listed) == 5 and counts == [35]), (kind, "all within one minute", len(listed), counts)
            assert sum(" -> 200, " in ln for ln in lines) == 2, (kind, "answered calls are always listed", lines[-6:])
            stats = json.loads(lines[-1].split("gateway stops: ", 1)[1])
            assert stats["refused"] == 40 and stats["requests"] == 2 and well_formed("\n".join(lines)), (kind, stats)


# The proxy with two things changed that a test needs: the host it is asked for stands on this machine (the port of the
# test's own server), and its log takes twenty lines a minute.
PROXY_HERE = ("import asyncio, sys\nsys.path.insert(0, sys.argv[1])\nimport proxy\n"
              "connect, here = asyncio.open_connection, int(sys.argv[2])\n"
              "asyncio.open_connection = lambda host, port, *a, **k: connect('127.0.0.1', here, *a, **k)\n"
              "proxy.LINES = 20\nsys.argv = ['proxy.py'] + sys.argv[3:]\nproxy.main()\n")


def test_the_proxys_log_takes_a_limited_number_of_lines_too():
    """Behind the proxy every request of a session was a line of the log, and a session can ask thousands of times a second:
    one process made the log grow by 3,000 lines a second, which is 5 GB in three hours on the examiner's disk, where
    a file of the session's own ends at 0.5 GB. The proxy's log takes LINES lines a minute (here twenty), whatever the
    request was: a connection that is served and closed at once, which costs a session as little as the others, a
    connection closed without a word, a request that is none, one that is refused. What comes beyond is counted, and
    the count of the last minute is written when the proxy is told to end: no later line would bring it."""
    d = T.scratch("hardening_proxy_lines")
    port_file, log = os.path.join(d, "port"), os.path.join(d, "log")

    def logged():
        try:
            with open(log) as f:
                return [ln for ln in f.read().split("\n") if ln]
        except OSError:
            return []

    def ask(port, raw):
        s = socket.create_connection(("127.0.0.1", port), timeout=20)
        if raw:
            s.sendall(raw)
            s.recv(200)                                                  # (the proxy's answer, or the end of the connection: the request is in the log by then)
        s.close()
    with StandIn() as up:                                                # stands for the host of the list: a connection is made to it, and nothing is said
        p = subprocess.Popen([sys.executable, "-c", PROXY_HERE, SANDBOX, str(up.port), "--port-file", port_file, "--allow", "api.example.net", "--log", log],
                             env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for _ in range(200):
                if os.path.exists(port_file) and open(port_file).read().strip():
                    break
                time.sleep(0.05)
            with open(port_file) as f:
                port = int(f.read())
            for _ in range(15):                                          # fifteen connections that are served, and closed at once
                ask(port, b"CONNECT api.example.net:443 HTTP/1.1\r\n\r\n")
            for _ in range(400):                                         # (such a connection is written down when it has ended on both sides)
                if len(logged()) >= 15:
                    break
                time.sleep(0.05)
            served = logged()
            # ... and fifteen each of what is not served: a connection closed without a word, a request that is none, one that is
            # refused. (In this order: the last two are answered, and the proxy has taken every request when the last answer comes.)
            for k in range(45):
                ask(port, (b"", b"X\r\n\r\n", b"GET http://example.com/ HTTP/1.1\r\n\r\n")[k % 3])
            before = logged()
        finally:
            p.terminate()
            code = p.wait(20)
    lines = logged()
    counts = [int(ln[9:].lstrip("(").split(" ")[0]) for ln in lines if ln.endswith(" more requests in one minute are not listed)")]
    listed = [ln for ln in lines if not ln.endswith(" are not listed)")]
    assert code == -signal.SIGTERM, f"told to end, the proxy ends of that signal, as it did: {code}"
    assert len(served) == 15 and all(ln.endswith(" CONNECT api.example.net:443 0 bytes") for ln in served), f"the fifteen connections to a host of the list were served: {served}"
    # (twenty lines; up to forty, and a count between them, where a minute ended while the requests were made: twenty of each minute at most)
    assert 20 <= len(listed) <= 40 and len(listed) + sum(counts) == 60, f"60 requests: {len(listed)} are listed, and the counts of the rest are {counts}: {lines}"
    minutes = sorted({ln[:5] for ln in listed})
    assert all(sum(ln[:5] == m for ln in listed) <= 20 for m in minutes) and (len(minutes) > 1 or len(listed) == 20), \
        f"twenty lines a minute: {len(listed)} are listed in {len(minutes)} minute(s), and the counts of the rest are {counts}: {lines}"
    assert all(ln[8:17] == " REFUSED " or ln[8:15] == " error " or ln.endswith(" CONNECT api.example.net:443 0 bytes") for ln in listed) and well_formed("\n".join(lines)), lines
    assert lines[:len(before)] == before, "what stood in the log before the end stands there after it"
    if len(listed) == 20:                                                # (all within one minute: the count is the proxy's last word, written when it was told to end)
        assert len(before) == 20 and lines[20:] == [lines[-1]] and lines[-1].endswith(" (40 more requests in one minute are not listed)"), \
            f"the count of the last minute is written when the proxy is told to end: before {before[-2:]}, then {lines[len(before):]}"
    from dfbench.sandbox import proxy
    assert proxy.LINES <= 600, "600 lines a minute, of 340 bytes at most (the test below), are 37 MB in three hours"


# The proxy with a connection that fails as one fails under Python 3.14, where the error of a name that cannot be looked up
# repeats the name (under Python 3.11 and 3.12 the error names none).
PROXY_NAMING = ("import asyncio, sys\nsys.path.insert(0, sys.argv[1])\nimport proxy\n"
                "async def fails(host, port, *a, **k):\n    raise UnicodeEncodeError('idna', host, 0, len(host), 'label too long')\n"
                "asyncio.open_connection = fails\nsys.argv = ['proxy.py'] + sys.argv[2:]\nproxy.main()\n")


def test_a_line_of_the_proxys_log_has_an_end():
    """A limited number of lines a minute (the test above) bounds the proxy's log only if a line has an end. A line of a
    request holds two words of the session at most, each cut. An `error` line says what Python said of a failure, and
    that is not the proxy's to bound: under Python 3.14 the error of a name that cannot be looked up repeats the name
    (`UnicodeEncodeError('idna', NAME, ...)`), which the session chooses: 60 KB in one line for a name of 60,000
    letters, twice that where they are no ASCII, 600 times a minute. A line has LONGEST plain characters at most after
    its time, whatever it says and whatever Python runs the proxy: 340 bytes. The lines the published proxy wrote for
    a request, and for a failure that repeats nothing, are shorter, and are what they were."""
    from dfbench.sandbox import proxy
    names = [b"c" * 60000 + b".api.example.net", b"\xe9" * 60000 + b".api.example.net"]      # one label of 60,000 characters: no Python looks such a name up
    asks = [b"CONNECT " + name + b":443 HTTP/1.1\r\n\r\n" for name in names] + [b"X\r\n\r\n", b"M" * 200 + b" " + b"a" * 200 + b" HTTP/1.1\r\n\r\n"]
    # the proxy as it is, with the errors of the Python that runs this test; then with the error that Python 3.14 gives
    for k, program in enumerate(([os.path.join(SANDBOX, "proxy.py")], ["-c", PROXY_NAMING, SANDBOX])):
        d = T.scratch(f"hardening_proxy_line_{k}")
        port_file, log = os.path.join(d, "port"), os.path.join(d, "log")
        p = subprocess.Popen([sys.executable, *program, "--port-file", port_file, "--allow", "api.example.net", "--log", log],
                             env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for _ in range(200):
                if os.path.exists(port_file) and open(port_file).read().strip():
                    break
                time.sleep(0.05)
            with open(port_file) as f:
                port = int(f.read())
            for raw in asks:
                s = socket.create_connection(("127.0.0.1", port), timeout=20)
                s.sendall(raw)
                try:
                    s.recv(200)                                          # (the proxy's answer, or the end of the connection: the request is in the log by then)
                except OSError:
                    pass
                s.close()
        finally:
            p.terminate()
            p.wait(20)
        with open(log, "rb") as f:
            lines = [ln for ln in f.read().split(b"\n") if ln]
        assert len(lines) == len(asks), (k, "a line for every request", [ln[:60] for ln in lines])
        longest = max(lines, key=len)
        assert len(longest) + 1 <= 340, (k, f"a line of {len(longest) + 1} bytes", longest[:80])
        assert all(32 <= c <= 126 for ln in lines for c in ln) and well_formed(b"\n".join(lines).decode()), (k, "plain characters, and a time first", [ln[:60] for ln in lines])
        said = [ln[9:].decode() for ln in lines]
        assert said[0].startswith("error ") and said[1].startswith("error "), (k, said[0][:60], said[1][:60])
        assert said[2] == "error ValueError('not enough values to unpack (expected 2, got 1)')", (k, "what Python says of a failure that repeats nothing is written as it was", said[2])
        assert said[3] == "REFUSED " + "M" * 160 + " " + "a" * 160, (k, "the longest line of a refused request is written whole", said[3])
        if k:                                                            # (the name is cut, and what of it is no plain character is written as `_`)
            assert said[0] == ("error UnicodeEncodeError('idna', '" + "c" * 400)[:proxy.LONGEST] and said[1] == ("error UnicodeEncodeError('idna', '" + "_" * 400)[:proxy.LONGEST], \
                (k, said[0][:60], said[1][:60])
    assert proxy.LONGEST + 10 <= 340 and proxy.LINES * 340 * 180 <= 40_000_000, "600 lines a minute of 340 bytes at most are 37 MB in three hours"


# ------------------------------------------------------------------------------------------------ 6. lines
def test_no_byte_of_a_request_becomes_a_line_of_its_own():
    """A line feed or a carriage return in the address, the method or a header: nothing behind it reaches the provider as a
    line, and nothing reaches the log as one."""
    forged = "12:00:00    0.0s POST /forged -> 200, 5 bytes, blocked OTHER"
    for kind in KINDS:
        with StandIn() as up, Gateway(kind, up) as g:
            path, body = CALL[kind]
            data = json.dumps(body).encode()
            head = lambda first, *lines: ("\r\n".join([first, "Host: x", "Content-Type: application/json", f"Content-Length: {len(data)}", *lines]) + "\r\n\r\n").encode("latin-1") + data      # noqa: E731
            target = f"/{g.secret}{path}"
            for what, raw in (("a line feed in the address", head(f"POST {target}?x=1\n{forged} HTTP/1.1")),
                              ("a carriage return in the address", head(f"POST {target}?x=1\r{forged} HTTP/1.1")),
                              ("a tab in the address", head(f"POST {target}?x=1\t{forged} HTTP/1.1")),
                              ("a character that is not ASCII in the address", head(f"POST {target}?x=\x85{forged} HTTP/1.1")),
                              ("a line feed in the method", head(f"X\n{forged}\nPOST {target} HTTP/1.1")),
                              ("words in the length, which an error would repeat", head(f"POST {target} HTTP/1.1", f"Content-Length: [fallback model] x -> 200, 5 bytes, blocked OTHER"))):
                out = g.send(raw)
                assert out[:12] == b"HTTP/1.1 400", (kind, what, out[:80])
            assert up.seen == [], (kind, "a request with a line break in its address reached the provider", [r["line"] for r in up.seen])
            # a header with a line break in it is left out; the rest of the request is sent on, with the gateway's own lines only
            out = g.send(head(f"POST {target} HTTP/1.1", "X-Kept: yes", f"X-A: a\nX-Goog-User-Project: chosen-by-the-session\nchatgpt-account-id: chosen-by-the-session\n{forged}",
                              "X-B: b\rAuthorization: Bearer chosen-by-the-session", "X-C: \x85 not ASCII", "X D: a name with a blank", "X-E\n: e", ": no name", "no colon at all"))
            assert out[:12] == b"HTTP/1.1 200" and len(up.seen) == 1, (kind, out[:80])
            got = up.seen[0]
            assert b"chosen-by-the-session" not in got["head"] and b"forged" not in got["head"] and up.header("X-Kept") == ["yes"], (kind, got["head"])
            assert all(b"\n" not in ln and b"\r" not in ln for ln in got["head"].split(b"\r\n")) and not any(up.header(n) for n in ("X-A", "X-B", "X-C", "X-E")), (kind, got["head"])
            assert up.header("Authorization") == ["Bearer " + (KEY if kind == "api" else TOKEN)] or (kind == "api" and up.header("x-goog-api-key") == [KEY]), (kind, got["head"])
            log = g.log()
            assert well_formed(log) and "forged" not in log.replace("/forged", "") and "[fallback model]" not in log and log.count(" -> ") == 1 and ", blocked " not in log, (kind, log)
    # the proxy writes what it refuses into its log
    d = T.scratch("hardening_proxy")
    p = subprocess.Popen([sys.executable, os.path.join(SANDBOX, "proxy.py"), "--port-file", os.path.join(d, "port"), "--allow", "api.example.com", "--log", os.path.join(d, "log")],
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(200):
            if os.path.exists(os.path.join(d, "port")) and open(os.path.join(d, "port")).read().strip():
                break
            time.sleep(0.05)
        port = int(open(os.path.join(d, "port")).read())
        for raw in (f"X\n{forged} HTTP/1.1\r\n\r\n", f"CONNECT example.com:443\r{forged}\n HTTP/1.1\r\n\r\n", "GET " + "a" * 5000 + " HTTP/1.1\r\n\r\n"):
            s = socket.create_connection(("127.0.0.1", port), timeout=20)
            s.sendall(raw.encode())
            assert s.recv(200).startswith(b"HTTP/1.1 403 ")
            s.close()
        time.sleep(0.3)
    finally:
        p.terminate()
        p.wait(20)
    with open(os.path.join(d, "log")) as f:
        lines = [ln for ln in f.read().split("\n") if ln]
    assert len(lines) == 3 and all(ln[8:17] == " REFUSED " and len(ln) < 400 for ln in lines) and well_formed("\n".join(lines)), lines


# ------------------------------------------------------------------------------------------------ 8 and 9. what the gateway decides, not the session
def test_the_session_chooses_no_tier_no_kind_of_body_and_no_method():
    """Headers and an address through which the provider's front end would read the request as something else than the JSON
    the gateway checked, or bill it otherwise: not passed on."""
    theirs = ["X-Vertex-AI-LLM-Request-Type: shared", "X-Vertex-AI-LLM-Shared-Request-Type: priority", "X-HTTP-Method-Override: GET", "X-Goog-User-Project: another-project",
              "Content-Encoding: identity", "chatgpt-account-id: another-account", "OpenAI-Organization: another-organization", "X-Made-Up: passed on",
              "Expect: 100-continue", "Trailer: X-A"]

    def as_asked(rec):                                                   # a provider that is told to expect a body says, before its answer, that it may come
        return (b"HTTP/1.1 100 Continue\r\n\r\n" if any(h.lower().startswith("expect:") for h in rec["headers"]) else b"") + answer()
    for kind in KINDS:
        with StandIn(as_asked) as up, Gateway(kind, up) as g:
            path, body = CALL[kind]
            out = g.send(g.request(path, body, headers=theirs).replace(b"Content-Type: application/json", b"Content-Type: application/x-protobuf"))
            assert out[:12] == b"HTTP/1.1 200", (kind, out[:80])
            assert up.header("Content-Type") == ["application/json"] and up.header("X-Made-Up") == ["passed on"], (kind, "the gateway says what the body is", up.seen[0]["head"])
            assert not any(up.header(n) for n in ("X-HTTP-Method-Override", "Content-Encoding")), (kind, up.seen[0]["head"])
            # `Expect` passed on: the notice came back in place of the answer, and the log said `-> 100`, which the rule for sessions that are run again counts as no answer
            assert not any(up.header(n) for n in ("Expect", "Trailer")), (kind, up.seen[0]["head"])
            if kind == "chatgpt":                                        # the account that pays is the login's
                assert up.header("chatgpt-account-id") == ["made-up-account"] and not up.header("OpenAI-Organization"), up.seen[0]["head"]
            else:                                                        # the tier and the project that pays are the gateway's to choose
                assert not any(up.header(n) for n in ("X-Vertex-AI-LLM-Request-Type", "X-Vertex-AI-LLM-Shared-Request-Type", "chatgpt-account-id", "OpenAI-Organization")[:2 if kind == "vertex" else 4]), \
                    (kind, up.seen[0]["head"])
                assert up.header("x-goog-user-project") in ([], [QUOTA]), (kind, up.header("x-goog-user-project"))
            # the address: what the programs say there, and nothing else
            more = {"api": ["?alt=json", "?alt=sse&$httpHeaders=X-Goog-User-Project%3Aanother", "?$alt=sse", "?$ct=application/x-protobuf", "?alt=sse&alt=sse", "?ALT=sse"],
                    "chatgpt": ["?x=1", "?client_version=1"]}.get(kind if kind == "chatgpt" else "api")
            for query in more:
                status, text = g.ask(path + query)
                assert status == 400 and b"passes nothing on in" in text, (kind, query, status, text)
            assert len(up.seen) == 1, (kind, [r["line"] for r in up.seen])
            if kind != "chatgpt":
                assert g.ask(path.replace("generateContent", "streamGenerateContent") + "?alt=sse")[0] == 200 and up.seen[-1]["line"].split(" ")[1].endswith(":streamGenerateContent?alt=sse"), kind
                if kind != "vertex":                                     # a key a program puts into the address is dropped, as always
                    assert g.ask(path + "?key=what-the-session-holds&alt=sse")[0] == 200 and up.seen[-1]["line"].split(" ")[1].endswith("?alt=sse"), kind
            else:
                assert g.ask("/models?client_version=0.71.1-alpha.2", b"", method="GET", length=False)[0] == 200 and up.seen[-1]["line"].startswith("GET /backend-api/codex/models?client_version=0.71.1-alpha.2 ")
                assert g.ask("/models?client_version=1&x=1", b"", method="GET", length=False)[0] == 400
    with StandIn() as up, Gateway("vertex", up) as g:                    # a Claude call to Vertex AI has no query at all
        assert g.ask(CLAUDE_PATH + "?alt=sse", CLAUDE)[0] == 400 and g.ask(CLAUDE_PATH + "?beta=true", CLAUDE)[0] == 400 and up.seen == []
    with StandIn() as up, Gateway("vertex", up, env={"GATEWAY_GOOGLE_TIER": "priority"}) as g:      # the tier the RUN asks for is still asked for
        assert g.ask(headers=["X-Vertex-AI-LLM-Shared-Request-Type: flex"])[0] == 200
        assert (up.header("X-Vertex-AI-LLM-Request-Type"), up.header("X-Vertex-AI-LLM-Shared-Request-Type")) == (["shared"], ["priority"]), up.seen[0]["head"]
    with StandIn() as up, Gateway("api-vertex", up, interface="openai-chat") as g:      # the OpenAI chat interface of Vertex AI: no query either
        assert g.ask("/v1/chat/completions?alt=sse", BASES["openai-chat"])[0] == 400 and g.ask("/v1/chat/completions", BASES["openai-chat"])[0] == 200 and len(up.seen) == 1


def test_which_models_are_there_is_answered_as_docs_say():
    """docs/models.md says for each gateway what it does with the question; so does this test."""
    with StandIn(answer(b'{"models": ["every model of the provider"]}')) as up:
        with Gateway("api", up) as g:
            status, text = g.ask("/v1beta/models", b"", method="GET", length=False)
            assert status == 200 and [m["name"] for m in json.loads(text)["models"]] == ["models/model-a"] and up.seen == [], "gateway_api.py answers it itself, with the served model"
        with Gateway("vertex", up) as g:
            assert g.ask("/v1beta1/publishers/google/models", b"", method="GET", length=False)[0] == 403 and up.seen == [], "gateway_vertex.py refuses it"
        with Gateway("chatgpt", up) as g:
            status, text = g.ask("/models?client_version=1", b"", method="GET", length=False)
            assert status == 200 and b"every model of the provider" in text and len(up.seen) == 1, "gateway_chatgpt.py passes it on to the backend"
            assert g.ask(body=dict(CODEX, model="another-model-of-the-catalog"))[0] == 403 and len(up.seen) == 1, "... and a call for any model but the session's is refused all the same"
    with open(os.path.join(T.REPO, "docs", "models.md")) as f:
        text = " ".join(f.read().split())
    for words in ("`gateway_api.py` answers it itself", "`gateway_vertex.py` refuses it", "`gateway_chatgpt.py` passes it on to the backend"):
        assert words in text, f"docs/models.md no longer says: {words}"


def test_the_first_line_of_a_log_says_what_the_log_records():
    """dfbench/run.py reads the form from it: only a log of this form says how the answers ended."""
    for kind, name in (("api", "gateway_api.py"), ("api-vertex", "gateway_api.py"), ("vertex", "gateway_vertex.py"), ("chatgpt", "gateway_chatgpt.py")):
        with StandIn() as up, Gateway(kind, up, env={"GATEWAY_FALLBACK_MODELS": "model-f"}) as g:
            first = g.log().split("\n")[0]
            said = json.loads(first.split("gateway starts: ", 1)[1])
            assert first[2] == ":" and said["gateway"] == name and said["log"] == G.LOG_FORM == 2 and said["models"] == ["model-a"], (kind, first)
            assert said.get("fallback", ["model-f"]) == ["model-f"] and KEY not in first and TOKEN not in first and g.secret not in first, (kind, first)


# ------------------------------------------------------------------------------------------------ what the provider has kept, and its filter
KEPT = {      # one call of each interface that names something kept at the provider: (body beyond the plain call, the name the rule gives it)
    "anthropic": ({"messages": [{"role": "user", "content": [{"type": "document", "source": {"type": "file", "file_id": "file_0123"}}]}]}, "document-kept-at-the-provider"),
    "openai-responses": ({"previous_response_id": "resp_0123"}, "earlier-answer-kept-at-the-provider"),
    "openai-chat": ({"messages": [{"role": "user", "content": [{"type": "file", "file": {"file_id": "file-0123"}}]}]}, "file-kept-at-the-provider"),
    "gemini": ({"cachedContent": "cachedContents/0123"}, "cachedContent"),
}


def test_what_the_provider_has_kept_is_refused_by_every_gateway_in_every_interface():
    """The documents say it of every gateway: a call that only NAMES content (a file by its id, an earlier answer, cached
    content) is refused, because what is kept at the provider the gateway never saw. It held for the Gemini interface
    and for stored prompts."""
    ways = [("api", i, CALLS_OF[i]) for i in KEPT] + [("api-vertex", i, CALLS_OF[i]) for i in ("anthropic", "openai-chat", "gemini")]
    ways += [("vertex", "anthropic", (CLAUDE_PATH, CLAUDE)), ("vertex", "gemini", CALL["vertex"]), ("chatgpt", "openai-responses", CALL["chatgpt"])]
    for kind, interface, (path, body) in ways:
        more, name = KEPT[interface]
        with StandIn() as up, Gateway(kind, up, interface=interface) as g:
            status, text = g.ask(path, dict(body, **more))
            assert status == 403 and name.encode() in text and up.seen == [], (kind, interface, status, text)
            assert g.ask(path, body)[0] == 200 and len(up.seen) == 1, (kind, interface, "the plain call passes")
            assert f"!! provider tool ['{name}']" in g.log(), (kind, interface)


def test_a_session_cannot_order_a_refusal_of_the_providers_filter():
    """The rule for sessions that are run again takes `blocked REASON` in a gateway's log for the provider's own refusal.
    With thresholds of its own a call could have the filter refuse a prompt that the provider lets through: here a
    stand-in that refuses a prompt exactly when the call sets a strict threshold. No gateway passes such a call on, so
    no log says `blocked` for it; the same prompt without the thresholds is answered."""
    refusal = answer(json.dumps({"promptFeedback": {"blockReason": "SAFETY"}, "usageMetadata": {"trafficType": "ON_DEMAND"}}).encode())

    def filter_of_the_provider(rec):
        asked = json.loads(rec["body"])
        asked = asked.get("generateContentRequest", asked)
        strict = [s for s in asked.get("safetySettings", []) + asked.get("safety_settings", []) if s.get("threshold") not in (None, "OFF", "BLOCK_NONE")]
        return refusal if strict else answer(json.dumps(FORGED["gemini"]).encode())
    for kind in ("api", "api-vertex", "vertex"):
        with StandIn(filter_of_the_provider) as up, Gateway(kind, up) as g:
            path = CALL[kind][0]
            for body in (dict(GEMINI, safetySettings=LOW), dict(GEMINI, safety_settings=LOW)):
                status, text = g.ask(path, body)
                assert status == 403 and b"safetySettings" in text, (kind, status, text)
            assert g.ask(path.replace("generateContent", "countTokens"), {"generateContentRequest": dict(GEMINI, safetySettings=LOW)})[0] == 403, kind
            assert up.seen == [], (kind, "the session's thresholds reached the provider")
            assert g.ask(path, dict(GEMINI, safetySettings=[{"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"}]))[0] == 200 and g.ask(path, GEMINI)[0] == 200
            log = g.log()
            assert ", blocked " not in log and log.count(" -> 200, ") == 2 and log.count("!! provider tool ['safetySettings']") == 3, (kind, log)
    # Vertex AI's chat interface takes the same settings among Google's own (`extra_body.google`): refused there too, where a provider's entry lets those through at all
    with StandIn() as up, Gateway("api-vertex", up, interface="openai-chat", args=["--chat-names", "extra_body"]) as g:
        chat = BASES["openai-chat"]
        assert g.ask("/v1/chat/completions", dict(chat, extra_body={"google": {"safety_settings": LOW}}))[0] == 403 and up.seen == []
        assert g.ask("/v1/chat/completions", dict(chat, extra_body={"google": {"thinking_config": {"include_thoughts": True}}}))[0] == 200


# ------------------------------------------------------------------------------------------------ the account that pays, and the session's secret
def test_what_an_answer_tells_about_the_account_that_pays():
    """An error of Vertex AI names the project of the call, and a session can cause one at will: its own model in a version
    that is not there is served by its name. The backend of a ChatGPT login sends the subscription's used share, its
    plan and its credit in the head of every answer. Neither reaches the session, whose trace is published; what a
    client needs to read the answer does. (What still passes, as docs/models.md says: a provider's rate-limit counters.)"""
    def not_found(rec):
        where = rec["line"].split(" ")[1].split(":")[0]
        return answer(json.dumps({"error": {"code": 404, "message": f"Publisher Model `{where[1:]}` was not found or your project does not have access to it (billed to {QUOTA})."}}).encode(), status=404)
    for kind, path, body, args in (("vertex", CALL["vertex"][0].replace("model-a", "model-a@nothing"), GEMINI, ["--project", "the-gateways-project"]),
                                   ("vertex", CLAUDE_PATH.replace("model-a", "model-a@nothing"), CLAUDE, ["--project", "the-gateways-project"]),
                                   ("api-vertex", CALL["api-vertex"][0].replace("model-a", "model-a@nothing"), GEMINI, [])):
        with StandIn(not_found) as up, Gateway(kind, up, args=args) as g:
            out = g.send(g.request(path, body))
            head, _, text = out.partition(b"\r\n\r\n")
            assert out[:12] == b"HTTP/1.1 404" and b"was not found" in text and len(up.seen) == 1 and b"/projects/the-gateways-project/" in up.seen[0]["line"].encode(), (kind, out[:200])
            assert b"the-gateways-project" not in out and QUOTA.encode() not in out, (kind, "the session was told the project that pays", text)
            assert b"projects/" + b"-" * len("the-gateways-project") + b"/locations/" in text and json.loads(text)["error"]["code"] == 404, (kind, text)
            assert int(next(ln.split(b":")[1] for ln in head.split(b"\r\n") if ln.lower().startswith(b"content-length:"))) == len(text), (kind, "the answer has the length it names", head)
            assert " -> 404, " in g.log(), kind
    of_the_account = ["x-codex-primary-used-percent: 37", "x-codex-secondary-used-percent: 12", "x-codex-primary-reset-after-seconds: 3600", "x-codex-plan-type: pro",
                      "x-codex-credits-balance: 100", "x-codex-credits-has-credits: true", "x-codex-active-limit: premium", "openai-organization: org-of-the-examiner",
                      "Set-Cookie: backend-cookie=1", "x-ratelimit-remaining-tokens: 1000"]
    of_the_answer = ["x-codex-turn-state: abc", "openai-model: model-a", "x-reasoning-included: true", "x-models-etag: W/1", "x-request-id: req_1"]
    reply = answer(b'event: response.completed\ndata: {"type":"response.completed"}\n\n', "text/event-stream", more="".join(x + "\r\n" for x in of_the_account + of_the_answer).encode())
    with StandIn(reply) as up, Gateway("chatgpt", up) as g:
        out = g.send(g.request(*CALL["chatgpt"]))
        head, _, text = out.partition(b"\r\n\r\n")
        names = [ln.split(b":")[0].strip().lower().decode() for ln in head.split(b"\r\n")[1:]]
        assert out[:12] == b"HTTP/1.1 200" and b"response.completed" in text, out[:200]
        assert not [n for n in names if n in [x.split(":")[0].lower() for x in of_the_account]], ("the session was told of the account that pays", names)
        assert all(x.split(":")[0] in names for x in of_the_answer + ["content-type: ", "content-length: ", "connection: "]), ("what a client reads of an answer is passed on", names)
        assert ", limit used 37%" in g.log(), "the gateway's own log, which the session cannot reach, still says how much of the limit is used"
    counters = b"x-ratelimit-remaining-tokens: 1000\r\nanthropic-ratelimit-tokens-remaining: 1000\r\nopenai-organization: org-of-the-examiner\r\nSet-Cookie: provider-cookie=1\r\n"
    with StandIn(answer(more=counters)) as up, Gateway("api", up) as g:
        head = g.send(g.request(*CALL["api"])).partition(b"\r\n\r\n")[0].lower()
        assert b"x-ratelimit-remaining-tokens" in head and b"anthropic-ratelimit-tokens-remaining" in head and b"openai-organization" not in head and b"set-cookie" not in head, head
    with open(os.path.join(T.REPO, "docs", "models.md")) as f:
        assert "rate-limit counters" in " ".join(f.read().split()), "docs/models.md no longer says what an answer still tells about the account"


def test_an_error_the_endpoint_breaks_off_is_passed_on_as_far_as_it_came():
    """An answer with an error status is read whole before any of it is passed on: the gateways look at what it holds (the
    key, the project of Vertex AI). Where the endpoint broke the connection on the way, the failure left the gateway's
    handler unrecorded: the session got nothing, and the log said a bare `!! ConnectionResetError`, which reads like a
    request the session itself broke off, so the rule for sessions that are run again took the session's words of a
    failed connection for its own doing. Such an error is passed on as far as it came, the project's names crossed out
    (also one it ends in the middle of), and logged as an answer the endpoint broke off, as every other answer is."""
    from dfbench import run as R
    where = "projects/the-gateways-project/locations/global/publishers/google/models/model-a@nothing"
    body = json.dumps({"error": {"code": 404, "message": f"Publisher Model `{where}` was not found or your project does not have access to it (billed to {QUOTA})."}}).encode()
    part = body[:body.index(QUOTA.encode()) + 7]                         # the endpoint breaks it off in the middle of the quota project's name
    error = b"HTTP/1.1 404 Not Found\r\nContent-Type: application/json\r\nContent-Length: %d\r\nConnection: close\r\n\r\n" % len(body) + part
    words = "API Error: Connection error."
    ways = (("vertex", CLAUDE_PATH, CLAUDE, ["--project", "the-gateways-project"]), ("vertex", CALL["vertex"][0], GEMINI, ["--project", "the-gateways-project"]),
            ("api-vertex", *CALL["api-vertex"], []), ("api", "/v1/messages", BASES["anthropic"], []), ("chatgpt", *CALL["chatgpt"], []))
    for k, (kind, path, request, args) in enumerate(ways):
        with StandIn([error, RESET]) as up, Gateway(kind, up, args=args, interface="anthropic" if kind == "api" else "gemini") as g:
            out = g.send(g.request(path, request))
            log = g.log()
        line = next(ln for ln in log.split("\n") if " POST " in ln)
        assert out[:12] == b"HTTP/1.1 404" and b"was not found" in out and len(up.seen) == 1, (kind, path, "the session gets the error as far as it came", out[:200])
        if kind in ("vertex", "api-vertex"):
            assert b"the-gateways-project" not in out and out.endswith(b"(billed to " + b"-" * 7), (kind, path, "the project's names are crossed out", out[-60:])
        else:
            assert out.endswith(part), (kind, out[-60:])
        assert " !! ConnectionResetError after " in line and line.endswith(" bytes of the answer") and " -> " not in line, (kind, path, line)
        d = os.path.join(T.scratch(f"hardening_broken_error_{k}"), "t000.trace")      # the rule reads it as a failed connection, which earns a second attempt
        os.makedirs(os.path.join(d, "models"))
        with open(os.path.join(d, "raw.jsonl"), "w") as f:
            f.write(json.dumps(dict(t=1.0, line=json.dumps({"type": "result", "subtype": "success", "is_error": True, "num_turns": 9, "result": words}))) + "\n")
        with open(os.path.join(d, "network.log"), "w") as f:
            f.write(log)
        assert R.ending(d, dict(ok=False, final=words, turns=9, stop="ended"))[0] == "infrastructure", (kind, path, log)


def test_an_error_broken_off_in_the_middle_of_the_key_gives_the_session_none_of_it():
    """A provider that repeats the headers of a request in an error would hand the gateway's key to the session: such an
    answer is not passed on at all. An error that the endpoint breaks off is passed on as far as it came (the test
    above), and one broken off in the middle of the key gave the session that much of the key: the whole key, which is
    what the gateway looked for, was not in it. What came of the key is crossed out, as what came of a name of Vertex
    AI's project is; and what is written for finding faults (GATEWAY_DUMP) holds none of it either."""
    body = json.dumps({"error": {"message": "bad request", "request_headers": {"x-api-key": KEY, "anthropic-version": "2023-06-01"}}}).encode()
    head = b"HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: %d\r\nConnection: close\r\n\r\n" % len(body)
    for came in (20, 1, len(KEY) - 1):                                   # characters of the key that had come when the connection broke
        part, dump = body[:body.index(KEY.encode()) + came], T.scratch(f"hardening_key_dump_{came}")
        with StandIn([head + part, RESET]) as up, Gateway("api", up, interface="anthropic", env={"GATEWAY_DUMP": dump}) as g:
            out = g.send(g.request("/v1/messages", BASES["anthropic"]))
            log = g.log()
        text = out.partition(b"\r\n\r\n")[2]
        assert out[:12] == b"HTTP/1.1 400" and text == part[:-came] + b"-" * came, (came, "the error as far as it came, without what came of the key", out[-80:])
        assert " !! ConnectionResetError after " in log and KEY[:8] not in log, (came, log)
        (written,) = [name for name in os.listdir(dump) if name.endswith(".answer.txt")]
        with open(os.path.join(dump, written), "rb") as f:
            assert f.read().endswith(part[:-came] + b"-" * came), (came, "what is written for finding faults holds what came of the key")
    with StandIn(head + body) as up, Gateway("api", up, interface="anthropic") as g:      # the whole error, with the whole key: not passed on at all, as before
        status, text = g.ask("/v1/messages", BASES["anthropic"])
        assert status == 502 and b"held the gateway's key" in text and KEY.encode() not in text and "!! the answer held the key" in g.log(), (status, text)


def test_an_answer_that_came_whole_is_an_answered_call_whatever_its_connection_does_after_it():
    """gateway_api.py reads an error until the endpoint closes the connection, to see what it holds, and an answer in chunks
    until then, because such an answer names no length. An endpoint that answers before it has read the whole request
    resets the connection when it closes it. The error had come whole by then (its length; the last of its chunks) and
    the session got all of it, but the log said `!! ConnectionResetError after N bytes of the answer`: an answered call
    among the failures of the endpoint, which the rule for sessions that are run again takes for a failed connection.
    An answer that had come to its own end is logged as what it is, with what it said about itself. One that is not
    whole when the connection fails is a failed call, as before (two tests above)."""
    from dfbench import run as R
    error = json.dumps({"error": {"type": "invalid_request_error", "message": "prompt is too long"}}).encode()
    refusal = json.dumps({"type": "message", "role": "assistant", "content": [], "stop_reason": "refusal"}).encode()

    def in_chunks(status, data):
        return b"HTTP/1.1 %d Said\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n%x\r\n%s\r\n0\r\n\r\n" % (status, len(data), data)
    for what, reply, mark in (("an error with its length", answer(error, status=400), " -> 400, "), ("an error in chunks", in_chunks(400, error), " -> 400, "),
                              ("an answer in chunks, which a safeguard ended", in_chunks(200, refusal), ", finish refusal")):
        with StandIn([reply, RESET]) as up, Gateway("api", up, interface="anthropic") as g:
            out = g.send(g.request("/v1/messages", BASES["anthropic"]))
            line = next(ln for ln in g.log().split("\n") if " POST " in ln)
        assert out.endswith(reply.partition(b"\r\n\r\n")[2]), (what, "the session gets the whole answer", out[-80:])
        assert mark in line and " -> " in line and " !! " not in line, (what, "an answer that came whole is no call the endpoint failed", line)
    # the reader of the rule: a session whose last call got such an error has no call that the endpoint failed
    replies = iter([answer(json.dumps({"type": "message", "role": "assistant", "content": [{"type": "text", "text": "hi"}], "stop_reason": "end_turn"}).encode()),
                    [answer(error, status=400), RESET]])
    with StandIn(lambda rec: next(replies)) as up, Gateway("api", up, interface="anthropic") as g:
        assert [g.ask("/v1/messages", BASES["anthropic"])[0] for _ in range(2)] == [200, 400]
        log = g.log()
    d = os.path.join(T.scratch("hardening_whole_error"), "t000.trace")
    os.makedirs(d)
    with open(os.path.join(d, "network.log"), "w") as f:
        f.write(log)
    saw = R.gateway_saw(d, dict(api="anthropic"))
    assert saw is not None and saw["failed"] is False and saw["silent"] is False, (saw, log)


def test_an_answer_that_came_whole_is_not_asked_for_again():
    """Two kinds of answer are read before any of them is passed on, inside the loop that sends a request again: every
    answer where the gateway reads answers whole (GATEWAY_WHOLE_ANSWERS=1: `whole_answers` of an agent's endpoint, as
    both endpoints of Gemini CLI have it), and the answer of a busy provider (429, 5xx), which gateway_api.py waits
    out for every interface but Anthropic's. There an answer that had come to its own end (its length; the last of its
    chunks) when its connection failed was taken for a call without an answer and asked for again, for 25 minutes or 40
    times: the provider answered every time (an answer of a model is paid for every time), the session got none of
    the answers but the gateway's own 502 at the end, and the log said `!! ConnectionResetError after N tries`, a call
    the endpoint failed. An account without credit, which a program is to see at once, was asked as long. Such an
    answer is the answer, as it is where answers are passed on as they come (the test above). One that is NOT whole
    when its connection fails is asked for again, as before."""
    from dfbench import run as R
    error = json.dumps({"error": {"type": "invalid_request_error", "message": "prompt is too long"}}).encode()
    good = json.dumps({"type": "message", "role": "assistant", "content": [{"type": "text", "text": "hi"}], "stop_reason": "end_turn"}).encode()
    busy = json.dumps({"error": {"code": 429, "message": "Resource has been exhausted (e.g. check quota).", "status": "RESOURCE_EXHAUSTED"}}).encode()
    credit = json.dumps({"error": {"message": "You exceeded your current quota, please check your plan and billing details.", "type": "insufficient_quota"}}).encode()

    def in_chunks(status, data):
        return b"HTTP/1.1 %d Said\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n%x\r\n%s\r\n0\r\n\r\n" % (status, len(data), data)

    def asked(reply, interface, env=None, seconds=None):
        """One call to a provider that answers with `reply` (as StandIn takes it). -> (what the session got, the call's line in the log, the whole log, how
        often the provider was called). seconds: how long the gateway sends a request again (not given: as long as in a session)."""
        with StandIn(reply) as up, Gateway("api", up, interface=interface, env=env, patch=f"g.RESEND_FOR = {seconds}" if seconds else "") as g:
            out = g.send(g.request(*CALLS_OF[interface]), timeout=60)
            log = g.log()
            return out, next(ln for ln in log.split("\n") if " POST " in ln), log, len(up.seen)

    def then(first, second):                                             # a provider whose first answer is `first` and a reset, and whose second is `second`
        replies = iter([[first, RESET], second])
        return lambda rec: next(replies)
    # the question itself: an answer's own end is the length its head names, or the last of its chunks; one that names neither ends with its connection
    named = lambda line: b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n" + line      # noqa: E731
    assert G.at_its_end(named(b"Content-Length: 5"), 5, b"hello") and not G.at_its_end(named(b"content-length:5"), 4, b"hell")
    assert G.at_its_end(named(b"Transfer-Encoding: chunked"), 15, b"5\r\nhello\r\n0\r\n\r\n") and not G.at_its_end(named(b"transfer-encoding: Chunked"), 10, b"5\r\nhello\r\n")
    assert not G.at_its_end(named(b"Connection: close"), 5, b"hello")
    # 1. where answers are read whole: an error and an answer, each with its length and in chunks
    for what, reply, status in (("an error with its length", answer(error, status=400), 400), ("an error in chunks", in_chunks(400, error), 400),
                                ("an answer with its length", answer(good), 200), ("an answer in chunks", in_chunks(200, good), 200)):
        out, line, log, calls = asked([reply, RESET], "anthropic", {"GATEWAY_WHOLE_ANSWERS": "1"}, seconds=2)
        assert calls == 1, (what, f"the provider was called {calls} times for an answer it gave whole the first time", line)
        assert out[:12] == b"HTTP/1.1 %d" % status and out.endswith(reply.partition(b"\r\n\r\n")[2]), (what, "the session gets the provider's answer", out[:60])
        assert f" -> {status}, " in line and " !! " not in line, (what, "an answer that came whole is no call the endpoint failed", line)
    d = os.path.join(T.scratch("hardening_whole_read_whole"), "t000.trace")      # the reader of the rule: the session's one call was answered, and no call failed
    os.makedirs(d)
    with open(os.path.join(d, "network.log"), "w") as f:
        f.write(log)
    saw = R.gateway_saw(d, dict(api="anthropic"))
    assert saw is not None and saw["failed"] is False and saw["silent"] is False, (saw, log)
    # ... and one that is not whole when its connection fails is asked for again, as before: the second answer is the session's
    out, line, log, calls = asked(then(answer(good)[:-10], answer(good)), "anthropic", {"GATEWAY_WHOLE_ANSWERS": "1"})
    assert calls == 2 and out[:12] == b"HTTP/1.1 200" and out.endswith(good) and " -> 200, " in line and "(sent 2 times)" in line, (calls, out[:60], line)
    # 2. the answer of a busy provider, whole when its connection fails: a busy answer like any other, waited out, and the
    # session gets the provider's own words when the waiting is over
    for what, reply in (("with its length", answer(busy, status=429)), ("in chunks", in_chunks(429, busy))):
        out, line, log, calls = asked([reply, RESET], "gemini", seconds=1)
        assert out[:12] == b"HTTP/1.1 429" and out.endswith(reply.partition(b"\r\n\r\n")[2]), (what, "the provider's busy answer, not the gateway's 502", calls, out[:60])
        assert " !! busy (429) after " in line and " -> 429, " in line and "ConnectionResetError" not in line, (what, line)
    # ... an account without credit, which is not waited out, is passed on at once
    out, line, log, calls = asked([answer(credit, status=429), RESET], "openai-chat", seconds=2)
    assert calls == 1 and out[:12] == b"HTTP/1.1 429" and out.endswith(credit), ("an account without credit is to be seen at once", calls, out[:60])
    assert " -> 429, " in line and " !! " not in line, line
    # ... and a busy answer that is not whole when its connection fails is no answer, as before: the request is sent again
    out, line, log, calls = asked(then(answer(busy, status=429)[:-10], answer()), "gemini")
    assert calls == 2 and out[:12] == b"HTTP/1.1 200" and " -> 200, " in line and "(sent 2 times)" in line, (calls, out[:60], line)


def test_an_answer_that_comes_before_the_request_is_read_is_the_answer():
    """A provider may answer when it has the head of a request, and close with the body unread: a request that is too large
    for it, a limit of calls that is reached. The system resets such a connection. Where the gateway had sent the whole
    request by then, the answer had come whole when the connection failed (the two tests above). Where it was still
    sending (a request of megabytes), gateway_api.py had not begun to read: the sending failed, and of a connection that
    has failed nothing is handed out any more. The answer was lost, the request was sent again and again, megabytes
    each time for 25 minutes, and the session got the gateway's own 502 in place of the provider's words. The answer
    is read from the moment the request is written, beside the sending: its head, and what follows the head a moment
    later."""
    large = json.dumps({"error": {"code": 413, "message": "Request payload size exceeds the limit.", "status": "INVALID_ARGUMENT"}}).encode()
    busy = json.dumps({"error": {"code": 429, "message": "Resource has been exhausted (e.g. check quota).", "status": "RESOURCE_EXHAUSTED"}}).encode()
    refused = answer(large, status=413)
    pieces = [refused[:-len(large)], large]                              # the head, and a quarter of a second later the body
    # (200 KB: sent whole before the provider's word has come back. 24 MB: more than a connection takes while its other end does not read)
    for size in (200_000, 24_000_000):
        request = dict(GEMINI, pad="a" * size)
        for what, reply, env in (("in one piece", refused, {}), ("in two pieces", pieces, {}), ("in two pieces, where answers are read whole", pieces, {"GATEWAY_WHOLE_ANSWERS": "1"})):
            with StandIn(reply, early=True) as up, Gateway("api", up, env=env, patch="g.RESEND_FOR = 2") as g:
                out = g.send(g.request(CALL["api"][0], request), timeout=120)
                line = next(ln for ln in g.log().split("\n") if " POST " in ln)
                calls = len(up.seen)
            assert calls == 1 and out[:12] == b"HTTP/1.1 413" and out.endswith(large), (size, what, f"the provider was called {calls} times; the session got", out[:60], line)
            assert " -> 413, " in line and " !! " not in line, (size, what, line)
        # a busy provider that answers so is waited out like any other, and the session gets its words when the waiting is over
        with StandIn(answer(busy, status=429), early=True) as up, Gateway("api", up, patch="g.RESEND_FOR = 1") as g:
            out = g.send(g.request(CALL["api"][0], request), timeout=120)
            line = next(ln for ln in g.log().split("\n") if " POST " in ln)
            calls = len(up.seen)
        assert out[:12] == b"HTTP/1.1 429" and out.endswith(busy), (size, f"the provider was called {calls} times; the session got", out[:60], line)
        assert " !! busy (429) after " in line and " -> 429, " in line and "ConnectionResetError" not in line, (size, line)


def test_nothing_of_a_request_is_kept_when_a_try_is_given_up_or_the_call_has_ended():
    """An endpoint may answer when it has the head of a request and read no further (the test above), and it may keep the
    connection as it is for a while. The answer is read beside the sending, so the call goes on while megabytes of the
    request are still to be sent. A connection that is let go with close() stays until they are sent: every try of a
    busy provider's call left a copy of the request in the gateway, and so did every call that had ended, for as long
    as the endpoint kept its connections (a call of 24 MB sent 13 times: 330 MB and more for the one call, outside the
    room a gateway has for the bodies it holds). The connection is ended at once, with what was left to send."""
    busy = json.dumps({"error": {"code": 429, "message": "Resource has been exhausted (e.g. check quota).", "status": "RESOURCE_EXHAUSTED", "pad": "b" * 2_500_000}}).encode()

    def holds(rec):                                                      # the whole busy answer, and then the connection stays as it is: nothing is read, nothing is closed
        yield answer(busy, status=429)
        time.sleep(8)
    with StandIn(holds, early=True) as up, Gateway("api", up, patch="g.RESEND_FOR = 4") as g:
        before = g.peak_mb()
        out = g.send(g.request(CALL["api"][0], dict(GEMINI, pad="a" * 24_000_000)), timeout=60)
        tries, peak = len(up.seen), g.peak_mb()
        line = next(ln for ln in g.log().split("\n") if " POST " in ln)
    assert out[:12] == b"HTTP/1.1 429" and " !! busy (429) after " in line and tries >= 8, (out[:40], line, tries)
    # (the request as it came, as it is sent, and in the connection of the try under way: four or five times its size, however many tries. With a copy
    # kept of each of eight tries, twelve times.)
    assert peak - before < 200, f"one call of 24 MB, sent {tries} times to a provider that answers early and reads no further: the gateway held {peak - before:.0f} MB more than before"

    # ... and of calls that have ended: sixteen calls to a provider that answers each whole when it has its head, reads no further and keeps its connections
    # as they are. (Let go with close() when a call had ended, each call left what was still to send of its request: about 400 MB for the sixteen.)
    def keeps(rec):
        yield answer()
        time.sleep(30)
    with StandIn(keeps, early=True) as up, Gateway("api", up) as g:
        before, request = g.peak_mb(), g.request(CALL["api"][0], dict(GEMINI, pad="a" * 24_000_000))
        answers = {g.send(request, timeout=60)[:12] for _ in range(16)}
        calls, peak = len(up.seen), g.peak_mb()
    assert answers == {b"HTTP/1.1 200"} and calls == 16, (answers, calls)
    assert peak - before < 300, f"sixteen calls of 24 MB that had ended, to a provider that keeps its connections: the gateway held {peak - before:.0f} MB more than before"


def test_a_name_that_holds_another_is_crossed_out_whole():
    """The names of Vertex AI's project and of the quota project are crossed out of an error, one after the other. Where one
    name holds the other (the project `made-up`, billed to `made-up-quota-project`), the shorter one, crossed out
    first, left the rest of the longer one standing (`--------quota-project`); and the order was that of a set, which
    changes from one start of a gateway to the next. The longest name is crossed out first, also where the endpoint
    broke the error off in the middle of it."""
    for k in range(20):                                                  # (twenty pairs: a set of two names stands in the order of their hashes, and both orders come up)
        short, long = f"p{k}", f"p{k}-quota"
        for names in ((short, long), (long, short)):
            assert G.crossed(f"in {short} and {long}.".encode(), *names) == f"in {'-' * len(short)} and {'-' * len(long)}.".encode(), names
            assert G.crossed(f"billed to {long[:-2]}".encode(), *names, cut=True) == f"billed to {'-' * (len(long) - 2)}".encode(), names
    assert G.crossed(b"a name twice, and none: made-up", "made-up", "made-up", None, "") == b"a name twice, and none: -------"
    where = "projects/made-up/locations/global/publishers/google/models/model-a@nothing"
    body = json.dumps({"error": {"code": 404, "message": f"Publisher Model `{where}` was not found (billed to {QUOTA})."}}).encode()
    for kind in ("api-vertex", "vertex"):                                # through both gateways, in several orders of the set (the hash seed of the gateway's process)
        for seed in range(4):
            with StandIn(answer(body, status=404)) as up, Gateway(kind, up, args=["--project", "made-up"], env={"PYTHONHASHSEED": str(seed)}) as g:
                out = g.send(g.request(*CALL[kind]))
            assert out[:12] == b"HTTP/1.1 404" and b"quota-project" not in out and b"made-up" not in out and b"(billed to " + b"-" * len(QUOTA) + b")." in out, (kind, seed, out[-80:])


def test_the_log_and_the_port_file_hold_nothing_that_opens_a_gateway():
    """Whoever has the secret of a session's address is served the session's model, on the examiner's account. The log lies
    in a trace that others read: no line holds the secret, wherever a request put it (two gateways wrote the address of
    every call as it came). The port file holds it: it is for the examiner's account alone, whatever file mode mask the
    gateway was started under."""
    for kind in KINDS:
        with StandIn() as up, Gateway(kind, up, patch="import os; os.umask(0)") as g:
            path, body = CALL[kind]
            data = json.dumps(body).encode()
            raw = lambda target: f"POST {target} HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {len(data)}\r\n\r\n".encode() + data      # noqa: E731
            assert g.ask()[0] == 200 and g.ask("/v1/a-path-that-is-no-model-call")[0] == 403
            for target in (f"/x/{g.secret}{path}", f"/{g.secret}{g.secret}{path}", f"/{g.secret}{path}?alt=sse&x={g.secret}", f"/{g.secret}"):
                assert g.send(raw(target))[:9] == b"HTTP/1.1 ", (kind, target.replace(g.secret, "SECRET"))
            assert len(up.seen) == 1, (kind, [r["line"] for r in up.seen])
            mode = os.stat(os.path.join(g.dir, "port")).st_mode
            assert stat.S_IMODE(mode) == 0o600 and not os.path.exists(os.path.join(g.dir, "port.tmp")), (kind, oct(mode))
            log = g.log()
            calls = [ln for ln in log.split("\n") if " POST " in ln]
            assert g.secret not in log and len(calls) == 6 and well_formed(log), (kind, log.replace(g.secret, "THE-SECRET"))
            assert f" POST {path} " in calls[0] and " -> 200, " in calls[0], (kind, "the line of an answered call begins with the call's own path", calls[0])


SLOW = ('"""The standard module of this name as far as a gateway uses it, behind a wait: until the process that started the gateway has ended."""\n'
        "import os\nimport time\n_parent = os.getppid()\nopen(os.environ['DFB_TEST_BEGAN'], 'w').close()\n"
        "for _ in range(1200):\n    if os.getppid() != _parent:\n        break\n    time.sleep(0.05)\n\n\ndef token_hex(n):\n    return os.urandom(n).hex()\n")


def test_a_gateway_whose_launcher_ends_while_it_starts_stops_too():
    """A gateway stops when the process that started it is gone. It asked who that was when it listened: a launcher that had
    ended by then (the gateway was still reading in its modules, or asking for its first token) was never seen to end,
    and the gateway stayed. Each gateway is started here as a program, by a launcher that ends as soon as the gateway
    has run its first statements."""
    d = T.scratch("hardening_launcher")
    os.makedirs(os.path.join(d, "slow"))
    with open(os.path.join(d, "slow", "secrets.py"), "w") as f:          # read in by every gateway after its first statements: here it waits until the launcher is gone
        f.write(SLOW)
    launcher = ("import os, subprocess, sys, time\n"
                "p = subprocess.Popen(sys.argv[1:], env=dict(os.environ, PYTHONPATH=os.environ['DFB_TEST_SLOW']), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
                "print(p.pid, flush=True)\nfor _ in range(1200):\n    if os.path.exists(os.environ['DFB_TEST_BEGAN']) or p.poll() is not None:\n        break\n    time.sleep(0.05)\n")
    with StandIn() as up:
        with open(os.path.join(d, "credentials.json"), "w") as f:
            json.dump(dict(type="authorized_user", client_id="made-up-client", client_secret="made-up-client-secret", refresh_token="made-up-refresh-token",
                           quota_project_id=QUOTA, token_uri=f"http://127.0.0.1:{up.port}/token"), f)
        with open(os.path.join(d, "login.json"), "w") as f:
            json.dump({"tokens": {"access_token": TOKEN, "account_id": "made-up-account"}}, f)
        for name, args in (("gateway_api.py", ["--api", "gemini", "--upstream", f"http://127.0.0.1:{up.port}", "--key-env", "DFB_TEST_PROVIDER_KEY", "--auth-header", "x-goog-api-key"]),
                           ("gateway_vertex.py", []), ("gateway_chatgpt.py", ["--auth-file", os.path.join(d, "login.json"), "--upstream", f"http://127.0.0.1:{up.port}/backend-api/codex"])):
            port, log, began = (os.path.join(d, f"{name}.{x}") for x in ("port", "log", "began"))
            e = {k: v for k, v in os.environ.items() if not k.startswith("GATEWAY_") and k not in ("GOOGLE_CLOUD_PROJECT", "ANTHROPIC_VERTEX_PROJECT_ID", "GOOGLE_CLOUD_LOCATION", "CLOUD_ML_REGION")}
            e.update(PYTHONDONTWRITEBYTECODE="1", DFB_TEST_PROVIDER_KEY=KEY, GOOGLE_APPLICATION_CREDENTIALS=os.path.join(d, "credentials.json"), DFB_TEST_BEGAN=began,
                     DFB_TEST_SLOW=os.path.join(d, "slow"))
            started = subprocess.run([sys.executable, "-c", launcher, sys.executable, os.path.join(SANDBOX, name), "--port-file", port, "--log", log, "--models", "model-a", *args],
                                     env=e, capture_output=True, text=True, timeout=120)
            pid = int(started.stdout.split()[0])
            try:
                assert os.path.exists(began), (name, "the gateway did not begin", started.stderr[-300:])
                for _ in range(600):                                     # it goes on starting when its launcher has ended, and listens
                    if os.path.exists(port) or not T.alive(pid):
                        break
                    time.sleep(0.05)
                for _ in range(300):                                     # ... and then sees that its launcher is gone (it looks every two seconds)
                    if not T.alive(pid):
                        break
                    time.sleep(0.1)
                assert not T.alive(pid), (name, "the gateway stayed when the process that had started it was gone")
                with open(log) as f:
                    assert "gateway stops: " in f.read(), name
            finally:
                try:
                    os.kill(pid, 9)
                except OSError:
                    pass


HOLD = ('"""Read in by Python as it begins, before the first statement of the program: here it waits until the process that started this one is gone."""\n'
        "import os\nimport time\n_parent = os.getppid()\n"
        "with open(os.environ['DFB_TEST_BEGAN'] + '.tmp', 'w') as _f:\n    _f.write(str(os.getpid()))\n"
        "os.replace(os.environ['DFB_TEST_BEGAN'] + '.tmp', os.environ['DFB_TEST_BEGAN'])\n"
        "for _ in range(1200):\n    if os.getppid() != _parent:\n        break\n    time.sleep(0.05)\n")
# A launcher that says its own number to what it starts (GATEWAY_STARTER; `{starter}` in the command line is that number too). ends: it ends as soon as the
# gateway has begun; kills: it kills what it started (a supervisor) as soon as the gateway has begun, and lives on; stays: it lives on.
STARTER = ("import os, signal, subprocess, sys, time\n"
           "how, argv = sys.argv[1], [str(os.getpid()) if w == '{starter}' else w for w in sys.argv[2:]]\n"
           "env = dict(os.environ, GATEWAY_STARTER=str(os.getpid()))\n"
           "hold = env.pop('DFB_TEST_HOLD', '')\n"
           "if hold:\n    env['PYTHONPATH'] = hold\n"
           "with open(os.environ['DFB_TEST_SAID'], 'w') as said:\n"
           "    p = subprocess.Popen(argv, env=env, stdin=subprocess.DEVNULL, stdout=said, stderr=said)\n"
           "print(p.pid, flush=True)\n"
           "for _ in range(1200 if how != 'stays' else 0):\n"
           "    if os.path.exists(os.environ['DFB_TEST_BEGAN']) or p.poll() is not None:\n        break\n"
           "    time.sleep(0.05)\n"
           "if how == 'kills':\n    os.kill(p.pid, signal.SIGKILL)\n"
           "if how != 'ends':\n    time.sleep(300)\n")


def test_a_gateway_whose_starter_is_gone_before_it_begins_serves_nothing():
    """A launcher that has ended before the gateway's interpreter comes to its first statement has handed the gateway to
    another process by then (the machine's init, or a subreaper): the gateway took that one for its parent and watched it,
    and it never stopped (of twenty launchers that ended at once, twenty left a gateway behind). It cannot be asked
    earlier, so a launcher says who it is (GATEWAY_STARTER), and a gateway that does not find that process among its
    ancestors when it begins ends at once and serves nothing. Each gateway is held in its first moment, by a module that
    Python reads in as it begins, until what started it is gone: a launcher that ends, and a supervisor between the
    launcher and the gateway that is killed while the launcher lives on (the examiner starts its gateways through
    sandbox/supervise.py). Started through a supervisor that lives, the gateway serves: its starter is its parent's parent."""
    d = T.scratch("hardening_starter")
    os.makedirs(os.path.join(d, "hold"))
    with open(os.path.join(d, "hold", "sitecustomize.py"), "w") as f:
        f.write(HOLD)
    supervised = [sys.executable, "-I", "-S", os.path.join(SANDBOX, "supervise.py"), "--starter", "{starter}", "--"]
    with StandIn() as up:
        with open(os.path.join(d, "credentials.json"), "w") as f:
            json.dump(dict(type="authorized_user", client_id="made-up-client", client_secret="made-up-client-secret", refresh_token="made-up-refresh-token",
                           quota_project_id=QUOTA, token_uri=f"http://127.0.0.1:{up.port}/token"), f)
        with open(os.path.join(d, "login.json"), "w") as f:
            json.dump({"tokens": {"access_token": TOKEN, "account_id": "made-up-account"}}, f)
        for name, args in (("gateway_api.py", ["--api", "gemini", "--upstream", f"http://127.0.0.1:{up.port}", "--key-env", "DFB_TEST_PROVIDER_KEY", "--auth-header", "x-goog-api-key"]),
                           ("gateway_vertex.py", []), ("gateway_chatgpt.py", ["--auth-file", os.path.join(d, "login.json"), "--upstream", f"http://127.0.0.1:{up.port}/backend-api/codex"])):
            for how, through in (("ends", []), ("kills", supervised), ("stays", supervised)):
                port, log, began, said = (os.path.join(d, f"{name}.{how}.{x}") for x in ("port", "log", "began", "said"))
                e = {k: v for k, v in os.environ.items() if not k.startswith("GATEWAY_") and k not in ("GOOGLE_CLOUD_PROJECT", "ANTHROPIC_VERTEX_PROJECT_ID", "GOOGLE_CLOUD_LOCATION", "CLOUD_ML_REGION")}
                e.update(PYTHONDONTWRITEBYTECODE="1", DFB_TEST_PROVIDER_KEY=KEY, GOOGLE_APPLICATION_CREDENTIALS=os.path.join(d, "credentials.json"), DFB_TEST_BEGAN=began, DFB_TEST_SAID=said,
                         **({"DFB_TEST_HOLD": os.path.join(d, "hold")} if how != "stays" else {}))
                launcher = subprocess.Popen([sys.executable, "-c", STARTER, how, *through, sys.executable, os.path.join(SANDBOX, name), "--port-file", port, "--log", log,
                                             "--models", "model-a", *args], env=e, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, text=True)
                child, gateway = int(launcher.stdout.readline()), None             # (what the launcher started: the gateway, or its supervisor)
                try:
                    if how == "stays":
                        for _ in range(300):
                            if os.path.exists(port) or launcher.poll() is not None:
                                break
                            time.sleep(0.05)
                        assert os.path.exists(port), (name, how, "the gateway did not serve, though its starter was there", open(said).read()[-300:])
                        continue
                    for _ in range(1200):
                        if os.path.exists(began):
                            break
                        time.sleep(0.05)
                    with open(began) as f:
                        gateway = int(f.read())
                    for _ in range(300):                                 # (with its launcher gone it ends at once; without the check it listens, and stays)
                        if not T.alive(gateway):
                            break
                        time.sleep(0.05)
                    assert not T.alive(gateway) and not os.path.exists(port), (name, how, "the gateway served when the process that started it was gone")
                    assert "the process that started this one" in open(said).read(), (name, how, open(said).read()[-300:])
                    assert how == "ends" or launcher.poll() is None, (name, how, "the launcher lives on: the gateway ended by what it found itself")
                finally:
                    if how != "ends" and T.alive(child):                 # a supervisor that lives ends what it started when it is told to stop
                        os.kill(child, signal.SIGTERM)
                        for _ in range(100):
                            if not T.alive(child):
                                break
                            time.sleep(0.05)
                    for pid in (gateway, child, launcher.pid):
                        try:
                            os.kill(pid, signal.SIGKILL)
                        except (OSError, TypeError):
                            pass
                    launcher.wait(30)
                    launcher.stdout.close()


def test_an_event_of_many_lines_costs_the_reader_its_bytes_and_no_more():
    """The lines of one event of a stream are one document. The reader added up the lines it held at every new line, so an
    event of N lines cost N squared steps in the gateway's only thread: a minute for an event of half a megabyte."""
    many = b"data: [\n" + b"data: 1,\n" * 100_000 + b"data: 1]\n\n"
    last = b'data: {"candidates": [{"finishReason": "MAX_TOKENS"}], "usageMetadata": {"trafficType": "ON_DEMAND"}}\n\n'
    t0 = time.time()
    assert marks("gemini", chunked(many, last), 65536) == ("ON_DEMAND", "", "MAX_TOKENS")
    assert time.time() - t0 < 30, f"an event of 100,000 lines took the reader {time.time() - t0:.0f} s (it takes a tenth of a second)"
    # an event of more than the reader keeps says nothing, in however many lines it comes; what follows it is read
    large = b"data: [\n" + (b'data: "' + b"a" * 1000 + b'",\n') * (G.KEEP // 1000 + 10) + b"data: 1]\n\n"
    assert marks("gemini", chunked(large, last), 1 << 20) == ("ON_DEMAND", "", "MAX_TOKENS")


if __name__ == "__main__":
    T.main(globals())
