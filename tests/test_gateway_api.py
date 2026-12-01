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
"""The gateway for the public model interfaces (dfbench/sandbox/gateway_api.py) against a stand-in for the provider.

    python tests/test_gateway_api.py [WORD ...]          or: python -m pytest tests/test_gateway_api.py

No network, no credentials and no sandbox are needed. A server on this machine plays the provider (and Vertex AI, with a
made-up token) and answers as a real one can: at once, in pieces, busy at first, with a connection closed without a word,
with an answer broken off, with an error that repeats the request's headers. Checked for each of the four interfaces:
the session's call arrives with the gateway's key and without anything the session sent as a credential; answers reach
the session unchanged, streamed ones as a stream; another model, every kind of tool the provider would run and every
other path are refused before anything leaves the machine; the key is in nothing the session or the log receives; the
log says what happened in the form dfbench/session.py and the reports read, and a session cannot write into it; and for
Vertex AI each interface is put into Vertex AI's own paths and bodies. Two tests at the end hold the descriptions of
Claude Code and Gemini CLI to what their endpoints for these interfaces must be. (What a session could send by hand, in
every way of writing a request, is in test_gateway_hardening.py, for the three gateways alike.)
"""
import contextlib
import gzip
import http.client
import http.server
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.parse

import support as T
from dfbench import agents, providers, session
from dfbench.sandbox import gateway_api as G

SANDBOX = os.path.join(T.REPO, "dfbench", "sandbox")
KEY = "TEST-KEY-0123456789abcdef"
TOKEN = "TEST-TOKEN-of-the-made-up-credentials"
PIECES = [b'event: one\ndata: {"n": 1}\n\n', b'event: two\ndata: {"text": "\\u00e9 and \xc3\xa9"}\n\n', b"event: three\ndata: [DONE]\n\n"]
# One allowed call of each interface: (path, body, the header the provider's key goes into, what stands before the key there).
CALLS = {"anthropic": ("/v1/messages", {"model": "model-a", "max_tokens": 8, "messages": [{"role": "user", "content": "hi"}]}, "x-api-key", ""),
         "openai-responses": ("/v1/responses", {"model": "model-a", "input": "hi"}, "Authorization", "Bearer "),
         "openai-chat": ("/v1/chat/completions", {"model": "model-a", "messages": [{"role": "user", "content": "hi"}]}, "Authorization", "Bearer "),
         "gemini": ("/v1beta/models/model-a:generateContent", {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]}, "x-goog-api-key", "")}
_n = [0]


# ------------------------------------------------------------------------------------------------ the stand-in for a provider
class Provider(http.server.BaseHTTPRequestHandler):
    """Answers by the `case` a request's body names (none: a small JSON answer) and keeps what it was sent."""
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def answer(self, status, body, kind="application/json", more=()):
        self.send_response(status)
        for k, v in (("Content-Type", kind), ("Content-Length", str(len(body))), *more):
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.server.seen.append(dict(method="GET", path=self.path, headers={k.lower(): v for k, v in self.headers.items()}, body=b"", case=None, n=1))
        self.answer(200, b'{"data": ["every model of the provider"]}')

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        try:
            case = json.loads(body).get("case")
        except (ValueError, AttributeError):
            case = None
        count = self.server.count
        n = count[case] = count.get(case, 0) + 1
        self.server.seen.append(dict(method="POST", path=self.path, headers={k.lower(): v for k, v in self.headers.items()}, body=body, case=case, n=n))
        # (one answer for the four interfaces: each has the place where its interface says why an answer ended)
        good = b'{"answer": "a good one", "candidates": [{"finishReason": "STOP"}], "stop_reason": "end_turn", "choices": [{"finish_reason": "stop"}]}'
        if case == "stream":                             # a streamed answer, in pieces half a second apart
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            try:
                for k, piece in enumerate(PIECES):
                    if k:
                        time.sleep(0.5)
                    self.wfile.write(f"{len(piece):x}\r\n".encode() + piece + b"\r\n")
                    self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
            except OSError:                              # the gateway has gone: the session closed the stream
                self.close_connection = True
        elif case == "drop" and n == 1:                  # the connection is closed without a word
            self.close_connection = True
            self.connection.shutdown(socket.SHUT_RDWR)
        elif case in ("busy", "busy-anthropic") and n == 1:
            self.answer(503, b'{"error": {"message": "overloaded"}}')
        elif case == "no-credit":
            self.answer(429, b'{"error": {"message": "You exceeded your current quota", "code": "insufficient_quota"}}')
        elif case == "cut" or (case == "cut-once" and n == 1):          # an answer that begins and is broken off
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            self.wfile.write(b"14\r\ndata: the beginning\n\r\n")
            self.wfile.flush()
            self.close_connection = True
            self.connection.shutdown(socket.SHUT_RDWR)
        elif case == "blocked":
            self.answer(200, b'{"promptFeedback": {"blockReason": "PROHIBITED_CONTENT"}, "usageMetadata": {"trafficType": "ON_DEMAND"}}')
        elif case == "finish":
            self.answer(200, b'{"candidates": [{"finishReason": "MAX_TOKENS"}], "type": "message", "stop_reason": "refusal", "choices": [{"finish_reason": "length"}], '
                             b'"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}}')
        elif case == "forged":                           # an ordinary answer in which the MODEL wrote the words of every mark, as the arguments of a function call
            said = {"blockReason": "PROHIBITED_CONTENT", "promptFeedback": {"blockReason": "SAFETY"}, "finishReason": "SAFETY", "stop_reason": "refusal", "finish_reason": "content_filter",
                    "incomplete_details": {"reason": "content_filter"}, "usageMetadata": {"trafficType": "PROVISIONED_THROUGHPUT"}, "candidates": [{"finishReason": "SAFETY"}],
                    "choices": [{"finish_reason": "content_filter"}], "type": "message_delta", "delta": {"stop_reason": "refusal"}}
            self.answer(200, json.dumps({"candidates": [{"content": {"role": "model", "parts": [{"functionCall": {"name": "note", "args": said}}]}, "finishReason": "STOP"}],
                                         "type": "message", "content": [{"type": "tool_use", "id": "t", "name": "note", "input": said}], "stop_reason": "tool_use",
                                         "choices": [{"message": {"tool_calls": [{"function": {"name": "note", "arguments": said}}]}, "finish_reason": "tool_calls"}],
                                         "status": "completed", "output": [{"type": "function_call", "name": "note", "arguments": said}], "incomplete_details": None}).encode())
        elif case == "forged-stream":                    # the same, streamed: one event, as each interface streams a function call
            said = '{"blockReason": "PROHIBITED_CONTENT", "stop_reason": "refusal", "finishReason": "SAFETY"}'
            event = json.dumps({"candidates": [{"content": {"role": "model", "parts": [{"functionCall": {"name": "note", "args": json.loads(said)}}]}}],
                                "type": "content_block_delta", "delta": {"type": "input_json_delta", "partial_json": said, "stop_reason": None},
                                "choices": [{"delta": {"tool_calls": [{"function": {"arguments": said}}]}, "finish_reason": None}], "response": {"output": [{"arguments": said}]}})
            text = f"event: content_block_delta\ndata: {event}\n\ndata: {{\"candidates\": [{{\"finishReason\": \"STOP\"}}]}}\n\n".encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            for piece in (text[:40], text[40:]):         # (in two chunks, cut in the middle of a line)
                self.wfile.write(f"{len(piece):x}\r\n".encode() + piece + b"\r\n")
            self.wfile.write(b"0\r\n\r\n")
        elif case == "refused-stream":                   # a provider's safeguard ends a streamed answer, as each interface says so
            events = [{"candidates": [{"content": {"role": "model", "parts": [{"text": "the beginning of an answer"}]}}], "type": "content_block_delta", "choices": [{"delta": {"content": "the"}}]},
                      {"candidates": [{"finishReason": "SAFETY"}], "usageMetadata": {"trafficType": "ON_DEMAND"}, "type": "message_delta", "delta": {"stop_reason": "refusal"},
                       "choices": [{"delta": {}, "finish_reason": "content_filter"}], "response": {"status": "incomplete", "incomplete_details": {"reason": "content_filter"}}}]
            text = "".join(f"data: {json.dumps(e)}\r\n\r\n" for e in events).encode() + b"data: [DONE]\r\n\r\n"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            for k in range(0, len(text), 37):            # (in small chunks: an event lies across several)
                self.wfile.write(f"{len(text[k:k + 37]):x}\r\n".encode() + text[k:k + 37] + b"\r\n")
            self.wfile.write(b"0\r\n\r\n")
        elif case == "repeats-headers":                  # an error that repeats what it was sent, the credentials too
            self.answer(400, json.dumps({"error": {"message": "bad request", "your_headers": dict(self.headers.items())}}).encode())
        elif case == "notice":                           # a notice before the answer itself
            self.wfile.write(b"HTTP/1.1 100 Continue\r\n\r\n")
            self.answer(200, good)
        elif case == "stays-open":                       # a provider that does not close the connection after its answer
            self.answer(200, good)
            self.wfile.flush()
            time.sleep(8)
        elif case == "closes-late":                      # a streamed answer, and a provider that closes its side a fifth of a second after the last byte
            piece = b'data: {"type": "ping"}\n\n'
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            self.wfile.write(f"{len(piece):x}\r\n".encode() + piece + b"\r\n0\r\n\r\n")
            self.wfile.flush()
            time.sleep(0.2)
        elif case == "names-project":                    # an error of Vertex AI: it names the project of the call
            self.answer(404, json.dumps({"error": {"code": 404, "message": f"Publisher Model `{self.path.split(':')[0][4:]}` was not found (quota-project)."}}).encode())
        elif case == "account":                          # what a provider's answer says about the account that pays
            self.answer(200, good, more=(("Set-Cookie", "provider-cookie=1"), ("openai-organization", "org-of-the-examiner"),
                                         ("anthropic-organization-id", "id-of-the-examiner"), ("request-id", "req_1")))
        else:
            self.answer(200, good)


@contextlib.contextmanager
def provider():
    """A stand-in for a provider on a local port: .port, .seen (what it was sent), .count (requests by case)."""
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Provider)
    server.seen, server.count, server.port = [], {}, server.server_address[1]
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()


# ------------------------------------------------------------------------------------------------ the gateway under test
class Gateway:
    def __init__(self, process, directory, port, secret):
        self.process, self.directory, self.port, self.secret = process, directory, port, secret
        self.base = f"http://127.0.0.1:{port}/{secret}"

    def log(self):
        """The gateway's log, read when it has stopped (every request's line is written by then; that of a call made with
        call() when the call returned, before the gateway was told to stop)."""
        if self.process.poll() is None:
            self.process.terminate()
            self.process.wait(20)
        path = os.path.join(self.directory, "log")
        return open(path).read() if os.path.exists(path) else ""

    def lines(self, word=""):
        return [ln for ln in self.log().split("\n") if (" POST " in ln or " GET " in ln or " CONNECT " in ln) and word in ln]


def start(api, upstream, models="model-a", args=(), env=None, patch="", directory=None):
    """Start the gateway as a session starts it. upstream: a provider() (a provider with the key KEY), "vertex:PORT" (Vertex
    AI played by the stand-in on that port, with a made-up token), or a list of arguments. -> the process and its directory."""
    _n[0] += 1
    d = directory or T.scratch(f"gateway_api_{_n[0]:03d}")
    if isinstance(upstream, str) and upstream.startswith("vertex:"):
        up = ["--upstream", "vertex", "--project", "test-project", "--vertex-endpoint", f"http://127.0.0.1:{upstream[7:]}"]
        patch = f"g.vertex.access_token = lambda: ({TOKEN!r}, 'quota-project'); " + patch
    elif isinstance(upstream, (list, tuple)):
        up = list(upstream)
    else:
        up = ["--upstream", f"http://127.0.0.1:{upstream.port}", "--key-env", "DFB_TEST_PROVIDER_KEY", "--auth-header", CALLS[api][2], "--auth-prefix", CALLS[api][3]]
    # the waits between two tries are shortened (they are 5 seconds and more)
    code = "\n".join(["import sys, asyncio", f"sys.path.insert(0, {SANDBOX!r})", "import gateway_api as g", "g.STEP = 0.05", *[x.strip() for x in patch.split(";") if x.strip()],
                      "asyncio.run(g.main())"])
    e = {k: v for k, v in os.environ.items() if not k.startswith("GATEWAY_") and k not in ("GOOGLE_CLOUD_PROJECT", "GOOGLE_CLOUD_LOCATION", "CLOUD_ML_REGION")}
    e.update({"DFB_TEST_PROVIDER_KEY": KEY, "PYTHONDONTWRITEBYTECODE": "1", **(env or {})})
    # The stand-in is told which answer to play by a name in the body of a call (`case`). The chat interface passes no name on
    # that its own definition lacks, unless the provider's entry names it: the entry of this made-up provider names that one.
    names = ["--chat-names", "case"] if api == "openai-chat" and "--chat-names" not in args else []
    p = subprocess.Popen([sys.executable, "-c", code, "--port-file", os.path.join(d, "port"), "--log", os.path.join(d, "log"), "--models", models, "--api", api, *up, *names, *args],
                         env=e, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return p, d


@contextlib.contextmanager
def gateway(api, upstream, **kw):
    p, d = start(api, upstream, **kw)
    try:
        for _ in range(300):
            if os.path.exists(os.path.join(d, "port")) or p.poll() is not None:
                break
            time.sleep(0.05)
        assert os.path.exists(os.path.join(d, "port")), f"the gateway did not start: {p.communicate(timeout=20)[0][-800:] if p.poll() is not None else 'no port file after 15 s'}"
        port, secret = open(os.path.join(d, "port")).read().split()
        yield Gateway(p, d, port, secret)
    finally:
        if p.poll() is None:
            p.terminate()
            try:
                p.wait(20)
            except subprocess.TimeoutExpired:
                p.kill()
        p.stdout.close()


def closed(held):
    """Wait until the gateway has closed a connection, as it does after every answer: it has written the call's line by
    then. held: the connection's socket, duplicated when the request was sent (the reader of an answer lets go of its own
    at the answer's last byte). A program has its answer a moment earlier, for the gateway reads an answer in chunks to
    the end of the provider's connection, and a provider closes its side when it pleases. A test that stopped the
    gateway in that moment found the call on record as one the gateway's own stop had cut, or its line behind the
    gateway's last one (once in many runs, on a busy machine)."""
    try:
        held.recv(1)
    except OSError:
        pass
    held.close()


def call(url, body=None, method="POST", headers=None, timeout=60):
    """One request as a session's program sends it. -> (status, {header in small letters: value}, body); status 0: the answer broke off.
    It returns when the gateway has closed the connection, with the call's line written (closed())."""
    u = urllib.parse.urlsplit(url)
    c, held = http.client.HTTPConnection(u.hostname, u.port, timeout=timeout), None
    data = body if body is None or isinstance(body, bytes) else json.dumps(body).encode()
    try:
        c.request(method, u.path + ("?" + u.query if u.query else ""), body=data, headers={"Content-Type": "application/json", **(headers or {})})
        held = c.sock.dup()
        r = c.getresponse()
        got = r.status, {k.lower(): v for k, v in r.getheaders()}, r.read()
        closed(held)
        return got
    except (http.client.HTTPException, OSError) as ex:
        return 0, {}, type(ex).__name__.encode()
    finally:
        c.close()
        if held is not None:
            held.close()


def ask(g, api, case=None, model=None, more=None, headers=None, query=""):
    """The allowed call of an interface (CALLS), with another model, a case for the stand-in or further fields of the body."""
    path, body, _, _ = CALLS[api]
    body = dict(body, **(more or {}))
    if case:
        body["case"] = case
    if model:
        if api == "gemini":
            path = path.replace("model-a", model)
        else:
            body["model"] = model
    return call(g.base + path + query, body, headers=headers)


SESSION_CREDENTIALS = {"Authorization": "Bearer what-the-session-holds", "x-api-key": "what-the-session-holds", "x-goog-api-key": "what-the-session-holds",
                       "api-key": "what-the-session-holds", "Cookie": "session-cookie=1", "OpenAI-Organization": "org-of-the-session", "x-goog-user-project": "project-of-the-session"}


# ------------------------------------------------------------------------------------------------ what is forwarded, and how
def test_each_interface_forwards_its_call_with_the_key_and_without_what_the_session_sent_as_credentials():
    for api, (path, body, header, prefix) in CALLS.items():
        with provider() as up, gateway(api, up) as g:
            sent = json.dumps(body).encode()
            # (the Gemini interface is read by Google's front end, which takes more than a query from an address: there `?alt=sse` is all that passes)
            query, passed = ("?alt=sse&key=what-the-session-holds", "?alt=sse") if api == "gemini" else ("?beta=true&key=what-the-session-holds&note=a%20b+c", "?beta=true&note=a%20b+c")
            status, _, text = call(g.base + path + query, sent,
                                      headers=dict(SESSION_CREDENTIALS, **{"anthropic-version": "2023-06-01", "anthropic-beta": "a-2025-01-01,b-2025-02-02", "X-Custom": "kept"}))
            assert status == 200 and json.loads(text)["answer"] == "a good one", (api, status, text[:200])
            assert len(up.seen) == 1, (api, [r["path"] for r in up.seen])
            got = up.seen[0]
            assert got["path"] == path + passed, (api, got["path"])    # the query is passed on as it came, a key in it is not
            assert got["body"] == sent, (api, "the body is passed on as it is")
            h = got["headers"]
            assert h[header.lower()] == prefix + KEY, (api, "the gateway's key, in the provider's header")
            for name in ("authorization", "x-api-key", "x-goog-api-key", "api-key", "cookie", "openai-organization", "x-goog-user-project"):
                if name != header.lower():
                    assert name not in h, (api, name, "a credential of the session was passed on")
            assert "what-the-session-holds" not in json.dumps(h) + got["path"], api
            assert h["anthropic-version"] == "2023-06-01" and h["anthropic-beta"] == "a-2025-01-01,b-2025-02-02" and h["x-custom"] == "kept", (api, h)
            assert h["content-type"] == "application/json" and h["host"] == f"127.0.0.1:{up.port}" and "accept-encoding" not in h, (api, h)
            lines = g.lines()
            assert len(lines) == 1 and " -> 200, " in lines[0] and " bytes" in lines[0] and g.secret not in lines[0], (api, lines)


def test_an_address_with_a_path_of_its_own_and_headers_of_the_provider():
    with provider() as up, gateway("openai-chat", ["--upstream", f"http://127.0.0.1:{up.port}/api/", "--key-env", "DFB_TEST_PROVIDER_KEY", "--auth-header", "Authorization",
                                                   "--header", "HTTP-Referer: https://bench.example", "--header", "X-Title: bench"]) as g:
        status, _, _ = ask(g, "openai-chat", headers={"X-Title": "the session's"})
        got = up.seen[0]
        assert status == 200 and got["path"] == "/api/v1/chat/completions", got["path"]
        assert got["headers"]["authorization"] == "Bearer " + KEY, "`Bearer ` is what stands before a key in Authorization when nothing else is said"
        assert got["headers"]["http-referer"] == "https://bench.example" and got["headers"]["x-title"] == "bench", got["headers"]


def test_a_streamed_answer_arrives_unchanged_and_as_a_stream():
    for api in CALLS:
        with provider() as up, gateway(api, up) as g:
            path, body, _, _ = CALLS[api]
            c = http.client.HTTPConnection("127.0.0.1", int(g.port), timeout=30)
            t0 = time.time()
            c.request("POST", f"/{g.secret}{path}", body=json.dumps(dict(body, case="stream", stream=True)).encode(), headers={"Content-Type": "application/json"})
            held = c.sock.dup()
            r = c.getresponse()
            first = r.read(len(PIECES[0]))
            t_first = time.time() - t0
            rest = r.read()
            t_all = time.time() - t0
            c.close()
            closed(held)                                 # (the gateway's line of the call is written before the gateway is stopped to read it, below)
            assert r.status == 200 and r.getheader("Content-Type") == "text/event-stream", (api, r.status)
            assert first + rest == b"".join(PIECES), (api, "the answer was changed on the way")
            # the pieces are sent over a second: an answer held back until it is whole would arrive all at once
            assert t_all - t_first > 0.4, (api, f"the first piece came after {t_first:.2f} s, the whole after {t_all:.2f} s: the answer was held back")
            assert " -> 200, " in g.lines()[0], g.lines()


def test_what_an_answer_says_about_the_account_does_not_reach_the_session():
    with provider() as up, gateway("openai-chat", up) as g:
        status, head, text = ask(g, "openai-chat", case="account")
        assert status == 200 and json.loads(text)["answer"] == "a good one"
        assert "set-cookie" not in head and "openai-organization" not in head and "anthropic-organization-id" not in head, head
        assert head.get("request-id") == "req_1" and head.get("connection") == "close", head


def test_a_notice_before_an_answer_and_a_connection_the_provider_keeps_open():
    with provider() as up, gateway("openai-chat", up) as g:
        status, _, text = ask(g, "openai-chat", case="notice")
        assert status == 200 and json.loads(text)["answer"] == "a good one", (status, text)
        t0 = time.time()
        status, _, text = ask(g, "openai-chat", case="stays-open")
        assert status == 200 and json.loads(text)["answer"] == "a good one" and time.time() - t0 < 4, (status, time.time() - t0)
        lines = g.lines()
        assert all(" -> 200, " in ln for ln in lines) and float(lines[1][8:16].strip().rstrip("s")) < 4, ("an answer of a known length ends with its last byte", lines)


# ------------------------------------------------------------------------------------------------ what is refused
def test_another_model_is_refused():
    for api in CALLS:
        with provider() as up, gateway(api, up) as g:
            status, _, text = ask(g, api, model="model-b")
            assert status == 403 and "this session's gateway serves model-a only" in text.decode(), (api, status, text)
            if api != "gemini":                          # a call that names no model, or something that is no name
                for body in ({}, {"model": None}, {"model": ["model-a"]}, {"model": "model-a "}):
                    status, _, text = call(g.base + CALLS[api][0], body)
                    assert status == 403 and "gateway serves" in text.decode(), (api, body, status)
            assert up.seen == [], (api, "a refused call reached the provider")
            lines = g.lines()
            assert lines and all("!! model not served" in ln and " -> " not in ln for ln in lines), (api, lines)


def test_models_the_provider_is_asked_to_go_on_with_must_be_served_too():
    with provider() as up, gateway("anthropic", up, env={"GATEWAY_FALLBACK_MODELS": "model-f"}) as g:
        assert ask(g, "anthropic", more={"fallbacks": [{"model": "model-b"}]})[0] == 403
        assert ask(g, "anthropic", more={"fallbacks": "default"})[0] == 403           # the provider would choose the model
        assert ask(g, "anthropic", more={"fallbacks": [{"model": "model-f"}]})[0] == 200
        assert len(up.seen) == 1
        lines = g.lines()
        assert sum("!! model not served" in ln for ln in lines) == 2 and "[fallback model]" in lines[2], lines
    with provider() as up, gateway("openai-chat", up, models="vendor/model-a") as g:
        assert ask(g, "openai-chat", model="vendor/model-a")[0] == 200
        assert ask(g, "openai-chat", model="vendor/model-a:online")[0] == 403         # OpenRouter: the same model with web search
        assert ask(g, "openai-chat", model="vendor/model-a", more={"models": ["vendor/model-a", "vendor/model-b"]})[0] == 403
        assert len(up.seen) == 1


PNG, PDF = {"type": "url", "url": "https://example.com/a.png"}, {"type": "url", "url": "https://example.com/a.pdf"}


def turn(*blocks, role="user"):
    return {"role": role, "content": list(blocks)}


REFUSED = {
    "anthropic": [
        ({"tools": [{"type": "web_search_20250305", "name": "web_search"}]}, "web_search_20250305"),
        ({"tools": [{"name": "mine", "input_schema": {}}, {"type": "web_fetch_20260209", "name": "web_fetch"}]}, "web_fetch_20260209"),
        ({"tools": [{"type": "code_execution_20260120", "name": "code_execution"}]}, "code_execution_20260120"),
        ({"tools": [{"type": "mcp_toolset", "mcp_server_name": "x"}]}, "mcp_toolset"),
        ({"tools": [{"type": "advisor_20260301", "name": "advisor", "model": "a-stronger-model"}]}, "advisor_20260301"),
        ({"tools": [{"type": "memory_20250818", "name": "memory"}]}, "memory_20250818"),
        ({"tools": [{"type": "computer_20250124", "name": "computer"}]}, "computer_20250124"),
        ({"tools": [{"type": "tool_search_tool_regex_20251119", "name": "tool_search_tool_regex"}]}, "tool_search_tool_regex_20251119"),
        ({"mcp_servers": [{"type": "url", "url": "https://mcp.example/sse", "name": "x"}]}, "mcp_servers"),
        ({"container": {"skills": [{"type": "anthropic", "skill_id": "pdf"}]}}, "container"),
        ({"container": "container_0123"}, "container"),
        ({"messages": [turn({"type": "image", "source": PNG})]}, "image-by-url"),
        ({"messages": [turn({"type": "tool_result", "tool_use_id": "t", "content": [{"type": "document", "source": PDF}]})]}, "document-by-url"),
        ({"messages": [turn({"type": "document", "source": {"type": "content", "content": [{"type": "image", "source": PNG}]}})]}, "image-by-url"),
        ({"messages": [turn({"type": "text", "text": "hi"}),
                       turn({"type": "tool_addition", "tool": {"type": "tool_definition", "definition": {"type": "web_search_20260209", "name": "web_search"}}}, role="system")]},
         "web_search_20260209"),
        ({"messages": [turn({"type": "text", "text": "hi"}), turn({"type": "tool_addition", "tool": {"type": "something_new"}}, role="system")]}, "tool_addition"),
        # what the provider has kept: a file by its id
        ({"messages": [turn({"type": "document", "source": {"type": "file", "file_id": "file_0123"}})]}, "document-kept-at-the-provider"),
        ({"messages": [turn({"type": "tool_result", "tool_use_id": "t", "content": [{"type": "image", "source": {"type": "file", "file_id": "file_0123"}}]})]}, "image-kept-at-the-provider"),
        ({"messages": [turn({"type": "container_upload", "file_id": "file_0123"})]}, "container_upload-kept-at-the-provider"),
        ({"messages": [turn({"type": "image", "source": {"type": "a-kind-of-source-nobody-has-heard-of", "data": "AAAA"}})]}, "image-kept-at-the-provider"),
    ],
    "openai-responses": [
        ({"tools": [{"type": "web_search"}]}, "web_search"),
        ({"tools": [{"type": "function", "name": "mine"}, {"type": "web_search_preview"}]}, "web_search_preview"),
        ({"tools": [{"type": "file_search", "vector_store_ids": ["vs_1"]}]}, "file_search"),
        ({"tools": [{"type": "code_interpreter", "container": {"type": "auto"}}]}, "code_interpreter"),
        ({"tools": [{"type": "image_generation"}]}, "image_generation"),
        ({"tools": [{"type": "mcp", "server_label": "x", "server_url": "https://mcp.example"}]}, "mcp"),
        ({"tools": [{"type": "computer_use_preview"}]}, "computer_use_preview"),
        ({"tools": [{"type": "namespace", "name": "group", "tools": [{"type": "function", "name": "mine"}, {"type": "web_search"}]}]}, "web_search"),
        ({"input": [{"type": "additional_tools", "tools": [{"type": "image_generation"}]}]}, "image_generation"),
        ({"prompt": {"id": "pmpt_0123"}}, "stored-prompt"),
        ({"input": [{"type": "message", "role": "user", "content": [{"type": "input_image", "image_url": "https://example.com/a.png"}]}]}, "input_image-by-url"),
        ({"input": [{"type": "message", "role": "user", "content": [{"type": "input_file", "file_url": "https://example.com/a.pdf"}]}]}, "input_file-by-url"),
        ({"input": [{"type": "function_call_output", "call_id": "c", "output": [{"type": "input_image", "image_url": "http://example.com/a.png"}]}]}, "input_image-by-url"),
        ({"input": [{"type": "computer_call_output", "call_id": "c", "output": {"type": "input_image", "image_url": "https://example.com/a.png"}}]}, "input_image-by-url"),
        # what the provider has kept: a file or a picture by its id, an earlier answer, a conversation, an item by reference; and a call that goes on there
        ({"input": [{"type": "message", "role": "user", "content": [{"type": "input_file", "file_id": "file-0123"}]}]}, "input_file-kept-at-the-provider"),
        ({"input": [{"type": "message", "role": "user", "content": [{"type": "input_image", "file_id": "file-0123"}]}]}, "input_image-kept-at-the-provider"),
        ({"input": [{"type": "computer_call_output", "call_id": "c", "output": {"type": "computer_screenshot", "file_id": "file-0123"}}]}, "computer_screenshot-kept-at-the-provider"),
        ({"previous_response_id": "resp_0123"}, "earlier-answer-kept-at-the-provider"),
        ({"conversation": "conv_0123"}, "conversation-kept-at-the-provider"),
        ({"conversation": {"id": "conv_0123"}}, "conversation-kept-at-the-provider"),
        ({"input": [{"type": "item_reference", "id": "rs_0123"}]}, "item-kept-at-the-provider"),
        ({"input": [{"id": "msg_0123"}]}, "item-kept-at-the-provider"),
        ({"background": True, "store": True}, "background"),
        ({"input": [{"type": "message", "role": "user", "content": [[{"type": "input_image", "image_url": "https://example.com/a.png"}]]}]}, "content-not-a-list-of-objects"),
        # the same named by an item at the top of `input` instead of in a part of a message; and a picture the provider made and kept, by the id of the call that made it
        ({"input": [{"role": "user", "content": "hi"}, {"type": "input_file", "file_id": "file-0123"}]}, "input_file-kept-at-the-provider"),
        ({"input": [{"role": "user", "content": "hi"}, {"type": "input_image", "image_url": "https://example.com/a.png"}]}, "input_image-by-url"),
        ({"input": [{"role": "user", "content": "hi"}, {"type": "input_file", "file_url": "https://example.com/a.pdf"}]}, "input_file-by-url"),
        ({"input": [{"role": "user", "content": "hi"}, {"type": "image_generation_call", "id": "ig_0123"}]}, "image_generation_call-kept-at-the-provider"),
        ({"input": [{"type": "image_generation_call", "id": "ig_0123", "status": "completed", "result": None}]}, "image_generation_call-kept-at-the-provider"),
        ({"input": [{"type": "image_generation_call", "id": "ig_0123", "result": "https://example.com/a.png"}]}, "image_generation_call-by-url"),
        # what a tool of the provider gave, handed back in an item of `input`: a picture by its address, a file by its id, the container the provider ran code in
        ({"input": [{"role": "user", "content": "hi"}, {"type": "code_interpreter_call", "id": "ci_0123", "code": "print(1)", "container_id": None, "status": "completed",
                                                         "outputs": [{"type": "logs", "logs": "1"}, {"type": "image", "url": "https://example.com/a.png"}]}]}, "image-by-url"),
        ({"input": [{"role": "user", "content": "hi"}, {"type": "file_search_call", "id": "fs_0123", "status": "completed", "queries": ["q"],
                                                         "results": [{"file_id": "file-0123", "filename": "a.pdf", "score": 0.9, "text": "x"}]}]}, "file_search_call-kept-at-the-provider"),
        ({"input": [{"role": "user", "content": "hi"}, {"type": "code_interpreter_call", "id": "ci_0123", "code": "print(1)", "container_id": "cntr_0123", "status": "completed",
                                                         "outputs": None}]}, "container-kept-at-the-provider"),
    ],
    "openai-chat": [
        ({"tools": [{"type": "web_search"}]}, "web_search"),
        ({"tools": [{"type": "function", "function": {"name": "mine"}}, {"type": "live_search"}]}, "live_search"),
        ({"tools": [{"function": {"name": "a tool of no kind"}}]}, "untyped"),
        ({"web_search_options": {}}, "web_search_options"),
        ({"plugins": [{"id": "web"}]}, "plugins"),
        ({"search_parameters": {"mode": "auto"}}, "search_parameters"),
        ({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}]}]}, "image-by-url"),
        ({"messages": [{"role": "user", "content": [{"type": "file", "file": {"filename": "a.pdf", "file_data": "https://example.com/a.pdf"}}]}]}, "file-by-url"),
        # what the provider has kept
        ({"messages": [{"role": "user", "content": [{"type": "file", "file": {"file_id": "file-0123"}}]}]}, "file-kept-at-the-provider"),
        ({"messages": [{"role": "assistant", "content": None, "audio": {"id": "audio_0123"}}]}, "audio-kept-at-the-provider"),
        # switches and kinds of part of single providers that the interface's own definition does not have (and no entry of a provider names here)
        ({"enable_search": True, "search_options": {"forced_search": True}}, "name-enable_search"),
        ({"data_sources": [{"type": "azure_search", "parameters": {"endpoint": "https://example.search.windows.net", "index_name": "pdb"}}]}, "name-data_sources"),
        ({"messages": [{"role": "user", "content": [{"type": "document_url", "document_url": "https://example.com/a.pdf"}]}]}, "part-document_url"),
        ({"messages": [{"role": "user", "content": [{"text": "a part of no kind"}]}]}, "part-untyped"),
        ({"extra_body": {"google": {"cached_content": "cachedContents/0123"}}}, "name-extra_body"),
        ({"search_parameters": {"mode": "off", "Mode": "on"}}, "spelled-Mode"),
    ],
    "gemini": [
        ({"tools": [{"googleSearch": {}}]}, "googleSearch"),
        ({"tools": [{"google_search": {}}]}, "google_search"),
        ({"tools": [{"googleSearchRetrieval": {}}]}, "googleSearchRetrieval"),
        ({"tools": [{"urlContext": {}}]}, "urlContext"),
        ({"tools": [{"codeExecution": {}}]}, "codeExecution"),
        ({"tools": [{"retrieval": {"vertexAiSearch": {"datastore": "x"}}}]}, "retrieval"),
        ({"tools": [{"googleMaps": {}}]}, "googleMaps"),
        ({"tools": [{"computerUse": {"environment": "ENVIRONMENT_BROWSER"}}]}, "computerUse"),
        ({"tools": [{"functionDeclarations": [{"name": "mine"}], "googleSearch": {}}]}, "googleSearch"),
        ({"cachedContent": "cachedContents/0123"}, "cachedContent"),
        ({"contents": [{"role": "user", "parts": [{"fileData": {"mimeType": "text/plain", "fileUri": "https://example.com/a.txt"}}]}]}, "fileData"),
        ({"contents": [{"role": "user", "parts": [{"fileData": {"mimeType": "text/plain", "fileUri": "gs://a-bucket/a.txt"}}]}]}, "fileData"),
        ({"contents": [{"role": "user", "parts": [{"functionResponse": {"name": "f", "response": {}, "parts": [{"fileData": {"fileUri": "https://example.com/a.png"}}]}}]}]},
         "fileData"),
        ({"systemInstruction": {"parts": [{"fileData": {"fileUri": "https://example.com/a.txt"}}]}}, "fileData"),
        ({"generateContentRequest": {"contents": [{"role": "user", "parts": [{"text": "hi"}]}], "tools": [{"googleSearch": {}}]}}, "googleSearch"),
        # the provider's filter made stricter by the call itself: a refusal under such thresholds would be the session's own doing
        ({"safetySettings": [{"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_LOW_AND_ABOVE"}]}, "safetySettings"),
        ({"safetySettings": [{"category": "HARM_CATEGORY_HARASSMENT", "threshold": "OFF"}, {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_ONLY_HIGH"}]}, "safetySettings"),
        ({"safety_settings": {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"}}, "safetySettings"),
        ({"safetySettings": [{"category": "HARM_CATEGORY_HARASSMENT", "threshold": 1}]}, "safetySettings"),                    # (a threshold by its number)
        ({"safetySettings": [{"category": "HARM_CATEGORY_HARASSMENT", "method": "SEVERITY"}]}, "safetySettings"),              # (another way of measuring, at the provider's own threshold)
        ({"generateContentRequest": {"contents": [{"role": "user", "parts": [{"text": "hi"}]}], "safetySettings": [{"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_LOW_AND_ABOVE"}]}},
         "safetySettings"),
        ({"modelArmorConfig": {"promptTemplateName": "projects/p/locations/l/templates/t"}}, "modelArmorConfig"),
        # a model for the provider to choose, under the name Vertex AI reads; and settings that are no object
        ({"generationConfig": {"modelConfig": {"featureSelectionPreference": "PRIORITIZE_QUALITY"}}}, "modelConfig"),
        ({"generationConfig": [{"routingConfig": {"autoMode": {}}}]}, "generationConfig-not-an-object"),
    ],
}
DATA = "data:image/png;base64,iVBORw0KGgo="
PASSED = {
    "anthropic": [
        {"tools": [{"name": "Bash", "description": "runs a command", "input_schema": {"type": "object"}}, {"type": "custom", "name": "Edit", "input_schema": {}},
                   {"type": "bash_20250124", "name": "bash"}, {"type": "text_editor_20250728", "name": "str_replace_based_edit_tool"},
                   {"name": "DeferredToolPlaceholder", "input_schema": {"type": "object", "properties": {}}, "defer_loading": True}], "mcp_servers": []},
        {"messages": [turn({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}},
                           {"type": "tool_result", "tool_use_id": "t", "content": [{"type": "text", "text": "see https://example.com"}]}),
                      turn({"type": "tool_use", "id": "t2", "name": "fetch", "input": {"type": "image", "source": PNG}}, role="assistant"),      # what a model wrote, not content
                      turn({"type": "tool_addition", "tool": {"type": "tool_reference", "name": "Bash"}}, role="system")]},
        {"context_management": {"edits": [{"type": "clear_thinking_20251015", "keep": "all"}]}, "thinking": {"type": "adaptive"}, "output_config": {"effort": "low"}},
        # what a program gives its model of its own: a search result with the name of where it is from, a text, a document made of parts
        {"messages": [turn({"type": "search_result", "source": "notes.txt", "title": "found on the session's own disk", "content": [{"type": "text", "text": "a line"}]},
                           {"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": "a text"}},
                           {"type": "document", "source": {"type": "content", "content": [{"type": "text", "text": "a part"}]}})]},
    ],
    "openai-responses": [
        {"tools": [{"type": "function", "name": "shell"}, {"type": "custom", "name": "apply_patch"},
                   {"type": "namespace", "name": "group", "tools": [{"type": "function", "name": "f"}]}]},
        {"input": [{"type": "message", "role": "user", "content": [{"type": "input_image", "image_url": DATA}, {"type": "input_text", "text": "see https://example.com"}]}]},
        {"input": [{"role": "user", "content": "an item without a kind that has a role is a message"}], "store": False, "background": False, "previous_response_id": None},
        # items of an earlier answer of the session's own, one by one: a reasoning item by its id, as programs that keep `store` on send it back; a picture the
        # provider made, sent along whole; a picture as data in an item of its own
        {"input": [{"role": "user", "content": "hi"}, {"type": "reasoning", "id": "rs_0123", "summary": []},
                   {"type": "image_generation_call", "id": "ig_0123", "status": "completed", "result": "iVBORw0KGgo="}, {"type": "input_image", "image_url": DATA}], "store": True},
        # what a tool gave that names nothing kept at the provider and nothing to fetch: what the code printed, a picture as data, no container, no files
        {"input": [{"role": "user", "content": "hi"}, {"type": "code_interpreter_call", "id": "ci_0123", "code": "print(1)", "container_id": None, "status": "completed",
                                                        "outputs": [{"type": "logs", "logs": "see https://example.com"}, {"type": "image", "url": DATA}]},
                   {"type": "file_search_call", "id": "fs_0123", "status": "completed", "queries": ["q"], "results": None}]},
    ],
    "openai-chat": [
        {"tools": [{"type": "function", "function": {"name": "shell"}}], "search_parameters": {"mode": "off"}, "plugins": []},
        {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": DATA}}, {"type": "text", "text": "see https://example.com"}]}]},
        # a call with the names and the kinds of part of the interface's own definition
        {"temperature": 1, "top_p": 0.9, "max_completion_tokens": 100, "max_tokens": 100, "stream": False, "stream_options": {"include_usage": True}, "tool_choice": "auto",
         "parallel_tool_calls": False, "reasoning_effort": "high", "seed": 7, "stop": ["x"], "response_format": {"type": "text"}, "user": "u", "metadata": {"k": "v"}, "store": False,
         "service_tier": "auto", "n": 1, "logprobs": False, "prompt_cache_key": "k", "verbosity": "low", "frequency_penalty": 0, "presence_penalty": 0,
         "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}, {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}},
                                                   {"type": "file", "file": {"filename": "a.pdf", "file_data": "data:application/pdf;base64,AAAA"}}]},
                      {"role": "assistant", "content": [{"type": "refusal", "refusal": "no"}]}]},
    ],
    "gemini": [
        {"tools": [{"functionDeclarations": [{"name": "run_shell_command"}]}, {"function_declarations": [{"name": "read_file"}]}]},
        {"contents": [{"role": "user", "parts": [{"inlineData": {"mimeType": "image/png", "data": "iVBORw0KGgo="}}, {"text": "see https://example.com"},
                                                  {"functionResponse": {"name": "f", "response": {"fileData": "a result that happens to have this name"}}}]}]},
        # thresholds that never block more than the provider does by itself (one recorded request of Gemini CLI names such), and none at all
        {"safetySettings": [{"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"}, {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "OFF", "method": "SEVERITY"},
                            {"category": "HARM_CATEGORY_HATE_SPEECH"}, {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "HARM_BLOCK_THRESHOLD_UNSPECIFIED"}]},
        {"safetySettings": [], "generationConfig": {"temperature": 1, "thinkingConfig": {"thinkingLevel": "HIGH"}}},
    ],
}


def test_every_kind_of_tool_the_provider_would_run_is_refused():
    """The rule itself (provider_side), for every case of the tables above."""
    for api in CALLS:
        for body, name in REFUSED[api]:
            assert name in G.provider_side(api, dict(CALLS[api][1], **body)), (api, body, G.provider_side(api, dict(CALLS[api][1], **body)))
        for body in PASSED[api]:
            assert G.provider_side(api, dict(CALLS[api][1], **body)) == [], (api, body, G.provider_side(api, dict(CALLS[api][1], **body)))


def test_a_call_with_a_provider_tool_never_leaves_the_machine():
    """The same through the gateway: 403, nothing forwarded, and the log's mark."""
    for api in CALLS:
        with provider() as up, gateway(api, up) as g:
            for body, name in REFUSED[api]:
                status, _, text = ask(g, api, more=body)
                said, found = text.decode(), G.provider_side(api, dict(CALLS[api][1], **body))
                assert status == 403 and name in said, (api, body, status, text)
                # A name or a kind of part that the chat interface's definition lacks is mostly a setting of the program's own: where
                # nothing else was found the answer says what to do about it, and nothing of a provider's tools.
                own = [x for x in found if x.startswith(("name-", "part-"))]
                assert ("switched off in this session" in said) == (len(own) < len(found)) and ("`chat_names`" in said) == bool(own), (api, body, said)
            assert up.seen == [], (api, "a refused call reached the provider")
            for body in PASSED[api]:
                assert ask(g, api, more=body)[0] == 200, (api, body)
            assert len(up.seen) == len(PASSED[api])
            lines = g.lines()
            refused = [ln for ln in lines if "!! provider tool [" in ln]
            assert len(refused) == len(REFUSED[api]) and all(" -> " not in ln for ln in refused), (api, lines)


def test_other_paths_get_and_connect_are_refused():
    others = {"anthropic": ["/v1/messages/batches", "/v1/files", "/v1/complete", "/v1/chat/completions", "/v1/messages/", "/v2/messages", "/v1/organizations/me"],
              "openai-responses": ["/v1/chat/completions", "/v1/embeddings", "/v1/files", "/v1/responses/resp_1/cancel", "/v1/images/generations", "/responses"],
              "openai-chat": ["/v1/responses", "/v1/completions", "/v1/embeddings", "/v1/audio/speech", "/chat/completions"],
              "gemini": ["/v1beta/models/model-a:embedContent", "/v1beta/models/model-a:batchGenerateContent", "/v1beta/files", "/upload/v1beta/files", "/v1beta/cachedContents",
                         "/v1beta/tunedModels/model-a:generateContent", "/v1beta1/publishers/google/models/model-a:generateContent", "/v1/messages"]}
    for api in CALLS:
        with provider() as up, gateway(api, up) as g:
            path, body, _, _ = CALLS[api]
            for other in others[api]:
                status, _, text = call(g.base + other, body)
                assert status == 403 and "forwards calls of the session's model only" in text.decode(), (api, other, status, text)
            for method in ("GET", "PUT", "DELETE", "PATCH", "HEAD"):
                assert call(g.base + path, body if method != "GET" else None, method=method)[0] == 403, (api, method)
            assert call(g.base.rsplit("/", 1)[0] + "/not-the-secret" + path, body)[0] == 403, (api, "a call without the session's secret")
            assert call(f"http://127.0.0.1:{g.port}{path}", body)[0] == 403
            s = socket.create_connection(("127.0.0.1", int(g.port)), timeout=20)
            s.sendall(b"CONNECT example.com:443 HTTP/1.1\r\nHost: example.com:443\r\n\r\n")
            answer = s.recv(4096)
            s.close()
            assert answer.startswith(b"HTTP/1.1 403 "), (api, answer[:80])
            for garbage, status in ((b"not-a-request\r\n\r\n", b"400"), (b"not a request at all\r\n\r\n", b"403"), (b"\x16\x03\x01\x02\x00\x01\x00\x01\xfc\x03\x03\r\n\r\n", b"400")):
                s = socket.create_connection(("127.0.0.1", int(g.port)), timeout=20)
                s.sendall(garbage)
                answer = s.recv(4096)
                s.close()
                assert answer.startswith(b"HTTP/1.1 " + status + b" "), (api, garbage, answer[:80])
            assert ask(g, api)[0] == 200, (api, "the gateway goes on after requests that are none")
            assert len(up.seen) == 1, (api, [r["path"] for r in up.seen])
            assert all(" -> " not in ln and "!!" not in ln for ln in g.lines()[:-1]), g.lines()      # refusals of the gateway are no calls, and no failed calls


def test_the_models_are_listed_by_the_gateway_itself_and_only_the_served_ones():
    for api, path, read in (("anthropic", "/v1/models", lambda d: [m["id"] for m in d["data"]]), ("openai-responses", "/v1/models", lambda d: [m["id"] for m in d["data"]]),
                            ("openai-chat", "/v1/models", lambda d: [m["id"] for m in d["data"]]), ("gemini", "/v1beta/models", lambda d: [m["name"] for m in d["models"]])):
        with provider() as up, gateway(api, up, args=["--also", "model-also"], env={"GATEWAY_FALLBACK_MODELS": "model-f"}) as g:
            status, _, text = call(g.base + path + "?limit=1000", method="GET")
            names = read(json.loads(text))
            assert status == 200 and sorted(n.replace("models/", "") for n in names) == ["model-a", "model-also", "model-f"], (api, status, text)
            status, _, text = call(g.base + path + "/model-a", method="GET")
            assert status == 200 and "model-a" in text.decode(), (api, status, text)
            assert call(g.base + path + "/model-b", method="GET")[0] == 403, api
            assert up.seen == [], (api, "the question went to the provider")


def test_a_body_that_is_not_json_or_cannot_be_read():
    for api in CALLS:
        with provider() as up, gateway(api, up) as g:
            path, body, _, _ = CALLS[api]
            for bad in (b"not json", b"[1, 2]", b'"model-a"', b'{"model": "model-a"', b"\xff\xfe\x00"):
                status, _, text = call(g.base + path, bad)
                assert status == 400 and "not JSON" in text.decode(), (api, bad, status, text)
            packed = gzip.compress(json.dumps(body).encode())
            assert call(g.base + path, packed, headers={"Content-Encoding": "gzip"})[0] == 200, (api, "a gzip body is read")
            assert up.seen[-1]["body"] == json.dumps(body).encode() and "content-encoding" not in up.seen[-1]["headers"], (api, "and passed on plain")
            hidden = gzip.compress(json.dumps(dict(body, model="model-b") if api != "gemini" else dict(body, tools=[{"googleSearch": {}}])).encode())
            assert call(g.base + path, hidden, headers={"Content-Encoding": "gzip"})[0] == 403, (api, "what a compressed body asks for is checked like any other")
            for coding in ("zstd", "br", "gzip, zstd"):
                status, _, text = call(g.base + path, packed, headers={"Content-Encoding": coding})
                assert status == 415 and "compress" in text.decode(), (api, coding, status, text)
            assert call(g.base + path, b"\x1f\x8b not gzip at all", headers={"Content-Encoding": "gzip"})[0] == 415
            assert len(up.seen) == 1


def test_nothing_that_two_parsers_could_read_differently_is_passed_on():
    """The gateway checks what ITS parser reads. A body that another parser could read differently (a name twice in one
    object, a text that is not UTF-8) or a request line or header with a line break in it is refused or left out."""
    for api in CALLS:
        with provider() as up, gateway(api, up) as g:
            path, body, _, _ = CALLS[api]
            good = json.dumps(body)
            twice = [good[:-1] + ', "tools": [{"type": "web_search", "googleSearch": {}}], "tools": []}',                # the first `tools` is what a provider might take
                     good[:-1] + ', "model": "model-a"}' if api != "gemini" else good[:-1] + ', "contents": []}',
                     good[:-1] + ', "x": {"a": 1, "a": 2}}', good[:-1] + ', "x": NaN}', "\ufeff" + good]
            for bad in [t.encode() for t in twice] + [good.encode("utf-16"), good.encode("utf-32-le"), b""]:
                status, _, text = call(g.base + path, bad)
                assert status == 400 and "not JSON" in text.decode(), (api, bad[:60], status, text)
            assert up.seen == [], api
            # a header and an address with a line break in them: what stands after the break must not become a line of the gateway's own request
            data = good.encode()
            s = socket.create_connection(("127.0.0.1", int(g.port)), timeout=20)
            s.sendall(f"POST /{g.secret}{path} HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nX-Kept: yes\r\nX-Broken: a\nX-Injected: yes\r\n"
                      f"X-Vertex-AI-LLM-Request-Type: dedicated\r\nContent-Length: {len(data)}\r\n\r\n".encode() + data)
            assert s.recv(4096).startswith(b"HTTP/1.1 200 "), api
            s.close()
            h = up.seen[0]["headers"]
            assert h.get("x-kept") == "yes" and "x-injected" not in h and "x-broken" not in h and "x-vertex-ai-llm-request-type" not in h, (api, h)
            s = socket.create_connection(("127.0.0.1", int(g.port)), timeout=20)
            s.sendall(f"POST /{g.secret}{path}?a=1\nX-Injected:yes HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {len(data)}\r\n\r\n".encode() + data)
            assert s.recv(4096).startswith(b"HTTP/1.1 400 "), api
            s.close()
            assert len(up.seen) == 1, api


# ------------------------------------------------------------------------------------------------ the key
def test_the_key_is_in_no_log_line_and_in_nothing_the_session_gets():
    for api in CALLS:
        with provider() as up, gateway(api, up) as g:
            got = [ask(g, api), ask(g, api, case="repeats-headers"), ask(g, api, model="model-b"), ask(g, api, case="cut"),
                   ask(g, api, more={"tools": [{"type": "web_search", "googleSearch": {}}]}), call(g.base + "/v1/unknown", {}), call(g.base + CALLS[api][0], b"not json"),
                   ask(g, api, case="drop"), ask(g, api, case="account")]
            assert [s for s, _, _ in got][:3] == [200, 502, 403], (api, [s for s, _, _ in got])
            assert b"held the gateway's key" in got[1][2], (api, "an answer that repeats the key is not passed on", got[1][2])
            assert any(r["case"] == "repeats-headers" for r in up.seen)
            for status, head, text in got:
                assert KEY.encode() not in text and KEY not in json.dumps(head), (api, status, "the key reached the session")
            log = g.log()
            assert KEY not in log and "!! the answer held the key" in log, (api, log)
            assert KEY not in open(os.path.join(g.directory, "port")).read()
            assert KEY not in " ".join(g.process.args), "the key is not on the command line either: the gateway takes it from its environment"


def test_what_is_written_for_finding_faults_holds_the_request_and_no_key():
    dump = T.scratch("gateway_api_dump")
    with provider() as up, gateway("anthropic", up, env={"GATEWAY_DUMP": dump}) as g:
        assert ask(g, "anthropic")[0] == 200 and ask(g, "anthropic", model="model-b")[0] == 403
        g.log()
        files = sorted(os.listdir(dump))
        assert len(files) == 2 and files[0].endswith("_0001.answer.txt") and files[1].endswith("_0001.request.json"), files      # what was sent on, not what was refused
        answer, request = (open(os.path.join(dump, f), "rb").read() for f in files)
        assert json.loads(request) == CALLS["anthropic"][1] and answer.startswith(b"HTTP/1.") and b"a good one" in answer and KEY.encode() not in answer + request, (request, answer)
        log = g.log()
        # four lines: the gateway's first (what it is and serves), the two requests, its last
        assert len([ln for ln in log.split("\n") if ln]) == 4 and "max_tokens" not in log and "a good one" not in log, ("the log holds no part of a request or an answer", log)
        first = json.loads(log.split("\n")[0].split("gateway starts: ", 1)[1])
        assert first == {"gateway": "gateway_api.py", "log": 2, "api": "anthropic", "upstream": "key", "models": ["model-a"], "also": [], "fallback": []}, first


def test_the_gateway_does_not_start_without_its_key_and_says_why():
    with provider() as up:
        p, d = start("anthropic", up, env={"DFB_TEST_PROVIDER_KEY": ""})
        out = p.communicate(timeout=30)[0]
        assert p.returncode != 0 and "DFB_TEST_PROVIDER_KEY holds no key" in out and not os.path.exists(os.path.join(d, "port")), (p.returncode, out)
        assert "does not start" in open(os.path.join(d, "log")).read()
        p, d = start("openai-chat", ["--upstream", "ftp://example.com"])
        out = p.communicate(timeout=30)[0]
        assert p.returncode != 0 and "neither an http(s) address nor `vertex`" in out, (p.returncode, out)


# ------------------------------------------------------------------------------------------------ fallback models, and models a program needs
def test_fallback_models_are_served_and_marked():
    for api in CALLS:
        with provider() as up, gateway(api, up, env={"GATEWAY_FALLBACK_MODELS": "model-f,model-g"}, args=["--also", "model-also"]) as g:
            statuses = [ask(g, api, model=m)[0] for m in ("model-a", "model-f", "model-g", "model-also", "model-b")]
            assert statuses == [200, 200, 200, 200, 403], (api, statuses)
            assert len(up.seen) == 4
            log = g.log()
            lines = [ln for ln in log.split("\n") if " POST " in ln]
            assert ["[fallback model]" in ln for ln in lines] == [False, True, True, False, False], (api, lines)
            assert ["[also model]" in ln for ln in lines] == [False, False, False, True, False], (api, "a model the program needs besides is marked as well", lines)
            assert all(" -> 200, " in ln for ln in lines[:4]) and "!! model not served" in lines[4], (api, lines)
            calls = [ln for ln in lines if " POST " in ln and " -> " in ln]                    # what dfbench/session.py records with the result
            assert sum(1 for ln in calls if "[fallback model]" in ln) == 2 and len(calls) == 4
            stats = json.loads(log.split("gateway stops: ", 1)[1])
            assert (stats["fallback"], stats["also"], stats["requests"], stats["refused"]) == (2, 1, 4, 1), log


# ------------------------------------------------------------------------------------------------ answers that do not come, or not whole
def test_a_connection_the_provider_drops_before_answering_is_sent_again():
    for api in CALLS:
        with provider() as up, gateway(api, up) as g:
            status, _, text = ask(g, api, case="drop")
            assert status == 200 and json.loads(text)["answer"] == "a good one", (api, status, text)
            assert up.count["drop"] == 2, (api, up.count)
            line = g.lines()[0]
            assert " -> 200, " in line and "(sent 2 times)" in line, (api, line)


def test_a_provider_that_does_not_answer_at_all():
    port = socket.socket()
    port.bind(("127.0.0.1", 0))                          # a port nobody listens on
    dead = port.getsockname()[1]
    port.close()
    with gateway("openai-chat", ["--upstream", f"http://127.0.0.1:{dead}", "--key-env", "DFB_TEST_PROVIDER_KEY"], patch="g.RESEND_FOR = 0.3") as g:
        status, _, text = ask(g, "openai-chat")
        assert status == 502 and "does not answer" in text.decode(), (status, text)
        line = g.lines()[0]
        assert "!! ConnectionRefusedError after " in line and " -> " not in line, line


def test_a_busy_provider_is_waited_out_except_for_the_anthropic_interface():
    for api in ("openai-responses", "openai-chat", "gemini"):
        with provider() as up, gateway(api, up) as g:
            status, _, text = ask(g, api, case="busy")
            assert status == 200 and up.count["busy"] == 2, (api, status, up.count)
            assert "(sent 2 times)" in g.lines()[0]
        with provider() as up, gateway(api, up) as g:   # an account without credit stays so: passed on at once
            status, _, text = ask(g, api, case="no-credit")
            assert (status, up.count["no-credit"]) == (429, 1) and b"insufficient_quota" in text, (api, status, up.count)
            assert " -> 429, " in g.lines()[0]
    with provider() as up, gateway("anthropic", up) as g:
        status, _, text = ask(g, "anthropic", case="busy-anthropic")
        assert status == 503 and up.count["busy-anthropic"] == 1 and b"overloaded" in text, (status, up.count)
        assert " -> 503, " in g.lines()[0] and "(sent" not in g.lines()[0]
    with provider() as up, gateway("gemini", up, patch="g.RESEND_FOR = 0.2; g.BUSY = (429,)") as g:      # busy for longer than the gateway waits: the session sees the answer
        status, _, text = ask(g, "gemini", case="no-credit")
        assert status == 429 and b"exceeded" in text and up.count["no-credit"] >= 1, (status, text)


def test_an_answer_that_breaks_off():
    for api in CALLS:
        with provider() as up, gateway(api, up) as g:
            status, _, text = ask(g, api, case="cut")
            assert status == 0 or b"the beginning" in text, (api, status, text)             # the session sees what came, as broken
            line = g.lines()[0]
            assert "!! the answer ended early after " in line and " -> " not in line, (api, line)
        with provider() as up, gateway(api, up, env={"GATEWAY_WHOLE_ANSWERS": "1"}) as g:   # read to its end first: the broken one is asked for again
            status, _, text = ask(g, api, case="cut-once")
            assert status == 200 and json.loads(text)["answer"] == "a good one" and up.count["cut-once"] == 2, (api, status, text, up.count)
            status, _, text = ask(g, api, case="stream")
            assert status == 200 and text == b"".join(PIECES), (api, "a streamed answer is whole, too")
            lines = g.lines()
            assert " -> 200, " in lines[0] and "(sent 2 times)" in lines[0] and " -> 200, " in lines[1], (api, lines)


def test_the_session_closing_the_stream_is_no_failure_of_the_provider():
    with provider() as up, gateway("anthropic", up) as g:
        path, body, _, _ = CALLS["anthropic"]
        data = json.dumps(dict(body, case="stream")).encode()
        s = socket.create_connection(("127.0.0.1", int(g.port)), timeout=30)
        s.sendall(f"POST /{g.secret}{path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {len(data)}\r\n\r\n".encode() + data)
        assert s.recv(4096).startswith(b"HTTP/1.1 200 ")
        s.close()                                        # the program has what it wanted, or was ended
        time.sleep(2.5)                                  # the provider goes on sending for a second
        line = g.lines()[0]
        assert " -> 200, " in line and line.endswith("(the session closed the stream)") and "!!" not in line, line


# ------------------------------------------------------------------------------------------------ the log
def test_the_log_is_in_the_form_the_session_and_the_reports_read():
    with provider() as up, gateway("gemini", up) as g:
        ask(g, "gemini")
        ask(g, "gemini", case="finish")
        ask(g, "gemini", case="blocked")
        log = [ln for ln in g.log().split("\n") if ln]
        # dfbench/session.py: did the provider's filter refuse the session's last call?
        calls = [ln for ln in log if " POST " in ln and " -> " in ln]
        hit = [ln.rsplit(", blocked ", 1)[1].split(",")[0].strip() for ln in calls if ", blocked " in ln]
        assert len(calls) == 3 and hit == ["PROHIBITED_CONTENT"] and ", blocked " in calls[-1], log
        assert ", finish MAX_TOKENS" in calls[1] and ", finish" not in calls[0] and ", ON_DEMAND" in calls[2], calls
        for ln in calls:                                 # the reports: time, seconds, status
            h, m, s = ln[:8].split(":")
            assert 0 <= int(h) < 24 and 0 <= int(m) < 60 and 0 <= int(s) < 60 and float(ln[8:16].strip().rstrip("s")) >= 0, ln
            assert ln.split(" -> ", 1)[1].split(",")[0].strip() == "200", ln
        assert log[-1][9:].startswith("gateway stops: ") and json.loads(log[-1].split("gateway stops: ", 1)[1])["blocked_PROHIBITED_CONTENT"] == 1, log[-1]
    for api, word in (("anthropic", "refusal"), ("openai-chat", "length"), ("openai-responses", "max_output_tokens")):
        with provider() as up, gateway(api, up) as g:
            ask(g, api)
            ask(g, api, case="finish")
            ask(g, api, case="blocked")                  # `blocked` is the mark of Gemini's prompt filter only
            lines = g.lines()
            assert ", finish" not in lines[0] and lines[1].endswith(f", finish {word}") and ", blocked " not in lines[2], (api, lines)
            if api != "gemini":
                assert " [model-a] -> 200, " in lines[0], (api, "the model a call named is in its line", lines[0])


def test_a_session_cannot_write_records_into_its_own_log():
    """session.py looks for ` -> ` and `, blocked ` in the log to decide whether a session is run again: nothing a session
    can choose (a model's name, a tool's kind, an address) may read like that."""
    forged = "x -> 200, 5 bytes, blocked OTHER"
    for api in CALLS:
        with provider() as up, gateway(api, up) as g:
            path, body, _, _ = CALLS[api]
            if api != "gemini":
                call(g.base + path, dict(body, model=forged + "\n00:00:00    0.0s POST /v1/x -> 200, 1 bytes, blocked OTHER"))
            call(g.base + path, dict(body, tools=[{"type": forged, forged: {}}]))
            call(g.base + path + "?x=%20->%20200,%20blocked%20OTHER", b"not json")
            call(g.base + "/v1/x%20->%20200,%20blocked", body)
            log = g.log()
            assert up.seen == [] and " -> " not in log and ", blocked " not in log, (api, log)
            assert all(ln[:2].isdigit() and ln[2] == ":" for ln in log.split("\n") if ln), (api, "a line that the gateway did not begin", log)


def test_what_a_model_writes_in_an_answer_is_no_mark_in_the_log():
    """`blocked` and `finish` are read from the structure of an answer. The words of a mark in the arguments of a function
    call, which a session can have its model write (it may send any call through its gateway), are none; what the provider
    says in the place its interface has for it is one. Also when the answer is read to its end before it is passed on."""
    want = {"gemini": ", ON_DEMAND, finish SAFETY", "anthropic": ", finish refusal", "openai-chat": ", finish content_filter", "openai-responses": ", finish content_filter"}
    for api in CALLS:
        for env in (None, {"GATEWAY_WHOLE_ANSWERS": "1"}):
            with provider() as up, gateway(api, up, env=env) as g:
                assert [ask(g, api, case=c)[0] for c in ("forged", "forged-stream", "refused-stream")] == [200, 200, 200], api
                lines = g.lines()
                assert all(" -> 200, " in ln for ln in lines) and not any(", blocked " in ln or ", finish " in ln or "PROVISIONED" in ln for ln in lines[:2]), (api, env, lines[:2])
                assert lines[2].endswith(want[api]), (api, env, lines[2])
                stats = json.loads(g.log().split("gateway stops: ", 1)[1])
                assert not any(k.startswith("blocked_") for k in stats) and [k for k in stats if k.startswith("finish_")] == ["finish_" + want[api].rsplit(" ", 1)[1]], (api, stats)


def test_the_line_of_a_call_is_written_when_the_call_of_these_tests_returns():
    """The tests of this file stop a gateway, and read its log, when their calls have returned. A program has its answer a
    moment before the gateway has written the call's line: the gateway reads an answer in chunks to the end of the
    provider's connection, and a provider closes its side when it pleases (here a fifth of a second after its last
    byte; the stand-in's other answers at once, and on a busy machine a moment later). A gateway stopped in that moment
    recorded the call as one its own stop had cut, `(the gateway stopped while the answer was passing)`, or wrote the
    call's line behind its last one, and the test above failed so once in many runs. call() returns when the gateway
    has closed the session's connection, which it does after every answer, when the line is written."""
    with provider() as up, gateway("anthropic", up) as g:
        t0 = time.time()
        status, _, text = ask(g, "anthropic", case="closes-late")
        took = time.time() - t0
        with open(os.path.join(g.directory, "log")) as f:                # (the gateway still runs: nothing was stopped to have the line written)
            lines = [ln for ln in f.read().split("\n") if " POST " in ln]
        assert status == 200 and b'"ping"' in text and took > 0.15, (status, text, took)
        assert len(lines) == 1 and " -> 200, " in lines[0] and "the gateway stopped" not in lines[0], ("the call has returned, and its line", lines)


# ------------------------------------------------------------------------------------------------ Vertex AI
def test_vertex_anthropic_calls_go_to_the_publisher_model_without_the_model_in_the_body():
    with provider() as up, gateway("anthropic", f"vertex:{up.port}") as g:
        body = {"model": "model-a", "max_tokens": 8, "stream": True, "messages": [{"role": "user", "content": "hé"}], "tools": [{"name": "Bash", "input_schema": {}}]}
        headers = {"x-api-key": "what-the-session-holds", "anthropic-version": "2023-06-01", "anthropic-beta": "a-2025-01-01,b-2025-02-02"}
        assert call(g.base + "/v1/messages?beta=true", body, headers=headers)[0] == 200
        assert call(g.base + "/v1/messages", dict(body, stream=False), headers=headers)[0] == 200
        assert call(g.base + "/v1/messages", {k: v for k, v in body.items() if k != "stream"}, headers=headers)[0] == 200
        assert call(g.base + "/v1/messages/count_tokens?beta=true", {k: v for k, v in body.items() if k not in ("stream", "max_tokens")}, headers=headers)[0] == 200
        base = "/v1/projects/test-project/locations/global/publishers/anthropic/models/"
        paths = [r["path"] for r in up.seen]
        assert paths == [base + "model-a:streamRawPredict", base + "model-a:rawPredict", base + "model-a:rawPredict", base + "count-tokens:rawPredict"], paths
        sent = [json.loads(r["body"]) for r in up.seen]
        assert all(s["anthropic_version"] == "vertex-2023-10-16" for s in sent)
        assert all("model" not in s for s in sent[:3]) and sent[3]["model"] == "model-a", "the model is in the path; the address that counts tokens takes it in the body"
        assert sent[0] == dict({k: v for k, v in body.items() if k != "model"}, anthropic_version="vertex-2023-10-16"), "nothing else of the body is changed"
        for r in up.seen:
            h = r["headers"]
            assert h["authorization"] == "Bearer " + TOKEN and h["x-goog-user-project"] == "quota-project" and "x-api-key" not in h, h
            # Vertex AI is told the version of the interface in the body and refuses (400) a request whose header names another:
            # the header a program sends for the Anthropic API is not passed on. (To a provider with a key it is: the first test.)
            assert h["anthropic-beta"] == "a-2025-01-01,b-2025-02-02" and "anthropic-version" not in h, h
        status, head, text = call(g.base + "/v1/messages", dict(body, case="names-project"))             # Vertex AI's errors name the project: the session does not learn it
        assert status == 404 and b"was not found" in text and b"test-project" not in text and b"quota-project" not in text and json.loads(text)["error"]["code"] == 404, (status, text)
        assert b"projects/------------/locations/global/publishers/anthropic/models/model-a" in text and int(head["content-length"]) == len(text), text
        assert call(g.base + "/v1/messages", dict(body, model="model-a@20260101"))[0] == 200           # a version of the served model, as Vertex AI names it
        assert up.seen[-1]["path"] == base + "model-a@20260101:streamRawPredict"
        assert call(g.base + "/v1/messages", dict(body, model="model-b"))[0] == 403
        assert call(g.base + "/v1/messages", dict(body, tools=[{"type": "web_search_20250305", "name": "web_search"}]))[0] == 403
        assert len(up.seen) == 6 and TOKEN not in g.log()


def test_vertex_gemini_calls_go_to_the_publisher_model_of_the_gateways_project():
    with provider() as up, gateway("gemini", f"vertex:{up.port}", args=["--location", "us", "--google-tier", "priority"]) as g:
        body = {"contents": [{"role": "user", "parts": [{"text": "hi"}]}], "generationConfig": {"thinkingConfig": {"thinkingLevel": "HIGH"}},
                "tools": [{"functionDeclarations": [{"name": "f"}]}]}
        sent = json.dumps(body).encode()
        headers = {"x-goog-api-key": "what-the-session-holds", "x-goog-api-client": "a-client/1.0", "X-Vertex-AI-LLM-Request-Type": "the session's"}
        assert call(g.base + "/v1beta/models/model-a:streamGenerateContent?alt=sse&key=what-the-session-holds", sent, headers=headers)[0] == 200
        assert call(g.base + "/v1/models/model-a:generateContent", sent, headers=headers)[0] == 200
        assert call(g.base + "/v1beta/models/model-a:countTokens", {"contents": body["contents"]}, headers=headers)[0] == 200
        base = "/projects/test-project/locations/us/publishers/google/models/model-a:"
        paths = [r["path"] for r in up.seen]
        assert paths == ["/v1beta1" + base + "streamGenerateContent?alt=sse", "/v1" + base + "generateContent", "/v1beta1" + base + "countTokens"], paths
        assert up.seen[0]["body"] == sent, "a request without a picture beside a tool's answer is passed on as it is"
        for r in up.seen:
            h = r["headers"]
            assert h["authorization"] == "Bearer " + TOKEN and h["x-goog-user-project"] == "quota-project" and "x-goog-api-key" not in h and h["x-goog-api-client"] == "a-client/1.0", h
            assert h["x-vertex-ai-llm-request-type"] == "shared" and h["x-vertex-ai-llm-shared-request-type"] == "priority", h
        # what gateway_vertex.py does for Gemini CLI: a picture beside a tool's answer is moved into the answer
        picture = {"inlineData": {"mimeType": "image/png", "data": "iVBORw0KGgo="}}
        turn = {"role": "user", "parts": [{"functionResponse": {"name": "read_file", "response": {"output": "a picture"}}}, picture]}
        assert call(g.base + "/v1beta/models/model-a:generateContent", dict(body, contents=body["contents"] + [turn]))[0] == 200
        moved = json.loads(up.seen[-1]["body"])["contents"][-1]["parts"]
        assert moved == [{"functionResponse": {"name": "read_file", "response": {"output": "a picture"}, "parts": [picture]}}], moved
        assert call(g.base + "/v1beta/models/model-a:generateContent", dict(body, tools=[{"googleSearch": {}}]))[0] == 403
        assert call(g.base + "/v1beta/models/model-b:generateContent", body)[0] == 403
        log = g.log()
        assert json.loads(log.split("gateway stops: ", 1)[1])["media_moved"] == 1 and TOKEN not in log, log
    was = dict(G.OPT)
    try:                                                 # the hosts, as gateway_vertex.py chooses them
        for location, host in (("global", "aiplatform.googleapis.com"), ("us", "aiplatform.us.rep.googleapis.com"), ("eu", "aiplatform.eu.rep.googleapis.com"),
                               ("europe-west4", "europe-west4-aiplatform.googleapis.com")):
            G.OPT["location"] = location
            assert G.vertex_host() == host, (location, G.vertex_host())
    finally:
        G.OPT.clear()
        G.OPT.update(was)


def test_vertex_chat_completions_go_to_the_openai_endpoint_with_the_publishers_name():
    with provider() as up, gateway("openai-chat", f"vertex:{up.port}", models="model-a,meta/model-m") as g:
        body = {"model": "model-a", "messages": [{"role": "user", "content": "hi"}], "tools": [{"type": "function", "function": {"name": "f"}}], "stream": True}
        assert call(g.base + "/v1/chat/completions", body, headers={"Authorization": "Bearer what-the-session-holds"})[0] == 200
        assert call(g.base + "/v1/chat/completions", dict(body, model="meta/model-m"))[0] == 200
        assert [r["path"] for r in up.seen] == ["/v1/projects/test-project/locations/global/endpoints/openapi/chat/completions"] * 2, [r["path"] for r in up.seen]
        sent = [json.loads(r["body"]) for r in up.seen]
        assert sent[0] == dict(body, model="google/model-a") and sent[1]["model"] == "meta/model-m", sent
        assert up.seen[0]["headers"]["authorization"] == "Bearer " + TOKEN
        assert call(g.base + "/v1/chat/completions", dict(body, model="google/model-a"))[0] == 403, "the session names its model as the run does"
        assert call(g.base + "/v1/chat/completions", dict(body, web_search_options={}))[0] == 403
        # Google's own settings of a chat call stand under `extra_body.google`, which is no name of the interface: refused
        status, _, text = call(g.base + "/v1/chat/completions", dict(body, extra_body={"google": {"thinking_config": {"include_thoughts": True}}}))
        assert status == 403 and b"name-extra_body" in text and b"chat_names" in text and len(up.seen) == 2, (status, text)
    # ... unless the provider's entry names it. Then what Google keeps and Google's filter are as in a Gemini call.
    with provider() as up, gateway("openai-chat", f"vertex:{up.port}", args=["--chat-names", "extra_body,google"]) as g:
        body = {"model": "model-a", "messages": [{"role": "user", "content": "hi"}]}
        low = [{"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_LOW_AND_ABOVE"}]
        passed = {"extra_body": {"google": {"thinking_config": {"include_thoughts": True}, "safety_settings": [{"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"}]}}}
        assert call(g.base + "/v1/chat/completions", dict(body, **passed))[0] == 200 and json.loads(up.seen[-1]["body"])["extra_body"] == passed["extra_body"]
        for what, more, name in (("content kept at the provider", {"extra_body": {"google": {"cached_content": "projects/p/locations/global/cachedContents/1"}}}, b"cachedContent"),
                                 ("the same, as a client library lays it into the call", {"google": {"cached_content": "cachedContents/1"}}, b"cachedContent"),
                                 ("thresholds that make the filter stricter", {"extra_body": {"google": {"safety_settings": low}}}, b"safetySettings"),
                                 ("the same under the other spelling", {"google": {"safetySettings": low}}, b"safetySettings"),
                                 ("settings that are no object", {"extra_body": [{"google": {"cached_content": "cachedContents/1"}}]}, b"extra_body-not-an-object"),
                                 ("another name, which the entry does not have", {"extra_body": {}, "enable_search": True}, b"name-enable_search")):
            status, _, text = call(g.base + "/v1/chat/completions", dict(body, **more))
            assert status == 403 and name in text, (what, status, text)
        assert len(up.seen) == 1 and json.loads(g.log().split("\n")[0].split("gateway starts: ", 1)[1])["chat_names"] == ["extra_body", "google"]


def test_vertex_has_no_responses_interface_and_the_gateway_says_so_at_once():
    with provider() as up:
        p, d = start("openai-responses", f"vertex:{up.port}")
        out = p.communicate(timeout=30)[0]
        assert p.returncode != 0 and "Vertex AI does not offer the OpenAI Responses interface" in out and not os.path.exists(os.path.join(d, "port")), (p.returncode, out)


# ------------------------------------------------------------------------------------------------ the gateway as a process
def test_the_gateway_stops_when_the_process_that_started_it_is_gone():
    with provider() as up:
        d = T.scratch("gateway_api_parent")
        # (the launcher goes when its gateway listens, however long that takes on a busy machine; a launcher that goes while
        # its gateway is still starting is in test_gateway_hardening.py, for the three gateways)
        code = (f"import os, subprocess, sys, time\n"
                f"p = subprocess.Popen([sys.executable, {os.path.join(SANDBOX, 'gateway_api.py')!r}, '--port-file', {os.path.join(d, 'port')!r}, '--log', {os.path.join(d, 'log')!r}, "
                f"'--models', 'model-a', '--api', 'anthropic', '--upstream', 'http://127.0.0.1:{up.port}', '--key-env', 'DFB_TEST_PROVIDER_KEY'])\n"
                f"print(p.pid, flush=True)\n"
                f"for _ in range(600):\n    if os.path.exists({os.path.join(d, 'port')!r}):\n        break\n    time.sleep(0.05)\n")
        parent = subprocess.run([sys.executable, "-c", code], env=dict(os.environ, DFB_TEST_PROVIDER_KEY=KEY), capture_output=True, text=True, timeout=60)
        pid = int(parent.stdout.split()[0])
        assert os.path.exists(os.path.join(d, "port")), parent.stderr[-500:]
        try:
            for _ in range(300):                         # it looks every two seconds whether its parent is still there (longer on a busy machine)
                if not T.alive(pid):
                    break
                time.sleep(0.1)
            assert not T.alive(pid), "the gateway went on after its parent had ended"
            assert "gateway stops: " in open(os.path.join(d, "log")).read()
        finally:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass


def test_the_command_line_the_benchmark_starts_the_gateway_with():
    """providers.helper() gives the command line of a session's gateway: it must be one this gateway takes."""
    with provider() as up:
        d = T.scratch("gateway_api_helper")
        p = {"name": "made-up", "apis": ["anthropic"], "url": f"http://127.0.0.1:{up.port}", "key_env": "DFB_TEST_PROVIDER_KEY", "auth_header": "x-api-key", "auth_prefix": "",
             "headers": {"X-Of-The-Provider": "yes"}}
        endpoint = {"gateway": {"also_models": ["model-also"], "whole_answers": True}}
        argv, env = providers.helper(p, "anthropic", "model-a", os.path.join(d, "port"), os.path.join(d, "log"), endpoint, ("model-f",))
        assert argv[1] == os.path.join(SANDBOX, "gateway_api.py") and env["GATEWAY_FALLBACK_MODELS"] == "model-f" and env["GATEWAY_WHOLE_ANSWERS"] == "1", argv
        process = subprocess.Popen(argv, env=dict(env, DFB_TEST_PROVIDER_KEY=KEY), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        try:
            for _ in range(300):
                if os.path.exists(os.path.join(d, "port")) or process.poll() is not None:
                    break
                time.sleep(0.05)
            assert os.path.exists(os.path.join(d, "port")), process.stderr.read()[-800:]
            port, secret = open(os.path.join(d, "port")).read().split()
            g = Gateway(process, d, port, secret)
            assert [ask(g, "anthropic", model=m)[0] for m in ("model-a", "model-also", "model-f", "model-b")] == [200, 200, 200, 403]
            h = up.seen[0]["headers"]
            assert h["x-api-key"] == KEY and h["x-of-the-provider"] == "yes", h
            assert "[fallback model]" in g.lines()[2]
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(20)
            process.stderr.close()
        argv, _ = providers.helper({"name": "vertex", "apis": ["gemini"], "credentials": "adc"}, "gemini", "model-a", "PORT", "LOG", {})
        assert argv[2:] == ["--port-file", "PORT", "--log", "LOG", "--models", "model-a", "--api", "gemini", "--upstream", "vertex"], argv
        # what a provider's entry names beyond the chat interface's own definition (docs/models.md, "Add a provider") reaches the gateway, and the gateway lets it through
        own = {"name": "made-up", "apis": ["openai-chat"], "url": f"http://127.0.0.1:{up.port}", "key_env": "DFB_TEST_PROVIDER_KEY", "chat_names": ["case", "top_k"], "chat_parts": ["video_url"]}
        argv, env = providers.helper(own, "openai-chat", "model-a", os.path.join(d, "port2"), os.path.join(d, "log2"), {})
        assert argv[argv.index("--chat-names") + 1] == "case,top_k" and argv[argv.index("--chat-parts") + 1] == "video_url", argv
        process = subprocess.Popen(argv, env=dict(env, DFB_TEST_PROVIDER_KEY=KEY), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        try:
            for _ in range(300):
                if os.path.exists(os.path.join(d, "port2")) or process.poll() is not None:
                    break
                time.sleep(0.05)
            assert os.path.exists(os.path.join(d, "port2")), process.stderr.read()[-800:]
            g = Gateway(process, d, *open(os.path.join(d, "port2")).read().split())
            video = {"messages": [{"role": "user", "content": [{"type": "video_url", "video_url": {"url": DATA}}]}]}
            assert ask(g, "openai-chat", more=dict(video, top_k=40))[0] == 200, "the names of the entry pass"
            status, _, text = ask(g, "openai-chat", more={"min_p": 0.1})
            said = json.loads(text)["error"]["message"]
            assert status == 403 and said.startswith("the chat interface's own definition has no such name") and said.endswith(": name-min_p") and "docs/models.md" in said, \
                ("another name does not, and the answer begins with what it is and says what to do", status, said)
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(20)
            process.stderr.close()


# ------------------------------------------------------------------------------------------------ the two agent programs' endpoints
def plan(agent, api, model="the-model", effort=None):
    a = agents.load(agent)
    return a, session.plan(a, api, a["endpoints"][api], model, "the task text", "/w/t000", {}, 180, agents.effort(a, effort), 400, [4, 68], "t000", False, [], {}, "45678",
                           "SECRETSECRET", 0.0)


def test_claude_code_is_pointed_at_the_gateway_as_an_anthropic_endpoint():
    a, (cmd, env, _) = plan("claude-code", "anthropic")
    assert agents.check(a) == [], agents.check(a)
    assert env["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:45678/SECRETSECRET" and env["ANTHROPIC_API_KEY"] == "none-the-gateway-holds-the-credentials", env
    assert not any(k in env for k in ("CLAUDE_CODE_USE_VERTEX", "ANTHROPIC_VERTEX_BASE_URL", "ANTHROPIC_AUTH_TOKEN")), sorted(env)
    _, (cmd_vertex, env_vertex, _) = plan("claude-code", "vertex")
    assert cmd == cmd_vertex, "the same command line as with Vertex AI: one agent, the six tools, no web tool"
    same = {k for k in env if k not in ("ANTHROPIC_BASE_URL", "ANTHROPIC_API_KEY", "SESSION_ENDS_AT")}
    assert all(env[k] == env_vertex[k] for k in same) and env["CLAUDE_CODE_DISABLE_AUTO_MEMORY"] == "1", "and the same settings: no memory"
    assert cmd[cmd.index("--tools") + 1] == "Bash,Read,Write,Edit,Glob,Grep" and "--tcp-connect" in cmd and cmd[cmd.index("--tcp-connect") + 1] == "45678"


def test_gemini_cli_is_pointed_at_the_gateway_as_a_gemini_endpoint_with_the_published_settings():
    a, (cmd, env, files) = plan("gemini-cli", "gemini", effort="HIGH")
    assert agents.check(a) == [], agents.check(a)
    assert env["GOOGLE_GEMINI_BASE_URL"] == "http://127.0.0.1:45678/SECRETSECRET" and env["GEMINI_API_KEY"] == "none-the-gateway-holds-the-credentials", env
    assert not any(k in env for k in ("GOOGLE_GENAI_USE_VERTEXAI", "GOOGLE_VERTEX_BASE_URL", "GOOGLE_API_KEY")), sorted(env)
    _, (cmd_vertex, _, files_vertex) = plan("gemini-cli", "vertex", effort="HIGH")
    assert cmd == cmd_vertex, "the same command line as with Vertex AI"
    (path, text), = files.items()
    settings, published = json.loads(text), json.loads(files_vertex[path])
    # The CLI must be told its method; everything else is the settings file of the published runs (a JSON file of an
    # endpoint is laid over the description's own, key by key: the endpoint names only what it adds).
    assert settings.pop("security") == {"auth": {"selectedType": "gemini-api-key"}}, "the CLI's headless mode refuses the method it would take from the environment"
    assert settings == published, "the settings of the Gemini API endpoint are no longer the published ones"
    assert "google_web_search" in settings["tools"]["exclude"] and "save_memory" in settings["tools"]["exclude"] and "invoke_agent" in settings["tools"]["exclude"]
    assert a["endpoints"]["gemini"]["gateway"] == {"whole_answers": True} == a["endpoints"]["vertex"]["gateway"]


if __name__ == "__main__":
    T.main(globals())
