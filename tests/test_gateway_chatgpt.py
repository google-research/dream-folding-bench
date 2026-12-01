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
"""The gateway of a Codex session against a stand-in for the backend: no account and no network are needed.

    python -m pytest tests/test_gateway_chatgpt.py        or        python tests/test_gateway_chatgpt.py

A local server plays the backend and answers as the real one can: at once; "usage limit reached" twice and then well;
busy once; "authorization refused" until the login file holds a newer token; a connection closed without a word; an
answer broken off in the middle. The login is a made-up file of the test. Checked: the session's call arrives with the
login's authorization (and only through the gateway), the session gets the answer whole and without the backend's
cookie, a kept-back request is answered once the limit is lifted, the log tells an answered call from a failed one in
the form the reports read, and the token is in nothing the session or the log receives. Then what the gateway refuses
by itself, so that it never reaches the backend: another model, every tool the provider would run (also inside the
CLI's own tool list), a call it cannot read, the WebSocket transport, other paths of the backend, a wrong address.
(What a session could send by hand in other ways of writing a request, and the whole form of the CLI's own call, are
in test_gateway_hardening.py, for the three gateways alike.)
"""
import http.server
import json
import os
import socket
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
TOKEN, NEWER, ACCOUNT = "TEST-TOKEN-0123456789", "TEST-TOKEN-NEWER-9876", "account-0000"
GOOD = 'event: response.completed\ndata: {"type":"response.completed"}\n\n'
SEEN, COUNT = [], {}


class Backend(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def answer(self, status, body, kind="application/json"):
        self.send_response(status)
        for k, v in (("Content-Type", kind), ("Content-Length", str(len(body))), ("Set-Cookie", "backend-cookie=1"), ("x-codex-primary-used-percent", "37"),
                     ("Connection", "close")):
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        SEEN.append(dict(path=self.path, auth=self.headers.get("Authorization"), account=self.headers.get("chatgpt-account-id"), cookie=self.headers.get("Cookie")))
        self.answer(200, b'{"models":[{"slug":"model-a"}]}')

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        case = json.loads(body).get("case")
        n = COUNT[case] = COUNT.get(case, 0) + 1
        SEEN.append(dict(path=self.path, case=case, n=n, auth=self.headers.get("Authorization"), account=self.headers.get("chatgpt-account-id"), cookie=self.headers.get("Cookie")))
        if case == "limit" and n <= 2:
            self.answer(429, json.dumps({"error": {"type": "usage_limit_reached", "message": "The usage limit has been reached"}}).encode())
        elif case == "busy" and n == 1:
            self.answer(503, b'{"error":{"message":"overloaded"}}')
        elif case == "unauthorized" and self.headers.get("Authorization") != "Bearer " + NEWER:
            self.answer(401, b'{"error":{"message":"token expired"}}')
        elif case == "drop" and n == 1:
            self.close_connection = True
            self.connection.close()
        elif case == "cut":                                              # an answer that begins and is broken off
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", "100000")
            self.end_headers()
            self.wfile.write(b"data: the beginning\n\n")
            self.wfile.flush()
            self.close_connection = True
            self.connection.shutdown(2)
        else:
            self.answer(200, GOOD.encode(), "text/event-stream")


def call(url, body=None, method="POST", headers=None, raw=None):
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    req = urllib.request.Request(url, data=data, method=method,
                                 headers=dict({"Content-Type": "application/json", "Authorization": "Bearer what-the-session-holds", "Cookie": "session-cookie=1"}, **(headers or {})))
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, r.read().decode(errors="replace"), str(r.headers)
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(errors="replace"), str(e.headers)
    except Exception as e:                                                # the answer broke off
        return 0, type(e).__name__, ""


class Gateway:
    """The gateway as a session starts it, with a made-up login, the stand-in as its backend, and its waits shortened
    (they are 30 seconds and more)."""

    def __enter__(self):
        del SEEN[:]
        COUNT.clear()
        self.dir = T.scratch("gateway_chatgpt")
        self.login = os.path.join(self.dir, "login.json")
        with open(self.login, "w") as f:
            json.dump({"tokens": {"access_token": TOKEN, "account_id": ACCOUNT}}, f)
        self.backend = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Backend)
        threading.Thread(target=self.backend.serve_forever, daemon=True).start()
        pf, self.log = os.path.join(self.dir, "port"), os.path.join(self.dir, "log")
        start = f"import sys, asyncio; sys.path.insert(0, {SANDBOX!r}); import gateway_chatgpt as g; g.LIMIT_WAIT = 1; g.BUSY_STEP = 0.2; asyncio.run(g.main())"
        self.process = subprocess.Popen([sys.executable, "-c", start, "--port-file", pf, "--log", self.log, "--models", "model-a", "--auth-file", self.login,
                                         "--upstream", f"http://127.0.0.1:{self.backend.server_address[1]}/backend-api/codex"],
                                        env=dict(os.environ, CODEX_AUTH_FILE=self.login, PYTHONDONTWRITEBYTECODE="1"))
        for _ in range(300):
            if os.path.exists(pf) or self.process.poll() is not None:
                break
            time.sleep(0.1)
        assert os.path.exists(pf), "the gateway did not start"
        with open(pf) as f:
            self.port, secret = f.read().split()
        self.base = f"http://127.0.0.1:{self.port}/{secret}"
        self.secret = secret
        return self

    def __exit__(self, *a):
        self.process.terminate()
        self.process.wait(30)
        self.backend.shutdown()
        self.backend.server_close()

    def logged(self):
        with open(self.log) as f:
            return f.read()


def ask(case):
    return {"model": "model-a", "stream": True, "case": case, "input": []}


def test_the_gateway_holds_the_login_and_waits_out_the_limit():
    with Gateway() as gw:
        status, text, head = call(f"{gw.base}/models?client_version=1", method="GET")
        assert status == 200 and "model-a" in text, f"the model catalog is served: {status} {text[:100]}"
        assert SEEN[-1]["path"] == "/backend-api/codex/models?client_version=1", f"... to the backend's path, with the query: {SEEN[-1]['path']}"
        status, text, head = call(f"{gw.base}/responses", ask("ok"))
        assert status == 200 and text == GOOD, f"a model call is answered whole: {status} {text[:100]!r}"
        assert SEEN[-1]["auth"] == "Bearer " + TOKEN and SEEN[-1]["account"] == ACCOUNT, f"the backend got the login's authorization, not the session's: {SEEN[-1]}"
        assert SEEN[-1]["cookie"] is None, f"the session's cookie is not sent on: {SEEN[-1]['cookie']}"
        assert "backend-cookie" not in head, f"the backend's cookie is not passed to the session: {head[:200]}"
        assert "x-codex-primary-used-percent" not in head.lower() and "content-type: text/event-stream" in head.lower(), \
            f"what the backend says of the subscription that pays (its used share) is not passed to the session; what a client needs is: {head[:300]}"
        t0 = time.time()
        status, text, head = call(f"{gw.base}/responses", ask("limit"))
        assert status == 200 and text == GOOD and COUNT["limit"] == 3 and time.time() - t0 >= 2, \
            f"a call kept back while the usage limit is reached is answered once it is lifted, and only with the good answer: {status}, sent {COUNT.get('limit')} times in {time.time() - t0:.1f} s: {text[:120]!r}"
        status, text, head = call(f"{gw.base}/responses", ask("busy"))
        assert status == 200 and text == GOOD and COUNT["busy"] == 2, f"a busy backend is asked again: {status}, sent {COUNT.get('busy')} times: {text[:120]!r}"
        status, text, head = call(f"{gw.base}/responses", ask("drop"))
        assert status == 200 and text == GOOD and COUNT["drop"] == 2, f"a connection closed without an answer is tried again: {status}, sent {COUNT.get('drop')} times"
        was = os.stat(gw.login)                                           # the CLI has renewed its token, and the file looks unchanged to the gateway
        with open(gw.login, "w") as f:
            json.dump({"tokens": {"access_token": NEWER, "account_id": ACCOUNT}}, f)
        os.utime(gw.login, ns=(was.st_atime_ns, was.st_mtime_ns))
        status, text, head = call(f"{gw.base}/responses", ask("unauthorized"))
        assert status == 200 and text == GOOD and SEEN[-1]["auth"] == "Bearer " + NEWER, f"a refused authorization is tried again with the login file read anew: {status} {SEEN[-1]['auth']}"
        status, text, head = call(f"{gw.base}/responses", ask("cut"))
        assert status == 0 or "response.completed" not in text, f"an answer broken off by the backend reaches the session as broken: {status} {text[:60]}"
        time.sleep(0.5)
        lines = [ln for ln in gw.logged().split("\n") if " POST " in ln]
        answered, failed = [ln for ln in lines if " -> 200" in ln], [ln for ln in lines if " -> " not in ln]
        assert len(answered) == 5 and len(failed) == 1, "the log: five calls answered, one failed (the form the reports count)\n" + "\n".join(lines)
        assert any("(sent 3 times)" in ln and "limit used 37%" in ln for ln in answered), "the log says how often a call was sent and how much of the limit is used\n" + "\n".join(answered)
        assert "hold: the account's usage limit is reached" in gw.logged(), "the log notes that a call was kept back"
        assert TOKEN not in gw.logged() and NEWER not in gw.logged(), "no token in the log"


def test_what_the_gateway_refuses_never_reaches_the_backend():
    with Gateway() as gw:
        inner = {"type": "additional_tools", "role": "developer", "tools": [{"type": "namespace", "name": "functions", "tools": [{"type": "web_search"}]}]}
        own = [{"type": "function", "name": "shell"}, {"type": "custom", "name": "apply_patch"}, {"type": "namespace", "name": "functions", "tools": [{"type": "function", "name": "x"}]}]
        s = socket.create_connection(("127.0.0.1", int(gw.port)), timeout=30)       # the WebSocket transport the CLI prefers with its built-in provider
        s.sendall(f"GET /{gw.secret}/responses HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: Upgrade\r\nUpgrade: websocket\r\nSec-WebSocket-Version: 13\r\nSec-WebSocket-Key: AAAAAAAAAAAAAAAAAAAAAA==\r\n\r\n".encode())
        ws = s.recv(200).decode(errors="replace")
        s.close()
        base = ask("ok")
        checks = [
            ("another model of the same provider", call(f"{gw.base}/responses", dict(base, model="model-b")), 403),
            ("the provider's web search as a tool", call(f"{gw.base}/responses", dict(base, tools=[{"type": "web_search"}])), 403),
            ("the provider's image generation as a tool", call(f"{gw.base}/responses", dict(base, tools=[{"type": "image_generation"}])), 403),
            ("the provider's code interpreter as a tool", call(f"{gw.base}/responses", dict(base, tools=[{"type": "code_interpreter", "container": {"type": "auto"}}])), 403),
            ("a remote MCP server as a tool", call(f"{gw.base}/responses", dict(base, tools=[{"type": "mcp", "server_label": "x", "server_url": "https://example.invalid/mcp"}])), 403),
            ("a provider's tool among the program's own", call(f"{gw.base}/responses", dict(base, tools=own + [{"type": "file_search"}])), 403),
            ("web search inside the CLI's own tool list", call(f"{gw.base}/responses", dict(base, input=[inner])), 403),
            ("an earlier answer kept at the provider", call(f"{gw.base}/responses", dict(base, previous_response_id="resp_0123")), 403),
            ("a file kept at the provider, named by its id",
             call(f"{gw.base}/responses", dict(base, input=[{"type": "message", "role": "user", "content": [{"type": "input_file", "file_id": "file-0123"}]}])), 403),
            ("a compressed call (the gateway could not read it)", call(f"{gw.base}/responses", raw=b"\x28\xb5\x2f\xfd\x00", headers={"Content-Encoding": "zstd"}), 415),
            ("a call that is not JSON", call(f"{gw.base}/responses", raw=b"not json"), 400),
            ("the WebSocket transport", (int(ws.split(" ")[1]) if ws.startswith("HTTP/1.1 ") else 0, ws, ""), 403),
            ("the account's usage through the gateway", call(f"{gw.base}/wham/usage", method="GET"), 403),
            ("the old compaction path", call(f"{gw.base}/responses/compact", base), 403),
            ("a path that climbs out of the backend's", call(f"{gw.base}/../wham/usage", base), 403),
            ("the right path without the session's secret", call(f"http://127.0.0.1:{gw.port}/wrong/responses", base), 403),
        ]
        wrong = [f"{what}: {status}, expected {want}: {text[:160]!r}" for what, (status, text, _), want in checks if status != want]
        assert not wrong, "\n".join(wrong)
        assert not SEEN, f"what the gateway refuses is not sent to the backend: {SEEN}"
        assert not [what for what, (status, text, head), _ in checks if TOKEN in text or TOKEN in head], "the token is in no answer"
        status, text, head = call(f"{gw.base}/responses", dict(base, tools=own))
        assert status == 200 and text == GOOD and len(SEEN) == 1, f"the tools the program runs itself are passed: {status} {text[:100]!r}"
        time.sleep(0.3)
        log = gw.logged()
        assert "!! model not served" in log and "!! provider tool ['web_search']" in log and "!! websocket" in log and "!! body not readable" in log, log
        assert TOKEN not in log


if __name__ == "__main__":
    T.main(globals())
