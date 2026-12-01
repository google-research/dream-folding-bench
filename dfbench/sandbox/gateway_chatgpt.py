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
"""Model-API gateway of ONE sandboxed Codex session that runs on a ChatGPT login: the only network path out of the sandbox.

The Codex CLI inside the sandbox holds no credential. It is configured with a model provider of its own whose address is
this gateway (agents/codex/agent.json), and may open TCP connections to this one local port only (Landlock, see
llsandbox.py). This process runs OUTSIDE the sandbox, listens on 127.0.0.1:PORT and forwards exactly two kinds of request
to the backend the CLI itself uses when it is logged in with ChatGPT, adding the authorization of that login (the access
token and the account id of `auth.json`, which the CLI's own `codex login` wrote and keeps fresh):

    POST /<SECRET>/responses                       the model call (Responses API, streamed)
    GET  /<SECRET>/models?client_version=...       the model catalog the CLI reads when it starts

A model call is refused when it names another model than the session's (--models), when it declares a tool that the
provider would run (web search, image generation, code interpreter, file search, remote MCP ...: anything but functions
and custom tools, which the CLI runs on this machine), or when its body cannot be read (compressed). Anything else (other
paths, the WebSocket transport, CONNECT) gets 403. Nothing of a request or an answer is changed, except: the
authorization is added, and of the head of an answer only what a client needs is passed on (PASS_ON: not the backend's
cookies, and not what it says about the account that pays).

WHAT WAS ADDED to this gateway after the published runs (the code is otherwise the code they were made with;
tests/parity/test_code_parity.py lists every changed place with its reason). A session has a shell and knows its
gateway's address, so it can send this gateway any bytes; the additions close what a session could have asked for by
hand, and the CLI's own requests pass as they did (tests/test_gateway_chatgpt.py holds the forms the published sessions
sent). This gateway cannot be tried here with its own program and backend: what it adds is tried against a stand-in.
  1. a model call is looked into by the rule of the newer gateway (gateway_api.py, provider_side, for the Responses
     interface), which includes provider_tools() below and refuses besides: a picture or a file given as an address
     for the provider to fetch, a prompt kept at the provider, a list of tools written in any other way than the CLI
     writes it (one object, a name in another spelling, a list in an item of another kind);
  2. a body is read strictly: a name twice in one object is no JSON (the backend might take the first `model` or
     `tools`, where this gateway took the last); a model must be a name, and a body that names models besides, for the
     backend to go on with, must name served ones;
  3. a request is read by the readers of gateway_api.py, the same for the three gateways: a body of at most the one
     limit however it is sent, a bounded number of requests at a time, and no word of a request with a line break in
     it (the method, the path, a header), which would have become a line of the session's own in the request sent on
     and in the log;
  4. a path says `?client_version=...` with the question for the model catalog, and nothing else; the gateway itself
     says that a body is JSON, and a header that names another method or a compressed body is not passed on;
  5. the log says why an answer ended if not in the ordinary way (`finish REASON`), read from the STRUCTURE of the
     answer as in the other gateways (gateway_api.py, Marks); its first line names the gateway and the form of the
     log, and refused requests get a limited number of lines;
  6. what the provider has kept is refused with what it would fetch: a file or a picture named by an id, an earlier
     answer, a conversation, an item by reference, a call that is to go on in the background (the same rule; the
     published sessions sent none of these: every item of their own session files passes it);
  7. of the head of an answer the session gets what a client needs and no more (PASS_ON): the backend sends the
     subscription's used share, plan and credit with every answer, and all of it was passed on; a line of the log
     holds the address of a call without the session's secret, and the port file, which holds the secret, is for the
     examiner's account alone; `Expect` and `Trailer` of a request are not passed on; and who started the gateway is
     asked when the program begins, not when it listens. A launcher may say its own process number in GATEWAY_STARTER:
     where that process is not among the gateway's ancestors when it begins, the gateway ends at once and serves
     nothing (gateway_api.py, stop_if_starter_gone).
The question for the model catalog is passed on to the backend as before: its answer names all the backend's models, and
a call for any but the session's is refused all the same.

A request is sent again and again while no answer has begun (up to 25 minutes): when the connection fails, when the
backend is busy (5xx, 429), and when the account's usage limit is reached. In the last case the request is kept back
until the limit is lifted (a reset credit, or the window's own reset), so that the session
only waits; after the 25 minutes the backend's answer is passed on as it is.

    gateway_chatgpt.py --port-file F [--secret S] [--log F] [--models M1,M2] [--auth-file A] [--upstream URL]
                                                         prints nothing; writes "PORT SECRET" to F when it listens
Stops when its parent process dies (the launcher), or on SIGTERM; with GATEWAY_STARTER (above, 7) does not begin when its
launcher is gone already. Tokens are never written to the log or to a dump.
"""
import os

PARENT = os.getppid()                                # ADDED: who started this program, asked before anything else is read in (main(): its end is watched for)
import argparse                                      # noqa: E402
import asyncio                                       # noqa: E402
import json                                          # noqa: E402
import secrets                                       # noqa: E402
import signal                                        # noqa: E402
import ssl                                           # noqa: E402
import time                                          # noqa: E402
import urllib.parse                                  # noqa: E402

UPSTREAM = "https://chatgpt.com/backend-api/codex"
OPT = {"models": None, "auth": os.path.expanduser(os.environ.get("CODEX_AUTH_FILE") or "~/.codex/auth.json"), "upstream": UPSTREAM}
RESEND_FOR = 25 * 60                                 # seconds a request is sent again and again while no answer begins
HEAD_WAIT = 10 * 60                                  # seconds the backend may take until its answer begins
LIMIT_WAIT = 30                                      # seconds between two tries while the account's usage limit is reached
BUSY_STEP = 5                                        # seconds (times the number of tries, at most a minute) between two tries otherwise
RUN_HERE = {"function", "custom"}                    # kinds of tool the CLI runs itself; "namespace" is a group of tools
# Never passed on: the session's credentials and what belongs to one connection, as always; and, ADDED after the published
# runs, what would have the backend read the request as something else than the JSON this gateway checked, and `Expect`
# and `Trailer` (the notice a backend sends before its answer to `Expect: 100-continue` was taken for the answer, and the
# call logged as `-> 100`, which the rule for sessions that are run again does not count as answered).
DROP = {"host", "authorization", "chatgpt-account-id", "connection", "proxy-connection", "keep-alive", "transfer-encoding", "content-length",
        "proxy-authorization", "te", "upgrade", "accept-encoding", "cookie", "x-api-key", "openai-organization", "openai-project",
        "content-encoding", "content-type", "x-http-method-override", "x-http-method", "x-method-override", "expect", "trailer"}
# ADDED after the published runs: what of the head of an answer is passed on to the session, and nothing else. It is what a
# client needs to read the answer, and what the CLI reads about the answer itself: which model served it, whether it was
# held back for a safety check, the state of its turn, the version of the model list, the ids by which a call is found
# again. The backend sends more with every answer (the names were read off answers it gave): the subscription's used share
# and the times its windows end, its plan and its credit. That is the account that pays, and what a session's program gets
# it writes into the session's own records, which are published with the session. (Every header but the cookies was passed on.)
PASS_ON = {"content-type", "content-length", "transfer-encoding", "content-encoding", "cache-control", "date", "retry-after", "etag", "openai-model", "x-reasoning-included",
           "x-models-etag", "x-codex-turn-state", "x-codex-safety-buffering-enabled", "x-codex-safety-buffering-faster-model", "x-request-id", "x-oai-request-id", "cf-ray"}
STATS = {"requests": 0, "refused": 0, "bytes_up": 0, "bytes_down": 0}
_auth = {"mtime": None, "token": None, "account": None}


def authorization(again=False):
    """-> (access token, account id) of the ChatGPT login; read again when the file has changed (the CLI renews its tokens)."""
    m = os.stat(OPT["auth"]).st_mtime
    if again or m != _auth["mtime"] or not _auth["token"]:
        with open(OPT["auth"]) as f:
            tokens = (json.load(f).get("tokens") or {})
        if not tokens.get("access_token") or not tokens.get("account_id"):
            raise RuntimeError("the login file holds no ChatGPT login (run `codex login`)")
        _auth.update(mtime=m, token=tokens["access_token"], account=tokens["account_id"])
    return _auth["token"], _auth["account"]


def provider_tools(request):
    """-> the kinds of tool in a model call that the CLI does not run itself (sorted). Tools are declared in `tools` and,
    by this CLI, in input items of the type `additional_tools`; a `namespace` groups tools."""
    found = set()

    def walk(tools):
        for t in tools if isinstance(tools, list) else []:
            kind = t.get("type") if isinstance(t, dict) else None
            if kind == "namespace":
                walk(t.get("tools"))
            elif kind not in RUN_HERE:
                found.add(str(kind))
    walk(request.get("tools"))
    for item in request.get("input") if isinstance(request.get("input"), list) else []:
        if isinstance(item, dict) and item.get("type") == "additional_tools":
            walk(item.get("tools"))
    return sorted(found)


async def _read_head(reader):
    head = await reader.readuntil(b"\r\n\r\n")
    lines = head.decode("latin-1").split("\r\n")
    first = lines[0].split(" ", 2)
    headers = []
    for ln in lines[1:]:
        if ln:
            k, _, v = ln.partition(":")
            headers.append((k.strip(), v.strip()))
    return first, headers


def _api():
    """ADDED after the published runs (see "WHAT WAS ADDED" above): the newer gateway, whose rule, readers of a request, reader
    of an answer and log this gateway uses. Loaded when first needed (that module reads this one)."""
    try:
        from . import gateway_api
    except ImportError:                              # started as a program: this file's directory is on the path
        import gateway_api
    return gateway_api


def _refuse(writer, code, msg):
    STATS["refused"] += 1
    body = json.dumps({"error": {"message": msg}}).encode()
    writer.write(f"HTTP/1.1 {code} Refused\r\nContent-Type: application/json\r\nContent-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode() + body)


def _note(log, text):
    _api().note(log, text)                           # (one log for the three gateways: lines of refused requests are limited there)


async def handle(reader, writer, secret, log):
    t0 = time.time()
    what = "?"
    try:
        api = _api()
        method, target, headers = await asyncio.wait_for(api.read_head(reader), 60)      # (read strictly: no line break of the session's in a word of it)
        what, target = api.first_words(method, target, secret)                           # CHANGED: the log's words are made when the secret is cut off the address
        if target is None:
            _refuse(writer, 403, "not allowed"); return
        path, _, query = target.partition("?")
        hl = {k.lower(): v for k, v in headers}
        if hl.get("upgrade", "").lower() == "websocket":
            what += " !! websocket"
            _refuse(writer, 403, "this gateway forwards HTTP calls only"); return
        body = b""
        if (method, path) == ("POST", "/responses"):
            body = await asyncio.wait_for(api.read_body(reader, headers), 300)      # (at most the limit of the three gateways, however it is sent)
            if hl.get("content-encoding", "identity").lower() not in ("", "identity"):
                what += " !! body not readable"
                _refuse(writer, 415, "this gateway reads a model call as plain JSON only (switch request compression off)"); return
            try:                                     # CHANGED: read strictly, and looked into by the newer gateway's rule (it includes provider_tools above)
                request = api.strictly(body or b"{}")
                named = api.models_named("openai-responses", request, request.get("model"))      # (the model, and models a body may name for the provider to go on with)
                foreign = api.provider_side("openai-responses", request)
            except (ValueError, AttributeError, RecursionError):
                _refuse(writer, 400, "the body is not JSON"); return
            request = None                           # (a call may take minutes: the objects it was read into are not kept that long)
            if OPT["models"] and not all(isinstance(x, str) and x in OPT["models"] for x in named):
                what += " !! model not served"
                _refuse(writer, 403, f"this session's gateway serves {', '.join(sorted(OPT['models']))} only"); return
            if foreign:
                what += f" !! provider tool {foreign}"
                _refuse(writer, 403, f"tools run by the provider are switched off in this session: {', '.join(foreign)}"); return
        elif (method, path) != ("GET", "/models"):
            _refuse(writer, 403, "this gateway forwards the model calls and the model catalog of the session only"); return
        if query and not (method == "GET" and api.CODEX_QUERY.fullmatch(query)):      # ADDED: the address says what the CLI says there, and nothing else
            what += " [refused: the address says more than ?client_version=...]"
            _refuse(writer, 400, "this gateway passes nothing on in an address but `?client_version=...` of the model catalog"); return
        up = urllib.parse.urlsplit(OPT["upstream"])
        secure = up.scheme == "https"
        dump, dump_n = os.environ.get("GATEWAY_DUMP") if method == "POST" else None, 0
        if dump:                                     # for finding faults only: what is sent (it holds no authorization) ...
            STATS["dumped"] = dump_n = STATS.get("dumped", 0) + 1
            with open(os.path.join(dump, f"{dump_n:04d}.request.json"), "wb") as f:
                f.write(body)
        # The request is sent until an answer begins (see the head of this file). As long as nothing of an answer has reached the
        # session, sending it again costs the session only time, which counts against its own limit.
        resent, renewed, held, status, head_lines, rest = 0, 0, False, None, [], b""
        while True:
            token, account = await asyncio.get_event_loop().run_in_executor(None, authorization, renewed > 0)
            out = [f"{method} {up.path.rstrip('/')}{path}{('?' + query) if query else ''} HTTP/1.1", f"Host: {up.netloc}",
                   f"Authorization: Bearer {token}", f"chatgpt-account-id: {account}", "Connection: close"]
            if method == "POST":
                out += [f"Content-Length: {len(body)}", "Content-Type: application/json"]
            out += [f"{k}: {v}" for k, v in headers if k.lower() not in DROP]
            again, text, uw, rest = None, "", None, b""
            try:
                ur, uw = await asyncio.open_connection(up.hostname, up.port or (443 if secure else 80), ssl=ssl.create_default_context() if secure else None,
                                                       limit=1 << 20)
                uw.write(("\r\n".join(out) + "\r\n\r\n").encode("latin-1") + body)
                await uw.drain()
                (_, code, *_), head_lines = await asyncio.wait_for(_read_head(ur), HEAD_WAIT)
                status = int(code)
                if status in (401, 429, 500, 502, 503, 504):             # an answer that is no answer: read it whole (it is short)
                    rest = await asyncio.wait_for(ur.read(1 << 16), 30)
                    text = rest.decode("utf-8", "replace")
                    if status == 401:
                        again = "authorization refused" if renewed < 2 else None
                        renewed += 1
                    elif "usage_limit_reached" in text or "usage limit" in text.lower():
                        again = "usage limit reached"
                    else:
                        again = f"busy ({status})"
            except (ConnectionError, asyncio.IncompleteReadError, asyncio.LimitOverrunError, asyncio.TimeoutError, ssl.SSLError, OSError, ValueError) as ex:
                again, status = type(ex).__name__, None
            if again is None:
                break
            resent += 1
            STATS["resent"] = STATS.get("resent", 0) + 1
            if again == "usage limit reached" and not held:
                held = True
                STATS["held_for_limit"] = STATS.get("held_for_limit", 0) + 1
                _note(log, f"{time.time() - t0:6.1f}s hold: the account's usage limit is reached; the request is kept back")
            if time.time() - t0 > RESEND_FOR or (resent > 40 and not held):
                what += f" !! {again} after {resent} tries"
                if status is not None:                 # let the session see what the backend says
                    break
                _refuse(writer, 502, "the model endpoint does not answer"); return
            try:
                if uw is not None:
                    uw.close()
            except Exception:
                pass
            await asyncio.sleep(LIMIT_WAIT if held else min(60, BUSY_STEP * resent))
        STATS["requests"] += 1
        STATS["bytes_up"] += len(body)
        used = next((v for k, v in head_lines if k.lower() == "x-codex-primary-used-percent"), None)
        if used is not None:
            STATS["limit_used_percent"] = used
        head = f"HTTP/1.1 {status} {'OK' if status == 200 else 'Status'}\r\n" + "".join(f"{k}: {v}\r\n" for k, v in head_lines if k.lower() in PASS_ON) + "Connection: close\r\n\r\n"
        # From here on the answer has begun. It is passed on as it comes; if the session closes the stream (the CLI does so when
        # it has what it needs) or the gateway is stopped with the session, that is no failure of the endpoint, and the log says
        # so. Only the endpoint breaking the answer off is logged as a failure (no " -> ").
        n, first, broken, note = len(rest), rest, None, ""
        hd = {k.lower(): v for k, v in head_lines}
        length = int(hd["content-length"]) if hd.get("content-length", "").isdigit() else None
        chunked, tail = "chunked" in hd.get("transfer-encoding", "").lower(), rest[-7:]
        marks = api.Marks("openai-responses")        # ADDED: why the answer ended, read from its structure as it passes (the log's `finish`, as in the other gateways)
        marks.feed(head.encode("latin-1") + rest)
        base = what
        what = base + f" -> {status} (the gateway stopped while the answer was passing)"
        try:
            writer.write(head.encode("latin-1") + rest)
            await writer.drain()
        except ConnectionError:
            note = " (the session closed the stream)"
        while not note:
            try:
                chunk = await ur.read(65536)
            except (ConnectionError, asyncio.IncompleteReadError, ssl.SSLError, OSError) as ex:
                broken = type(ex).__name__
                break
            if not chunk:
                break
            if len(first) < 4096:
                first += chunk
            n += len(chunk)
            marks.feed(chunk)
            tail = (tail + chunk)[-7:]
            try:
                writer.write(chunk)
                await writer.drain()
            except ConnectionError:
                note = " (the session closed the stream)"
        if not broken and not note and ((length is not None and n < length) or (chunked and tail[-5:] != b"0\r\n\r\n")):
            broken = "the answer ended early"              # the connection was closed before the answer was complete
        STATS["bytes_down"] += n
        uw.close()
        STATS[f"status_{status}"] = STATS.get(f"status_{status}", 0) + 1
        if broken:
            what = base + f" !! {broken} after {n} bytes of the answer"
        else:
            what = (base + f" -> {status}, {n} bytes" + (f" (sent {resent + 1} times)" if resent else "") + (f", limit used {api._safe(used, 8)}%" if used is not None else "")
                    + (f", finish {marks.read()[2]}" if marks.read()[2] else "") + note)
        if dump:                                     # ... and how the answer began
            with open(os.path.join(dump, f"{dump_n:04d}.answer.txt"), "wb") as f:
                f.write(head.encode("latin-1") + first[:4096])
    except _api().Unfit as ex:                       # ADDED: not in the form the gateways read, or too large: refused, and nothing of it kept
        what += f" [refused: {ex.mark}]"
        _refuse(writer, ex.status, ex.words)
    except (asyncio.IncompleteReadError, ConnectionError, asyncio.TimeoutError) as ex:
        what += f" !! {type(ex).__name__}"
    except Exception as ex:                          # never crash the gateway
        what += f" !! {type(ex).__name__}: {_api()._safe(str(ex), 200)}"
        try:
            _refuse(writer, 502, "gateway error")
        except Exception:
            pass
    finally:
        try:
            await writer.drain()
            writer.close()
        except Exception:
            pass
        _note(log, f"{time.time() - t0:6.1f}s {what}")


async def main():
    _api().stop_if_starter_gone(PARENT, "gateway_chatgpt.py")     # ADDED: a launcher that says its number (GATEWAY_STARTER) and is gone already ends this program at once
    ap = argparse.ArgumentParser()
    ap.add_argument("--port-file", required=True)
    ap.add_argument("--secret", default=None)
    ap.add_argument("--log", default=None)
    ap.add_argument("--models", default="", help="serve these models only (comma-separated)")
    ap.add_argument("--auth-file", default=OPT["auth"], help="the login file of the Codex CLI (default: $CODEX_AUTH_FILE or ~/.codex/auth.json)")
    ap.add_argument("--upstream", default=os.environ.get("CODEX_GATEWAY_UPSTREAM") or UPSTREAM, help="the backend (another one only for tests)")
    a = ap.parse_args()
    OPT.update(models={x for x in a.models.split(",") if x} or None, auth=os.path.expanduser(a.auth_file), upstream=a.upstream)
    secret = a.secret or secrets.token_hex(16)
    authorization()                                  # fail early if there is no login
    api = _api()
    api.started(a.log, "gateway_chatgpt.py", models=sorted(OPT["models"] or []))
    server = await asyncio.start_server(api.at_once(lambda r, w: handle(r, w, secret, a.log), a.log, STATS), "127.0.0.1", 0, limit=1 << 16)
    api.listening(a.port_file, server.sockets[0].getsockname()[1], secret)      # CHANGED: the file with the secret is for the examiner's account alone
    parent = PARENT                                  # CHANGED: as it was when this program began (a launcher that ended while the gateway was starting went unnoticed)
    loop = asyncio.get_event_loop()
    stop = asyncio.Event()
    for s in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(s, stop.set)

    async def watch():
        while os.getppid() == parent and not stop.is_set():
            await asyncio.sleep(2)
        stop.set()
    asyncio.ensure_future(watch())
    await stop.wait()
    server.close()
    _note(a.log, f"gateway stops: {json.dumps(STATS)}")


if __name__ == "__main__":
    asyncio.run(main())
