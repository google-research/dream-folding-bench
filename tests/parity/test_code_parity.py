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
"""Is the code that defines the measurement the code the published runs were made with?

    python tests/parity/test_code_parity.py PATH_OF_THE_EARLIER_REPOSITORY        (or DFB_EARLIER_REPOSITORY=... python -m pytest tests/parity)

The sandbox, the gateways of the published runs, the scorer, the evaluators, the viewer, the reading of what agent
programs print, the watcher of a session's workspace and the scoring of a run were carried over from the earlier code
(the research code of the published results). Their comments were brought up to date; their CODE must not have changed,
but for the differences listed here with their reasons (the layout's paths; the watch over a workspace follows no link,
measures it to a bounded depth, keeps versions within a budget, and takes its last look after the session is over; the
versions of a model that are scored are bounded; the record of a Codex session is read without following a link; the
gateways and the proxy hardened, the proxy's log bounded; more refused by the filter of the sandbox, its core limit
after the machine, and three options added to it). For every such module, and for every such function that now lives in
another module, the syntax tree without comments and documentation strings is compared with the earlier one. The
differences are listed here, each with its reason, and applied to the earlier text before the comparison; anything else
is a failure, and so is a listed difference whose earlier text is no longer there.
Skipped when the earlier repository is not on this machine (it is not part of this one).
"""
import ast
import os
import sys

NEW = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OLD = os.environ.get("DFB_EARLIER_REPOSITORY") or ""           # run as a program, the first argument names it instead (below)

# The gateway to Vertex AI of the published runs, hardened (the top of dfbench/sandbox/gateway_vertex.py says what was added and
# why). The agent programs' own requests pass as they did: tests/test_gateway_vertex.py and tests/test_gateway_hardening.py hold
# the forms they send. Everything else of it is the code the published runs were made with.
HARDENED = [
    ("""import argparse
import asyncio
import json
import os
import re
""", """import os
PARENT = os.getppid()
import argparse
import asyncio
import json
import re
""", "who started the gateway is asked before anything else is read in, not when the gateway listens: a launcher that ended while its gateway was still starting was never "
     "seen to end, and the gateway stayed (main() watches for the end of this process)"),
    ("""OPT = {"models": None, "project": None, "location": "global", "tier": None, "fallback": set(), "whole": False}""",
     """OPT = {"models": None, "project": None, "location": "global", "tier": None, "fallback": set(), "whole": False, "claude_project": None, "claude_location": "global"}""",
     "the project and the location of a Claude call are the gateway's own too (they were what the call named)"),
    (r"""TIER_RE = re.compile(rb'"trafficType"\s*:\s*"([A-Z_]+)"')
BLOCK_RE = re.compile(rb'"blockReason"\s*:\s*"([A-Z_]+)"')         # the provider's filter refused the prompt: an answer without content
FINISH_RE = re.compile(rb'"finishReason"\s*:\s*"([A-Z_]+)"')
""", "", "what an answer says about itself is no longer looked for among its bytes, where a session can have its model write the same words (below: Marks)"),
    ("""        "proxy-authorization", "te", "upgrade", "x-goog-api-key", "accept-encoding"}""",
     """        "proxy-authorization", "te", "upgrade", "x-goog-api-key", "accept-encoding", "x-vertex-ai-llm-request-type", "x-vertex-ai-llm-shared-request-type",
        "content-encoding", "content-type", "x-http-method-override", "x-http-method", "x-method-override", "expect", "trailer"}""",
     "not passed on: the session's choice of the paid tier, what would have Vertex AI read the request as something else than the JSON the gateway checked, and `Expect` "
     "and `Trailer` (the notice a provider sends before its answer to `Expect: 100-continue` was taken for the answer: the call was logged `-> 100`, which the rule for "
     "sessions that are run again does not count as answered)"),
    ("""                answer.setdefault("parts", []).append(part)""", """                if not isinstance(answer.setdefault("parts", []), list):
                    answer["parts"] = [answer["parts"]]
                answer["parts"].append(part)""", "one part where the list of a tool answer's parts belongs, as Vertex AI reads it, is a list of one"),
    (r"""    m = re.search(rb"content-length:\s*(\d+)", h)
    return len(rest) >= int(m.group(1)) if m else True          # without a length the close of the connection is the end
""", r"""    m = re.search(rb"content-length:\s*(\d+)", h)
    return len(rest) >= int(m.group(1)) if m else True


def came_whole(first, n, tail):
    head, sep, _ = first.partition(b"\r\n\r\n")
    if not sep:
        return True
    h = {k.strip().lower(): v.strip().lower() for k, _, v in (ln.partition(b":") for ln in head.split(b"\r\n")[1:])}
    if b"chunked" in h.get(b"transfer-encoding", b""):
        return bool(WHOLE_RE.search(tail))
    return n - len(head) - 4 >= int(h[b"content-length"]) if h.get(b"content-length", b"").isdigit() else True
""", "did an answer that was passed on as it came end where its head says it ends? Asked for the log (below: an answer the endpoint breaks off)"),
    ("""async def _read_head(reader):
    head = await reader.readuntil(b"\\r\\n\\r\\n")
    lines = head.decode("latin-1").split("\\r\\n")
    method, target, _ = lines[0].split(" ", 2)
    headers = []
    for ln in lines[1:]:
        if ln:
            k, _, v = ln.partition(":")
            headers.append((k.strip(), v.strip()))
    return method, target, headers


async def _read_body(reader, headers):
    h = {k.lower(): v for k, v in headers}
    if "content-length" in h:
        return await reader.readexactly(int(h["content-length"]))
    if h.get("transfer-encoding", "").lower() == "chunked":
        out = b""
        while True:
            size = int((await reader.readline()).split(b";")[0].strip() or b"0", 16)
            if size == 0:
                await reader.readline()
                return out
            out += await reader.readexactly(size)
            await reader.readline()
    return b""
""", """def _api():
    try:
        from . import gateway_api
    except ImportError:
        import gateway_api
    return gateway_api
""", "a request is read by the readers of gateway_api.py, the same for the three gateways: a head without a line break of the session's in any word, a body of at most "
     "the one limit however it is sent; the rule for what a provider would run or fetch, the reader of an answer and the log are that module's too"),
    ("""        method, target, headers = await asyncio.wait_for(_read_head(reader), 60)
        what = f"{method} {target[:160]}"
        path = target.split("?", 1)[0]
        prefix = f"/{secret}"
        if not path.startswith(prefix + "/"):
            _refuse(writer, 403, "not allowed"); return
        path = path[len(prefix):]
""", """        api = _api()
        method, target, headers = await asyncio.wait_for(api.read_head(reader), 60)
        what, target = api.first_words(method, target, secret)
        if target is None:
            _refuse(writer, 403, "not allowed"); return
        path = target.split("?", 1)[0]
""", "the strict reader; the method and the address reach the log as plain words, and the log's words are made after the session's secret is cut off the address "
     "(gateway_api.py, first_words): the log lies in a trace that others read, and whoever has the secret is served the session's model on the examiner's account"),
    ("""        body = await asyncio.wait_for(_read_body(reader, headers), 300)""", """        if "?" in target and not (g and target.split("?", 1)[1] == "alt=sse"):
            what += " [refused: the address says more than ?alt=sse]"
            _refuse(writer, 400, "this gateway passes nothing on in the address of a call but `?alt=sse` on a Gemini call"); return
        body = await asyncio.wait_for(api.read_body(reader, headers), 300)""",
     "an address says `?alt=sse` or nothing (all the agent programs say there): Vertex AI's front end takes headers, a method and a kind of body from an address too; "
     "and the body's reader with the limit"),
    ("""        if m:                                        # Claude Code names a location itself; the gateway's own, if one was set, replaces it
            loc = OPT["location"] if OPT["location"] not in (None, "", "global") else m.group(2)
            if loc != m.group(2):
                path = f"/v1/projects/{m.group(1)}/locations/{loc}/publishers/anthropic/models/{m.group(3)}:{m.group(4)}"
                what += f" [sent to {loc}]\"""", """        if m:
            project, loc = OPT["claude_project"] or _tok.get("quota"), OPT["claude_location"]
            try:
                request = api.strictly(body or b"{}")
                named = api.models_named("anthropic", request, request.get("model", model))
                foreign = api.provider_side("anthropic", request)
            except (ValueError, AttributeError, RecursionError):
                _refuse(writer, 400, "the body is not JSON"); return""",
     "a Claude call is looked into as a Gemini call always was (read strictly; the rule for what the provider would run or fetch; the models its body names), and it "
     "goes to the project and the location of the gateway, whatever it names"),
    ("""            try:
                request = json.loads(body or b"{}")
                tools = request.get("tools") or []
            except (ValueError, AttributeError):
                _refuse(writer, 400, "the body is not JSON"); return
            if media_into_answers(request):
                body = json.dumps(request).encode()
                STATS["media_moved"] = STATS.get("media_moved", 0) + 1
            foreign = sorted({k for t in tools if isinstance(t, dict) for k in t if k not in ("functionDeclarations", "function_declarations")})
            if foreign:
                what += f" !! provider tool {foreign}"
                _refuse(writer, 403, f"tools run by the provider are switched off in this session: {', '.join(foreign)}"); return
            project, loc = g.group(2) or OPT["project"] or _tok.get("quota"), g.group(3) or OPT["location"]
            if not project:
                _refuse(writer, 502, "the gateway was given no project"); return
            path = f"/{g.group(1)}/projects/{project}/locations/{loc}/publishers/google/models/{model}:{g.group(5)}\"""", """            try:
                request = api.strictly(body or b"{}")
                named = api.models_named("gemini", request, model)
                if media_into_answers(request):
                    body = json.dumps(request).encode()
                    STATS["media_moved"] = STATS.get("media_moved", 0) + 1
                foreign = api.provider_side("gemini", request)
            except (ValueError, AttributeError, RecursionError):
                _refuse(writer, 400, "the body is not JSON"); return
            project, loc = OPT["project"] or _tok.get("quota"), OPT["location"]
        request = None
        if (m.group(2) if m else g.group(3) or loc) != loc:
            what += f" [sent to {loc}]"
        if any(x != model for x in named):
            what += " !! model not served"
            _refuse(writer, 403, f"this session's gateway serves {', '.join(sorted(OPT['models'] or [model]))} only"); return
        if foreign:
            what += f" !! provider tool {foreign}"
            _refuse(writer, 403, f"tools run by the provider are switched off in this session: {', '.join(foreign)}"); return
        if not project:
            _refuse(writer, 502, "the gateway was given no project"); return
        if project != (m.group(1) if m else g.group(2) or project):
            what += " [sent to the gateway's project]"
        path = (f"/v1/projects/{project}/locations/{loc}/publishers/anthropic/models/{model}:{m.group(4)}" if m
                else f"/{g.group(1)}/projects/{project}/locations/{loc}/publishers/google/models/{model}:{g.group(5)}")""",
     "a Gemini call: a body is read strictly (what two parsers could read differently is no JSON); the rule is gateway_api.py's (also a file the provider would fetch, "
     "content kept there, every way of writing that Vertex AI's parser takes; the names reach the log as plain words); a model its body names must be the address's; "
     "the project and the location are the gateway's, whatever the call names. Then, for both kinds of call, the refusals and the address that is sent on"),
    ("""f"Authorization: Bearer {token}", "Connection: close", f"Content-Length: {len(body)}"]""",
     """f"Authorization: Bearer {token}", "Connection: close", f"Content-Length: {len(body)}", "Content-Type: application/json"]""",
     "what the body is, is said by the gateway that read it as that"),
    ("""        served, tail = (TIER_RE.findall(first) or [b""])[-1], first[-80:]
        blocked, finish = (BLOCK_RE.findall(first) or [b""])[-1], (FINISH_RE.findall(first) or [b""])[-1]
        while True:
            chunk = await ur.read(65536)
            if not chunk:
                break
            n += len(chunk)
            if g:                                    # the tier that served the call stands in the answer's usage record;
                both = tail + chunk                  # so do a refusal of the prompt by the provider's filter and the reason the answer ended
                served = (TIER_RE.findall(both) or [served])[-1]
                blocked = (BLOCK_RE.findall(both) or [blocked])[-1]
                finish = (FINISH_RE.findall(both) or [finish])[-1]
                tail = chunk[-80:]
            writer.write(chunk)
            await writer.drain()
""", """        marks = api.Marks("gemini" if g else "anthropic")
        marks.feed(first)
        while True:
            chunk = await ur.read(65536)
            if not chunk:
                break
            n += len(chunk)
            marks.feed(chunk)
            writer.write(chunk)
            await writer.drain()
        served, blocked, finish = (x.encode() for x in marks.read())
""", "the tier, a refusal by the provider's filter and the reason an answer ended are read from the STRUCTURE of the answer (gateway_api.py, Marks), for a Claude call "
     "too: the rule for sessions that are run again reads them from the log"),
    ("""        n = len(first)
        writer.write(first)
        await writer.drain()
        marks = api.Marks("gemini" if g else "anthropic")
        marks.feed(first)
        while True:
            chunk = await ur.read(65536)
            if not chunk:
                break
            n += len(chunk)
            marks.feed(chunk)
            writer.write(chunk)
            await writer.drain()
""", """        n, gone = len(first), ""
        marks = api.Marks("gemini" if g else "anthropic")
        marks.feed(first)
        try:
            writer.write(first)
            await writer.drain()
        except ConnectionError:
            gone = " (the session closed the stream)"
        while not gone:
            chunk = await ur.read(65536)
            if not chunk:
                break
            n += len(chunk)
            marks.feed(chunk)
            try:
                writer.write(chunk)
                await writer.drain()
            except ConnectionError:
                gone = " (the session closed the stream)"
""", "a session that closes the stream of an answer has had its answer: the call is logged as answered, with what the answer said about itself and `(the session closed "
     "the stream)`. It was logged as a failed call (`!! ConnectionResetError`), and Claude Code closes the stream the moment a safeguard ends an answer: the stop that the "
     "rule for sessions that are run again asks the log for was lost there"),
    ("""        dump = os.environ.get("GATEWAY_DUMP")
""", """        what += gone
        dump = os.environ.get("GATEWAY_DUMP")
""", "the same: the line of such a call says so"),
    ("""        n, gone = len(first), ""
""", """        n, gone, broken, tail = len(first), "", None, first[-200:]
""", "an answer that the ENDPOINT breaks off is a failed call in the log, `!! ... after N bytes of the answer`, as the other two gateways write it. A connection of the "
     "endpoint that failed while an answer passed was logged like a session that had closed its stream, and an answer that only stopped coming (the connection closed "
     "before the answer's own end) as an answered call: the rule for sessions that are run again takes a failed connection from these lines. This entry and the next three"),
    ("""        while not gone:
            chunk = await ur.read(65536)
            if not chunk:
                break
            n += len(chunk)
            marks.feed(chunk)
""", """        while not gone:
            try:
                chunk = await ur.read(65536)
            except (ConnectionError, asyncio.IncompleteReadError, ssl.SSLError, OSError) as ex:
                broken = type(ex).__name__
                break
            if not chunk:
                break
            n, tail = n + len(chunk), (tail + chunk)[-200:]
            marks.feed(chunk)
""", "the same: the endpoint's connection fails while the answer passes"),
    ("""        served, blocked, finish = (x.encode() for x in marks.read())
""", """        if not broken and not gone and not came_whole(first, n, tail):
            broken = "the answer ended early"
        served, blocked, finish = (x.encode() for x in marks.read())
""", "the same: the connection is closed before the answer's own end"),
    ("""        what += f" -> {status[0] if status else '?'}, {n} bytes" + (f" (sent {resent + 1} times)" if resent else "") + (f", {served.decode()}" if served else "")
""", """        if broken:
            what += f" !! {broken} after {n} bytes of the answer"
            served = blocked = finish = b""
        else:
            what += f" -> {status[0] if status else '?'}, {n} bytes" + (f" (sent {resent + 1} times)" if resent else "") + (f", {served.decode()}" if served else "")
""", "the same: the line of such a call (no ` -> `; what a broken answer said about itself is not on record)"),
    (r"""        STATS["bytes_up"] += len(body)
""", r"""        STATS["bytes_up"] += len(body)
        status = first.split(b"\r\n", 1)[0].decode("latin-1").split(" ", 2)[1:2]
        if status and status[0][:1] in ("4", "5"):
            first += await api._to_the_end(ur, 1 << 20, 30)
            first = api.crossed(first, project, quota)
""", "an error of Vertex AI names the project of the call, which is the examiner's (a session's trace is published), and a session can cause one at will, by asking for "
     "its own model in a version that is not there: the error is read whole and the gateway's project and the quota project are crossed out of it, at the same length, as "
     "gateway_api.py does"),
    (r"""        uw.close()
        status = first.split(b"\r\n", 1)[0].decode("latin-1").split(" ", 2)[1:2]
""", """        uw.close()
""", "the same (the status is read before the answer is passed on)"),
    ("""        if status and status[0][:1] in ("4", "5"):
            first += await api._to_the_end(ur, 1 << 20, 30)
            first = api.crossed(first, project, quota)
        n, gone, broken, tail = len(first), "", None, first[-200:]
""", """        broken = None
        if status and status[0][:1] in ("4", "5"):
            more, broken = await api.error_whole(ur)
            first = api.crossed(first + more, project, quota, cut=broken is not None)
        n, gone, tail = len(first), "", first[-200:]
""", "an error whose connection the endpoint breaks while the gateway reads it whole is passed on as far as it came, crossed out as far as it came (also a name it "
     "ends in the middle of), and logged as an answer the endpoint broke off, `!! NAME after N bytes of the answer` (gateway_api.py, error_whole). The failure left the "
     "handler through its outer `except`: the session got nothing, and the line, a bare `!! ConnectionResetError`, read like a request the session itself had broken "
     "off, which the rule for sessions that are run again takes for the session's own doing. This entry and the next"),
    ("""        while not gone:
""", """        while not gone and not broken:
""", "the same: an answer so broken is not read on"),
    ("""    except (asyncio.IncompleteReadError, ConnectionError, asyncio.TimeoutError) as ex:
        what += f" !! {type(ex).__name__}"
    except Exception as ex:                          # never crash the gateway
        what += f" !! {type(ex).__name__}: {str(ex)[:200]}\"""", """    except _api().Unfit as ex:
        what += f" [refused: {ex.mark}]"
        _refuse(writer, ex.status, ex.words)
    except (asyncio.IncompleteReadError, ConnectionError, asyncio.TimeoutError) as ex:
        what += f" !! {type(ex).__name__}"
    except Exception as ex:
        what += f" !! {type(ex).__name__}: {_api()._safe(str(ex), 200)}\"""",
     "a request the strict readers do not take is refused in so many words; the words of an error, which a session can choose, reach the log as plain words"),
    ("""        if log:
            with open(log, "a") as f:
                f.write(f"{time.strftime('%H:%M:%S')} {time.time() - t0:6.1f}s {what}\\n")""", """        _api().note(log, f"{time.time() - t0:6.1f}s {what}")""",
     "one log for the three gateways: the lines of refused requests are limited there"),
    ("""               whole=(os.environ.get("GATEWAY_WHOLE_ANSWERS") or "") not in ("", "0"))
    secret = a.secret or secrets.token_hex(16)
    access_token()                                   # fail early if the credentials do not work
    server = await asyncio.start_server(lambda r, w: handle(r, w, secret, a.log), "127.0.0.1", 0, limit=1 << 20)""",
     """               whole=(os.environ.get("GATEWAY_WHOLE_ANSWERS") or "") not in ("", "0"),
               claude_project=os.environ.get("ANTHROPIC_VERTEX_PROJECT_ID") or a.project or None,
               claude_location=a.location if a.location != "global" else os.environ.get("CLOUD_ML_REGION") or "global")
    secret = a.secret or secrets.token_hex(16)
    access_token()
    api = _api()
    api.started(a.log, "gateway_vertex.py", models=sorted(OPT["models"] or []), fallback=sorted(OPT["fallback"]))
    server = await asyncio.start_server(api.at_once(lambda r, w: handle(r, w, secret, a.log), a.log, STATS), "127.0.0.1", 0, limit=1 << 16)""",
     "where a Claude call goes: the settings Claude Code itself is given (so a program that names what it was given is served where it was); the first line of the log "
     "names its form; a bound on the requests served at a time, and a connection may send little before it is read"),
    ("""    if a.log:
        with open(a.log, "a") as f:
            f.write(f"{time.strftime('%H:%M:%S')} gateway stops: {json.dumps(STATS)}\\n")""", """    api.note(a.log, f"gateway stops: {json.dumps(STATS)}")""", "the same log"),
    (r"""    port = server.sockets[0].getsockname()[1]
    tmp = a.port_file + ".tmp"
    with open(tmp, "w") as f:
        f.write(f"{port} {secret}\n")
    os.replace(tmp, a.port_file)
    parent = os.getppid()
""", """    api.listening(a.port_file, server.sockets[0].getsockname()[1], secret)
    parent = PARENT
""", "the port file, which holds the session's secret, is for the examiner's account alone whatever the file mode mask of the gateway (gateway_api.py, listening); and the "
     "process whose end is watched for is the one that started this program (the first entry)"),
    ("""async def main():
    ap = argparse.ArgumentParser()
""", """async def main():
    _api().stop_if_starter_gone(PARENT, "gateway_vertex.py")
    ap = argparse.ArgumentParser()
""", "a launcher that says its own process number (GATEWAY_STARTER) and is not among the ancestors of this program when it begins is gone already: the program ends "
     "at once and serves nothing (gateway_api.py, stop_if_starter_gone). The first entry asks who the parent is with the first statement, but a launcher gone before "
     "even that statement had handed the gateway to another process, which the gateway watched, and it never stopped"),
]

# The gateway of a Codex session of the published runs, hardened in the same way (the top of dfbench/sandbox/gateway_chatgpt.py).
# It cannot be tried with its own program here: tests/test_gateway_chatgpt.py holds every form the published Codex sessions sent.
CODEX = [
    ("""import argparse
import asyncio
import json
import os
import secrets
""", """import os
PARENT = os.getppid()
import argparse
import asyncio
import json
import secrets
""", "who started the gateway is asked before anything else is read in, not when the gateway listens (as in the gateway to Vertex AI, above)"),
    ("""        "proxy-authorization", "te", "upgrade", "accept-encoding", "cookie", "x-api-key", "openai-organization", "openai-project"}""",
     """        "proxy-authorization", "te", "upgrade", "accept-encoding", "cookie", "x-api-key", "openai-organization", "openai-project",
        "content-encoding", "content-type", "x-http-method-override", "x-http-method", "x-method-override", "expect", "trailer"}""",
     "not passed on: what would have the backend read the request as something else than the JSON the gateway checked, and `Expect` and `Trailer` (the notice a backend "
     "sends before its answer to the first was taken for the answer, and the call logged `-> 100`)"),
    ("""STATS = {"requests": 0, "refused": 0, "bytes_up": 0, "bytes_down": 0}
_auth = """, """PASS_ON = {"content-type", "content-length", "transfer-encoding", "content-encoding", "cache-control", "date", "retry-after", "etag", "openai-model", "x-reasoning-included",
           "x-models-etag", "x-codex-turn-state", "x-codex-safety-buffering-enabled", "x-codex-safety-buffering-faster-model", "x-request-id", "x-oai-request-id", "cf-ray"}
STATS = {"requests": 0, "refused": 0, "bytes_up": 0, "bytes_down": 0}
_auth = """, "what of the head of an answer is passed on to the session: what a client needs to read the answer, and what the CLI reads about the answer itself (below)"),
    ("""async def _read_body(reader, headers):
    h = {k.lower(): v for k, v in headers}
    if "content-length" in h:
        return await reader.readexactly(int(h["content-length"]))
    if h.get("transfer-encoding", "").lower() == "chunked":
        out = b""
        while True:
            size = int((await reader.readline()).split(b";")[0].strip() or b"0", 16)
            if size == 0:
                await reader.readline()
                return out
            out += await reader.readexactly(size)
            await reader.readline()
    return b""
""", """def _api():
    try:
        from . import gateway_api
    except ImportError:
        import gateway_api
    return gateway_api
""", "a request is read by the readers of gateway_api.py, the same for the three gateways (the reader of a head that is left reads the backend's answer); the rule, the "
     "reader of an answer and the log are that module's too"),
    ("""    if log:
        with open(log, "a") as f:
            f.write(f"{time.strftime('%H:%M:%S')} {text}\\n")""", """    _api().note(log, text)""", "one log for the three gateways: the lines of refused requests are limited there"),
    ("""        (method, target, _), headers = await asyncio.wait_for(_read_head(reader), 60)
        what = f"{method} {target[:160]}"
        path, _, query = target.partition("?")
        prefix = f"/{secret}"
        if not path.startswith(prefix + "/"):
            _refuse(writer, 403, "not allowed"); return
        path = path[len(prefix):]
""", """        api = _api()
        method, target, headers = await asyncio.wait_for(api.read_head(reader), 60)
        what, target = api.first_words(method, target, secret)
        if target is None:
            _refuse(writer, 403, "not allowed"); return
        path, _, query = target.partition("?")
""", "the strict reader; the method and the address reach the log as plain words, and the log's words are made after the session's secret is cut off the address "
     "(gateway_api.py, first_words): the log holds nothing that opens a gateway"),
    ("""            body = await asyncio.wait_for(_read_body(reader, headers), 300)""", """            body = await asyncio.wait_for(api.read_body(reader, headers), 300)""",
     "a body of at most the one limit, however it is sent"),
    ("""                request = json.loads(body or b"{}")
                model = request.get("model")
            except (ValueError, AttributeError):
                _refuse(writer, 400, "the body is not JSON"); return
            if OPT["models"] and model not in OPT["models"]:""", """                request = api.strictly(body or b"{}")
                named = api.models_named("openai-responses", request, request.get("model"))
                foreign = api.provider_side("openai-responses", request)
            except (ValueError, AttributeError, RecursionError):
                _refuse(writer, 400, "the body is not JSON"); return
            request = None
            if OPT["models"] and not all(isinstance(x, str) and x in OPT["models"] for x in named):""",
     "a body is read strictly (a name twice: the backend might take the first `model` or `tools`, where this gateway took the last), and the rule is gateway_api.py's: "
     "it includes provider_tools() and refuses besides a picture or a file given as an address, a prompt kept at the provider, and every other way of writing a list of tools. "
     "A model must be a name, and so must every model a body names besides for the provider to go on with"),
    ("""            foreign = provider_tools(request)
            if foreign:""", """            if foreign:""", "(the rule is asked above)"),
    ("""            _refuse(writer, 403, "this gateway forwards the model calls and the model catalog of the session only"); return
""", """            _refuse(writer, 403, "this gateway forwards the model calls and the model catalog of the session only"); return
        if query and not (method == "GET" and api.CODEX_QUERY.fullmatch(query)):
            what += " [refused: the address says more than ?client_version=...]"
            _refuse(writer, 400, "this gateway passes nothing on in an address but `?client_version=...` of the model catalog"); return
""", "an address says what the CLI says there (its version, with the question for the model catalog) and nothing else"),
    ("""                out.append(f"Content-Length: {len(body)}")""", """                out += [f"Content-Length: {len(body)}", "Content-Type: application/json"]""",
     "what the body is, is said by the gateway that read it as that"),
    (r"""        head = f"HTTP/1.1 {status} {'OK' if status == 200 else 'Status'}\r\n" + "".join(f"{k}: {v}\r\n" for k, v in head_lines if k.lower() != "set-cookie") + "\r\n"
""",
     r"""        head = f"HTTP/1.1 {status} {'OK' if status == 200 else 'Status'}\r\n" + "".join(f"{k}: {v}\r\n" for k, v in head_lines if k.lower() in PASS_ON) + "Connection: close\r\n\r\n"
""",
     "of the head of an answer the session gets what a client needs and no more (PASS_ON). Every header but the backend's cookies was passed on, and the backend sends the "
     "subscription's used share, the times its windows end, its plan and its credit with every answer: that is the account that pays, and what a session's program is told "
     "it writes into the session's own records, which are published with the session. The gateway's own log still says how much of the limit is used"),
    ("""        base = what
        what = base + f" -> {status} (the gateway stopped while the answer was passing)\"""", """        marks = api.Marks("openai-responses")
        marks.feed(head.encode("latin-1") + rest)
        base = what
        what = base + f" -> {status} (the gateway stopped while the answer was passing)\"""",
     "why an answer ended is read from its structure as it passes, and written to the log as the other gateways write it (`, finish REASON`)"),
    ("""            n += len(chunk)
            tail = (tail + chunk)[-7:]""", """            n += len(chunk)
            marks.feed(chunk)
            tail = (tail + chunk)[-7:]""", "the same"),
    ("""            what = base + f" -> {status}, {n} bytes" + (f" (sent {resent + 1} times)" if resent else "") + (f", limit used {used}%" if used is not None else "") + note""",
     """            what = (base + f" -> {status}, {n} bytes" + (f" (sent {resent + 1} times)" if resent else "") + (f", limit used {api._safe(used, 8)}%" if used is not None else "")
                    + (f", finish {marks.read()[2]}" if marks.read()[2] else "") + note)""", "the same; what an answer's header says reaches the log as a plain word"),
    ("""    except (asyncio.IncompleteReadError, ConnectionError, asyncio.TimeoutError) as ex:
        what += f" !! {type(ex).__name__}"
    except Exception as ex:                          # never crash the gateway
        what += f" !! {type(ex).__name__}: {str(ex)[:200]}\"""", """    except _api().Unfit as ex:
        what += f" [refused: {ex.mark}]"
        _refuse(writer, ex.status, ex.words)
    except (asyncio.IncompleteReadError, ConnectionError, asyncio.TimeoutError) as ex:
        what += f" !! {type(ex).__name__}"
    except Exception as ex:
        what += f" !! {type(ex).__name__}: {_api()._safe(str(ex), 200)}\"""",
     "a request the strict readers do not take is refused in so many words; the words of an error, which a session can choose, reach the log as plain words"),
    ("""    authorization()                                  # fail early if there is no login
    server = await asyncio.start_server(lambda r, w: handle(r, w, secret, a.log), "127.0.0.1", 0, limit=1 << 20)""", """    authorization()
    api = _api()
    api.started(a.log, "gateway_chatgpt.py", models=sorted(OPT["models"] or []))
    server = await asyncio.start_server(api.at_once(lambda r, w: handle(r, w, secret, a.log), a.log, STATS), "127.0.0.1", 0, limit=1 << 16)""",
     "the first line of the log names its form; a bound on the requests served at a time, and a connection may send little before it is read"),
    (r"""    port = server.sockets[0].getsockname()[1]
    tmp = a.port_file + ".tmp"
    with open(tmp, "w") as f:
        f.write(f"{port} {secret}\n")
    os.replace(tmp, a.port_file)
    parent = os.getppid()
""", """    api.listening(a.port_file, server.sockets[0].getsockname()[1], secret)
    parent = PARENT
""", "the port file, which holds the session's secret, is for the examiner's account alone (gateway_api.py, listening); and the process whose end is watched for is the "
     "one that started this program (the first entry)"),
    ("""async def main():
    ap = argparse.ArgumentParser()
""", """async def main():
    _api().stop_if_starter_gone(PARENT, "gateway_chatgpt.py")
    ap = argparse.ArgumentParser()
""", "a launcher that says its own process number (GATEWAY_STARTER) and is gone before this program has begun ends it at once (as in the gateway to Vertex AI, above)"),
]

# The proxy of the published runs: what a session sends reaches its log as plain words, and the log takes a limited
# number of lines a minute, each of a limited length. Which requests are served, and what passes through a connection,
# is the published code.
PROXY = [
    ("""                f.write(time.strftime("%H:%M:%S ") + text + "\\n")
""", """                f.write(time.strftime("%H:%M:%S ") + text + "\\n")

    def plain(word):
        return "".join(c if "!" <= c <= "~" else "_" for c in word[:160])
""", "a word of the session as the log takes it: a line break in a method or an address would begin a line of the session's own there"),
    ("""                log(f"REFUSED {method} {target}")""", """                log(f"REFUSED {plain(method)} {plain(target)}")""", "the same"),
    ("""            log(f"{time.time() - t0:7.1f}s CONNECT {target} {n[0]} bytes")""", """            log(f"{time.time() - t0:7.1f}s CONNECT {plain(target)} {n[0]} bytes")""", "the same"),
    ("""    def log(text):
        if a.log:
            with open(a.log, "a") as f:
                f.write(time.strftime("%H:%M:%S ") + text + "\\n")
""", """    quiet = {"minute": None, "n": 0, "more": 0}

    def log(text):
        if not a.log:
            return
        now, minute, lines = time.strftime("%H:%M:%S "), int(time.time() // 60), []
        if quiet["more"] and (text is None or minute != quiet["minute"]):
            lines.append(f"{now}({quiet['more']} more requests in one minute are not listed)")
            quiet["more"] = 0
        if text is not None:
            if minute != quiet["minute"]:
                quiet.update(minute=minute, n=0)
            quiet["n"] += 1
            if quiet["n"] <= LINES:
                lines.append(now + "".join(c if " " <= c <= "~" else "_" for c in text[:LONGEST]))
            else:
                quiet["more"] += 1
        if lines:
            with open(a.log, "a") as f:
                f.write("\\n".join(lines) + "\\n")
""", "the log takes LINES lines a minute; what comes beyond is counted, and one line says how many when the minute is over (with the next line that is written, or "
     "when the proxy is told to end). Every request was a line, refused or served, and a session can ask thousands of times a second: one process made the log grow "
     "by 3,000 lines a second, which is 5 GB in three hours on the examiner's disk, where a file of the session's own ends at 0.5 GB. And a line has LONGEST plain "
     "characters at most after its time, whatever it says: an `error` line says what Python said of a failure, and under Python 3.14 the error of a name that "
     "cannot be looked up repeats the name, which the session chooses (60 KB in one line for a name of 60,000 letters, twice that where they are no ASCII). A line "
     "that is so short and plain, as every line of a request is, is the published one. This entry and the next two"),
    ("""import argparse
import asyncio
import time
""", """import argparse
import asyncio
import os
import signal
import time

LINES = 600
LONGEST = 330
""", "the same: the two bounds, and what the next entry needs to end the proxy of a signal"),
    ("""    async def run():
        server = await asyncio.start_server(serve, "127.0.0.1", 0)
""", """    def ended():
        try:
            log(None)
        finally:
            signal.signal(signal.SIGTERM, signal.SIG_DFL)
            os.kill(os.getpid(), signal.SIGTERM)

    async def run():
        server = await asyncio.start_server(serve, "127.0.0.1", 0)
        asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, ended)
""", "the same: told to end (the SIGTERM of its supervisor), the proxy first writes the count of what its last minute left unlisted, which no later line would "
     "bring, and then ends of that signal, as the published proxy did"),
]

# The sandbox of the published runs with more refused by its system-call filter, a core limit that follows the machine, and
# three options that open something more (the top of dfbench/sandbox/llsandbox.py says what and why; docs/isolation.md).
# What holds for every session: no stream socket of another protocol than TCP, no listen(), neither of the terminal
# requests TIOCSTI and TIOCSETD, no pair of sockets but a unix stream or sequenced-packet pair, no new limits for another
# process, no new namespace by clone() (clone3() is answered as a call the kernel does not have), none of the mount calls
# that came after mount(), no reading of the kernel's log, nothing done by the newer calls that change the attributes of
# a file, and a core limit that stays what the sandbox gave: 1 where the machine has a crash handler, 0 as before elsewhere.
# tests/test_llsandbox_options.py reads both filters as the kernel does, for every call and every argument that matters, and
# finds them different in exactly these places; and it runs real programs under both sandboxes, which end alike wherever a
# call was allowed before and is allowed now. No session on the machine itself is given an option: tests/test_session.py
# and tests/test_agent_descriptions.py hold the command line of a session to that. Everything else is the code the published
# runs were made with.
SANDBOX = [
    ("""SCOPE_ABSTRACT_UNIX, SCOPE_SIGNAL = 1 << 0, 1 << 1
""", """SCOPE_ABSTRACT_UNIX, SCOPE_SIGNAL = 1 << 0, 1 << 1
EXTRA = {"--pty": [("/dev/ptmx", READ_FILE | WRITE_FILE | IOCTL_DEV), ("/dev/pts", RO | WRITE_FILE | IOCTL_DEV)],
         "--proc": [("/proc", RO)]}
TIOCSTI, TIOCSETD = 0x5412, 0x5423
""", "the two exceptions that are paths, as Landlock rules (pseudo-terminals; /proc to read), and the two terminal requests that are refused"),
    ("def landlock(paths, tcp_ports):", "def landlock(paths, tcp_ports, listen=False):",
     "--listen, the third exception, is no path: main() hands it to the two functions that make the rules"),
    ("""        _check(libc.syscall(SYS_landlock_add_rule, fd, 2, rule, 0), f"landlock_add_rule(tcp {port})")
""", """        _check(libc.syscall(SYS_landlock_add_rule, fd, 2, rule, 0), f"landlock_add_rule(tcp {port})")
    if listen:
        _check(libc.syscall(SYS_landlock_add_rule, fd, 2, struct.pack("QQ", NET_BIND_TCP, 0), 0), "landlock_add_rule(tcp bind 0)")
""", "--listen: one Landlock rule more. A TCP socket may be bound to the port 0, for which the kernel gives a number of its range of local ports. No number can be "
     "bound directly; within that range a program gets the one it wants all the same (the socket option IP_LOCAL_PORT_RANGE narrows the range of one socket to it, "
     "and without the option a program binds again until the kernel gives it). Connecting stays as it was, to the number of the gateway's port and no other: a "
     "session reaches what it listens on only where it listens on that number on another address of its loopback, and there it talks to itself. For a session in "
     "a container of its own whose agent program declares the need (it listens on a local port of its own when a session starts); without the option nothing changes"),
    ("DENY = dict(io_uring_setup=425,", "DENY = dict(listen=50, io_uring_setup=425,",
     "a refusal more: listen(). Landlock refuses every bind of a TCP socket, but a socket that was never bound could be told to listen: the kernel gave it a port "
     "of its own choice on every address of the machine, no rule saw it, and a connection from outside the sandbox was accepted. It was the one socket of a "
     "session that could listen (bind is refused, unix sockets are refused, a pair of unix sockets cannot listen), so a program meets the difference only "
     "if it listened on a TCP socket it had not bound"),
    ("mq_open=240, mq_unlink=241, ptrace=101,", "mq_open=240, mq_unlink=241, syslog=103, ptrace=101,",
     "a refusal more: syslog(), the call that reads the kernel's log. That log is the whole machine's: what the kernel wrote about its devices and, by name, about the "
     "programs that died of a signal or were ended for want of memory. Where a machine leaves it open to every account (kernel.dmesg_restrict is 0, the kernel's own "
     "default) any process may read all of it by this call, which no rule of Landlock sees. EPERM is what the kernel itself answers where that setting is 1"),
    ("""fanotify_init=300, fanotify_mark=301)""", """fanotify_init=300, fanotify_mark=301,
            open_tree=428, move_mount=429, fsopen=430, fsconfig=431, fsmount=432, fspick=433, mount_setattr=442, statmount=457, listmount=458, open_tree_attr=467)""",
     "refusals more: the mount calls that came after mount(), umount2(), pivot_root() and chroot(), which were refused. Most of them the kernel refuses to a process "
     "without the capability, and the filter did not name them. Not all: statmount() and listmount() told a process in the sandbox the mount table of the whole "
     "machine, which is what /proc/self/mountinfo holds and the file rules keep closed (seen on Linux 7.0), and open_tree() gave a descriptor of the path of any "
     "directory (as opening a path alone does; nothing is read through one). A program that asks for none of them meets no difference"),
    ("""lremovexattr=198, fremovexattr=199)""", """lremovexattr=198, fremovexattr=199,
            setxattrat=463, removexattrat=466, file_setattr=469)""",
     "three calls more that do nothing and report success: the newer calls that change the attributes of a file by its path (setxattrat and removexattrat since "
     "Linux 6.13, file_setattr since 6.17). The filter did so with chmod, chown, utime and the older calls for extended attributes, because Landlock does not cover "
     "them and they act on every file of the account whose path is known; it did not know the newer ones. On Linux 7.0, from inside the sandbox, setxattrat() "
     "changed the mode of a file outside it where chmod() and setxattr() did nothing (an access list of three entries, written as the attribute "
     "system.posix_acl_access, is a mode), it set an attribute of that file and removexattrat() removed one, and file_setattr() set a flag of it"),
    ("def seccomp_filter(allow_unix=False, allow_netlink=False):", "def seccomp_filter(allow_unix=False, allow_netlink=False, listen=False):", "--listen, as for landlock() above"),
    ("""    ALLOW, EPERM, EAFNOSUPPORT, ZERO = 0x7fff0000, 0x00050000 | 1, 0x00050000 | 97, 0x00050000
""", """    ALLOW, EPERM, EAFNOSUPPORT, ZERO, ENOSYS = 0x7fff0000, 0x00050000 | 1, 0x00050000 | 97, 0x00050000, 0x00050000 | 38
""", "one answer more that the filter can give: `no such call` (ENOSYS), which is what a kernel without the call answers. For clone3() (below)"),
    ("""        (JEQ, "socket", 0, 41),
    ]""", """        (JEQ, "socket", 0, 41),
        (JEQ, "pair", 0, 53),
        (JEQ, "ioctl", 0, 16),
        (JEQ, "limit", 0, 160),
        (JEQ, "limits", 0, 302),
        (JEQ, "clone", 0, 56),
        (JEQ, "no_call", 0, 435),
    ]""", "socketpair(), ioctl(), setrlimit(), prlimit64() and clone() are looked into, as socket() always was, and clone3() is answered whole (what for: the entries below)"),
    ("""    prog += [(JEQ, "deny", 0, nr) for nr in sorted(DENY.values())]""",
     """    prog += [(JEQ, "deny", 0, nr) for nr in sorted(DENY.values()) if not (listen and nr == DENY["listen"])]""",
     "--listen: the refusal of listen() is left out of the filter, and nothing else of it changes"),
    ("""        (RET, 0, 0, ALLOW),
        ("socket", LD, 0, 0, 16),""", """        (RET, 0, 0, ALLOW),
        ("ioctl", LD, 0, 0, 24),
        (JEQ, "deny", 0, TIOCSTI),
        (JEQ, "deny", "allow", TIOCSETD),
        ("socket", LD, 0, 0, 16),""", "two refusals more, each by the half of the request that the kernel reads. TIOCSTI puts characters into a terminal's input as "
                                      "if they had been typed there; TIOCSETD changes a terminal's line discipline, for which the kernel may load a module. "
                                      "A session without a terminal meets them only if it asks one of something that is none (EPERM now, where the kernel "
                                      "said ENOTTY or EBADF)"),
    ("""        ("socket", LD, 0, 0, 16),""", """        ("limit", LD, 0, 0, 16),
        (JEQ, "noop", "allow", resource.RLIMIT_CORE),
        ("limits", LD, 0, 0, 32),
        (JEQ, 0, "new", 0),
        (LD, 0, 0, 36),
        (JEQ, "allow", 0, 0),
        ("new", LD, 0, 0, 16),
        (JEQ, 0, "deny", 0),
        (LD, 0, 0, 24),
        (JEQ, 0, "allow", resource.RLIMIT_CORE),
        (LD, 0, 0, 40),
        (JEQ, 0, "deny", 0),
        (LD, 0, 0, 44),
        (JEQ, "noop", "deny", 0),
        ("socket", LD, 0, 0, 16),""", "two things more in setrlimit() and prlimit64(), each number by the half of it that the kernel reads. A refusal: new limits for "
                                      "ANOTHER process. No rule of Landlock looks at prlimit64(), and from inside the sandbox it gave new limits to any process of "
                                      "the account outside it (under a CPU limit of a second the kernel ended that process; under a file-size limit of 0 its next "
                                      "write to a file ended it or failed). A question about any process passes as it did, and a process changes its own limits by the number 0, which is "
                                      "how setrlimit() and the shells ask; one that names itself by its own number is refused too. And the core limit stays what "
                                      "main() made it: a call that sets it does nothing and reports success (EPERM where the same call asks for the old limit, "
                                      "which would not be written). Programs and shells set it to 0 to switch core files off, and on a machine with a crash "
                                      "handler that brought the handler back for everything they started"),
    ("""        (JEQ, "allow", "deny", 1),""", """        (JEQ, 0, "deny", 1),
        (LD, 0, 0, 32),
        (JEQ, "allow", 0, 0),
        (JEQ, "allow", "deny", 6),""", "a refusal more: a stream socket is made only with the protocol 0 (the family's own, TCP) or 6 (TCP by its number), by the "
                                       "half of the argument that the kernel reads. The filter looked at family and type only, and Landlock's TCP rules do not "
                                       "reach a stream socket of another protocol: on Linux 7.0 a multipath TCP socket (262) connected to any port of any "
                                       "address. SCTP (132) and SMC (256) are of that kind. A TCP socket is made and used as before, with flags in the type "
                                       "or without"),
    ("""        ("allow", RET, 0, 0, ALLOW),""", """        ("pair", LD, 0, 0, 16),
        (JEQ, 0, "deny", 1),
        (LD, 0, 0, 24),
        (AND, 0, 0, 0xf),
        (JEQ, "allow", 0, 1),
        (JEQ, "allow", "deny", 5),
        ("allow", RET, 0, 0, ALLOW),""", "a refusal more: of socketpair() only a unix stream or sequenced-packet pair is let through, by the half of each argument that the "
                                         "kernel reads. The filter did not look at the call. From one end of a pair of unix DATAGRAM sockets (asked for as datagram, or "
                                         "as raw, of which the kernel makes a datagram socket) a datagram went to any path-name datagram socket of the account, in a "
                                         "directory the sandbox could not open, and that end, taken off its peer and bound in the workspace, received what another "
                                         "process sent there: two sandboxes of one machine passed datagrams in both directions. A pair of another family is no socket "
                                         "of Landlock's where a kernel gives one, and the kernel loads the family's module to look. An end of a stream or "
                                         "sequenced-packet pair reaches its peer and nothing else: the processes of a session talk through such pairs as before"),
    ("""        ("allow", RET, 0, 0, ALLOW),""", """        ("clone", LD, 0, 0, 16),
        (AND, 0, 0, 0x7E020000),
        (JEQ, "allow", "deny", 0),
        ("allow", RET, 0, 0, ALLOW),""", "a refusal more: clone() with one of its seven flags of a new namespace (mount, cgroup, UTS, IPC, user, PID, network), by the half "
                                         "of the flags that the kernel reads. unshare() and setns() were refused; clone() was not looked at, and with the flag of a new "
                                         "user namespace it made a process in namespaces of its own wherever the machine lets an ordinary account make one (seen on "
                                         "Linux 7.0; Landlock and the filter held for that process as for every other of the sandbox). EPERM is what Docker's default "
                                         "profile answers. A thread or a process without such a flag is made as before"),
    ("""        ("noop", RET, 0, 0, ZERO),""", """        ("noop", RET, 0, 0, ZERO),
        ("no_call", RET, 0, 0, ENOSYS),""", "clone3() is answered as a call the kernel does not have (ENOSYS). Its flags lie in memory, where a filter cannot read them: "
                                            "through it the refusal above could be gone around. A C library that is told so makes its thread or its process with "
                                            "clone(), whose flags the filter reads: a program meets the difference where its library asks clone3() first, and goes "
                                            "on. It is what Docker's default profile answers, so programs that run in containers have met it"),
    ("""            flags["unix" if "unix" in f else "netlink"] = True
""", """            flags["unix" if "unix" in f else "netlink"] = True
    for f in EXTRA:
        if f in opts:
            opts = [o for o in opts if o != f]
            paths += EXTRA[f]
""", "--pty and --proc: for a session in a container of its own whose agent program declares the need; without them nothing changes"),
    ("""    kinds = {"--ro": RO,""", """    listen = "--listen" in opts
    opts = [o for o in opts if o != "--listen"]
    kinds = {"--ro": RO,""", "--listen: taken out of the options as the two others are; without it nothing changes"),
    ("""    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
""", """    limit = core_limit()
    resource.setrlimit(resource.RLIMIT_CORE, (limit, limit))
""", "the core limit is 1 where the machine pipes the memory of a process that dies of a signal to a program (kernel.core_pattern begins with a bar), and 0, as it "
     "was, everywhere else. The kernel starts such a program as root, outside the sandbox and outside every container, for any process that crashes; a limit of 0 "
     "does not stop a pipe, and a limit of exactly 1 does (the kernel's own guard against a handler that crashes; seen on Linux 7.0 with apport as the handler: a "
     "process of root for every crash at 0, none at 1). No core file is written at either limit"),
    ("""def main(argv):""", """CORE_PATTERN = "/proc/sys/kernel/core_pattern"


def core_limit(pattern=CORE_PATTERN):
    try:
        with open(pattern, "rb") as f:
            limit = 1 if f.read(1) == b"|" else 0
    except OSError:
        limit = 1
    hard = resource.getrlimit(resource.RLIMIT_CORE)[1]
    return hard if 0 <= hard < limit else limit


def main(argv):""", "the function that reads what the machine does with a process that dies (the entry above): by the first character of the pattern, as the kernel reads it; "
                    "1 where the pattern cannot be read; and no more than the hard limit the sandbox was started under, which no process can raise"),
    ("""    landlock(paths, ports)
    seccomp_filter(allow_unix=flags["unix"], allow_netlink=flags["netlink"])""", """    landlock(paths, ports, listen)
    seccomp_filter(allow_unix=flags["unix"], allow_netlink=flags["netlink"], listen=listen)""", "--listen: handed to the two functions"),
]

# The scorer (score.py) and its reading and writing of structure files (pdbio.py), with what a model file could do to the scoring
# taken away: a reading time that grew with the square of a residue's atoms and a memory that grew with the size of the file, a
# model voided by one line, residues the TM-score program passed over for their names or their order, a file on which the program
# does not return. Every final model of the published runs is still handed to the program byte for byte as the published code
# handed it over, and scores what it scored: tests/parity/test_scores_parity.py scores all of them again. tests/test_scoring_hard.py
# holds each change.
READER = [
    ("""                   'CSD': 'CYS', 'HYP': 'PRO', 'PCA': 'GLN'}
""", """                   'CSD': 'CYS', 'HYP': 'PRO', 'PCA': 'GLN'}
MOST_ATOMS = 100
""",
     "the most atoms one residue may have (the bound of the next entry)"),
    ("""def read_pdb(path, first_model_only=True, keep_hetatm_modres=True):
""", """def read_pdb(path, first_model_only=True, keep_hetatm_modres=True, model=False):
""",
     "the reading of a model to be scored (the entries below)"),
    ("""    residues = []
    index = {}
    with _open(path) as fh:
""", """    residues = []
    index = {}
    names = []
    with _open(path) as fh:
""",
     "the atom names of each residue as a set (the next entries)"),
    ("""    names = []
    with _open(path) as fh:
        for line in fh:
            rec = line[:6]
            if rec.startswith('ENDMDL') and first_model_only and residues:
""", """    names = []
    first = None
    with _open(path) as fh:
        for line in fh:
            rec = line[:6]
            if rec.startswith('ENDMDL') and first_model_only and first is not None:
""",
     "the chain of the first atom line that is read, which is the chain of the model, kept apart: where the lines of a model that have an insertion code are "
     "not kept (the next entry but one), the residues no longer tell it. The first model of a file still ends at the first ENDMDL after an atom line that is read"),
    ("""            altloc = line[16]
            name = line[12:16].strip()
            chain = line[21]
            try:
                resnum = int(line[22:26])
            except ValueError:
                continue
            icode = line[26].strip()
            xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])
""", """            name = line[12:16].strip()
            try:
                altloc = line[16]
                chain = line[21]
                resnum = int(line[22:26])
                icode = line[26].strip()
                xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])
            except (ValueError, IndexError):
                continue
""",
     "an atom line that is cut short or whose coordinates are no numbers is passed over, as a line with an unreadable residue number was. The published code "
     "raised on it, and one such line (the last line of a file whose session ended while it wrote) made every unit of the model zero"),
    ("""            except (ValueError, IndexError):
                continue
            try:
                b = float(line[60:66])
""", """            except (ValueError, IndexError):
                continue
            if first is None:
                first = chain
            if model and (chain != first or icode):
                continue
            try:
                b = float(line[60:66])
""",
     "of a model to be scored only what a score takes is read: the residues of its chain (that of its first atom line that is read, as select_model_chain() takes "
     "it) without an insertion code, the only ones evaluate() scores. A residue that no score takes no longer voids the model by the bound of the next entry: a "
     "group of more than MOST_ATOMS atoms under one number in a second chain, read for nothing, made every unit zero. And the memory of the reading follows the "
     "model, not the file: every residue of every chain was kept, about 18 bytes for each byte of the file, 9 GB for the 500 MB a session may write, and a "
     "MemoryError is the examiner's own failure, so that one such model kept its run from ever being finished. Of every file, the residues and atoms read for "
     "the score are those the whole reading has (for all 36,992 final models and kept versions of the published runs, atom for atom)"),
    ("""                residues.append({'chain': chain, 'resnum': resnum, 'icode': icode,
                                 'resname': resname, 'atoms': []})
            res = residues[index[key]]
            if any(a[0] == name for a in res['atoms']):
                continue  # altloc duplicate
            if altloc not in (' ', 'A', '1') and altloc != res.get('_alt', altloc):
                pass
            res['atoms'].append((name, elem, xyz, b))
""", """                residues.append({'chain': chain, 'resnum': resnum, 'icode': icode,
                                 'resname': resname, 'atoms': []})
                names.append(set())
            res = residues[index[key]]
            if name in names[index[key]]:
                continue  # altloc duplicate
            if altloc not in (' ', 'A', '1') and altloc != res.get('_alt', altloc):
                pass
            if len(res['atoms']) >= MOST_ATOMS:
                raise ValueError(f"more than {MOST_ATOMS} atoms in residue {resnum}: this is no model of a protein")
            names[index[key]].add(name)
            res['atoms'].append((name, elem, xyz, b))
""",
     "one lookup in a set per atom line instead of a search through the atoms of its residue, and a bound on the atoms of one residue. The published code's "
     "reading time grew with the square of the atoms under one residue number: 40,000 lines there held a run for minutes, a file of the size a session may "
     "write for weeks. The first atom of a name still wins, so every file with at most MOST_ATOMS atoms in each residue is read as it was"),
    ("""def write_pdb(residues, path, chain=None, remarks=()):
""", """def reads_as_amino_acid(resname):
    name = '%3s' % resname
    return len(name) == 3 and name.isascii() and not (name[0] == ' ' and name[1] in ' D')


def write_pdb(residues, path, chain=None, remarks=(), names=None):
""",
     "the test for a residue name that the TM-score program takes for an amino acid, and the names to write instead (the next entry)"),
    ("""            resname = ONE2THREE.get(resname.strip().upper(), resname)
""", """            resname = ONE2THREE.get(resname.strip().upper(), resname)
        if names is not None and not reads_as_amino_acid(resname):
            resname = names.get(res['resnum'], '')
            if not reads_as_amino_acid(resname):
                resname = 'UNK'
""",
     "for the TM-score program (the scorer passes the reference's names) a residue is written under a name the program takes for an amino acid, whatever its "
     "file called it: a blank name, a letter that is none of the twenty and a name that begins with a blank and a D made the program look for a nucleotide's "
     "atom and pass over the residue, a letter of more than one byte moved every column behind it. No score depends on the name. Without `names` (every "
     "other use of the function) nothing changes, and a name the program takes for an amino acid is written as before"),
]
SCORER = [
    ("""src/scoring/bin/TMscore is missing: run src/scoring/build.sh""", """dfbench/scoring/bin/TMscore is missing: run dfbench/scoring/build.sh""",
     "the message names the scorer's place in this layout"),
    ("""import argparse
import os
import re
import subprocess
""", """import argparse
import math
import os
import re
import signal
import subprocess
""",
     "for the check of the places the program reads, and for telling how the program ended"),
    ("""TMSCORE_SECONDS = 600                                 # the program takes a second or two on a real model


def run_tmscore(model_pdb, ref_pdb):
    out = subprocess.run([TMSCORE_BIN, model_pdb, ref_pdb], capture_output=True, text=True,
                         check=True, timeout=TMSCORE_SECONDS).stdout
""", """TMSCORE_SECONDS = 60
TMSCORE_SECONDS_PER_PAIR = 0.0002


def time_limit(n):
    return TMSCORE_SECONDS + TMSCORE_SECONDS_PER_PAIR * n * n


def _processor_seconds(pid):
    try:
        with open(f"/proc/{pid}/stat") as f:
            fields = f.read().rsplit(")", 1)[1].split()
        return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, IndexError):
        return None


def run_tmscore(model_pdb, ref_pdb, seconds=None):
    with subprocess.Popen([TMSCORE_BIN, model_pdb, ref_pdb], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as p:
        try:
            out, err = p.communicate(timeout=seconds or time_limit(0))
        except subprocess.TimeoutExpired as ex:
            ex.worked = _processor_seconds(p.pid)
            p.kill()
            p.communicate()
            raise
        except BaseException:
            p.kill()
            raise
    if p.returncode:
        raise subprocess.CalledProcessError(p.returncode, p.args, out, err)
""",
     "the time limit of one call of the program follows the size of the reference (60 s and 0.0002 s for each pair of its residues: 62 s for 100 residues, "
     "605 s for the largest unit, 1,651 residues) instead of 600 s for every unit. What the program needs grows with the square of the residues; the "
     "published models need at most a few seconds on the largest units but for one, which needs 156 s there, so that for that unit the limit stays what it "
     "was. And the program is started so that, when the limit ends it, the processor time it had used by then is known (what subprocess.run does, written "
     "out): a program that worked for the whole of its time was kept busy by the model, one that did not was kept waiting by the machine"),
    ("""def select_model_chain(residues, chain=None):
    chains = []
    for r in residues:
        if r['chain'] not in chains:
            chains.append(r['chain'])
    if chain is None:
        chain = chains[0] if chains else ' '
    return [r for r in residues if r['chain'] == chain]
""", """def select_model_chain(residues, chain=None):
    if chain is None:
        chain = residues[0]['chain'] if residues else ' '
    return [r for r in residues if r['chain'] == chain]
""",
     "the first chain of the file is the chain of its first residue: the same chain as before, without the list of every chain of the file, which was "
     "searched for every residue. A file in which every line is of another chain (any character can stand in that column) held the scoring for hours: the "
     "time grew with the square of the chains"),
    ("""def no_structure(residues):
""", r"""def _atof(text):
    m = re.match(rb'[ \t\n\v\f\r]*([+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?)', text)
    return float(m.group(1)) if m else 0.0


def read_by_tmscore(path):
    places, chain = [], None
    with open(path, 'rb') as fh:
        for line in fh.read().split(b'\n'):
            if places and line[:3] in (b'END', b'TER'):
                break
            if len(line) < 54 or line[:6] != b'ATOM  ' or line[16:17] not in (b' ', b'A'):
                continue
            if line[12:16] != (b" C3'" if line[17:18] == b' ' and line[18:19] in (b' ', b'D') else b' CA '):
                continue
            if chain is not None and line[21:22] != chain:
                break
            chain = line[21:22]
            places.append(tuple(_atof(line[k:k + 8]) for k in (30, 38, 46)))
    return places


def no_structure(residues):
""",
     "what the TM-score program reads from the file it is given: the atoms it takes and the place of each, by the program's own rules (the next entry)"),
    ("""    model = select_model_chain(read_pdb(model_path), chain)
""", """    model = select_model_chain(read_pdb(model_path, model=chain is None), chain)
""",
     "the model's file is read as a model (pdbio.read_pdb): its chain, without the residues with an insertion code, which were left out of the score anyway. "
     "Where a chain is named (no caller names one), the whole file is read as before"),
    ("""    model_u = finite([r for r in model if not r['icode'] and (ranges is None or in_ranges(r['resnum'], ranges)) and r['resnum'] in ref_nums])
""", """    model_u = finite([r for r in model if not r['icode'] and (ranges is None or in_ranges(r['resnum'], ranges)) and r['resnum'] in ref_nums])
    model_u.sort(key=lambda r: r['resnum'])
""",
     "residues correspond by number: the TM-score program pairs the two files in one pass and passed over every residue of a model that came after a higher "
     "number, so that a model written out of order had GDT_TS 1 beside an lDDT of 100. In ascending order (every published model is) nothing changes"),
    ("""        write_pdb(model_u, mp, chain='A')
        write_pdb(ref, rp, chain='A')
        tm = run_tmscore(mp, rp) if model_u and not degenerate else dict(tm=0.0, gdt_ts=0.0, gdt_ha=0.0, rmsd_common=None, n_common=0)
""", """        write_pdb(model_u, mp, chain='A', names=ref_type)
        write_pdb(ref, rp, chain='A')
        places = read_by_tmscore(mp)
        degenerate = degenerate or bool(model_u) and (len(set(places)) < 4 or not all(math.isfinite(v) for p in places for v in p))
        tm, failed = dict(tm=0.0, gdt_ts=0.0, gdt_ha=0.0, rmsd_common=None, n_common=0), None
        if model_u and not degenerate:
            try:
                tm = run_tmscore(mp, rp, time_limit(len(ref)))
            except subprocess.TimeoutExpired as ex:
                worked = getattr(ex, 'worked', None)
                failed = f"the TM-score program did not return within {ex.timeout:.0f} s" + ("" if worked is None else f" (it had the processor for {worked:.0f} s of them)")
            except subprocess.CalledProcessError as ex:
                if ex.returncode == -signal.SIGKILL:
                    raise
                failed = "the TM-score program " + (f"ended by signal {-ex.returncode}" if ex.returncode < 0 else f"ended with exit code {ex.returncode}")
""",
     "the model's file for the program is written with the reference's names (pdbio.write_pdb). The check for a model that is no structure also looks at "
     "what the program reads from that file: a coordinate too wide for its eight columns (1e30) is printed wide, the program then reads every such atom at "
     "one place, and the published check, which looked at the numbers, let the model through to a program that does not return on it. A model the published "
     "check let through whose places are different for the program too is handed over as before, byte for byte. And a failure of the program (a signal, an "
     "exit code, the time limit) no longer leaves evaluate() as an exception: the measures of the program are zero, the lDDT, which needs no program, is "
     "computed as for any model, and the failure is said under `error` (the next entry). A program that was killed from outside (signal 9: a machine short "
     "of memory) says nothing about the model and is raised as before"),
    ("""    if degenerate:
        out['degenerate'] = True
    return out
""", """    if degenerate:
        out['degenerate'] = True
    if failed:
        out['error'] = failed
    return out
""",
     "the failure of the TM-score program, beside the scores that do not need it"),
]

# whole modules: (this code, the earlier code, [(earlier text, text now, why)])
MODULES = [
    ("dfbench/sandbox/llsandbox.py", "src/bench/sandbox/llsandbox.py", SANDBOX),
    ("dfbench/sandbox/gateway_vertex.py", "src/bench/sandbox/gateway.py", HARDENED),
    ("dfbench/sandbox/gateway_chatgpt.py", "src/bench/sandbox/gateway_chatgpt.py", CODEX),
    ("dfbench/sandbox/proxy.py", "src/bench/sandbox/proxy.py", PROXY),
    ("dfbench/scoring/score.py", "src/scoring/score.py", SCORER),
    ("dfbench/scoring/pdbio.py", "src/scoring/pdbio.py", READER),
    ("dfbench/evaluators/evaluate.py", "src/evaluators/evaluate.py", []),
    ("dfbench/evaluators/geometry.py", "src/evaluators/geometry.py", []),
    ("dfbench/evaluators/physics.py", "src/evaluators/physics.py", []),
    ("dfbench/evaluators/rosetta.py", "src/evaluators/rosetta.py", []),
    ("dfbench/viewer/view.py", "src/viewer/view.py", []),
    ("dfbench/session_tools/time_left", "src/session_tools/time_left", []),
]
# The watch over a session's workspace (session.watch) with what a session could do to the examiner through its workspace
# taken away. For the plain files a session writes it keeps what the published code kept, under the same names and with
# the same records: tests/test_session.py holds an ordinary workspace to the trace the published code leaves. The rest
# of the function (which names are looked at, what is a model, what counts into the size of the workspace) is the
# published code.
WATCH = [
    (r"""def watch(workdir, trace, t0, stop, every=4.0):
    """ + '"""Keep every version of model.pdb and of the text files at the top of the workspace; note the size of the workspace."""' + r"""
    seen, last_size = {}, 0.0
""", r"""def watch(workdir, trace, t0, stop, every=4.0, keeps=None, noted=None):
    seen, last_size, budget = {}, 0.0, _Budget(keeps)
""", "the versions of a session's files are kept within a budget (session._Budget; `keeps`: the bounds, `noted`: where the caller is told how many versions were "
     "passed over). The published watch copied without a limit: a file of 20 MB that changed all the time cost a trace 27 GB in three hours. No published session "
     "comes near the budget, and within it every version is kept as before"),
    (r"""    while True:
        try:
            names = [n for n in os.listdir(workdir) if n == "model.pdb" or n.endswith((".md", ".txt"))]
""", r"""    while True:
        budget.last = stop.is_set()
        try:
            names = [n for n in os.listdir(workdir) if n == "model.pdb" or n.endswith((".md", ".txt"))]
""", "the look that begins when the session is over keeps the last versions out of a second allowance of the budget (below)"),
    (r"""            p = os.path.join(workdir, name)
            try:
                if os.path.islink(p) or not os.path.isfile(p) or os.path.getsize(p) > 20_000_000:
                    continue
                with open(p, "rb") as f:
                    data = f.read()
            except OSError:
                continue
            h = hashlib.md5(data).hexdigest()
            if seen.get(name, (None, 0))[0] == h or (name == "model.pdb" and data.count(b"ATOM") < 20):
                continue
            n = seen.get(name, (None, 0))[1] + 1
            seen[name] = (h, n)
            sub, out = ("models", f"v{n:03d}.pdb") if name == "model.pdb" else ("files", f"{name}.v{n:03d}")
            with open(os.path.join(trace, sub, out), "wb") as f:
                f.write(data)
            with open(os.path.join(trace, sub, "index.jsonl"), "a") as f:
                f.write(json.dumps(dict(file=out, name=name, t=round(time.time() - t0, 1), bytes=len(data),
                                        atoms=data.count(b"\nATOM") if name == "model.pdb" else None)) + "\n")
""", r"""            try:
                data = _own_file(os.path.join(workdir, name), largest=20_000_000)
                if data is None:
                    continue
                h = hashlib.md5(data).hexdigest()
                if seen.get(name, (None, 0))[0] == h or (name == "model.pdb" and data.count(b"ATOM") < 20):
                    continue
                n = seen.get(name, (None, 0))[1] + 1
                sub, out = ("models", f"v{n:03d}.pdb") if name == "model.pdb" else ("files", _kept_as(name, f".v{n:03d}"))
                if not budget.room(sub, name, h, len(data)):
                    continue
                with open(os.path.join(trace, sub, out), "wb") as f:
                    f.write(data)
                with open(os.path.join(trace, sub, "index.jsonl"), "a") as f:
                    f.write(json.dumps(dict(file=out, name=name, t=round(time.time() - t0, 1), bytes=len(data),
                                            atoms=data.count(b"\nATOM") if name == "model.pdb" else None, **budget.gap(name, h))) + "\n")
                seen[name] = (h, n)
            except Exception:                                            # (this one could not be kept; the others are)
                continue
""",
     "a file at the top of the workspace is opened without following a link and without waiting, and what was opened is looked at (session._own_file). The "
     "published code asked the name three questions and then opened it: a link put under the name in between led the examiner to a file of the machine, and "
     "its content into the trace. A version whose name would be longer than a file's name can be is kept under a shorter one (session._kept_as), and a file "
     "that cannot be kept is passed over, whatever went wrong with it: a note with a name of 251 characters or more ended the published watch, and no version "
     "of the model was kept after that. A version counts as seen once it is written. A version for which the budget has no room is passed over and counted, "
     "and the line of the next one that is kept says how many were (`passed_over`); an ordinary line is the published one"),
    (r"""        try:                                                         # reports of the evaluators the session called (evaluations/NNN.txt):
            for name in sorted(os.listdir(os.path.join(workdir, "evaluations"))):      # written part by part, so kept again whenever one has grown
                p = os.path.join(workdir, "evaluations", name)
                if not name.endswith(".txt") or os.path.islink(p) or not os.path.isfile(p):
                    continue
                with open(p, "rb") as f:
                    data = f.read(2_000_000)
                h = hashlib.md5(data).hexdigest()
                if seen.get("evaluations/" + name) == h:
                    continue
                first = ("evaluations/" + name) not in seen
                seen["evaluations/" + name] = h
                os.makedirs(os.path.join(trace, "evaluations"), exist_ok=True)
                with open(os.path.join(trace, "evaluations", name), "wb") as f:
                    f.write(data)
                with open(os.path.join(trace, "evaluations", "index.jsonl"), "a") as f:      # one line when a report appears, one more each time it has grown
                    f.write(json.dumps(dict(file=name, t=round(time.time() - t0, 1), bytes=len(data), first=first, complete=b"\n(complete: " in data)) + "\n")
        except OSError:
            pass
""", r"""        try:
            reports = os.open(os.path.join(workdir, "evaluations"), os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
        except OSError:
            reports = None
        if reports is not None:
            try:
                for name in sorted(os.listdir(reports)):
                    try:
                        data = _own_file(name, at=reports, most=2_000_000) if name.endswith(".txt") else None
                        if data is None:
                            continue
                        h = hashlib.md5(data).hexdigest()
                        if seen.get("evaluations/" + name) == h:
                            continue
                        first = ("evaluations/" + name) not in seen
                        if not budget.room("evaluations", "evaluations/" + name, h, len(data)):
                            continue
                        os.makedirs(os.path.join(trace, "evaluations"), exist_ok=True)
                        with open(os.path.join(trace, "evaluations", name), "wb") as f:
                            f.write(data)
                        with open(os.path.join(trace, "evaluations", "index.jsonl"), "a") as f:      # one line when a report appears, one more each time it has grown
                            f.write(json.dumps(dict(file=name, t=round(time.time() - t0, 1), bytes=len(data), first=first, complete=b"\n(complete: " in data,
                                                    **budget.gap("evaluations/" + name, h))) + "\n")
                        seen["evaluations/" + name] = h
                    except Exception:
                        continue
            except Exception:
                pass
            finally:
                os.close(reports)
""",
     "the directory `evaluations` is opened as a directory and never through a link, and its reports are opened in it, each as above. The published code "
     "listed whatever the name led to: a session that made `evaluations` a link to a directory of the machine had every .txt there (2 MB of each) copied into "
     "its trace. One report that cannot be kept no longer ends the look at the others. The reports share the budget of the notes"),
    (r"""            for dp, dn, fs in os.walk(workdir, followlinks=False):
                dn[:] = [d for d in dn if not os.path.islink(os.path.join(dp, d))]
                for f in fs:
                    try:
                        if not os.path.islink(os.path.join(dp, f)):
                            files, size = files + 1, size + os.path.getsize(os.path.join(dp, f))
                    except OSError:
                        pass
            with open(os.path.join(trace, "workspace.jsonl"), "a") as f:
                f.write(json.dumps(dict(t=round(time.time() - t0, 1), files=files, bytes=size)) + "\n")
""", r"""            whole = {}
            try:
                for dp, dn, fs, at in os.fwalk(workdir, follow_symlinks=False):
                    if dn and dp.count(os.sep) - workdir.count(os.sep) >= DEEPEST:
                        dn[:], whole = [], {"whole": False}
                    for f in fs:
                        try:
                            info = os.stat(f, dir_fd=at, follow_symlinks=False)
                            if not stat.S_ISLNK(info.st_mode) and not stat.S_ISDIR(info.st_mode):      # (a directory: a name that was none when it was listed)
                                files, size = files + 1, size + info.st_size
                        except OSError:
                            pass
            except Exception:
                whole = {"whole": False}
            try:
                with open(os.path.join(trace, "workspace.jsonl"), "a") as f:
                    f.write(json.dumps(dict(t=round(time.time() - t0, 1), files=files, bytes=size, **whole)) + "\n")
            except OSError:
                pass
""",
     "the workspace is measured by a walk through opened directories, each looked at after it was opened (os.fwalk), and every file is asked in its opened "
     "directory. The published pass asked a directory's name whether it was a link and entered it afterwards: a session that turned the directory into a link in "
     "between led the walk out of its workspace, through any tree of the machine. Nothing the walk meets ends the watch: under Python 3.11 a thousand "
     "directories one inside another ended the published one. Such a walk holds one descriptor of the examiner for every level it is below (the published one "
     "held none), so it goes session.DEEPEST levels down and no further: a session with a thousand directories one inside another took an examiner with a limit "
     "of 1024 open files to that limit once a minute, and the sessions beside it could not be started. What lies deeper is not counted, and the line then says "
     "that the count is not whole; it says so too where the walk itself was refused something (it said nothing, and gave a part of the tree). Of a tree within "
     "that depth the same files are counted, with the same sizes"),
    (r"""        if stop.is_set():
            return
        stop.wait(every)
""", r"""        if noted is not None:
            noted["versions"] = budget.over()
        if budget.last:
            return
        stop.wait(every)
""", "the last look is the one that begins after the session is over, and it keeps the last version of every file that changed, also of one whose versions "
     "were passed over (out of the second allowance); the caller is told how many versions are not in the trace. The published watch returned at the end "
     "of the look in which the session ended: a file that look had read before the session wrote it a last time had no last version in the trace (9 of 24 "
     "times where a look read 60 notes of 5 MB). The traces of the published sessions are as they were, and a run scores the model in the workspace, not "
     "these versions"),
]

# dfbench/streams.py, _codex_tokens (the token counts of a Codex session that printed none): (the earlier body, the body now, why)
CODEX_RECORD = [(r"""    best = None
    for dp, _, fs in os.walk(os.path.join(private, "cfg", "sessions")):
        for f in fs:
            if f.startswith("rollout-") and f.endswith(".jsonl"):
                p = os.path.join(dp, f)
                if best is None or os.path.getmtime(p) > os.path.getmtime(best):
                    best = p
    if best is None:
        return None
    last = None
    try:
        with open(best, errors="replace") as f:
            for line in f:
                if '"token_count"' in line:
                    last = line
        u = json.loads(last)["payload"]["info"]["total_token_usage"] if last else None
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return {k: u.get(k) for k in ("input_tokens", "cached_input_tokens", "cache_write_input_tokens", "output_tokens", "reasoning_output_tokens")} if isinstance(u, dict) else None
""", r"""    from . import session                                                # (here and not at the top: session.py reads this file)
    newest, left = [None, None, None], [_MANY]                           # the newest record: when it was last written, its directory (opened), its name; names still to be looked at

    def look(at, depth):
        try:
            with os.scandir(at) as names:
                for e in names:
                    left[0] -= 1
                    if left[0] < 0:
                        return
                    if e.name.startswith("rollout-") and e.name.endswith(".jsonl"):
                        try:
                            info = e.stat(follow_symlinks=False)         # (of the name itself: a link is no record, wherever it leads)
                        except OSError:
                            continue
                        if stat.S_ISREG(info.st_mode) and (newest[1] is None or info.st_mtime > newest[0]):
                            older, newest[:] = newest[1], (info.st_mtime, os.dup(at), e.name)
                            if older is not None:
                                os.close(older)
                    elif depth < _DEEP and e.is_dir(follow_symlinks=False):
                        fd = _directory(e.name, at)
                        if fd is not None:
                            try:
                                look(fd, depth + 1)
                            finally:
                                os.close(fd)
        except OSError:                                                  # (a directory that cannot be listed is passed over, as the published walk passed over it)
            pass

    home = _directory(os.path.join(private, "cfg"))
    top = _directory("sessions", home) if home is not None else None
    try:
        if top is not None:
            look(top, 0)
        data = session._own_file(newest[2], at=newest[1], tail=_TAIL) if newest[1] is not None else None
        if data is None:
            return None
        at = data.rfind(b'"token_count"')                                # the last line that holds the words (one whose beginning was not read is no JSON)
        if at < 0:
            return None
        a, b = data.rfind(b"\n", 0, at) + 1, data.find(b"\n", at)
        u = json.loads(data[a:len(data) if b < 0 else b].decode(errors="replace"))["payload"]["info"]["total_token_usage"]
    except (OSError, ValueError, KeyError, TypeError, RecursionError):   # (RecursionError: a line of JSON nested deeper than Python follows)
        return None
    finally:
        for fd in (home, top, newest[1]):
            if fd is not None:
                os.close(fd)
    # A count is a whole number, one that sums and tables hold exactly; anything else a session wrote in its place is none.
    count = lambda v: v if isinstance(v, int) and not isinstance(v, bool) and 0 <= v < 10 ** 15 else None
    return {k: count(u.get(k)) for k in ("input_tokens", "cached_input_tokens", "cache_write_input_tokens", "output_tokens", "reasoning_output_tokens")} if isinstance(u, dict) else None
""",
     "the record the Codex CLI keeps of a session lies in the session's own directory, where the session can put anything in its place. The published code w"
     "alked `sessions` by its path and opened the newest record by its name: a pipe there held the examiner for good after the session had ended, a link was"
     " followed to any file of the machine and read to its end, and a link in the place of the directory led the walk through any tree. Now no directory is "
     "entered through a link, the walk has an end (six directories down, 100,000 names), the record is opened as the watch opens a workspace's files (sessio"
     "n._own_file: no link followed, nothing waited for, a plain file, its last 16 MB), and a count is a whole number or none. An ordinary record gives the "
     "counts it gave: all 319 private directories of the published Codex sessions give the same counts with both functions")]

# functions that moved: (this module, the earlier module, names, [(earlier text, text now, why)])
FUNCTIONS = [
    ("dfbench/streams.py", "src/bench/session.py", ["_short", "_inner_command", "_codex_tokens", "events_of"], CODEX_RECORD),
    ("dfbench/session.py", "src/bench/session.py", ["watch"], WATCH),
    ("dfbench/run.py", "src/bench/assess.py", ["atoms_per_residue", "renumber", "score", "score_versions", "evaluate_versions"],
     [("from scoring.score import evaluate", "from .scoring.score import evaluate", "the scorer is a part of this package"),
          ('os.path.join(C.SRC, "evaluators", name + ".py")', 'os.path.join(C.PACKAGE, "evaluators", name + ".py")', "where the code is has another name in config.py"),
          # What follows a session is bounded (docs/results.md): at most run.VERSIONS versions of a model are scored and given to the evaluators, spread over
          # the session, within run.VERSIONS_SECONDS (run._chosen). Every published session kept fewer, so its versions.jsonl is what it was.
          ("""def score_versions(trace, rec):""", """def score_versions(trace, rec, unscored=None):""",
           "a list that is given the versions which the examiner itself failed to score"),
          ("""    idx = os.path.join(trace, "models", "index.jsonl")
    rows = []
    for line in open(idx) if os.path.exists(idx) else []:
        v = json.loads(line)
        p = os.path.join(trace, "models", v["file"])
        s = score(p, rec, p[:-4] + ".scored")
""", """    rows = []
    for line in _chosen(versions_kept(trace)):
        v = json.loads(line)
        p = os.path.join(trace, "models", v["file"])
        try:
            s = score_for_a_run(p, rec, p[:-4] + ".scored", 2)
        except NotScored as ex:
            if unscored is not None:
                unscored.append(f"{v['file']}: {ex}")
            continue
""", "a bounded number of versions, the last first; a version the examiner itself failed to score (no process, no memory) gets no line instead of a zero"),
          ("""                         tm=round(sum(float(x["TM_score"]) for x in s.values()) / max(1, len(s)), 4)))
""", """                         tm=round(sum(float(x["TM_score"]) for x in s.values()) / max(1, len(s)), 4)))
    rows.sort(key=lambda r: r["t"])
""", "the lines in the order the versions were written, whatever order they were scored in"),
          ("""    for line in open(idx):
        v = json.loads(line)
        text = []
""", """    for line in _chosen(versions_kept(trace)):
        v = json.loads(line)
        text = []
""", "the evaluators' reports on the same bounded number of versions")]),
]


def tree(text, names=None):
    """The syntax of a text without documentation strings (comments are no part of it anyway): whole, or of the named functions."""
    mod = ast.parse(text)
    for node in ast.walk(mod):
        body = getattr(node, "body", None)
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and body and isinstance(body[0], ast.Expr) \
                and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
            node.body = body[1:] or [ast.Pass()]
    if names is None:
        return ast.dump(mod)
    found = {n.name: ast.dump(n) for n in mod.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    missing = [n for n in names if n not in found]
    assert not missing, f"functions not found: {missing}"
    return {n: found[n] for n in names}


def compare():
    """-> [what differs]."""
    out = []
    for new, old, allowed in MODULES + [(n, o, a) for n, o, _, a in FUNCTIONS]:
        names = next((f[2] for f in FUNCTIONS if f[0] == new and f[1] == old), None)
        a, b = open(os.path.join(OLD, old)).read(), open(os.path.join(NEW, new)).read()
        for was, now, _ in allowed:
            if was not in a:
                out.append(f"{new}: the earlier code no longer has the text an allowed difference names ({was[:60]!r})")
            a = a.replace(was, now)
        ta, tb = tree(a, names), tree(b, names)
        if names is None:
            if ta != tb:
                out.append(f"{new}: the code differs from {old}")
        else:
            out += [f"{new}: the function {n} differs from {old}" for n in names if ta[n] != tb[n]]
    return out


def test_the_carried_over_code_is_unchanged():
    if not os.path.isfile(os.path.join(OLD, "src", "bench", "session.py")):
        try:
            import pytest
            pytest.skip("the earlier repository is not on this machine")
        except ImportError:
            return
    diff = compare()
    assert not diff, "\n".join(diff)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        OLD = sys.argv[1]
    if not os.path.isfile(os.path.join(OLD, "src", "bench", "session.py")):
        sys.exit("skipped: the earlier repository is not on this machine")
    d = compare()
    for line in d:
        print("DIFFERENT ", line)
    n = len(MODULES) + sum(len(f[2]) for f in FUNCTIONS)
    print("RESULT:", f"{len(MODULES)} modules and {sum(len(f[2]) for f in FUNCTIONS)} functions compared, " + ("the carried-over code is unchanged but for the differences this file lists" if not d else f"{len(d)} DIFFERENCES"))
    sys.exit(1 if d else 0)
