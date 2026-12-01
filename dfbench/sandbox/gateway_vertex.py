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
"""Model-API gateway of ONE sandboxed agent session: the only network path that leaves the sandbox.

The sandboxed agent program has no credentials and may open TCP connections to one local port only
(Landlock, see llsandbox.py). This process runs OUTSIDE the sandbox, listens on 127.0.0.1:PORT and forwards
exactly two kinds of request to Vertex AI, with a fresh OAuth bearer token from the launcher's application-default
credentials:

    POST /<SECRET>/v1/projects/<project>/locations/<loc>/publishers/anthropic/models/<model>:<verb>      (Claude Code)
    POST /<SECRET>/<v1|v1beta1>/[projects/<project>/locations/<loc>/]publishers/google/models/<model>:<verb>   (Gemini CLI)

Every call is sent to the project and the location of this gateway, whatever its path names (Gemini CLI in "express"
mode, with a key that is not one, names none). Requests that ask for a tool run by the provider (web search, URL
reading, code execution: anything but functions the agent program runs itself) are refused, so a session has no web
access through its model either. With --models only the named models are served: a session cannot call a stronger
model than the one under test. The environment variable GATEWAY_FALLBACK_MODELS names models that are served besides
(comma-separated): the models an agent program itself falls back to when the provider's safeguard ends an answer of the
model under test (Claude Code then goes on with another Claude model). Calls to them are marked in the log.
With GATEWAY_WHOLE_ANSWERS=1 an answer of a Gemini model is read to its end before any of it is passed on, and one that
breaks off on the way is asked for again like a call that got no answer: Gemini CLI ends the whole session on an answer
that stops in the middle, and the endpoint ends about one answer in two hundred that way. Anything else (other paths, other hosts, CONNECT, GET) gets 403.

WHAT WAS ADDED to this gateway after the published runs (the code is otherwise the code they were made with;
tests/parity/test_code_parity.py lists every changed place with its reason). A session has a shell and knows its
gateway's address, so it can send this gateway any bytes; the additions close what a session could have asked for by
hand, and the agent programs' own requests pass as they did (tests/test_gateway_vertex.py, tests/test_gateway_hardening.py):
  1. a Claude call is looked into as a Gemini call always was: a tool the provider would run (web search, URL reading,
     code execution, a remote MCP server), or a picture or document given as a web address or by the id of a file kept
     at the provider, is refused;
  2. a Gemini call that names a file the provider would fetch (`fileData`: a web address, a storage object), content
     kept at the provider, a model for the provider to route the call to, or a threshold that makes the provider's
     filter stricter than it is by itself (`safetySettings`: the refusal would be the session's own doing, and it
     would stand in the log like the provider's), is refused;
  3. the refusals hold for every way of writing a call that Vertex AI's parser takes: a body is read strictly (a name
     twice in one object, or a number JSON does not have, is no JSON), one object where a list belongs is read as a
     list of one, and what the rule could not look into is refused (a list inside a list, a name in another spelling).
     The rule itself is the newer gateway's (gateway_api.py, provider_side);
  4. a body that names another model than the path, or models for the provider to go on with, is refused; and the
     project and the location of a call are this gateway's (a Gemini call that named its own kept them; a Claude call
     kept its project, and its location where this gateway's was `global`);
  5. a request is read by the readers of gateway_api.py, the same for the three gateways: a body of at most the one
     limit however it is sent (a length in digits, chunks), a bounded number of requests at a time, and no word of a
     request with a line break in it (the method, the path, a header), which would have become a line of the
     session's own in the request sent on and in the log;
  6. the path says `?alt=sse` (a Gemini call) or nothing, the gateway itself says that the body is JSON, and the
     session's choice of a paid tier, of another method or of a compressed body is not passed on: Vertex AI's front
     end would have read the request as something else than the call that was checked;
  7. what the log says of an answer (the tier that served it, `blocked REASON` for a refusal by the provider's filter,
     `finish REASON` for an answer that did not end in the ordinary way, now for a Claude call too) is read from the
     STRUCTURE of the answer (gateway_api.py, Marks). It was looked for among the answer's bytes, where the arguments
     of a function call stand as the model wrote them; the rule for sessions that are run again reads these marks.
     The log's first line names the gateway and the form of the log, and refused requests get a limited number of lines;
  8. a session that closes the stream of an answer has had its answer: the call is logged as answered, with what the
     answer said about itself, and `(the session closed the stream)`. It was logged as a failed call, and Claude Code
     closes the stream the moment a safeguard ends an answer: the stop that the rule asks the log for was lost there.
     An answer that the ENDPOINT breaks off (its connection fails, or closes before the answer's own end) is a failed
     call, `!! ... after N bytes of the answer`, as the other two gateways log it: the first read like a session that
     closed its stream, the second like an answered call. The rule takes a failed connection from these lines;
  9. what a session learns about the account that pays, and what others learn from a session's trace: the project and
     the quota project are crossed out of an error of Vertex AI (a session can cause one at will, by asking for its
     own model in a version that is not there); a line of the log holds the address of a call without the session's
     secret; and the port file, which holds the secret, is for the examiner's account alone. An error is read whole
     for that, and one whose connection the endpoint breaks on the way is passed on as far as it came and logged as an
     answer the endpoint broke off (it left the handler unrecorded: the session got nothing, and the log's bare
     `!! NAME` read like a request the session had broken off);
 10. `Expect` and `Trailer` of a request are not passed on (the notice a provider sends before its answer to the first
     was taken for the answer); and who started the gateway is asked when the program begins, not when it listens. A
     launcher may say its own process number in GATEWAY_STARTER: where that process is not among the gateway's
     ancestors when it begins (a launcher that was gone before the gateway's first statement had handed the gateway to
     another process), the gateway ends at once and serves nothing (gateway_api.py, stop_if_starter_gone).

    gateway_vertex.py --port-file F [--secret S] [--log F] [--models M1,M2] [--project P] [--location L] [--google-tier T]
                                                         P, L: where every call goes, whatever the program itself names.
                                                         P: GOOGLE_CLOUD_PROJECT, else ANTHROPIC_VERTEX_PROJECT_ID, else the
                                                         credentials' quota project; L: GOOGLE_CLOUD_LOCATION, else
                                                         CLOUD_ML_REGION, else global (a multi-region us, eu, or a region).
                                                         A Claude call goes where the settings that Claude Code itself is
                                                         given say: the project ANTHROPIC_VERTEX_PROJECT_ID where that is
                                                         set, and the location CLOUD_ML_REGION where L is global
                                                         prints nothing; writes "PORT SECRET" to F when it listens
Stops when its parent process dies (the launcher), or on SIGTERM; with GATEWAY_STARTER (above, 10) does not begin when
its launcher is gone already.
"""
import os

PARENT = os.getppid()                                # ADDED: who started this program, asked before anything else is read in (main(): its end is watched for)
import argparse                                      # noqa: E402
import asyncio                                       # noqa: E402
import json                                          # noqa: E402
import re                                            # noqa: E402
import secrets                                       # noqa: E402
import signal                                        # noqa: E402
import ssl                                           # noqa: E402
import sys                                           # noqa: E402
import time                                          # noqa: E402
import urllib.parse                                  # noqa: E402
import urllib.request                                # noqa: E402

ADC = os.path.expanduser(os.environ.get("GOOGLE_APPLICATION_CREDENTIALS") or "~/.config/gcloud/application_default_credentials.json")
PATH_RE = re.compile(r"^/v1/projects/([A-Za-z0-9._-]+)/locations/([a-z0-9-]+)/publishers/anthropic/models/([A-Za-z0-9@._-]+):(streamRawPredict|rawPredict)$")
GOOGLE_RE = re.compile(r"^/(v1|v1beta1)/(?:projects/([A-Za-z0-9._-]+)/locations/([a-z0-9-]+)/)?publishers/google/models/([A-Za-z0-9@._-]+):(streamGenerateContent|generateContent|countTokens)$")
OPT = {"models": None, "project": None, "location": "global", "tier": None, "fallback": set(), "whole": False, "claude_project": None, "claude_location": "global"}
WHOLE_RE = re.compile(rb"(?:^|\r\n)0\r\n(?:[^\r\n]+\r\n)*\r\n$")       # the end of a chunked body: the chunk of length 0, trailers if any, an empty line
RESEND_FOR = 25 * 60                                 # seconds a request is sent again and again while no answer begins
# Never passed on: the session's credentials and what belongs to one connection, as always; and, ADDED after the published
# runs, the choice of the paid tier (the gateway's to make), what would have Vertex AI read the request as something
# else than the JSON this gateway checked (a compressed body, another kind of body, another method), and `Expect` and
# `Trailer` (to `Expect: 100-continue` a provider answers with a notice before its answer; this gateway took the notice
# for the answer and logged the call as `-> 100`, which the rule for sessions that are run again does not count as answered).
DROP = {"host", "authorization", "connection", "proxy-connection", "keep-alive", "x-goog-user-project", "transfer-encoding", "content-length",
        "proxy-authorization", "te", "upgrade", "x-goog-api-key", "accept-encoding", "x-vertex-ai-llm-request-type", "x-vertex-ai-llm-shared-request-type",
        "content-encoding", "content-type", "x-http-method-override", "x-http-method", "x-method-override", "expect", "trailer"}
_tok = {"value": None, "exp": 0.0, "quota": None}
STATS = {"requests": 0, "refused": 0, "bytes_up": 0, "bytes_down": 0}


def media_into_answers(request):
    """Gemini CLI sends a picture that a tool read as a part BESIDE the tool's answer. Vertex AI refuses such a turn when it holds
    one answer only ("Requests ending with a model turn are not supported", seen 2026-11 with the Gemini 4 models and CLI 0.71.1),
    and the session ends there. The form the API documents is the picture INSIDE the answer (`functionResponse.parts`): move it
    there. Nothing else of a request is changed. -> True if the request was changed."""
    changed = False
    for content in request.get("contents") or []:
        parts = content.get("parts") if isinstance(content, dict) else None
        if not isinstance(parts, list) or content.get("role") != "user":
            continue
        kept, answer = [], None
        for part in parts:
            if isinstance(part, dict) and isinstance(part.get("functionResponse"), dict):
                answer = part["functionResponse"]
            elif answer is not None and isinstance(part, dict) and ("inlineData" in part or "fileData" in part):
                if not isinstance(answer.setdefault("parts", []), list):      # ADDED: one part where the list of them belongs, as Vertex AI reads it
                    answer["parts"] = [answer["parts"]]
                answer["parts"].append(part)
                changed = True
                continue
            kept.append(part)
        content["parts"] = kept
    return changed


def whole(raw):
    """Is `raw`, an HTTP/1.1 response read until the server closed the connection, a complete response?"""
    head, sep, rest = raw.partition(b"\r\n\r\n")
    if not sep:
        return False
    h = head.lower()
    if b"transfer-encoding: chunked" in h:
        return bool(WHOLE_RE.search(rest))
    m = re.search(rb"content-length:\s*(\d+)", h)
    return len(rest) >= int(m.group(1)) if m else True          # without a length the close of the connection is the end


def came_whole(first, n, tail):
    """ADDED after the published runs. Did an answer that was passed on as it came end where its head says it ends?
    first: its beginning (the head is in it), n: how many bytes came, tail: the last of them. An answer whose head is
    not whole in its first piece, or names no length, says nothing about its end: there the close of the connection is
    the end, as it was for every answer. (The headers are read by their names: an answer taken for broken where it was
    whole would stand in the log as a failed call.)"""
    head, sep, _ = first.partition(b"\r\n\r\n")
    if not sep:
        return True
    h = {k.strip().lower(): v.strip().lower() for k, _, v in (ln.partition(b":") for ln in head.split(b"\r\n")[1:])}
    if b"chunked" in h.get(b"transfer-encoding", b""):
        return bool(WHOLE_RE.search(tail))
    return n - len(head) - 4 >= int(h[b"content-length"]) if h.get(b"content-length", b"").isdigit() else True


def access_token():
    if _tok["value"] and time.time() < _tok["exp"] - 300:
        return _tok["value"], _tok["quota"]
    cred = json.load(open(ADC))
    if cred.get("type") != "authorized_user":
        raise RuntimeError("gateway supports authorized_user application-default credentials only")
    data = urllib.parse.urlencode(dict(grant_type="refresh_token", client_id=cred["client_id"], client_secret=cred["client_secret"],
                                       refresh_token=cred["refresh_token"])).encode()
    with urllib.request.urlopen(urllib.request.Request(cred.get("token_uri") or "https://oauth2.googleapis.com/token", data=data), timeout=30) as r:
        tok = json.load(r)
    _tok.update(value=tok["access_token"], exp=time.time() + float(tok.get("expires_in", 3000)), quota=cred.get("quota_project_id"))
    return _tok["value"], _tok["quota"]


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


async def handle(reader, writer, secret, log):
    t0 = time.time()
    what = "?"
    try:
        api = _api()
        method, target, headers = await asyncio.wait_for(api.read_head(reader), 60)      # (read strictly: no line break of the session's in a word of it)
        what, target = api.first_words(method, target, secret)                           # CHANGED: the log's words are made when the secret is cut off the address
        if target is None:
            _refuse(writer, 403, "not allowed"); return
        path = target.split("?", 1)[0]
        m, g = PATH_RE.match(path), GOOGLE_RE.match(path)
        if method != "POST" or not (m or g):
            _refuse(writer, 403, "this gateway forwards calls of the session's model only"); return
        if "?" in target and not (g and target.split("?", 1)[1] == "alt=sse"):      # ADDED: Vertex AI's front end takes headers and a method from an address too
            what += " [refused: the address says more than ?alt=sse]"
            _refuse(writer, 400, "this gateway passes nothing on in the address of a call but `?alt=sse` on a Gemini call"); return
        body = await asyncio.wait_for(api.read_body(reader, headers), 300)          # (at most the limit of the three gateways, however it is sent)
        model = m.group(3) if m else g.group(4)
        if model.split("@")[0] in OPT["fallback"]:              # the agent program's own fallback after a safeguard's stop: served, and marked
            what += " [fallback model]"
            STATS["fallback"] = STATS.get("fallback", 0) + 1
        elif OPT["models"] and model.split("@")[0] not in OPT["models"]:
            what += " !! model not served"
            _refuse(writer, 403, f"this session's gateway serves {', '.join(sorted(OPT['models']))} only"); return
        if m:                                        # a Claude call. CHANGED: the project and the location are this gateway's, whatever the program names
            project, loc = OPT["claude_project"] or _tok.get("quota"), OPT["claude_location"]
            try:                                     # ADDED after the published runs: what the provider would run or fetch is refused for Claude too
                request = api.strictly(body or b"{}")
                named = api.models_named("anthropic", request, request.get("model", model))
                foreign = api.provider_side("anthropic", request)
            except (ValueError, AttributeError, RecursionError):
                _refuse(writer, 400, "the body is not JSON"); return
        else:                                        # a Gemini call: no tool run by the provider, and the project of this gateway
            try:
                request = api.strictly(body or b"{}")
                named = api.models_named("gemini", request, model)
                if media_into_answers(request):
                    body = json.dumps(request).encode()
                    STATS["media_moved"] = STATS.get("media_moved", 0) + 1
                foreign = api.provider_side("gemini", request)   # ADDED after the published runs: also a file the provider would fetch, content kept there
            except (ValueError, AttributeError, RecursionError):
                _refuse(writer, 400, "the body is not JSON"); return
            project, loc = OPT["project"] or _tok.get("quota"), OPT["location"]      # CHANGED: this gateway's, also where the call names its own
        request = None                               # (a call may take minutes: the objects it was read into are not kept that long)
        if (m.group(2) if m else g.group(3) or loc) != loc:
            what += f" [sent to {loc}]"
        if any(x != model for x in named):           # ADDED: the address names the model. A body that names another, or models for the provider to go on with, is
            what += " !! model not served"           # no call of the session's model
            _refuse(writer, 403, f"this session's gateway serves {', '.join(sorted(OPT['models'] or [model]))} only"); return
        if foreign:
            what += f" !! provider tool {foreign}"
            _refuse(writer, 403, f"tools run by the provider are switched off in this session: {', '.join(foreign)}"); return
        if not project:
            _refuse(writer, 502, "the gateway was given no project"); return
        if project != (m.group(1) if m else g.group(2) or project):
            what += " [sent to the gateway's project]"
        path = (f"/v1/projects/{project}/locations/{loc}/publishers/anthropic/models/{model}:{m.group(4)}" if m
                else f"/{g.group(1)}/projects/{project}/locations/{loc}/publishers/google/models/{model}:{g.group(5)}")
        host = ("aiplatform.googleapis.com" if loc == "global" else f"aiplatform.{loc}.rep.googleapis.com" if loc in ("us", "eu")     # the multi-regions
                else f"{loc}-aiplatform.googleapis.com")
        # Google's models: which pay-as-you-go tier serves the call. "priority" asks for Priority PayGo (served ahead of the
        # standard traffic when the shared capacity is short, at a higher price); the answer says which tier served it.
        tier = [("X-Vertex-AI-LLM-Request-Type", "shared"), ("X-Vertex-AI-LLM-Shared-Request-Type", "priority")] if g and OPT["tier"] == "priority" else []
        drop = DROP | {k.lower() for k, _ in tier}
        # The request is sent until an answer begins. An endpoint under load drops long requests without a word (the connection
        # is reset after a minute or two), and an agent program gives the whole session up after a few such failures. As long
        # as nothing of an answer has reached the session the request can be sent again without the session noticing more than
        # the delay, which counts against its own time. Gemini's "busy" answers (429, 5xx) are waited out the same way; Claude
        # Code handles those itself, so for Claude they are passed on.
        resent, first = 0, b""
        while True:
            token, quota = await asyncio.get_event_loop().run_in_executor(None, access_token)
            out = [f"POST {path}{('?' + target.split('?', 1)[1]) if '?' in target else ''} HTTP/1.1", f"Host: {host}",
                   f"Authorization: Bearer {token}", "Connection: close", f"Content-Length: {len(body)}", "Content-Type: application/json"]
            if quota:
                out.append(f"x-goog-user-project: {quota}")
            out += [f"{k}: {v}" for k, v in tier] + [f"{k}: {v}" for k, v in headers if k.lower() not in drop]
            again = None
            try:
                ur, uw = await asyncio.open_connection(host, 443, ssl=ssl.create_default_context())
                uw.write(("\r\n".join(out) + "\r\n\r\n").encode("latin-1") + body)
                await uw.drain()
                first = await ur.read(65536)
                if not first:
                    again = "closed without an answer"
                elif g and first.split(b" ", 2)[1:2] and first.split(b" ", 2)[1] in (b"429", b"500", b"502", b"503", b"504"):
                    again = "busy (" + first.split(b" ", 2)[1].decode() + ")"
                elif g and OPT["whole"]:              # the answer is read to its end before any of it reaches the session
                    while True:
                        chunk = await ur.read(65536)
                        if not chunk:
                            break
                        first += chunk
                    if not whole(first):
                        again = "the answer broke off"
            except (ConnectionError, asyncio.IncompleteReadError, ssl.SSLError, OSError) as ex:
                again = type(ex).__name__
            if again is None:
                break
            resent += 1
            STATS["resent"] = STATS.get("resent", 0) + 1
            if time.time() - t0 > RESEND_FOR or resent > 40:
                what += f" !! {again} after {resent} tries"
                if first:                            # a busy answer: let the session see it
                    break
                _refuse(writer, 502, "the model endpoint does not answer"); return
            try:
                uw.close()
            except Exception:
                pass
            await asyncio.sleep(min(60, 5 * resent))
        STATS["requests"] += 1
        STATS["bytes_up"] += len(body)
        status = first.split(b"\r\n", 1)[0].decode("latin-1").split(" ", 2)[1:2]
        broken = None
        if status and status[0][:1] in ("4", "5"):   # ADDED: an error of Vertex AI names the project of the call, which is the examiner's (a session's trace is
            more, broken = await api.error_whole(ur)     # published). It is read whole (an error is short; one the endpoint breaks off, as far as it came) and the
            first = api.crossed(first + more, project, quota, cut=broken is not None)      # names are crossed out, at the same length
        n, gone, tail = len(first), "", first[-200:]
        marks = api.Marks("gemini" if g else "anthropic")       # CHANGED: the tier that served the call, a refusal of the prompt by the provider's filter and the
        marks.feed(first)                            # reason the answer ended are read from the answer's structure as it passes, for a Claude call too
        try:                                         # CHANGED: a session that closes the stream has had its answer. Claude Code does so the moment a safeguard
            writer.write(first)                      # ends an answer, and calls its fallback model; the call was then logged as a failed one (`!! ConnectionResetError`)
            await writer.drain()                     # and what the answer had said was lost, with it the stop that the rule for sessions that are run again asks for
        except ConnectionError:
            gone = " (the session closed the stream)"
        while not gone and not broken:
            try:                                     # CHANGED: an answer that the ENDPOINT breaks off is logged as that (below). It read like a session
                chunk = await ur.read(65536)         # that closed its stream (`!! ConnectionResetError` for both), and the rule for sessions that are run
            except (ConnectionError, asyncio.IncompleteReadError, ssl.SSLError, OSError) as ex:      # again asks the log which of the two it was
                broken = type(ex).__name__
                break
            if not chunk:
                break
            n, tail = n + len(chunk), (tail + chunk)[-200:]
            marks.feed(chunk)
            try:
                writer.write(chunk)
                await writer.drain()
            except ConnectionError:
                gone = " (the session closed the stream)"
        if not broken and not gone and not came_whole(first, n, tail):
            broken = "the answer ended early"        # ADDED: the connection was closed before the answer was complete (it was logged as an answered call)
        served, blocked, finish = (x.encode() for x in marks.read())
        STATS["bytes_down"] += n
        uw.close()
        STATS["status_" + (status[0] if status else "none")] = STATS.get("status_" + (status[0] if status else "none"), 0) + 1
        if broken:                                   # ADDED: a failed call, written as the other two gateways write it (no " -> "); what a broken answer said
            what += f" !! {broken} after {n} bytes of the answer"      # about itself is not on record
            served = blocked = finish = b""
        else:
            what += f" -> {status[0] if status else '?'}, {n} bytes" + (f" (sent {resent + 1} times)" if resent else "") + (f", {served.decode()}" if served else "")
        if served:
            STATS["tier_" + served.decode()] = STATS.get("tier_" + served.decode(), 0) + 1
        if blocked:                                  # recorded, never sent again: a provider's safeguard is not worked around
            what += f", blocked {blocked.decode()}"
            STATS["blocked_" + blocked.decode()] = STATS.get("blocked_" + blocked.decode(), 0) + 1
        elif finish and finish != b"STOP":
            what += f", finish {finish.decode()}"
            STATS["finish_" + finish.decode()] = STATS.get("finish_" + finish.decode(), 0) + 1
        what += gone
        dump = os.environ.get("GATEWAY_DUMP")
        if dump:                                     # for finding faults only: what was sent and how the answer began
            k = f"{os.getpid()}_{STATS['requests']:04d}"          # several sessions may share the directory
            with open(os.path.join(dump, f"{k}.request.json"), "wb") as f:
                f.write(body)
            with open(os.path.join(dump, f"{k}.answer.txt"), "wb") as f:
                f.write(first)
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
        _api().note(log, f"{time.time() - t0:6.1f}s {what}")


async def main():
    _api().stop_if_starter_gone(PARENT, "gateway_vertex.py")      # ADDED: a launcher that says its number (GATEWAY_STARTER) and is gone already ends this program at once
    ap = argparse.ArgumentParser()
    ap.add_argument("--port-file", required=True)
    ap.add_argument("--secret", default=None)
    ap.add_argument("--log", default=None)
    ap.add_argument("--models", default="", help="serve these models only (comma-separated)")
    ap.add_argument("--project", default=os.environ.get("GOOGLE_CLOUD_PROJECT") or os.environ.get("ANTHROPIC_VERTEX_PROJECT_ID") or "")
    ap.add_argument("--location", default=os.environ.get("GOOGLE_CLOUD_LOCATION") or os.environ.get("CLOUD_ML_REGION") or "global")
    ap.add_argument("--google-tier", default=os.environ.get("GATEWAY_GOOGLE_TIER") or "", choices=["", "standard", "priority"],
                    help="pay-as-you-go tier asked for Google's models: priority = Priority PayGo; default: the standard tier")
    a = ap.parse_args()
    OPT.update(models={x for x in a.models.split(",") if x} or None, project=a.project or None, location=a.location, tier=a.google_tier or None,
               fallback={x for x in (os.environ.get("GATEWAY_FALLBACK_MODELS") or "").split(",") if x},
               whole=(os.environ.get("GATEWAY_WHOLE_ANSWERS") or "") not in ("", "0"),
               claude_project=os.environ.get("ANTHROPIC_VERTEX_PROJECT_ID") or a.project or None,
               claude_location=a.location if a.location != "global" else os.environ.get("CLOUD_ML_REGION") or "global")
    secret = a.secret or secrets.token_hex(16)
    access_token()                                   # fail early if the credentials do not work
    api = _api()
    api.started(a.log, "gateway_vertex.py", models=sorted(OPT["models"] or []), fallback=sorted(OPT["fallback"]))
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
    api.note(a.log, f"gateway stops: {json.dumps(STATS)}")


if __name__ == "__main__":
    asyncio.run(main())
