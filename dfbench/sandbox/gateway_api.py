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
"""Model-API gateway of ONE sandboxed agent session for the public model interfaces: the only network path out of the sandbox.

The agent program inside the sandbox holds no credential and may open TCP connections to one local port only (Landlock,
see llsandbox.py). This process runs OUTSIDE the sandbox, listens on 127.0.0.1:PORT and forwards the model calls of ONE
public interface (--api), and nothing else, to ONE upstream (--upstream), adding the credentials there:

    --api anthropic          POST /<SECRET>/v1/messages    POST /<SECRET>/v1/messages/count_tokens      the model is the body's "model"
    --api openai-responses   POST /<SECRET>/v1/responses                                                 the model is the body's "model"
    --api openai-chat        POST /<SECRET>/v1/chat/completions                                          the model is the body's "model"
    --api gemini             POST /<SECRET>/<v1beta|v1>/models/<model>:<streamGenerateContent|generateContent|countTokens>

    --upstream URL           a provider with a key. The call goes to URL + path (the query string too; of a Gemini call
                             `?alt=sse` and nothing else), with the header --auth-header set to --auth-prefix + the key. The
                             key is the value of the environment variable --key-env names, read from THIS process's
                             environment: never from a request, and written to no log, file or answer. Every credential
                             header the session sent is dropped; the interface's own headers (anthropic-version,
                             anthropic-beta, accept ...) are passed on; `Content-Type: application/json` is said by the
                             gateway. The body is passed on as it is. http:// addresses are for self-hosted models and tests.
    --upstream vertex        Vertex AI with application-default credentials (the token code of gateway_vertex.py), for agent
                             programs that have no Vertex AI mode of their own:
                               anthropic    -> .../publishers/anthropic/models/<model>:streamRawPredict (rawPredict when the body
                                               does not say "stream": true), the body without "model" and with "anthropic_version";
                                               count_tokens -> .../publishers/anthropic/models/count-tokens:rawPredict.
                                               The header anthropic-version is not passed on: the body names the version
                                               there, and Vertex AI refuses (400) a request whose header names another
                               gemini       -> .../publishers/google/models/<model>:<verb>, with what gateway_vertex.py does for
                                               Gemini CLI: a picture beside a tool's answer is moved into the answer
                               openai-chat  -> .../endpoints/openapi/chat/completions, the model named "google/<model>"
                               openai-responses is not offered by Vertex AI: the gateway does not start.
                             Project: --project, GOOGLE_CLOUD_PROJECT, ANTHROPIC_VERTEX_PROJECT_ID, else the quota project of the
                             credentials. Location: --location, GOOGLE_CLOUD_LOCATION, CLOUD_ML_REGION, else "global".

What a session gets, whatever the interface (the same as with gateway_vertex.py and gateway_chatgpt.py):
  - its own model only (--models). A call for another model gets 403 "this session's gateway serves ... only". Two kinds of
    model are served besides, and every call of one is marked in the log: the models of GATEWAY_FALLBACK_MODELS
    (comma-separated; "[fallback model]"), which an agent program falls back to when the provider's safeguard ends an
    answer of the model under test, and the models given with --also ("[also model]"), which an agent program itself
    cannot work without.
  - no tool the PROVIDER would run and nothing the provider would fetch for the model, so that a session has no web access
    through its model either: such a call gets 403 (provider_side() says what counts for each interface). What the gateway
    cannot see is a model that searches by itself whatever the request says: such a model is not one to name to a run.
  - nothing the provider has KEPT: a file or a picture named by an id, an earlier answer, a conversation, a stored prompt,
    cached content, a call that goes on at the provider when the session's connection has ended. What is kept there the
    gateway never saw. And no threshold that makes the provider's filter stricter than it is by itself: a refusal that a
    session ordered would stand in the log like the provider's own, and the rule for sessions that are run again reads it.
  - with the chat interface, no name at the top of a call and no kind of part that the interface's own definition does not
    have, unless the provider's entry names it (--chat-names, --chat-parts; docs/models.md): a provider somebody adds
    cannot be told to search or to fetch by a switch this rule has never heard of.
  - nothing else of the provider: other paths, GET, CONNECT get 403. One exception, answered HERE and never forwarded:
    GET .../models and .../models/<model> list the served models, because programs ask what there is before they begin
    (the Codex CLI reads a model catalog when it starts; the gateway for its ChatGPT login passes that question on, and
    the gateway for the programs' own Vertex AI modes refuses it).
A session has a shell and knows this address: it can send any bytes, not only what its agent program sends. So a request
is checked as THIS program reads it, and must be one that the provider's parser reads the same way: one JSON object in
UTF-8 with no name twice in an object (anything else gets 400); a compressed body is read if it is gzip and refused
otherwise; and provider_side() refuses what it could not look into (what is no list of objects where an interface has
a list, a name it reads in another spelling). No word of a request that holds a line break is passed on or logged, and
nothing that would have the provider read the request as something else than the call that was checked (a header
that names another method, a kind of body, a paid tier; for Google's front end, anything in the address but `?alt=sse`).
The limits are the same for the three gateways, whose requests are read by the readers below (MAX_BODY, MAX_VALUES, ROOM,
AT_ONCE): a body beyond them is refused however it is sent, and nothing of a refused request is kept in memory.
An answer is passed on as it comes, streamed ones as a stream. Not passed on: the provider's cookies, the headers that
name the account that pays, the project's name in an error of Vertex AI (crossed out), and any answer that repeats the key
(of an error that the endpoint broke off in the middle of the key, what came of the key is crossed out).
(What an answer still tells about the account: the provider's rate-limit counters, and the words of its errors.)
A request is sent again and again while no answer has begun (up to 25 minutes): when the connection fails, and, except for
the anthropic interface (Claude Code waits by itself), when the provider is busy (429, 5xx). With GATEWAY_WHOLE_ANSWERS=1
an answer is read to its end before any of it is passed on, and one that breaks off on the way is asked for again like a
call that got no answer (Gemini CLI ends a whole session on an answer that stops in the middle). An answer that had come
to its own end, by its length or its last chunk, when its connection failed has not broken off: it is the answer, also
where it is read before it is passed on (a busy answer, every answer with GATEWAY_WHOLE_ANSWERS), and also where it came
before the endpoint had read the whole request (an answer is read from the moment its request is written).

    gateway_api.py --port-file F --log F --models MODEL --api {anthropic|openai-responses|openai-chat|gemini}
                   (--upstream URL --key-env NAME --auth-header H --auth-prefix P [--header "K: V"]... | --upstream vertex) [--also M]...
                   [--chat-names NAME,...] [--chat-parts KIND,...]
                                                         prints nothing; writes "PORT SECRET" to F when it listens (a file
                                                         for the examiner's account alone: the secret opens the gateway)
The log has one line per request, in the form of the other gateways (`HH:MM:SS  12.3s POST /path [model] -> 200, N bytes`,
then ` (sent K times)`, `, blocked REASON`, `, finish REASON` where they apply; `!! ...` for a call that failed or was
refused). The path stands there without the session's secret: the log holds nothing that opens a gateway.
Its first line is `gateway starts: {...}`: the gateway, what it serves, and the form of the log. What a line
says of an answer is read from the answer's STRUCTURE (Marks), never looked for among its bytes: the rule for sessions
that are run again reads `blocked` and `finish` (dfbench/session.py, dfbench/run.py). It reads, too, the two ways in
which the three gateways say that the UPSTREAM failed a call: `!! WHAT after N tries` (no answer in all the tries) and
`!! WHAT after N bytes of the answer` (an answer that broke off; here, one that had come to its own end, by its length
or its last chunk, is an answered call whatever its connection did after that). A request that the session itself
broke off has neither, and no word a session can choose reaches the log with a blank in it (_safe). Requests that were
not answered get at most REFUSED_LINES lines a minute. Bodies are not logged; with GATEWAY_DUMP=DIR every request and
the beginning of its answer are written there, for finding faults. Stops when its parent process dies (the launcher),
or on SIGTERM.
A launcher may say its own process number in GATEWAY_STARTER: a gateway that does not find that process among its
ancestors when it begins ends at once, with exit code 1 and one line, and serves nothing (stop_if_starter_gone).
"""
import os

# The process that started this one, asked before anything else is read in: main() watches for its end. (It was asked
# there, when the gateway listened: a launcher that ended while its gateway was starting left a gateway that never stopped.
# One that was gone before even this statement is told by the number it gives: stop_if_starter_gone().)
PARENT = os.getppid()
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
import zlib                                          # noqa: E402

try:                                                 # part of the package ...
    from . import gateway_chatgpt as chatgpt
    from . import gateway_vertex as vertex
except ImportError:                                  # ... or started as a program: this file's directory is on the path
    import gateway_chatgpt as chatgpt
    import gateway_vertex as vertex

APIS = ("anthropic", "openai-responses", "openai-chat", "gemini")
CALL = {"anthropic": re.compile(r"^/v1/messages(/count_tokens)?$"),
        "openai-responses": re.compile(r"^/v1/responses$"),
        "openai-chat": re.compile(r"^/v1/chat/completions$"),
        "gemini": re.compile(r"^/(v1beta|v1)/models/([A-Za-z0-9@._-]+):(streamGenerateContent|generateContent|countTokens)$")}
LIST = {"anthropic": re.compile(r"^/v1/models(?:/(.+))?$"), "openai-responses": re.compile(r"^/v1/models(?:/(.+))?$"),
        "openai-chat": re.compile(r"^/v1/models(?:/(.+))?$"), "gemini": re.compile(r"^/(?:v1beta|v1)/models(?:/([^:]+))?$")}
OPT = {"api": None, "models": set(), "also": set(), "fallback": set(), "whole": False, "upstream": None, "key": "", "auth": ("Authorization", "Bearer "), "headers": [],
       "project": None, "quota": None, "location": "global", "tier": None, "vertex_at": None, "chat_names": set(), "chat_parts": set()}
# The chat interface as its own definition has it (OpenAI's reference of `POST /v1/chat/completions`): the names at the top of
# a call, and the kinds of part in a message's content. Many providers offer this interface, each with switches of its own,
# and some of those make the provider search the web or fetch a document. A name or a kind that is not here is refused
# unless the provider's entry names it (`chat_names`, `chat_parts` in providers.json, given here as --chat-names and
# --chat-parts). CHAT_KNOWN: names of single providers that the rule below reads itself, and lets through only in the form
# that asks for nothing (no model besides, no plugin, a search that is off).
CHAT_NAMES = frozenset({"messages", "model", "audio", "frequency_penalty", "function_call", "functions", "logit_bias", "logprobs", "max_completion_tokens", "max_tokens",
                        "metadata", "modalities", "n", "parallel_tool_calls", "prediction", "presence_penalty", "prompt_cache_key", "prompt_cache_retention",
                        "reasoning_effort", "response_format", "safety_identifier", "seed", "service_tier", "stop", "store", "stream", "stream_options", "temperature",
                        "tool_choice", "tools", "top_logprobs", "top_p", "user", "verbosity", "web_search_options"})
CHAT_PARTS = frozenset({"text", "image_url", "input_audio", "file", "refusal"})
CHAT_KNOWN = frozenset({"models", "plugins", "search_parameters"})
# The thresholds of Google's filter that a call may name: the ones that never block more than the provider does by itself
# (which is not the same for every model, so no other can be let through). None: the entry names no threshold.
LAX = (None, "OFF", "BLOCK_NONE", "HARM_BLOCK_THRESHOLD_UNSPECIFIED")
POLITE = 10                                          # seconds a request that finds no place is read for before it is told so (at_once)
RESEND_FOR = vertex.RESEND_FOR                       # seconds a request is sent again and again while no answer begins
STEP = 5                                             # seconds (times the number of tries, at most a minute) between two tries
CONNECT_WAIT = 30                                    # seconds to reach the upstream
HEAD_WAIT = 30 * 60                                  # seconds until an answer begins (a model may reason for many minutes before its first word,
IDLE_WAIT = 30 * 60                                  # and an answer that is not streamed begins when it is complete); seconds without a byte later on
BUSY = (429, 500, 502, 503, 504)
# The limits of one gateway, the same for the three gateways (gateway_vertex.py and gateway_chatgpt.py read a request with the
# readers below). A session can send its gateway any bytes, and the gateway runs outside the sandbox, on the examiner's memory.
MAX_BODY = 1 << 26                                   # bytes of a request's body, however it arrives: with a length, in chunks, compressed (then of what it expands to)
ROOM = 4 * MAX_BODY                                  # bytes of request bodies a gateway holds at a time; a body there is no room for waits
ROOM_WAIT = 300                                      # seconds it waits
MAX_VALUES = 1_000_000                               # values in a body's JSON: reading them takes up to two hundred bytes each, whatever the body's size
AT_ONCE = 64                                         # requests a gateway serves at a time (the published agent programs make six at most); one more is refused unread
REFUSED_LINES = 600                                  # lines a minute the log gets for requests that were not answered; what is beyond is counted in one line
KEEP = 1 << 23                                       # bytes of an answer (of one event of a streamed one) that are read for what the answer says about itself
LOG_FORM = 2                                         # what `gateway starts` says of the log: 2 = `blocked` and `finish` are read from the structure of the answers
CLIENT_RUN = re.compile(r"^(bash|text_editor)_[0-9]+$")       # tools Anthropic defines and the CLIENT runs
# A header is kept if its name is of HTTP's own characters and its value of visible ASCII: a line break in one would be a line of the session's own in what is sent on.
HEADER_NAME, HEADER_VALUE = re.compile(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+"), re.compile(r"[\t\x20-\x7e]*")
STRINGS = re.compile(rb'"[^"\\]*(?:\\.[^"\\]*)*(?:"|\\?\Z)', re.S)        # a JSON text's strings (one that does not end runs to the end: no search starts twice)
# Never passed on to the upstream: what belongs to one connection, every credential and account header of the session
# (it holds none that is real; the gateway's own are added), the choice of Vertex AI's paid tier (the gateway's to make), and
# what would have the provider read the request as something else than the JSON the gateway checked (another method, another
# kind of body: the gateway says `Content-Type: application/json` itself). A tier that a call names in its BODY (`service_tier`
# of the OpenAI and Anthropic interfaces) is passed on with the body: an agent's description may ask for one on purpose, and
# the gateway cannot tell whose choice it is. It costs the examiner's account, and the log does not show it.
DROP = {"host", "connection", "proxy-connection", "keep-alive", "transfer-encoding", "content-length", "te", "trailer", "upgrade", "expect", "accept-encoding",
        "content-encoding", "content-type", "x-http-method-override", "x-http-method", "x-method-override",
        "authorization", "proxy-authorization", "x-api-key", "x-goog-api-key", "api-key", "cookie", "x-goog-user-project", "openai-organization", "openai-project",
        "chatgpt-account-id", "x-vertex-ai-llm-request-type", "x-vertex-ai-llm-shared-request-type"}
QUERY_DROP = {"key", "api_key", "api-key", "access_token"}       # the same for credentials a program puts into the address (the Gemini interface allows ?key=)
GOOGLE_QUERY = ("", "alt=sse")                       # all a call may say in its address where Google's front end reads it (it takes headers and a method from there too)
CODEX_QUERY = re.compile(r"client_version=[0-9A-Za-z.+_-]{1,40}")       # all the Codex CLI says in an address: with its question for the model catalog
VERTEX_DROP = {"anthropic-version"}                  # never passed on to Vertex AI: the version of the Anthropic interface is named in the body there
# Never passed on to the session: the provider's cookies, and the headers that name the account that pays (a session's trace is published).
HIDE = {"connection", "keep-alive", "set-cookie", "openai-organization", "openai-project", "anthropic-organization-id"}
# The reasons that are the ordinary end of an answer (not logged); every other one is, as `, finish REASON` (Marks reads them).
ORDINARY = {"anthropic": {"end_turn", "tool_use", "stop_sequence", "pause_turn"}, "openai-chat": {"stop", "tool_calls", "function_call"}, "openai-responses": set(),
            "gemini": {"STOP"}}
STATS = {"requests": 0, "refused": 0, "bytes_up": 0, "bytes_down": 0}
_tls = {}
_held, _open, _quiet = {}, set(), {"minute": None, "n": 0, "more": 0}      # bytes of bodies in memory by request; the requests under way; the log's count of refused lines
_turned = set()                                      # the requests that found no place and are being read before they are told so (at_once)


def _count(key):
    STATS[key] = STATS.get(key, 0) + 1


def _safe(text, n=80):
    """A word of the session for the log. Whatever a session can choose (a method, an address, a model's name, a tool's
    kind, the words of an error it caused) is cut and reduced to plain characters without spaces, so that no session can
    write something into its log that reads like another record (session.py looks for ` -> ` and `, blocked ` there, and
    run.py for `, finish `, to decide whether a session is run again)."""
    return re.sub(r"[^A-Za-z0-9_.:@/?&=%+~-]", "_", str(text))[:n]


def first_words(method, target, secret):
    """The first words of a request's line in the log (the three gateways begin a line with them), and what the address
    says behind the session's secret: -> (words, address), the address None if it is not this session's. The words are
    made after the secret is cut off, and where the secret stands in an address besides (one that is not the session's
    own, a query) it is written as SECRET: the log lies in a trace that others read, and it holds nothing that opens a
    gateway."""
    mine = target.startswith(f"/{secret}/")
    rest = target[len(secret) + 1:] if mine else target
    return f"{_safe(method, 12)} {_safe(rest.replace(secret, 'SECRET'), 160)}", rest if mine else None


def listening(port_file, port, secret):
    """The gateway listens: "PORT SECRET" is written to its port file, whole or not at all, and the file is for the
    examiner's account alone (whatever this process's file mode mask is): with the secret another process of the machine
    is served the session's model."""
    tmp = port_file + ".tmp"
    with open(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
        os.fchmod(f.fileno(), 0o600)
        f.write(f"{port} {secret}\n")
    os.replace(tmp, port_file)


def crossed(data, *names, cut=False):
    """An error of Vertex AI as a session gets it. Such errors name the project of the call, which is the examiner's (a
    session's trace is published): the names are crossed out, at the same length, so that the answer's own length holds.
    cut: the endpoint broke the answer off (error_whole), and a name it ends in the middle of is crossed out as far as it came.
    The longest name first, and names of one length in one order: where one name holds another (the project begins the
    name of the quota project), the shorter one, crossed out first, left the rest of the longer one standing
    (`--------quota-project`), in the order of a set, which changes from one start of a gateway to the next."""
    for name in sorted(set(names) - {None, ""}, key=lambda name: (-len(name), name)):
        data = data.replace(name.encode(), b"-" * len(name))
        for k in range(len(name) - 1, 0, -1) if cut else ():
            if data.endswith(name[:k].encode()):
                data = data[:-k] + b"-" * k
                break
    return data


def note(log, text, key=""):
    """One line of a gateway's log (the three gateways write through here). Lines of requests that were not answered (refused
    at the door, or failed) are limited to REFUSED_LINES a minute, and what is beyond is counted in one line when the minute
    is over: a session can send its gateway thousands of requests a second, and the log lies in a trace that is published."""
    if not log:
        return
    now, lines = time.strftime("%H:%M:%S"), []
    listed = " -> " in text or text.startswith("gateway ")
    minute = int(time.time() // 60)
    if _quiet["more"] and (minute != _quiet["minute"] or text.startswith("gateway stops")):
        lines.append(f"{now} ({_quiet['more']} more requests were refused or failed in one minute and are not listed)")
        _quiet["more"] = 0
    if not listed:
        if minute != _quiet["minute"]:
            _quiet.update(minute=minute, n=0)
        _quiet["n"] += 1
        if _quiet["n"] > REFUSED_LINES:
            _quiet["more"] += 1
            text = None
    if text is not None:
        lines.append(f"{now} {text.replace(key, '[the key]') if key else text}")
    if lines:
        with open(log, "a") as f:
            f.write("\n".join(lines) + "\n")


def _note(log, text):
    note(log, text, OPT["key"])


def started(log, gateway, **facts):
    """The first line of a gateway's log: which gateway this is, what it serves, and the form of its log (LOG_FORM). The
    rule for sessions that are run again reads the form: only a log of this form says how the answers ended."""
    note(log, "gateway starts: " + json.dumps(dict(gateway=gateway, log=LOG_FORM, **facts), sort_keys=True))


def stop_if_starter_gone(parent, gateway):
    """A gateway's first step (main(), in the three gateways): it ends at once, with exit code 1 and one line, where the
    process that started it is gone already. That process says its own number in GATEWAY_STARTER; without it nothing is
    asked. A gateway watches for the end of its parent (`parent`, asked with its first statement), but the interpreter
    takes some hundredths of a second to come to that statement, and a launcher that had ended by then had handed the
    gateway to another process (the machine's init, or a subreaper): the gateway watched that one, and never stopped. So
    the starter must be the parent or one of the parent's ancestors (a launcher may start its gateway through a
    supervisor, sandbox/supervise.py); where it is neither, it is gone, and nothing is served."""
    starter = os.environ.get("GATEWAY_STARTER") or ""
    if not starter:
        return
    if not starter.isdecimal():
        sys.exit(f"{gateway}: GATEWAY_STARTER takes the process number of whoever starts the gateway, not {_safe(starter, 40)}")
    pid = parent
    for _ in range(4096):                            # (from the parent up: the first process of the machine, or of a container, has no parent there)
        if pid == int(starter):
            return
        if pid <= 1:
            break
        try:
            with open(f"/proc/{pid}/stat") as f:
                pid = int(f.read().rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):    # gone meanwhile, or not this account's to read
            break
    sys.exit(f"{gateway}: the process that started this one ({starter}) is gone, or is not among the ancestors of this process: nothing is served")


def _refuse(writer, code, msg):
    STATS["refused"] += 1
    body = json.dumps({"error": {"message": msg}}).encode()
    writer.write(f"HTTP/1.1 {code} Refused\r\nContent-Type: application/json\r\nContent-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode() + body)


def _answer(writer, value):
    body = json.dumps(value).encode()
    writer.write(f"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode() + body)


# ------------------------------------------------------------------------------------------------ what a session may ask for
def served(model):
    """Is this model served to the session? -> None: no; "": yes, the model under test; " [fallback model]" or " [also model]":
    yes, and the call is marked so in the log (a fallback model of the run; a model the agent program itself needs).
    On Vertex AI a model may be named with a version (`name@version`): the name counts, as in gateway_vertex.py."""
    name = model.split("@")[0] if OPT["upstream"] == "vertex" else model
    if OPT["upstream"] == "vertex" and OPT["api"] != "openai-chat" and not re.fullmatch(r"[A-Za-z0-9._-]+(@[A-Za-z0-9._-]+)?", model):
        return None                                      # (the name becomes a part of Vertex AI's path: a name and a version, nothing that reads like a path)
    if name in OPT["fallback"]:
        return " [fallback model]"
    return "" if name in OPT["models"] else " [also model]" if name in OPT["also"] else None


def models_named(api, request, model):
    """Every model a call names: the one that is to answer, and the ones the provider is asked to go on with if that one
    does not (`fallbacks` of the Anthropic interface; `models`, which OpenRouter takes with the chat interface and which
    is held to the same rule wherever a body names its model). All of them must be served, and a call that names a
    fallback model is marked as one: the gateway cannot tell which of them answered."""
    more = []
    if api == "anthropic" and request.get("fallbacks") is not None:
        f = request["fallbacks"]
        more = [x.get("model") if isinstance(x, dict) else x for x in f] if isinstance(f, list) else [None]      # "default": the provider would choose the model
    if api != "gemini" and request.get("models") is not None:
        more += request["models"] if isinstance(request["models"], list) else [None]        # (what is no list names no model this gateway could check)
    if api == "gemini":                                  # the address names the model. A body that names one too (the request whose tokens are
        for r in (request, request.get("generateContentRequest"), request.get("generate_content_request")):      # counted does) must name the same
            if isinstance(r, dict) and "model" in r:
                more.append(model if isinstance(r["model"], str) and r["model"].removeprefix("models/") == model else None)
    return [model] + more


def _fold(name):
    """A name as a parser that is lenient about spelling may read it: without case, underscores, hyphens or blanks."""
    return re.sub(r"[\s_-]", "", str(name)).lower()


def _data(value):
    """Is this data sent along (`data:image/png;base64,...`), as opposed to the address of something the provider would fetch?"""
    return isinstance(value, str) and value[:5].lower() == "data:"


def _web(value):
    """Is this the address of something on the internet (as opposed to data sent along, `data:...`)?"""
    return isinstance(value, str) and bool(re.match(r"\s*[A-Za-z][A-Za-z0-9+.-]*://", value))


def provider_side(api, request):
    """-> what in a model call the PROVIDER would run or fetch for the model (sorted names, fit for the log); empty: nothing.
    A session has no network, so its only way to the internet would be through the provider of its model: a search or
    fetch tool the provider runs, a remote MCP server the provider connects to, a container of the provider with code
    execution, or a picture or document the provider is asked to download from an address. All of it is refused; what the
    agent program runs itself inside the sandbox (functions, custom tools, Anthropic's bash and text editor tools) passes.

    Refused with it, in every interface, is what the provider has KEPT and a call only names: a file or a picture by its
    id (a picture the provider made, too, by the id of the call that made it), a container in which it ran code, an
    earlier answer, a conversation, a stored prompt, cached content, an item by reference, and a call that is to go on at
    the provider after the connection has ended. What is kept there (tools among it) the gateway never saw, and it
    belongs to the account that pays, which other work may share. A session itself can put no file there (the paths for
    that are not served). Of an answer of its own that the provider stores, a later call can name the items one by one,
    each in its own form, which may carry the item's id (a reasoning item by its id is how programs that keep `store`
    on send it back): that passes; the answer as a whole, and an item by a bare reference, do not.
    Also refused: a threshold that makes the provider's filter block more than it does by itself
    (Gemini's `safetySettings`, and the same settings in a chat call to Vertex AI). The provider's answer to such a call
    reads `blockReason: SAFETY` like a refusal of its own, and the rule for sessions that are run again goes by that.
    And for the chat interface, which many providers offer with switches of their own: a name at the top of a call or a
    kind of part that the interface's definition does not have (CHAT_NAMES, CHAT_PARTS), unless the provider's entry
    names it (OPT["chat_names"], OPT["chat_parts"]).

    A session can send its gateway any bytes, so the rule must hold for every way of writing a call that the PROVIDER's
    parser takes, not only for the way the agent programs write it. What this rule could not see is refused with the rest:
      - where an interface has a list (tools, messages, parts), anything that is no list of objects. Google's parser takes
        one object for a list of one (its own examples write `"contents": {"parts": {"text": ...}}`): there one object is
        looked into like a list of one;
      - a name this rule reads, spelled otherwise (`Tools`, `file-data`): a parser that is lenient about names would read
        what stands under it, and this rule would not;
      - a picture, a file or a document given as anything but data in the call itself, in a part or in an item of its
        own at the top of the Responses interface's `input` (whether a provider's parser takes such an item is not known);
        and the same in what an item of `input` hands back of a tool the provider ran: the pictures of a
        `code_interpreter_call` (`outputs`, each by its `url`), the files of a `file_search_call` (`results`, by their ids)."""
    found = set()

    def spelled(obj, *names):
        folded = {_fold(n) for n in names}
        found.update(f"spelled-{k}" for k in obj if k not in names and _fold(k) in folded)

    def listed(v, what, one=False):
        """What stands where the interface has a list: -> the objects in it (`one`: one object stands for a list of one)."""
        if v is None:
            return []
        if one and isinstance(v, dict):
            return [v]
        if isinstance(v, list) and all(isinstance(x, dict) for x in v):
            return v
        found.add(f"{what}-not-a-list-of-objects")
        return []

    def stricter(*settings):
        """Thresholds of Google's filter as a call names them (a list of {"category", "threshold", "method"}): is one among
        them that could block more than the provider does by itself? Only OFF and BLOCK_NONE never do; an entry without a
        threshold changes nothing, unless it names another method of measuring."""
        for s in [x for v in settings for x in listed(v, "safetySettings", one=True)]:
            spelled(s, "threshold", "method", "category")
            if s.get("threshold") not in LAX or (s.get("threshold") not in ("OFF", "BLOCK_NONE") and s.get("method") is not None):
                found.add("safetySettings")

    def anthropic_tool(t):
        if not isinstance(t, dict):
            found.add("tool-not-an-object")
            return
        spelled(t, "type")
        kind = t.get("type")
        if kind is not None and kind != "custom" and not CLIENT_RUN.match(str(kind)):       # web_search_*, web_fetch_*, code_execution_*, mcp_toolset, advisor_* ...
            found.add(str(kind))

    def blocks(content):
        """The content blocks of a message of the Anthropic interface, with the blocks inside a tool's answer and inside a
        document made of blocks. What a model wrote as the arguments of a tool call is not content and is not looked into."""
        if content is None or isinstance(content, str):
            return
        for b in listed(content, "content"):
            spelled(b, "type", "source", "content", "tool", "file_id")
            yield b
            yield from blocks(b.get("content"))
            if isinstance(b.get("source"), dict):
                yield from blocks(b["source"].get("content"))

    if api == "anthropic":
        spelled(request, "model", "models", "fallbacks", "tools", "mcp_servers", "container", "messages", "system")
        for t in listed(request.get("tools"), "tools"):
            anthropic_tool(t)
        if request.get("mcp_servers"):
            found.add("mcp_servers")
        if request.get("container") is not None:
            found.add("container")
        for message in listed(request.get("messages"), "messages") + [{"content": request.get("system")}]:
            spelled(message, "content")
            for b in blocks(message.get("content")):
                source = b.get("source")
                if source is not None and not isinstance(source, dict):
                    if b.get("type") != "search_result" or not isinstance(source, str):      # (a search result of the client's own names where it is from, in a text:
                        found.add("source-not-an-object")                                    # nothing is fetched for it)
                elif source is not None:
                    spelled(source, "type", "url", "content", "file_id")
                    if _fold(source.get("type")) == "url" or "url" in source:                # a picture or a document the provider would download
                        found.add(f"{b.get('type')}-by-url")
                    elif source.get("type") not in ("base64", "text", "content") or "file_id" in source:
                        found.add(f"{b.get('type')}-kept-at-the-provider")                   # a file by its id; or a kind of source this rule has not heard of
                if b.get("file_id") is not None:                                             # (a file by its id in the block itself, for the provider's container)
                    found.add(f"{b.get('type')}-kept-at-the-provider")
                if b.get("type") == "tool_addition" or "tool" in b:                          # a tool declared in the middle of a conversation: the same rule
                    t = b.get("tool") if isinstance(b.get("tool"), dict) else {}
                    spelled(t, "type", "definition")
                    if t.get("type") == "tool_definition":
                        anthropic_tool(t.get("definition"))
                    elif t.get("type") != "tool_reference":
                        found.add("tool_addition")
    elif api == "openai-responses":
        spelled(request, "model", "models", "tools", "input", "prompt", "previous_response_id", "conversation", "background")
        found.update(chatgpt.provider_tools(request))                                        # the rule of the Codex gateway: functions and custom tools only

        def lists(tools):                                                                    # that rule looks into lists of objects: nothing else may stand for one
            for t in listed(tools, "tools"):
                spelled(t, "type", "tools")
                if "tools" in t:
                    lists(t["tools"])
        lists(request.get("tools"))
        if request.get("prompt") is not None:                                                # a prompt kept at the provider may declare tools the gateway cannot see
            found.add("stored-prompt")
        for name, what in (("previous_response_id", "earlier-answer"), ("conversation", "conversation")):
            if request.get(name) is not None:                                                # what the provider kept of earlier calls: the same
                found.add(f"{what}-kept-at-the-provider")
        if request.get("background") not in (None, False):                                   # the call would go on at the provider when the session's connection has ended
            found.add("background")
        for item in listed(None if isinstance(request.get("input"), str) else request.get("input"), "input"):
            spelled(item, "type", "tools", "content", "output", "role", "id", "result", "outputs", "results", "container_id")
            if _fold(item.get("type")) == "itemreference" or not ("type" in item or "role" in item):
                found.add("item-kept-at-the-provider")                                       # an item by its id (what has neither a kind nor a role is read as one)
            if _fold(item.get("type")) == "imagegenerationcall":                             # a picture the provider made: in the call itself, or kept there and named
                if _web(item.get("result")):                                                 # by the id of the call that made it
                    found.add("image_generation_call-by-url")
                elif item.get("id") is not None and not (isinstance(item.get("result"), str) and item["result"]):
                    found.add("image_generation_call-kept-at-the-provider")
            if item.get("container_id") is not None:                                         # the container in which the provider ran code, kept there (the item of a
                found.add("container-kept-at-the-provider")                                  # `code_interpreter_call` names it)
            if "tools" in item:                                                              # the CLI declares its tools in items of the type `additional_tools`:
                lists(item["tools"])                                                         # a list of tools in any other item is not looked into by that rule
                if item.get("type") != "additional_tools":
                    found.add("tools-in-another-item")
            parts = [item]                                                                   # the item itself (a part named as an item of `input`), the parts of
            for key in ("content", "output", "outputs", "results"):                          # a message and of a tool's answer, and what a tool of the provider gave:
                v = item.get(key)                                                            # the pictures of a `code_interpreter_call`, the files of a `file_search_call`
                parts += listed(v, key) if isinstance(v, list) else [v]
            for part in parts:
                if isinstance(part, dict):
                    spelled(part, "type", "image_url", "file_url", "file_id", "url")
                    kind = part.get("type") or item.get("type") or "untyped"                 # (an entry of `results` has no kind of its own: named after its item)
                    if part.get("file_url") is not None or not all(part.get(k) is None or _data(part[k]) for k in ("image_url", "url")):
                        found.add(f"{kind}-by-url")
                    if part.get("file_id") is not None:                                      # a file or a picture by its id
                        found.add(f"{kind}-kept-at-the-provider")
    elif api == "openai-chat":
        spelled(request, "model", "models", "tools", "web_search_options", "plugins", "search_parameters", "messages", "extra_body", "google")
        # What the interface's own definition does not have, and the provider's entry does not name: refused (a name the rule
        # reads in another spelling is said above).
        ours = CHAT_NAMES | CHAT_KNOWN | OPT["chat_names"]
        found.update(f"name-{k}" for k in request if k not in ours and f"spelled-{k}" not in found)
        for t in listed(request.get("tools"), "tools"):
            spelled(t, "type")
            if t.get("type") != "function":
                found.add(str(t.get("type") or "untyped"))
        if request.get("web_search_options") is not None:                                    # OpenAI's search models
            found.add("web_search_options")
        if request.get("plugins"):                                                           # OpenRouter: web search, file parsing
            found.add("plugins")
        search = request.get("search_parameters")                                            # xAI: live search
        if isinstance(search, dict):
            spelled(search, "mode")
        if search is not None and not (isinstance(search, dict) and search.get("mode") == "off"):
            found.add("search_parameters")
        # Vertex AI's chat interface takes Google's own settings under `extra_body.google` (a client library lays them into the
        # call as `google`): where a provider's entry names one of the two, cached content and the filter are as in a Gemini call.
        extra = request.get("extra_body")
        if extra is not None and not isinstance(extra, dict):
            found.add("extra_body-not-an-object")
        for holder in (extra, request):
            google = holder.get("google") if isinstance(holder, dict) else None
            if isinstance(google, dict):
                spelled(google, "cached_content", "cachedContent", "safety_settings", "safetySettings")
                if google.get("cached_content") or google.get("cachedContent"):
                    found.add("cachedContent")
                stricter(google.get("safety_settings"), google.get("safetySettings"))
            elif google is not None:
                found.add("google-not-an-object")
        for message in listed(request.get("messages"), "messages"):
            spelled(message, "content", "audio")
            if isinstance(message.get("audio"), dict) and message["audio"].get("id") is not None:      # an earlier answer in sound, by its id
                found.add("audio-kept-at-the-provider")
            content = message.get("content")
            for part in [] if content is None or isinstance(content, str) else listed(content, "content"):
                spelled(part, "type", "image_url", "video_url", "audio_url", "file")
                if not (isinstance(part.get("type"), str) and part["type"] in CHAT_PARTS | OPT["chat_parts"]):
                    found.add(f"part-{part['type'] if isinstance(part.get('type'), str) else 'untyped'}")
                for key in ("image_url", "video_url", "audio_url", "file"):
                    v = part.get(key)
                    if isinstance(v, dict):
                        spelled(v, "url", "file_url", "file_id")
                    address = v.get("url", v.get("file_url")) if isinstance(v, dict) else None if key == "file" else v
                    if any(_web(x) for x in (list(v.values()) if isinstance(v, dict) else [v])) or not (address is None or _data(address)):
                        found.add(f"{key.removesuffix('_url')}-by-url")
                    if isinstance(v, dict) and v.get("file_id") is not None:                 # a file by its id
                        found.add(f"{key.removesuffix('_url')}-kept-at-the-provider")
    elif api == "gemini":
        spelled(request, "model", "tools", "contents", "systemInstruction", "system_instruction", "cachedContent", "cached_content", "generateContentRequest",
                "generate_content_request", "generationConfig", "generation_config", "safetySettings", "safety_settings", "modelArmorConfig", "model_armor_config")
        found.update(k for t in listed(request.get("tools"), "tools", one=True) for k in t if k not in ("functionDeclarations", "function_declarations"))
        if request.get("cachedContent") or request.get("cached_content"):                    # content kept at the provider may hold tools the gateway cannot see
            found.add("cachedContent")
        # The provider's filter, made stricter by the call itself: its thresholds, or a screening template kept in the project.
        stricter(request.get("safetySettings"), request.get("safety_settings"))
        if request.get("modelArmorConfig") is not None or request.get("model_armor_config") is not None:
            found.add("modelArmorConfig")
        choosing = ("routingConfig", "routing_config", "modelSelectionConfig", "model_selection_config", "modelConfig", "model_config")
        for config in (request.get("generationConfig"), request.get("generation_config")):   # the provider would choose the model that answers (Vertex AI's model routing;
            if isinstance(config, dict):                                                     # `modelConfig` is the name Vertex AI reads, `modelSelectionConfig` the programs' own)
                spelled(config, *choosing)
                found.update(k for k in choosing if k in config)
            elif config is not None:
                found.add("generationConfig-not-an-object")
        for nested in (request.get("generateContentRequest"), request.get("generate_content_request")):     # the request whose tokens are to be counted
            if isinstance(nested, dict):
                found.update(provider_side(api, nested))
            elif nested is not None:
                found.add("generateContentRequest-not-an-object")
        system = [x for x in (request.get("systemInstruction"), request.get("system_instruction")) if x is not None]
        if not all(isinstance(x, dict) for x in system):
            found.add("systemInstruction-not-an-object")
        for content in listed(request.get("contents"), "contents", one=True) + [x for x in system if isinstance(x, dict)]:
            spelled(content, "parts")
            parts = listed(content.get("parts"), "parts", one=True)
            for part in list(parts):                                                         # the parts inside a tool's answer
                spelled(part, "fileData", "file_data", "functionResponse", "function_response")
                for answer in (part.get("functionResponse"), part.get("function_response")):
                    if isinstance(answer, dict):
                        spelled(answer, "parts")
                        parts = parts + listed(answer.get("parts"), "parts", one=True)
                    elif answer is not None:
                        found.add("functionResponse-not-an-object")
            for part in parts:
                spelled(part, "fileData", "file_data")
                if "fileData" in part or "file_data" in part:                                # a file the provider would fetch: the web, its own storage
                    found.add("fileData")
    names = sorted(_safe(x, 60) for x in found)
    return names[:12] + ([f"and-{len(names) - 12}-more"] if len(names) > 12 else [])         # (a call can name tools without end: the log and the answer stay short)


def strictly(body):
    """A request body as JSON that every parser reads alike: UTF-8, no name twice in one object, no number that JSON does not
    have. What two parsers can read differently could show the gateway one request and the provider another (the second
    `tools` of an object counts here; a provider might take the first). And at most MAX_VALUES values: a body of a few
    kilobytes, compressed, can hold millions of empty objects, each of which costs this process some two hundred bytes
    (counted before anything is read: every value but the first stands behind a comma or opens a list or an object)."""
    def pairs(items):
        d = dict(items)
        if len(d) != len(items):
            raise ValueError("a name twice in one object")
        return d

    def constant(name):
        raise ValueError(name)
    bare = STRINGS.sub(b"", body)
    if bare.count(b",") + bare.count(b"[") + bare.count(b"{") > MAX_VALUES:
        raise ValueError("too many values")
    del bare
    try:
        request = json.loads(body.decode("utf-8"), object_pairs_hook=pairs, parse_constant=constant)
    except RecursionError:
        raise ValueError("lists inside lists, too deep to read") from None
    if not isinstance(request, dict):
        raise ValueError("not an object")
    return request


def plain(body, encoding):
    """A request body that came compressed, as the gateway can read it. -> the bytes, or None if it cannot (a compression
    the standard library has no reader for, or more than MAX_BODY bytes)."""
    for name in reversed([e.strip().lower() for e in encoding.split(",") if e.strip()]):
        if name == "identity":
            continue
        if name not in ("gzip", "x-gzip", "deflate"):
            return None
        try:
            d = zlib.decompressobj(31 if name != "deflate" else 15)
            body = d.decompress(body, MAX_BODY)
            if d.unconsumed_tail or not d.eof:
                return None
        except zlib.error:
            return None
    return body


# ------------------------------------------------------------------------------------------------ a request, read strictly
class Unfit(Exception):
    """A request that is not in the form a gateway reads, or that there is no room for: refused, and nothing of it is kept.
    status and words are the answer, mark is what the log says."""

    def __init__(self, status, words, mark):
        super().__init__(words)
        self.status, self.words, self.mark = status, words, mark


async def read_head(reader):
    """The head of a request. -> (method, address, [(header's name, value)]). The method and the address must be visible
    ASCII, and of the header lines only those are kept whose name is of HTTP's own characters and whose value is visible
    ASCII: the gateways put these words into the request they send on and into the log, where a line feed or carriage
    return of the session's would begin a line of the session's own. Unfit: what is no such head."""
    try:
        head = await reader.readuntil(b"\r\n\r\n")
    except asyncio.LimitOverrunError:
        raise Unfit(400, "not an HTTP request", "not an HTTP request") from None
    lines = head[:-4].decode("latin-1").split("\r\n")
    first = lines[0].split(" ", 2)
    if len(first) != 3 or not first[0] or not first[1] or re.search(r"[^\x21-\x7e]", first[0] + first[1]):
        raise Unfit(400, "not an HTTP request", "not an HTTP request")
    headers = []
    for ln in lines[1:]:
        k, colon, v = ln.partition(":")
        k, v = k.strip(" \t"), v.strip(" \t")
        if colon and HEADER_NAME.fullmatch(k) and HEADER_VALUE.fullmatch(v):
            headers.append((k, v))
    return first[0], first[1], headers


def _length(headers):
    """How a request says where its body ends: -> the number of bytes, None for a body in chunks, 0 for no body. One way
    only, and a length in digits only (Python's int() also reads `+5` and `5_000`). Unfit: anything else, or a body
    above the limit."""
    lengths = [v for k, v in headers if k.lower() == "content-length"]
    chunked = [v for k, v in headers if k.lower() == "transfer-encoding"]
    if len(lengths) + len(chunked) > 1 or (lengths and not re.fullmatch(r"[0-9]{1,15}", lengths[0])) or (chunked and chunked[0].lower() != "chunked"):
        raise Unfit(400, "a request's body has one length in digits (Content-Length), or is sent in chunks", "no plain length")
    if lengths and int(lengths[0]) > MAX_BODY:
        raise Unfit(413, f"the request is too large (the limit is {MAX_BODY >> 20} MB)", "too large")
    return int(lengths[0]) if lengths else None if chunked else 0


async def _chunks(reader, keep):
    """A body in chunks, read to its end. -> its pieces (none when they are not kept). One of more than MAX_BODY bytes is not
    kept: it is read on and dropped, as far as drop_body() reads, and is Unfit; so is a chunk whose size is no plain
    hexadecimal number."""
    pieces, n, over = [], 0, not keep
    while True:
        try:
            line = (await reader.readline()).split(b";")[0].strip()
        except ValueError:                           # a line longer than the reader's limit
            line = b""
        if not re.fullmatch(rb"[0-9A-Fa-f]{1,8}", line):
            raise Unfit(400, "not an HTTP request", "not an HTTP request")
        size = int(line, 16)
        if size == 0:
            for _ in range(64):                      # lines that may follow the last chunk, to the empty one
                if (await reader.readline()).strip() == b"":
                    break
            break
        n += size
        if n > MAX_BODY and not over:
            pieces, over = [], True
        if n > 8 * MAX_BODY:
            break
        while size:                                  # (never more than a piece in memory when nothing is kept)
            piece = await reader.readexactly(min(size, 1 << 16))
            size -= len(piece)
            if not over:
                pieces.append(piece)
        await reader.readline()
    if keep and over:
        raise Unfit(413, f"the request is too large (the limit is {MAX_BODY >> 20} MB)", "too large")
    return pieces


async def _room(reader, n):
    """Room for n more bytes of this request's body among the bodies the gateway holds; it waits for it. Unfit: none in time."""
    end = time.time() + ROOM_WAIT
    while sum(_held.values()) + n > ROOM:
        if time.time() > end:
            raise Unfit(503, "this gateway holds too many large requests at a time", "no room")
        await asyncio.sleep(0.05)
    _held[reader] = _held.get(reader, 0) + n


async def read_body(reader, headers):
    """The body of a request, at most MAX_BODY bytes however it is sent. Unfit: see _length() and _chunks(). (One that is
    too large is read and dropped before it is refused: drop_body().)"""
    try:
        n = _length(headers)
    except Unfit as ex:
        if ex.status == 413:
            await drop_body(reader, headers)
        raise
    await _room(reader, MAX_BODY if n is None else n)
    if n is not None:
        return await reader.readexactly(n) if n else b""
    body = b"".join(await _chunks(reader, True))
    _held[reader] = len(body)                        # (a body in chunks was given the room of the largest; now its length is known)
    return body


async def drop_body(reader, headers, seconds=30):
    """Read the body of a request that is refused, and keep nothing of it. It is read all the same, as far as eight times
    the limit and for half a minute: a program that is still sending when its answer comes sees a broken connection
    instead of the refusal, and takes that for a fault of the network."""
    async def read():
        lengths = [v for k, v in headers if k.lower() == "content-length" and re.fullmatch(r"[0-9]{1,15}", v)]
        if any(k.lower() == "transfer-encoding" for k, _ in headers):
            await _chunks(reader, False)
        n = min(int(lengths[0]), 8 * MAX_BODY) if lengths else 0
        while n:
            piece = await reader.read(min(n, 1 << 16))
            if not piece:
                break
            n -= len(piece)
    try:
        await asyncio.wait_for(read(), seconds)
    except (Unfit, asyncio.TimeoutError, asyncio.IncompleteReadError, ConnectionError, ValueError):
        pass


def at_once(handler, log, stats):
    """The handler of a gateway's connections, with the bound on requests served at a time: one more than AT_ONCE is told
    so (503) and is not served. -> the function the server calls for each connection. When a request has ended, the
    room its body took is free again.

    The request that finds no place is read and dropped before it is answered, like every other refusal. Answered unread,
    a program that was still sending a large call saw a broken connection in place of the 503 and closed its session with
    the words of a network failure, for which a session is run again; and a session could bring that about by holding the
    places itself, with connections that send nothing. As many requests as are served at a time are turned away in this
    way. What comes beyond them is answered at once, unread, as before: the rule for sessions that are run again reads
    these lines of the log (dfbench/run.py, ending())."""
    async def served(reader, writer):
        if len(_open) >= AT_ONCE:
            stats["refused"] = stats.get("refused", 0) + 1
            note(log, "   0.0s ? [refused: too many requests at a time]")
            if len(_turned) < AT_ONCE:
                _turned.add(reader)
                try:
                    await drop_body(reader, (await asyncio.wait_for(read_head(reader), POLITE))[2], POLITE)
                except Exception:                    # (no request came, or none this gateway reads: it is told the same)
                    pass
                finally:
                    _turned.discard(reader)
            body = b'{"error": {"message": "this gateway serves no more requests at a time"}}'
            try:
                writer.write(b"HTTP/1.1 503 Refused\r\nContent-Type: application/json\r\nContent-Length: %d\r\nRetry-After: 1\r\nConnection: close\r\n\r\n" % len(body) + body)
                await writer.drain()
                writer.close()
            except (ConnectionError, OSError):
                pass
            return
        _open.add(reader)
        try:
            await handler(reader, writer)
        finally:
            _open.discard(reader)
            _held.pop(reader, None)
    return served


# ------------------------------------------------------------------------------------------------ what an answer says about itself
class Marks:
    """What an answer says about itself, read from its STRUCTURE while it passes:
        blocked   the provider's filter refused the prompt of a Gemini call (`promptFeedback.blockReason` of a response)
        finish    why the answer ended, if not in the ordinary way: `candidates[].finishReason` (Gemini), `stop_reason` of the
                  message or of a `message_delta` event (Anthropic), `choices[].finish_reason` (OpenAI chat),
                  `incomplete_details.reason` of the response (OpenAI Responses)
        tier      which tier of Vertex AI served a Gemini call (`usageMetadata.trafficType`)
    The examiner decides from these marks whether a session is run again (dfbench/session.py, dfbench/run.py), so they are
    never looked for among the answer's bytes: the arguments of a function call stand in an answer as JSON of the model's
    writing, and a session can have its model write `"blockReason": "..."` there. An answer is read as a parser reads it
    (the head; the body out of its chunks; one JSON document, or one in each `data:` event of a stream), and only the
    named places of each response object count. An answer of more than KEEP bytes that is no stream, or one event of
    more than that, is not read: it says nothing. feed() takes the answer's bytes as they come, from its first line."""

    def __init__(self, api):
        self.api, self.tier, self.blocked, self.finish = api, "", "", ""
        self._head, self._lost, self._stream, self._chunked = bytearray(), False, False, False
        self._left, self._after, self._size, self._ended = 0, 0, bytearray(), False      # where the reader stands in a body sent in chunks
        self._line, self._skip, self._event, self._doc = b"", False, [], bytearray()
        self._bytes = 0                              # bytes of the event that is being read, counted as they come (summed up at every line, an event of many lines cost the square of them)

    def feed(self, data):
        if self._lost or not data:
            return
        try:
            if self._head is not None:
                self._head += data
                while True:
                    at = self._head.find(b"\r\n\r\n")
                    if at < 0:
                        self._lost = len(self._head) > 1 << 20
                        return
                    head, data = bytes(self._head[:at]), bytes(self._head[at + 4:])
                    lines = head.decode("latin-1").split("\r\n")
                    status = lines[0].split(" ", 2)[1:2]
                    if status and status[0].startswith("1"):                 # a notice before the answer itself
                        self._head = bytearray(data)
                        continue
                    h = {k.strip().lower(): v.strip().lower() for k, _, v in (ln.partition(":") for ln in lines[1:])}
                    if status != ["200"] or h.get("content-encoding", "identity") not in ("", "identity"):
                        self._lost = True                                    # an error says nothing of this kind; a compressed answer is not read
                        return
                    self._head, self._chunked, self._stream = None, "chunked" in h.get("transfer-encoding", ""), h.get("content-type", "").startswith("text/event-stream")
                    break
            if self._chunked:
                data = self._out_of_chunks(data)
            if self._stream:
                lines = (self._line + data).split(b"\n")
                self._line = lines.pop()
                for ln in lines:
                    self._of_a_stream(ln)
                if len(self._line) > KEEP:                                   # a line that does not end: what is left of it is passed over
                    self._line, self._skip, self._event, self._bytes = b"", True, [], 0
            elif len(self._doc) + len(data) <= KEEP:
                self._doc += data
            else:
                self._lost = True
        except Exception:                                                    # an answer this reader cannot follow says nothing; it is passed on all the same
            self._lost = True

    def _out_of_chunks(self, data):
        out, i = [], 0
        while i < len(data) and not self._ended:
            if self._left:                                                   # inside a chunk
                piece = data[i:i + self._left]
                out.append(piece)
                i, self._left = i + len(piece), self._left - len(piece)
                self._after = 0 if self._left else 2                         # (the line break behind a chunk)
            elif self._after:
                step = min(self._after, len(data) - i)
                i, self._after = i + step, self._after - step
            else:                                                            # the line that says how long the next chunk is
                at = data.find(b"\n", i)
                self._size += data[i:] if at < 0 else data[i:at]
                if len(self._size) > 64:
                    raise ValueError("no chunk size")
                if at < 0:
                    break
                i, size, self._size = at + 1, int(bytes(self._size).split(b";")[0].strip() or b"0", 16), bytearray()
                self._left, self._ended = size, size == 0
        return b"".join(out)

    def _of_a_stream(self, line):
        """One line of a stream of events: the `data:` lines of an event are one JSON document, and an empty line ends the event."""
        if self._skip:                                                       # the end of a line that was too long
            self._skip = False
            return
        line = line.rstrip(b"\r")
        if line.startswith(b"data:"):
            self._event.append(line[5:])
            self._bytes += len(line) - 4             # (with the line break that joins it to the next)
            if self._bytes > KEEP:
                self._event, self._bytes = [], 0
        elif not line and self._event:
            self._document(b"\n".join(self._event))
            self._event, self._bytes = [], 0

    def _document(self, text):
        try:
            value = json.loads(text)
        except (ValueError, RecursionError):
            return
        for x in value if isinstance(value, list) else [value]:
            if isinstance(x, dict):
                self._response(x)

    def _response(self, x):
        def word(v):
            return v if isinstance(v, str) and re.fullmatch(r"[A-Za-z_]{1,40}", v) else ""

        def inside(v, name):
            return v.get(name) if isinstance(v, dict) else None

        def each(v, name):
            return [inside(c, name) for c in v] if isinstance(v, list) else []
        reasons = []
        if self.api == "gemini":
            self.blocked = word(inside(x.get("promptFeedback"), "blockReason")) or self.blocked
            self.tier = word(inside(x.get("usageMetadata"), "trafficType")) or self.tier
            reasons = each(x.get("candidates"), "finishReason")
        elif self.api == "anthropic":
            reasons = [inside(x.get("delta"), "stop_reason") if x.get("type") == "message_delta" else x.get("stop_reason")]
        elif self.api == "openai-chat":
            reasons = each(x.get("choices"), "finish_reason")
        elif self.api == "openai-responses":
            reasons = [inside(x.get("incomplete_details"), "reason"), inside(inside(x.get("response"), "incomplete_details"), "reason")]
        for r in reasons:
            self.finish = word(r) or self.finish

    def read(self):
        """The answer has ended. -> (tier, blocked, finish), each a word or ""; finish is "" for the ordinary end of an answer."""
        if not self._lost and self._head is None:
            if self._stream:
                if self._event:                      # a last event without its empty line
                    self._document(b"\n".join(self._event))
                    self._event, self._bytes = [], 0
            elif self._doc:
                self._document(bytes(self._doc))
                self._doc = bytearray()
        return self.tier, self.blocked, "" if self.finish in ORDINARY[self.api] else self.finish


def listing(api, name):
    """The answer to "which models are there" in the form of each interface: the served models, made here (never forwarded).
    name: one model that was asked for (None: all). -> the answer, or None for a model that is not served."""
    names = sorted(OPT["models"] | OPT["also"] | OPT["fallback"])
    if name is not None and name not in names:
        return None
    if api == "gemini":
        rows = [{"name": f"models/{m}", "baseModelId": m, "displayName": m, "supportedGenerationMethods": ["generateContent", "countTokens"]} for m in names]
        return next(r for r in rows if r["baseModelId"] == name) if name is not None else {"models": rows}
    if api == "anthropic":
        rows = [{"type": "model", "id": m, "display_name": m, "created_at": "1970-01-01T00:00:00Z"} for m in names]
        return next(r for r in rows if r["id"] == name) if name is not None else {"data": rows, "has_more": False, "first_id": names[0], "last_id": names[-1]}
    rows = [{"id": m, "object": "model", "created": 0, "owned_by": "provider"} for m in names]
    return next(r for r in rows if r["id"] == name) if name is not None else {"object": "list", "data": rows}


# ------------------------------------------------------------------------------------------------ where a call goes
def vertex_host():
    loc = OPT["location"]
    return "aiplatform.googleapis.com" if loc == "global" else f"aiplatform.{loc}.rep.googleapis.com" if loc in ("us", "eu") else f"{loc}-aiplatform.googleapis.com"


def upstream(m, query, request, model, body):
    """-> (address of the upstream as urlsplit gives it, path with query, body, headers the gateway adds besides the credentials).
    With a key the call is passed on as it is. For Vertex AI it is put into Vertex AI's own form (see the top of this file)."""
    query = "&".join(x for x in query.split("&") if x and urllib.parse.unquote(x.split("=", 1)[0]).lower() not in QUERY_DROP)
    if OPT["upstream"] != "vertex":
        up = OPT["upstream"]
        return up, up.path.rstrip("/") + m.group(0) + ("?" + query if query else ""), body, list(OPT["headers"])
    up = urllib.parse.urlsplit(OPT["vertex_at"] or f"https://{vertex_host()}")
    where, name = f"projects/{OPT['project']}/locations/{OPT['location']}", urllib.parse.quote(model, safe="@")
    if OPT["api"] == "anthropic":                                        # the query (?beta=true) belongs to the Anthropic API's own address
        request.setdefault("anthropic_version", "vertex-2023-10-16")
        if m.group(1):                                                   # one address counts tokens for every model; the model stays in the body
            return up, f"/v1/{where}/publishers/anthropic/models/count-tokens:rawPredict", json.dumps(request).encode(), []
        request.pop("model", None)
        verb = "streamRawPredict" if request.get("stream") is True else "rawPredict"
        return up, f"/v1/{where}/publishers/anthropic/models/{name}:{verb}", json.dumps(request).encode(), []
    if OPT["api"] == "gemini":
        if vertex.media_into_answers(request):
            body = json.dumps(request).encode()
            _count("media_moved")
        # Google's models: which pay-as-you-go tier serves the call (gateway_vertex.py says more).
        tier = [("X-Vertex-AI-LLM-Request-Type", "shared"), ("X-Vertex-AI-LLM-Shared-Request-Type", "priority")] if OPT["tier"] == "priority" else []
        return up, f"/{'v1beta1' if m.group(1) == 'v1beta' else 'v1'}/{where}/publishers/google/models/{name}:{m.group(3)}" + ("?" + query if query else ""), body, tier
    request["model"] = model if "/" in model else "google/" + model     # openai-chat: the endpoint names a model by its publisher
    return up, f"/v1/{where}/endpoints/openapi/chat/completions" + ("?" + query if query else ""), json.dumps(request).encode(), []


async def credentials():
    """-> the header lines that authorise a call at the upstream: the key, or a fresh token of the application-default credentials."""
    if OPT["upstream"] != "vertex":
        return [f"{OPT['auth'][0]}: {OPT['auth'][1]}{OPT['key']}"] if OPT["key"] else []
    token, quota = await asyncio.get_event_loop().run_in_executor(None, vertex.access_token)
    return [f"Authorization: Bearer {token}"] + ([f"x-goog-user-project: {quota}"] if quota else [])


async def _answer_head(ur):
    """The beginning of an upstream's answer. -> (status, head without its closing empty line, what came after it);
    status None: the connection was closed before a whole head had come."""
    buf = b""
    while True:
        while b"\r\n\r\n" not in buf:
            chunk = await ur.read(65536)
            if not chunk:
                return None, b"", b""
            buf += chunk
            if len(buf) > 1 << 20:
                raise ValueError("the head of the answer does not end")
        head, _, buf = buf.partition(b"\r\n\r\n")
        first = head.split(b"\r\n", 1)[0].split(b" ", 2)
        if len(first) < 2 or not first[0].startswith(b"HTTP/") or not first[1].isdigit():
            raise ValueError("not an HTTP answer")
        if int(first[1]) >= 200:                                         # 1xx: a notice before the answer itself
            return int(first[1]), head, buf


async def _begun(ur, uw):
    """A request has been written to the upstream (uw). -> the beginning of its answer, as _answer_head gives it: awaited
    for HEAD_WAIT from the moment the request is sent, and read from the first moment, beside the sending, which goes on
    by itself until the connection is closed. An endpoint may answer before it has read the whole request (one that is
    too large for it; a limit of calls that is reached) and close the connection, which resets it under a request that
    is still being sent. Of a connection that has failed nothing is handed out any more, not even what came before the
    failure: read only when the request was sent, such an answer was lost, the request was sent again and again
    (megabytes each time, for 25 minutes), and the session got the gateway's own 502 in place of the provider's words.
    (Over a plain connection, as to a self-hosted model: a TLS connection takes the whole request at once, and there
    the answer was read already.)"""
    sent, began = asyncio.ensure_future(uw.drain()), asyncio.ensure_future(_answer_head(ur))
    sent.add_done_callback(lambda task: task.cancelled() or task.exception())      # (a sending that fails shows in the reading: nobody else asks how it ended)
    try:
        await asyncio.wait({sent, began}, return_when=asyncio.FIRST_COMPLETED)     # until the request is sent, or an answer has begun before that
        return await asyncio.wait_for(began, HEAD_WAIT)
    finally:
        began.cancel()


async def _to_the_end(ur, limit=None, seconds=None, out=None):
    """What is left of an answer, read until the upstream closes the connection (or `limit` bytes, or `seconds`). out: a list
    that gets the pieces as they come, and holds what had come when the connection fails on the way."""
    out, n, end = [] if out is None else out, 0, time.time() + (seconds or 0)
    while limit is None or n < limit:
        try:
            chunk = await asyncio.wait_for(ur.read(65536), IDLE_WAIT if seconds is None else max(0.1, end - time.time()))
        except asyncio.TimeoutError:
            if seconds is None:
                raise
            break
        if not chunk:
            break
        out.append(chunk)
        n += len(chunk)
    return b"".join(out)


def own_end(head):
    """Where an answer ends by what its head says. -> (the length it names, or None; whether its body comes in chunks)."""
    hd = {k.strip().lower(): v.strip() for k, _, v in (ln.decode("latin-1").partition(":") for ln in head.split(b"\r\n")[1:])}
    return int(hd["content-length"]) if hd.get("content-length", "").isdigit() else None, "chunked" in hd.get("transfer-encoding", "").lower()


def at_its_end(head, got, tail):
    """Has an answer come to its own end: the length its head names, or the last of its chunks? got: how many bytes of its
    body came, tail: the last 200 of them. (An answer that names neither ends with its connection, and a connection
    that fails is no end.) One that has is whole, whatever its connection does afterwards: an endpoint that answers
    before it has read the whole request resets the connection when it closes it."""
    length, chunked = own_end(head)
    return (length is not None and got >= length) or (chunked and bool(vertex.WHOLE_RE.search(tail)))


async def _read_ahead(ur, head, rest, limit=None, seconds=None):
    """The body of an answer that is read before any of it is passed on, inside the loop that sends a request again (the
    answer of a busy provider; with GATEWAY_WHOLE_ANSWERS every answer): `rest`, which came with the head, and what
    _to_the_end reads after it. A connection that fails on the way fails the call only where the answer had not come to
    its own end by then (at_its_end). An answer that had was taken for a call without an answer and asked for again, for
    25 minutes or 40 times: the provider answered every time, and an answer of a model is paid for every time; the
    session got none of the answers but the gateway's own 502 at the end; an account without credit, which a program
    is to see at once, was asked as long; and the log said `!! NAME after N tries`, a call the endpoint failed."""
    came = []
    try:
        await _to_the_end(ur, limit, seconds, came)
    except (ConnectionError, asyncio.IncompleteReadError, asyncio.TimeoutError, ssl.SSLError, OSError):
        body = rest + b"".join(came)
        if not at_its_end(head, len(body), body[-200:]):
            raise
    return rest + b"".join(came)


async def error_whole(ur):
    """The rest of an answer whose status is an error: it is short, and it is read whole before any of it is passed on, to
    see what it holds. -> (what came, None), or (what came, the name of the failure) where the endpoint's connection failed
    on the way: such an answer is passed on as far as it came and logged as one the endpoint broke off (`!! NAME after N
    bytes of the answer`), as every other answer is. (The failure left the handler unrecorded: the session got nothing,
    and the log's bare `!! NAME` read like a request that the session itself had broken off.) The caller asks whether
    the error had come to its own end by then (at_its_end: its length, the last of its chunks): one that had is whole,
    whatever its connection did afterwards."""
    got = []
    try:
        await _to_the_end(ur, 1 << 20, 30, got)
    except (ConnectionError, asyncio.IncompleteReadError, ssl.SSLError, OSError) as ex:
        return b"".join(got), type(ex).__name__
    return b"".join(got), None


def _for_session(head):
    """The head of an answer as the session gets it: the same, without HIDE, and saying that the connection ends with the answer."""
    lines = head.split(b"\r\n")
    return b"\r\n".join(lines[:1] + [ln for ln in lines[1:] if ln.split(b":", 1)[0].strip().lower().decode("latin-1") not in HIDE]) + b"\r\nConnection: close\r\n\r\n"


# ------------------------------------------------------------------------------------------------ one request
async def handle(reader, writer, secret, log):
    t0 = time.time()
    what, api, uw = "?", OPT["api"], None
    try:
        method, target, headers = await asyncio.wait_for(read_head(reader), 60)
        what, target = first_words(method, target, secret)                                         # without the secret: the log holds nothing that opens a gateway
        if target is None:
            what += " [refused: not this session's address]"
            _refuse(writer, 403, "not allowed"); return
        path, _, query = target.partition("?")
        hl = {k.lower(): v for k, v in headers}
        m = CALL[api].match(path) if method == "POST" else None
        if m is None:
            # What is no model call is answered here or refused. Its body is read first, and nothing of it is kept: a program
            # that is still sending when the answer comes sees a broken connection instead of the refusal, and takes it for
            # a fault of the network.
            await drop_body(reader, headers)
            ls = LIST[api].match(path) if method == "GET" else None
            answer = listing(api, urllib.parse.unquote(ls.group(1)) if ls.group(1) else None) if ls else None
            if answer is not None:
                what += " [answered here]"
                _answer(writer, answer); return
            what += " [refused: not a model call]"
            _refuse(writer, 403, f"this gateway forwards calls of the session's model only ({api} interface)"); return
        body = await asyncio.wait_for(read_body(reader, headers), 300)
        if hl.get("content-encoding", "identity").lower() not in ("", "identity"):
            await _room(reader, MAX_BODY - len(body))    # what it expands to is held as well
            body = plain(body, hl["content-encoding"])
            if body is None:
                what += " !! body not readable"
                _refuse(writer, 415, "this gateway reads a model call as plain JSON (or gzip): it cannot read this compressed body; switch request compression off"); return
            _held[reader] = len(body)
        try:
            request = strictly(body)
        except ValueError:
            what += " [refused: the body is not JSON]"
            _refuse(writer, 400, f"the body is not JSON (one object, in UTF-8, no name twice in an object, at most {MAX_VALUES} values)"); return
        model = m.group(2) if api == "gemini" else request.get("model")
        if api != "gemini":
            what += f" [{_safe(model)}]"
        marks = [served(x) if isinstance(x, str) else None for x in models_named(api, request, model)]
        if None in marks:
            what += " !! model not served"
            _refuse(writer, 403, f"this session's gateway serves {', '.join(sorted(OPT['models'] | OPT['also']))} only"); return
        for mark in sorted(set(marks) - {""}):           # the agent program's own fallback after a safeguard's stop, or a model it needs besides: served, and marked
            what += mark
            _count(mark.strip(" []").split()[0])
        try:
            foreign = provider_side(api, request)
        except RecursionError:
            foreign = ["lists-inside-lists"]
        if foreign:
            what += f" !! provider tool {foreign}"
            # (A program's author reads this answer. A name that the chat interface's definition lacks is mostly no tool of a
            # provider but a setting of his own program: where nothing else was found the answer begins with what to do.)
            own = [x for x in foreign if x.startswith(("name-", "part-"))]
            hint = "the chat interface's own definition has no such name at the top of a call (`name-...`) or kind of part (`part-...`), and this gateway passes on none that "\
                   "the provider's entry does not name (`chat_names`, `chat_parts`; docs/models.md)"
            if len(own) == len(foreign):
                _refuse(writer, 403, f"{hint}: {', '.join(foreign)}"); return
            _refuse(writer, 403, "tools run by the provider, and files it would fetch, are switched off in this session; so are what the provider has kept, and settings that "
                                 f"make its filter stricter: {', '.join(foreign)}" + (f" ({hint})" if own else "")); return
        # Where Google's front end reads the address (the Gemini interface, and every call to Vertex AI) a call may say
        # `?alt=sse` there and nothing else: that front end takes headers, another method and another kind of body from an
        # address too, past everything this gateway drops and checks. (A call of the Anthropic interface to Vertex AI
        # loses its query anyway: upstream().)
        asked = "&".join(x for x in query.split("&") if x and urllib.parse.unquote(x.split("=", 1)[0]).lower() not in QUERY_DROP)
        if (api == "gemini" and asked not in GOOGLE_QUERY) or (api == "openai-chat" and OPT["upstream"] == "vertex" and asked):
            what += " [refused: the address says more than ?alt=sse]"
            _refuse(writer, 400, "this gateway passes nothing on in the address of a call but `?alt=sse` on a Gemini call"); return
        up, address, body, more = upstream(m, query, request, model, body)
        del request                                      # (read, checked and sent on in the provider's form: the call may take minutes, the objects are not kept that long)
        _held[reader] = len(body)
        secure, host = up.scheme == "https", up.netloc.rpartition("@")[2]
        if secure and "context" not in _tls:
            _tls["context"] = ssl.create_default_context()
        drop = DROP | {OPT["auth"][0].lower()} | {k.lower() for k, _ in more} | (VERTEX_DROP if OPT["upstream"] == "vertex" else set())
        if not any(k.lower() == "content-type" for k, _ in more):
            more = more + [("Content-Type", "application/json")]      # what the body is, said by the gateway that read it as that
        passed = [f"{k}: {v}" for k, v in more] + [f"{k}: {v}" for k, v in headers if k.lower() not in drop]      # (read_head() kept the well-formed ones only)
        waits = api != "anthropic"                       # a busy provider is waited out here, except for Claude Code, which does that itself
        # The request is sent until an answer begins. An endpoint under load drops long requests without a word, and an agent
        # program gives the whole session up after a few such failures. As long as nothing of an answer has reached the
        # session the request can be sent again without the session noticing more than the delay, which counts against its own time.
        resent, status, head, rest = 0, None, b"", b""
        while True:
            again, status, head, rest = None, None, b"", b""
            try:
                out = [f"POST {address} HTTP/1.1", f"Host: {host}", *(await credentials()), "Connection: close", f"Content-Length: {len(body)}"] + passed
                ur, uw = await asyncio.wait_for(asyncio.open_connection(up.hostname, up.port or (443 if secure else 80), ssl=_tls["context"] if secure else None,
                                                                        limit=1 << 20), CONNECT_WAIT)
                uw.write(("\r\n".join(out) + "\r\n\r\n").encode("latin-1") + body)
                status, head, rest = await _begun(ur, uw)
                if status is None:
                    again = "closed without an answer"
                elif waits and status in BUSY:
                    rest = await _read_ahead(ur, head, rest, 1 << 20, 30)      # an answer that is no answer is short
                    if b"insufficient_quota" not in rest:                # an account without credit stays so: the program is to see that at once
                        again = f"busy ({status})"
                elif OPT["whole"]:                   # the answer is read to its end before any of it reaches the session
                    rest = await _read_ahead(ur, head, rest)
                    if not vertex.whole(head + b"\r\n\r\n" + rest):
                        again = "the answer broke off"
            except (ConnectionError, asyncio.IncompleteReadError, asyncio.TimeoutError, ssl.SSLError, OSError, ValueError) as ex:
                again, status = type(ex).__name__, None
            if again is None:
                break
            resent += 1
            _count("resent")
            if time.time() - t0 > RESEND_FOR or resent > 40:
                what += f" !! {again} after {resent} tries"
                if status is not None:               # a busy answer, or one that broke off: let the session see it
                    break
                _refuse(writer, 502, "the model endpoint does not answer"); return
            if uw is not None:
                # (Not close(), which keeps the connection until what is left of the request is sent: an endpoint that answered
                # before it had read the request, and reads no further, kept a copy of the request here with every try, outside
                # the room a gateway has for the bodies it holds.)
                uw.transport.abort()
            await asyncio.sleep(min(60, STEP * resent))
        STATS["requests"] += 1
        STATS["bytes_up"] += len(body)
        number, broken = STATS["requests"], None
        length, chunked = own_end(head)
        if status >= 400:                            # an error is short: it is read whole, to see what it holds (one the endpoint breaks off: as far as it came)
            more, broken = await error_whole(ur)
            rest += more
            if broken and at_its_end(head, len(rest), rest[-200:]):      # the connection failed after the error's own end (an endpoint that answers before it has read
                broken = None                                    # the request resets it then): the error came whole, an answered call. It was logged as one broken off
        if OPT["key"] and OPT["key"].encode() in head + rest:      # a provider that repeats the request's headers in an error would hand the key to the session
            what += " !! the answer held the key"
            _refuse(writer, 502, "the provider's answer was not passed on: it held the gateway's key"); return
        if OPT["upstream"] == "vertex" and status >= 400:          # Vertex AI's errors name the project, which is the examiner's: crossed out
            rest = crossed(rest, OPT["project"], OPT["quota"], cut=broken is not None)
        if broken and OPT["key"]:                    # an error broken off in the middle of the key (it is not whole there, and was passed on as far as it came):
            rest = crossed(rest, OPT["key"], cut=True)           # what came of the key is crossed out, like a name of the project
        dump, began = os.environ.get("GATEWAY_DUMP"), head + b"\r\n\r\n" + rest[:65536]
        if dump:                                     # for finding faults only: what was sent (it holds no credential) ...
            dump = os.path.join(dump, f"{os.getpid()}_{number:04d}")          # several sessions may share the directory
            with open(dump + ".request.json", "wb") as f:
                f.write(body)
        # From here on the answer has begun. It is passed on as it comes. If the session closes the stream, or the gateway is
        # stopped with the session, that is no failure of the endpoint, and the log says so; an answer the endpoint breaks off
        # is logged as a failure (no " -> ").
        n, got, tail, gone = len(head) + 4 + len(rest), len(rest), rest[-200:], ""
        marks = Marks(api)                           # the tier that served the call, a refusal of the prompt by the provider's filter and the reason the
        marks.feed(head + b"\r\n\r\n" + rest)        # answer ended: read from the answer's structure as it passes, never looked for among its bytes
        base = what
        what = base + f" -> {status} (the gateway stopped while the answer was passing)"
        try:
            writer.write(_for_session(head) + rest)
            await asyncio.wait_for(writer.drain(), IDLE_WAIT)
        except (ConnectionError, asyncio.TimeoutError):
            gone = " (the session closed the stream)"
        while not gone and not broken and not (length is not None and got >= length):      # an answer of a known length ends there, whether or not the upstream closes it
            try:
                chunk = await asyncio.wait_for(ur.read(65536), IDLE_WAIT)
            except (ConnectionError, asyncio.IncompleteReadError, asyncio.TimeoutError, ssl.SSLError, OSError) as ex:
                broken = type(ex).__name__
                break
            if not chunk:
                break
            n, got, tail = n + len(chunk), got + len(chunk), (tail + chunk)[-200:]
            if dump and len(began) < 65536:
                began += chunk[:65536 - len(began)]
            marks.feed(chunk)
            try:
                writer.write(chunk)
                await asyncio.wait_for(writer.drain(), IDLE_WAIT)
            except (ConnectionError, asyncio.TimeoutError):
                gone = " (the session closed the stream)"
        if broken and at_its_end(head, got, tail):   # (the same for an answer in chunks, which is read on to the close of the connection: its last chunk had
            broken = None                            # come when the connection failed)
        if not broken and not gone and ((length is not None and got < length) or (chunked and not vertex.WHOLE_RE.search(tail))):
            broken = "the answer ended early"        # the connection was closed before the answer was complete
        STATS["bytes_down"] += n
        _count(f"status_{status}")
        if dump:                                     # ... and how the answer began
            with open(dump + ".answer.txt", "wb") as f:
                f.write(began)
        if broken:
            what = base + f" !! {broken} after {n} bytes of the answer"
        else:
            tier, blocked, finish = marks.read()
            what = base + f" -> {status}, {n} bytes" + (f" (sent {resent + 1} times)" if resent else "") + (f", {tier}" if tier else "")
            if tier:
                _count("tier_" + tier)
            if blocked:                              # recorded, never sent again: a provider's safeguard is not worked around
                what += f", blocked {blocked}"
                _count("blocked_" + blocked)
            elif finish:
                what += f", finish {finish}"
                _count("finish_" + finish)
            what += gone
    except Unfit as ex:                              # not in the form this gateway reads, or too large: refused, and nothing of it kept
        what += f" [refused: {ex.mark}]"
        _refuse(writer, ex.status, ex.words)
    except (asyncio.IncompleteReadError, ConnectionError, asyncio.TimeoutError) as ex:
        what += f" !! {type(ex).__name__}"
    except Exception as ex:                          # never crash the gateway
        what += f" !! {type(ex).__name__}: {_safe(str(ex), 200)}"
        try:
            _refuse(writer, 502, "gateway error")
        except Exception:
            pass
    finally:
        try:
            if uw is not None:
                uw.transport.abort()                 # (the same when the call has ended: nothing more is to be sent or read there)
            await writer.drain()
            writer.close()
        except Exception:
            pass
        _note(log, f"{time.time() - t0:6.1f}s {what}")


async def main():
    stop_if_starter_gone(PARENT, "gateway_api.py")
    ap = argparse.ArgumentParser(description="The gateway of one session for the public model interfaces (see the top of this file).")
    ap.add_argument("--port-file", required=True)
    ap.add_argument("--secret", default=None)
    ap.add_argument("--log", default=None)
    ap.add_argument("--models", required=True, help="the session's model: only these are served (comma-separated)")
    ap.add_argument("--also", action="append", default=[], help="a model the agent program itself cannot work without (may be given more than once)")
    ap.add_argument("--api", required=True, choices=APIS, help="the interface the agent program talks")
    ap.add_argument("--upstream", required=True, help="what stands before the interface's own path at the provider (https://api.example.com), or `vertex`")
    ap.add_argument("--key-env", default="", help="the environment variable that holds the provider's key")
    ap.add_argument("--auth-header", default="Authorization", help="the header the key goes into")
    ap.add_argument("--auth-prefix", default=None, help="what stands before the key there (default: `Bearer ` for Authorization, nothing otherwise)")
    ap.add_argument("--header", action="append", default=[], metavar="K: V", help="a header the provider wants besides (may be given more than once)")
    ap.add_argument("--chat-names", default="", metavar="NAME,...", help="chat interface: names at the top of a call that this provider has beyond the interface's own "
                                                                          "definition (`chat_names` of its entry)")
    ap.add_argument("--chat-parts", default="", metavar="KIND,...", help="chat interface: kinds of part in a message that this provider has beyond them (`chat_parts`)")
    ap.add_argument("--project", default=os.environ.get("GOOGLE_CLOUD_PROJECT") or os.environ.get("ANTHROPIC_VERTEX_PROJECT_ID") or "")
    ap.add_argument("--location", default=os.environ.get("GOOGLE_CLOUD_LOCATION") or os.environ.get("CLOUD_ML_REGION") or "global")
    ap.add_argument("--google-tier", default=os.environ.get("GATEWAY_GOOGLE_TIER") or "", choices=["", "standard", "priority"],
                    help="pay-as-you-go tier asked for Google's models on Vertex AI: priority = Priority PayGo; default: the standard tier")
    ap.add_argument("--vertex-endpoint", default=os.environ.get("GATEWAY_VERTEX_ENDPOINT") or "", help="where Vertex AI is reached, if not at its own host (tests)")
    a = ap.parse_args()

    def refuse_to_start(why):
        _note(a.log, f"gateway does not start: {why}")
        sys.exit(f"gateway_api.py: {why}")

    OPT.update(api=a.api, models={x for x in a.models.split(",") if x}, also={x for x in a.also if x}, location=a.location, tier=a.google_tier or None,
               fallback={x for x in (os.environ.get("GATEWAY_FALLBACK_MODELS") or "").split(",") if x},
               whole=(os.environ.get("GATEWAY_WHOLE_ANSWERS") or "") not in ("", "0"))
    if not OPT["models"]:
        refuse_to_start("--models names no model")
    more = {}                                        # what the provider's entry names beyond the chat interface's own definition (read for that interface only)
    for option, given in (("chat_names", a.chat_names), ("chat_parts", a.chat_parts)):
        words = {x.strip() for x in given.split(",") if x.strip()}
        if any(not re.fullmatch(r"[A-Za-z0-9_.-]{1,60}", x) for x in words):
            refuse_to_start(f"--{option.replace('_', '-')} takes names, with commas between them")
        if words and a.api == "openai-chat":
            OPT[option] = more[option] = words
    if a.upstream == "vertex":
        if a.api == "openai-responses":
            refuse_to_start("Vertex AI does not offer the OpenAI Responses interface: use a provider that does, or an agent endpoint of the kind openai-chat")
        try:
            _, quota = vertex.access_token()         # fail early if the credentials do not work
        except Exception as ex:
            refuse_to_start(f"the application-default credentials do not work ({type(ex).__name__}); `gcloud auth application-default login` makes them")
        if not (a.project or quota):
            refuse_to_start("no project for Vertex AI: set GOOGLE_CLOUD_PROJECT")
        OPT.update(upstream="vertex", project=a.project or quota, quota=quota, vertex_at=a.vertex_endpoint or None)
    else:
        up = urllib.parse.urlsplit(a.upstream)
        if up.scheme not in ("http", "https") or not up.hostname:
            refuse_to_start(f"--upstream {a.upstream!r} is neither an http(s) address nor `vertex`")
        key = (os.environ.get(a.key_env) or "").strip() if a.key_env else ""
        if a.key_env and not key:
            refuse_to_start(f"the environment variable {a.key_env} holds no key")
        headers = [tuple(x.strip() for x in h.split(":", 1)) for h in a.header]
        if any(len(h) != 2 or not h[0] for h in headers):
            refuse_to_start("--header takes `Name: value`")
        prefix = a.auth_prefix if a.auth_prefix is not None else ("Bearer " if a.auth_header.lower() == "authorization" else "")
        try:
            (a.auth_header + prefix + key + "".join(k + v for k, v in headers)).encode("latin-1")
        except UnicodeEncodeError:
            refuse_to_start(f"the key in {a.key_env} or a header holds a character that cannot stand in an HTTP header")
        if any(c in key + a.auth_header + prefix for c in "\r\n"):
            refuse_to_start(f"the key in {a.key_env} holds a line break")
        OPT.update(upstream=up, key=key, auth=(a.auth_header, prefix), headers=headers)
    secret = a.secret or secrets.token_hex(16)
    started(a.log, "gateway_api.py", api=a.api, upstream="vertex" if a.upstream == "vertex" else "key", models=sorted(OPT["models"]), also=sorted(OPT["also"]),
            fallback=sorted(OPT["fallback"]), **{k: sorted(v) for k, v in more.items()})
    # (limit: what a connection may send before it is read; a head is a few kilobytes)
    server = await asyncio.start_server(at_once(lambda r, w: handle(r, w, secret, a.log), a.log, STATS), "127.0.0.1", 0, limit=1 << 16)
    listening(a.port_file, server.sockets[0].getsockname()[1], secret)
    parent = PARENT                                  # (who started this program, as it was when the program began: the top of this file)
    loop = asyncio.get_event_loop()
    stop = asyncio.Event()
    for s in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(s, stop.set)

    async def watch():
        while os.getppid() == parent and not stop.is_set():
            await asyncio.sleep(2)
        stop.set()
    watcher = asyncio.ensure_future(watch())
    await stop.wait()
    watcher.cancel()
    server.close()
    _note(a.log, f"gateway stops: {json.dumps(STATS)}")


if __name__ == "__main__":
    asyncio.run(main())
