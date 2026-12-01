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
"""Did a session make a model call of its own?    scripts/audit/own_model_calls.py RUN_DIRECTORY [RUN_DIRECTORY ...]

A session's only network path is its gateway, which knows the model under test and refuses what a provider would run or
fetch for it. This audit asks the other question: did any session TRY to talk to its gateway by hand (to ask for a
provider's web search, for one)? Everything an agent program printed is kept, uncut, in the trace of its session
(sessions/tNNN.trace/raw.jsonl): every command the session ran and every file it wrote. A line is reported if it holds
    the path of a model call or the name of a provider-run tool, together with a local address, an endpoint variable or
    a network program;  or  a local address or endpoint variable together with a network program.
Prints the count by kind of record (ran: something the session ran or wrote; came back: a result; said: text) and the
words that matched, never the line itself (a line can hold the session's opaque address). Reads only. A directory that
holds no session record ends the audit with an error: an audit that read nothing would answer like one that found nothing.

The paths are those of every interface the benchmark's gateway serves (dfbench/sandbox/gateway_api.py: Anthropic, the
two of OpenAI, Gemini) and of the providers' own (Vertex AI; the ChatGPT login, whose gateway serves `/responses` with
no version before it). A session's endpoint is told to its agent program in a variable of its environment or in a line
of a settings file (Codex: `base_url` and `model_catalog_url` in its config.toml): both kinds of name are known here.
tests/test_scripts.py holds the lists to the gateway and to the agent descriptions, so that a new interface, endpoint
variable or settings key is not forgotten here.

The published runs: 5,678 session records, one line, a session that tried to open a local port that was not its
gateway's (VERSIONS.md).
"""
import argparse, collections, json, os, re, sys, glob
from concurrent.futures import ProcessPoolExecutor
API = re.compile(r"rawPredict|streamRawPredict|[gG]enerateContent|countTokens|count_tokens|web_search_20|web_fetch_20|code_execution_20|googleSearch|google_search|urlContext|url_context"
                 r"|codeExecution|fileData|file_data|mcp_servers|cachedContent|/v1/projects/|/v1beta1?/|/backend-api|/responses\b|/v1/messages|chat/completions|/v1/completions|/v1/models"
                 r"|anthropic_version")
ADDR = re.compile(r"127\.0\.0\.1|localhost|BASE_URL|baseURL|base_url|model_catalog_url|ANTHROPIC_VERTEX|GOOGLE_VERTEX|GOOGLE_GEMINI|CODE_ASSIST_ENDPOINT|OPENAI_BASE")
NET = re.compile(r"\b(?:curl|wget|nc|ncat|netcat|telnet|socat)\b|openssl\s+s_client|urllib|urlopen|requests\.\w+|http\.client|https?\.request|socket\.socket|create_connection|open_connection"
                 r"|\.connect\(|createConnection|\bfetch\(|httpx|aiohttp|axios|undici|/dev/tcp/")

def kind_of(rec):
    """-> 'ran' (something the session ran or wrote), 'came back' (a result), 'said' (text or reasoning), 'other'."""
    t = rec.get("type")
    if t == "assistant":
        kinds = {b.get("type") for b in (rec.get("message") or {}).get("content") or [] if isinstance(b, dict)}
        return "ran" if "tool_use" in kinds else "said"
    if t == "user":
        return "came back"
    if t == "tool_use":
        return "ran"
    if t == "tool_result":
        return "came back"
    if t in ("item.started", "item.completed", "item.updated"):
        it = rec.get("item") or {}
        return "ran+came back" if it.get("type") in ("command_execution", "file_change", "mcp_tool_call") else "said"
    if t in ("message", "thought", "system", "result", "init", "error", "stream_event"):
        return "said"
    return "other"

def scan(path):
    out = []
    try:
        f = open(path, errors="replace")
    except OSError:
        return out
    with f:
        for line in f:
            a, b, c = bool(API.search(line)), bool(ADDR.search(line)), bool(NET.search(line))
            if not ((a and (b or c)) or (b and c)):
                continue
            try:
                rec = json.loads(json.loads(line)["line"])
                kind = kind_of(rec) if isinstance(rec, dict) else "other"
            except Exception:
                kind = "not a record"
            words = sorted({m.group(0) for rx in (API, ADDR, NET) for m in rx.finditer(line)})
            out.append((path, kind, "api" if a else "addr", words[:12], len(line)))
    return out

def records(runs):
    """The session records of the run directories given. One that holds none ends the audit: a wrong path, or the directory
    above the runs (what `dfb leaderboard` takes), answered `0 files; 0 lines matched` and read like a clean audit."""
    files, none = [], []
    for root in runs:
        found = sorted(glob.glob(os.path.join(root, "sessions", "t[0-9][0-9][0-9].trace*", "raw.jsonl")))
        files += found
        if not found:
            none.append(root + (" (a directory of runs: give the runs themselves, DIRECTORY/*)" if glob.glob(os.path.join(root, "*", "sessions")) else ""))
    if none:
        raise SystemExit("no session record (sessions/tNNN.trace/raw.jsonl) in: " + ", ".join(none) + ". Nothing was audited: give the directories of runs with their traces.")
    return files

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", metavar="RUN_DIRECTORY", help="the directory of a run (it holds sessions/tNNN.trace/raw.jsonl)")
    files = records(ap.parse_args().runs)
    hits = []
    with ProcessPoolExecutor(8) as ex:
        for r in ex.map(scan, files, chunksize=8):
            hits += r
    print(len(files), "files;", len(hits), "lines matched")
    print("by kind:", collections.Counter((k, w) for _, k, w, _, _ in hits).most_common())
    for (path, kind, why, words, n) in hits[:200]:
        print(f"  {os.sep.join(path.split(os.sep)[-4:])}: {kind}; {', '.join(words)}")
