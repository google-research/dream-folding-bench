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
"""What mini.py prints -> the benchmark's timeline (the `stream` of agent.json: "parse.py:events"; dfbench/streams.py says what an event is).

    events(line) -> [{"kind": "say" | "think" | "tool" | "result" | "retry" | "end" | "other", ...}]

A reader of its own, not "generic-json": that one knows no reasoning, no call that was made again and no failed command,
all of which mini.py records. Read on the examiner's side, never inside a session.
"""
import json


def _short(x, n=4000):
    s = x if isinstance(x, str) else json.dumps(x, ensure_ascii=False)
    return s if len(s) <= n else s[:n] + f" ... [{len(s) - n} more characters]"


def events(line):
    try:
        m = json.loads(line)
    except ValueError:                                                   # not a record: a notice of the Python that runs the program (a fault's trace)
        return [dict(kind="other", record=_short(line.rstrip("\n"), 1500))] if line.strip() else []
    if not isinstance(m, dict):
        return []
    kind = m.get("type")
    if kind == "text":
        return [dict(kind="say", text=_short(str(m.get("text") or "")))] if str(m.get("text") or "").strip() else []
    if kind == "thinking":                                               # the seconds it took are not known: an answer comes whole
        return [dict(kind="think", text=_short(str(m.get("thinking") or "")), seconds=0.0)] if str(m.get("thinking") or "").strip() else []
    if kind == "tool_use":
        return [dict(kind="tool", name=m.get("name"), input=_short(m.get("input")))]
    if kind == "tool_result":
        return [dict(kind="result", text=_short(str(m.get("output") or ""), 2000), error=bool(m.get("is_error")))]
    if kind == "api_retry":
        return [dict(kind="retry", status=m.get("status"), error=m.get("error"), attempt=m.get("attempt"))]
    if kind == "result":                                                 # no cost: the program knows no prices (the benchmark works one out from the tokens where it has a price)
        return [dict(kind="end", ok=m.get("subtype") == "success" and not m.get("is_error"), turns=m.get("num_turns"), cost_usd=None,
                     usage=m.get("usage") if isinstance(m.get("usage"), dict) else {}, final=_short(str(m.get("result") or ""), 20000), ended=m.get("subtype"))]
    if kind == "init":
        return []
    return [dict(kind="other", record=_short(m, 1500))]
