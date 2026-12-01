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
"""Does this code start a session exactly as the last version of the code of the published runs did?

    python tests/parity/test_command_parity.py PATH_OF_THE_EARLIER_REPOSITORY        (or DFB_EARLIER_REPOSITORY=... python -m pytest tests/parity)

For the three agent programs of the published results (Claude Code and Gemini CLI on Vertex AI, Codex on a ChatGPT login)
the earlier code (the research code of the published results, `src/bench/session.py`) is asked what it would start: its sandbox command line, the
session's environment and the settings files it writes first. The same is asked of this code (`dfbench/session.py`,
`plan`). Nothing is started: the earlier code's process launch is replaced by a recorder. The two must be equal once the
places that differ by construction are named alike (the repository's own path, the session's directory, the end time).
Skipped when the earlier repository is not on this machine (it is not part of this one).
"""
import json
import os
import subprocess
import sys
import tempfile

NEW = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OLD = os.environ.get("DFB_EARLIER_REPOSITORY") or ""           # run as a program, the first argument names it instead (below)
CASES = [("claude-code", "claude-fable-5-2", "max"), ("gemini-cli", "gemini-4-neon", "XHIGH"), ("codex", "gpt-6.2-sol", "max")]
PROMPT = "Predict the three-dimensional structure ... {EFFORT} {MODEL} (a text with braces in it)"


def earlier(name, model, effort, workdir, ro, rx, more_env, search_tools, cpus):
    """What the earlier code starts: (command line, environment, {path: text})."""
    code = r'''
import json, os, subprocess, sys, threading
sys.path.insert(0, os.path.join(sys.argv[1], "src"))
import config as C
from bench import session
a = json.loads(sys.argv[2])
dummy = subprocess.Popen(["sleep", "600"], start_new_session=True)      # what the code's clean-up may signal instead of a session
seen = {}
class Recorder:
    def __init__(self, cmd, **kw):
        seen.update(cmd=cmd, env=kw.get("env"))
        self.pid, self.returncode, self.stdout = dummy.pid, 0, iter(())
    def wait(self): return 0
class Helper:
    def terminate(self): pass
session.subprocess.Popen = Recorder
session._wait_for_a_place = lambda: None
session._helper = lambda script, private, *args: (seen.update(helper=[script, *args]) or Helper(), ("45678", "SECRETSECRET") if script != "proxy.py" else ("45678",))
session.run(a["name"], a["model"], a["prompt"], a["workdir"], ro=a["ro"], minutes=180, effort=a["effort"], who="t000", cpus=a["cpus"],
            search_tools=a["search_tools"], rx=a["rx"], more_env=a["more_env"])
dummy.kill()
files = {}
for dp, _, fs in os.walk(a["workdir"] + ".private"):
    for f in fs:
        if f not in ("port", "network.log"):
            files[os.path.join(dp, f)] = open(os.path.join(dp, f)).read()
print("RECORD " + json.dumps(dict(cmd=seen["cmd"], env=seen["env"], files=files, helper=seen["helper"],
                                  config=dict(RUNTIME=C.RUNTIME, SEARCH_TOOLS=C.SEARCH_TOOLS, program=session.harness(a["name"])["program"]))))
'''
    arg = json.dumps(dict(name=name, model=model, effort=effort, prompt=PROMPT, workdir=workdir, ro=ro, rx=rx, more_env=more_env, search_tools=search_tools, cpus=cpus))
    r = subprocess.run([sys.executable, "-c", code, OLD, arg], capture_output=True, text=True, env=dict(os.environ, FILE_LIMIT="500000000", PYTHONDONTWRITEBYTECODE="1"), cwd=OLD)
    line = [x for x in r.stdout.splitlines() if x.startswith("RECORD ")]
    if not line:
        raise RuntimeError("the earlier code did not answer:\n" + r.stdout[-2000:] + r.stderr[-2000:])
    return json.loads(line[-1][7:])


def present(name, model, effort, workdir, ro, rx, more_env, search_tools, cpus, cfg):
    """What this code starts, on a machine set up like the earlier one."""
    code = r'''
import json, os, sys
sys.path.insert(0, sys.argv[1])
a = json.loads(sys.argv[2])
from dfbench import agents, providers, session
ag = agents.load(a["name"])
pname, p, api = providers.choose(ag, a["provider"])
cmd, env, files = session.plan(ag, api, ag["endpoints"][api], a["model"], a["prompt"], a["workdir"], a["ro"], 180, agents.effort(ag, a["effort"]), 400, a["cpus"], "t000",
                               a["search_tools"], a["rx"], a["more_env"], "45678", "SECRETSECRET", 0.0)
helper, _ = providers.helper(p, api, a["model"], "PORTFILE", "LOG", ag["endpoints"][api])
print("RECORD " + json.dumps(dict(cmd=cmd, env=env, files=files, helper=[os.path.basename(helper[1])] + helper[6:], api=api, provider=pname)))
'''
    provider = "chatgpt" if name == "codex" else "vertex"
    arg = json.dumps(dict(name=name, model=model, effort=effort, prompt=PROMPT, workdir=workdir, ro=ro, rx=rx, more_env=more_env, search_tools=search_tools, cpus=cpus, provider=provider))
    env = dict(os.environ, FILE_LIMIT="500000000", RUNTIME=cfg["RUNTIME"], SEARCH_TOOLS=cfg["SEARCH_TOOLS"], PYTHONDONTWRITEBYTECODE="1")
    env["HARNESS_" + name.upper().replace("-", "_")] = cfg["program"]
    for k in ("DFB_MACHINE", "DFB_AGENTS_PATH", "DFB_PROVIDERS"):
        env.pop(k, None)
    r = subprocess.run([sys.executable, "-c", code, NEW, arg], capture_output=True, text=True, env=env, cwd=tempfile.gettempdir())
    line = [x for x in r.stdout.splitlines() if x.startswith("RECORD ")]
    if not line:
        raise RuntimeError("this code did not answer:\n" + r.stdout[-2000:] + r.stderr[-2000:])
    return json.loads(line[-1][7:])


def alike(x, workdir):
    """Name alike what differs by construction: the two repositories' own paths, the session's directory."""
    s = json.dumps(x, sort_keys=True)
    for a, b in ((OLD + "/src/bench/sandbox/", "<CODE>/sandbox/"), (NEW + "/dfbench/sandbox/", "<CODE>/sandbox/"),
                 (OLD + "/src/session_tools", "<CODE>/session_tools"), (NEW + "/dfbench/session_tools", "<CODE>/session_tools"),
                 (workdir, "<SESSION>"), ("(harnesses/codex.json)", "(the agent's description)"), ("(agents/codex/agent.json)", "(the agent's description)"),
                 ('"gateway.py"', '"gateway_vertex.py"')):                # the Vertex gateway's file has a new name, the same content
        s = s.replace(a, b)
    return json.loads(s)


def compare():
    """-> the differences found: [(case, what, earlier, present)]."""
    out = []
    for name, model, effort in CASES:
        for setting in ("open-book", "closed-book"):
            base = tempfile.mkdtemp(prefix="parity_")
            data = {n: os.path.join(base, "data", n) for n in ("view", "pdb", "seqdb_a", "evaluate", "openmm")}
            for d in data.values():
                os.makedirs(d)
            ro = dict(view=data["view"], evaluate=data["evaluate"])
            if setting == "open-book":
                ro.update({"pdb": data["pdb"], "seqdb/UniRef30_2023_02": data["seqdb_a"]})
            rx, more_env = [data["evaluate"], data["openmm"]], {"EVALUATE_PYTHONPATH_PHYSICS": data["openmm"]}
            res = []
            for which in ("earlier", "present"):
                wd = os.path.join(base, which, "sessions", "t000")
                kw = dict(workdir=wd, ro=ro, rx=rx, more_env=more_env, search_tools=setting == "open-book", cpus=[4, 68])
                r = earlier(name, model, effort, **kw) if which == "earlier" else present(name, model, effort, cfg=res[0]["config"], **kw)
                r["env"].pop("SESSION_ENDS_AT", None)
                res.append(dict(alike(dict(cmd=r["cmd"], env=r["env"], files=r["files"], helper=r["helper"]), wd), config=r.get("config")))
            for what in ("cmd", "env", "files", "helper"):
                if res[0][what] != res[1][what]:
                    out.append((f"{name}, {setting}", what, res[0][what], res[1][what]))
    return out


def test_sessions_start_as_in_the_published_runs():
    if not os.path.isfile(os.path.join(OLD, "src", "bench", "session.py")):
        try:
            import pytest
            pytest.skip("the earlier repository is not on this machine")
        except ImportError:
            return
    diff = compare()
    assert not diff, "\n".join(f"{c}: {w} differs\n  earlier: {json.dumps(a)[:1500]}\n  present: {json.dumps(b)[:1500]}" for c, w, a, b in diff)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        OLD = sys.argv[1]
    if not os.path.isfile(os.path.join(OLD, "src", "bench", "session.py")):
        sys.exit("skipped: the earlier repository is not on this machine")
    d = compare()
    for c, w, a, b in d:
        print(f"DIFFERENT  {c}: {w}")
        if isinstance(a, dict):
            for k in sorted(set(a) | set(b)):
                if a.get(k) != b.get(k):
                    print(f"    {k}\n      earlier: {str(a.get(k))[:600]}\n      present: {str(b.get(k))[:600]}")
        else:
            print(f"      earlier: {a}\n      present: {b}")
    print("RESULT:", f"{len(CASES) * 2} cases, " + ("sessions start exactly as the last version of the code of the published runs started them" if not d else f"{len(d)} DIFFERENCES"))
    sys.exit(1 if d else 0)
