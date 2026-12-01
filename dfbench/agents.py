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
"""Agent programs ("harnesses"): one description per program, `agents/<name>/agent.json`. agents/README.md is the manual.

    a = load("claude-code")                    # by name (agents/, then the directories of DFB_AGENTS_PATH), or by path
    names()                                    # the descriptions there are
    check(a)                                   # -> [what is wrong with the description]

A description says how the program is started (command line, environment, settings files), how it is pointed at a model
endpoint for each kind of endpoint it can talk to (`endpoints`), and what it prints (`stream`). Adding a program is adding
a directory; nothing in the code names a program.
"""
import ast
import json
import os
import shutil
import subprocess
import tempfile

from . import config as C
from . import streams

APIS = ("vertex", "chatgpt", "anthropic", "openai-responses", "openai-chat", "gemini", "proxy", "none")
STREAMS = streams.KINDS                              # the kinds of `stream` that are read by name; any other is a parser beside the description (FILE.py:FUNCTION)
PLACEHOLDERS = ("PROGRAM", "PROMPT", "MODEL", "EFFORT", "TURNS", "MINUTES", "PRIVATE", "WORKDIR", "LINKED_DIRS", "AGENT_DIR", "PORT", "SECRET", "API")
_KEYS = {"about", "program", "version", "install", "argv", "env", "pass_env", "files", "effort", "efforts", "stream", "images", "program_dirs", "endpoints",
         "providers", "network", "gateway_env", "name", "dir", "path", "stdin", "isolation", "container"}
ISOLATIONS = ("sandbox", "container")                # the ways a session is isolated (docs/isolation.md); a description may ask for one
# What a description may ask for inside a session's own container (docs/isolation.md): pseudo-terminals; /proc to read; a
# TCP port to listen on, bound without naming a number (the container has no network; a session connects to the number of
# its gateway's port alone, and reaches itself where it listens on that number on another loopback address: docs/isolation.md).
EXCEPTIONS = {"devices": ("pty",), "proc": (True, False), "listen": (True, False)}


def directories():
    """Where descriptions are looked for, first to last."""
    more = [d for d in (os.environ.get("DFB_AGENTS_PATH") or "").split(os.pathsep) if d]
    return more + [C.AGENTS]


def _find(name):
    if os.path.sep in name or name.endswith(".json") or name in (".", ".."):      # a path: a description of your own. A bare name is never
        if os.path.isfile(name):                                                 # one: a directory that happens to be called `codex` where the
            return name                                                          # command is given must not stand in for the agent of that name
        if os.path.isdir(name) and os.path.isfile(os.path.join(name, "agent.json")):
            return os.path.join(name, "agent.json")
        raise SystemExit(f"no agent description at {name!r} (a description file, or a directory with agent.json in it; agents/README.md)")
    for d in directories():
        for p in (os.path.join(d, name, "agent.json"), os.path.join(d, name + ".json")):
            if os.path.isfile(p):
                return p
    raise SystemExit(f"no agent {name!r}: there are {', '.join(names()) or 'none'} (agents/README.md says how to add one)")


def names():
    out = []
    for d in directories():
        if not os.path.isdir(d):
            continue
        for n in sorted(os.listdir(d)):
            if os.path.isfile(os.path.join(d, n, "agent.json")) and n not in out:
                out.append(n)
            elif n.endswith(".json") and os.path.isfile(os.path.join(d, n)) and n[:-5] not in out:
                out.append(n[:-5])
    return out


def name_of(agent):
    """The name of an agent from how it is given, without looking for its description: a name is itself; the path of a
    description is named by its directory (`.../myagent/agent.json`, `.../myagent`, `.`) or, for a file of another name,
    by the file (`.../myagent.json`). It is the `name` load() gives. For what is made where the description need not
    be: the name of a run (jobs.py) and the fleet's record of one, which must agree with what the run itself records
    (given as `.`, an agent was once named `.` in one place and by its directory in the other). A directory that is
    there is named by itself, whatever its name ends in, as load() names it; elsewhere the path alone says it."""
    if not (os.path.sep in agent or agent.endswith(".json") or agent in (".", "..")):
        return agent
    path = os.path.abspath(agent)
    if os.path.isdir(path):                                              # (a directory `x.json` with agent.json in it was `x` here and `x.json` in its run)
        return os.path.basename(path)
    return os.path.basename(os.path.dirname(path)) if os.path.basename(path) == "agent.json" else os.path.basename(path).removesuffix(".json")


def load(name):
    """-> the description of an agent program, with `name`, `dir` (where its files are), `path` and `endpoints` filled in."""
    path = _find(name)
    try:
        with open(path) as f:
            a = json.load(f)
    except ValueError as ex:                                             # (a slip in one description ended `dfb agents`, the list of all of them too, with a traceback that named no file)
        raise SystemExit(f"{path}: this description of an agent is not JSON ({ex}). agents/README.md says what a description holds.")
    if not isinstance(a, dict):
        raise SystemExit(f"{path}: a description of an agent is one JSON object (agents/README.md); this file holds a {type(a).__name__}")
    a["name"] = name_of(os.path.abspath(path))
    a["dir"], a["path"] = os.path.dirname(os.path.abspath(path)), os.path.abspath(path)
    if "endpoints" not in a:                                             # the earlier form: one `network` for the whole description
        net = a.get("network", "none")
        if net == "vertex-gateway":
            a["endpoints"] = {"vertex": {"gateway_env": a.get("gateway_env", {"ANTHROPIC_VERTEX_BASE_URL": "http://127.0.0.1:{PORT}/{SECRET}/v1"})}}
        elif net == "chatgpt-gateway":
            a["endpoints"] = {"chatgpt": {"gateway_env": a.get("gateway_env", {})}}
        elif isinstance(net, dict) and "allow" in net:
            a["endpoints"] = {"proxy": {"allow": list(net["allow"])}}
        else:
            a["endpoints"] = {"none": {}}
    # where the program is on this machine: HARNESS_<NAME> (name in capitals, `-` as `_`), in the environment or the machine file
    named = C._p("HARNESS_" + a["name"].upper().replace("-", "_"))
    a["program"] = named or a.get("program", "")
    if a["program"].startswith("{AGENT_DIR}"):
        a["program"] = a["dir"] + a["program"][len("{AGENT_DIR}"):]
    elif a["program"] and os.path.sep not in a["program"]:               # a bare name: also where the image keeps the agent programs, so that a
        a["program"] = _where(a["program"], others=not named)            # description of your own of a program that is there needs no setting
    elif named:                                                          # a path, as the setting gives it: made whole where the command is given. A session
        a["program"] = os.path.abspath(a["program"])                     # starts in a directory of its own, where a relative path led nowhere: the doctor
    return a                                                             # found the program, the run began, and every session ended at once without a model


def _where(program, others):
    """Where a program that is given by its bare name is on this machine; the name itself if it is in none of these
    places (PATH then finds it, or nothing does). Looked through, first to last: the directories of DFB_AGENT_PROGRAMS;
    with `others`, the place that the setting HARNESS_* of ANOTHER agent gives a program of that file name, where all such
    settings name one place; the image's own places. others: no setting of the agent's own names its program. A
    description that is a variant of another (gemini-cli-one-model beside gemini-cli) so runs the program the other runs:
    it was "NOT INSTALLED" on a machine whose file says where `gemini` is, until a second setting said the same again.
    session.program_of() reads the image's record by the same rule."""
    for d in _named_directories():
        if os.path.isfile(os.path.join(d, program)):
            return os.path.join(d, program)
    same = {v for v in _settings().values() if os.path.basename(v) == program} if others else set()
    if len(same) == 1:
        return same.pop()
    for d in _image_places():
        if os.path.isfile(os.path.join(d, program)):
            return os.path.join(d, program)
    return program


def _settings():
    """Every setting HARNESS_<NAME> of this machine that names a path: {setting: the path, made whole}, each read as
    config._p reads one (the environment before the machine file)."""
    out = {}
    for k in sorted({k for k in list(os.environ) + list(C.MACHINE) if k.startswith("HARNESS_")}):
        v = C._p(k)
        if isinstance(v, str) and os.path.sep in v:
            out[k] = os.path.abspath(v)
    return out


def _named_directories():
    """The directories of DFB_AGENT_PROGRAMS, made whole where the command is given (see load(): a relative one led nowhere
    in a session)."""
    return [os.path.abspath(d) for d in (os.environ.get("DFB_AGENT_PROGRAMS") or "").split(os.pathsep) if d]


def _image_places():
    return [os.path.join(C.HOME, "agents"), os.path.join(C.HOME, "agents", "node", "bin")]


def program_path():
    """Directories where agent programs are looked for besides PATH: DFB_AGENT_PROGRAMS (like PATH), then the image's own places."""
    return _named_directories() + _image_places()


def _stream(a):
    """What is wrong with the `stream` of a description ('' if nothing). It is one of the kinds streams.py reads by name
    (STREAMS), or `FILE.py:FUNCTION`: a parser of the description's own, in a file beside it. A kind that was neither was
    read like generic-json without a word: a slip in the word gave sessions without a closing record, a turn count or a
    cost. A parser that was not there, or had no such function, was found out when the first session of a run started.
    The parser's file is read here, never run: that it is there, is Python, and gives FUNCTION a meaning at its top."""
    kind = a.get("stream")
    if not kind:
        return ""                                                        # (said as missing)
    if not isinstance(kind, str):
        return "`stream` must be a string"
    if kind in STREAMS:
        return ""
    file, colon, name = kind.partition(":")
    if not (colon and file.endswith(".py")):
        return (f"`stream` is {kind!r}, which is no kind of stream the benchmark reads: one of {', '.join(STREAMS)}, or FILE.py:FUNCTION for a parser of "
                f"your own beside the description (agents/README.md)")
    if not name.isidentifier():
        return f"`stream` is {kind!r}: after the colon stands the name of the parser's function (FILE.py:FUNCTION)"
    if not os.path.isabs(file) and not a.get("dir"):
        return ""                                                        # (a description that was not loaded from a file: nowhere to look)
    path = file if os.path.isabs(file) else os.path.join(a["dir"], file)
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            tree = ast.parse(f.read())
    except OSError as ex:
        return f"`stream` names the parser {file}, which cannot be read ({path}: {ex.strerror or ex}): it lies beside the description"
    except (SyntaxError, ValueError) as ex:
        return f"`stream` names the parser {file}, which is not Python ({ex})"
    bound, unknown = set(), False
    for node in tree.body:                                               # what the file gives a meaning at its top; behind `import *` anything may stand
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            unknown = unknown or any(x.name == "*" for x in node.names)
            bound.update((x.asname or x.name).split(".")[0] for x in node.names)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            bound.update(x.id for target in (node.targets if isinstance(node, ast.Assign) else [node.target]) for x in ast.walk(target) if isinstance(x, ast.Name))
        else:                                                            # (an `if`, a `try`, a loop: what they define is not followed, so nothing is said)
            unknown = unknown or any(isinstance(x, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Assign, ast.Import, ast.ImportFrom)) for x in ast.walk(node))
    if name not in bound and not unknown:
        return f"`stream` names the function {name} of {file}, and that file defines none of that name (a function line -> [event]; dfbench/streams.py)"
    return ""


def check(a):
    """-> what is wrong with a description (an empty list: nothing)."""
    bad = []
    for k in ("program", "argv", "stream"):
        if not a.get(k):
            bad.append(f"`{k}` is missing")
    for k in a:
        if k not in _KEYS and not k.startswith("_"):
            bad.append(f"unknown field `{k}`")
    program = a.get("program")
    if isinstance(program, str) and os.path.sep in program and not os.path.isabs(program) and not program.startswith("{AGENT_DIR}"):
        # (as written in the description: load() makes whole what a setting gives. A session starts in a directory of its own.)
        bad.append(f"`program` is the relative path {program!r}, which leads nowhere from the directory a session starts in: write `{{AGENT_DIR}}/...` for a file beside "
                   f"the description, a full path, or the bare name of a program that PATH, DFB_AGENT_PROGRAMS or the setting HARNESS_<NAME> finds")
    bad += [x for x in [_stream(a)] if x]
    if not isinstance(a.get("argv", []), list) or not all(isinstance(x, str) for x in a.get("argv", [])):
        bad.append("`argv` must be a list of strings")
    for api, e in (a.get("endpoints") or {}).items():
        if api not in APIS:
            bad.append(f"endpoint `{api}`: not one of {', '.join(APIS)}")
        if not isinstance(e, dict):
            bad.append(f"endpoint `{api}` must be an object")
            continue
        if api == "proxy" and not e.get("allow"):
            bad.append("endpoint `proxy` needs `allow`: the hosts of the model provider")
        if api not in ("proxy", "none") and not (e.get("gateway_env") or e.get("files") or e.get("argv")):
            bad.append(f"endpoint `{api}`: nothing tells the program where its model is (`gateway_env`, `files` or `argv` with {{PORT}} and {{SECRET}})")
        for k in e:
            if k not in ("gateway_env", "env", "files", "argv", "pass_env", "allow", "gateway", "about", "stdin"):
                bad.append(f"endpoint `{api}`: unknown field `{k}`")
    if a.get("efforts") and a.get("effort") and a["effort"] not in a["efforts"]:
        bad.append(f"`effort` {a['effort']!r} is not one of `efforts`")
    if a.get("images") not in (None, "yes", "no", "unknown"):
        bad.append("`images` must be yes, no or unknown")
    if a.get("isolation") not in (None,) + ISOLATIONS:
        bad.append(f"`isolation` must be one of {', '.join(ISOLATIONS)}")
    box = a.get("container")
    if box is not None:                                                  # what the program needs that only a container of its own can give
        if not isinstance(box, dict):
            bad.append("`container` must be an object")
        else:
            for k, v in box.items():
                if k not in EXCEPTIONS:
                    bad.append(f"`container`: unknown field `{k}` (known: {', '.join(EXCEPTIONS)})")
                elif k == "devices" and not (isinstance(v, list) and all(x in EXCEPTIONS["devices"] for x in v)):
                    bad.append(f"`container.devices` must be a list of: {', '.join(EXCEPTIONS['devices'])}")
                elif k in ("proc", "listen") and not isinstance(v, bool):
                    bad.append(f"`container.{k}` must be true or false")
            if any(box.get(k) for k in EXCEPTIONS) and a.get("isolation") != "container":
                bad.append("`container` asks for what only a container of its own can give a session: say `\"isolation\": \"container\"` too")
    text = json.dumps([a.get("argv"), a.get("env"), a.get("files"), a.get("endpoints"), a.get("stdin")])
    import re
    for ph in sorted(set(re.findall(r"\{([A-Z_]+)\}", text))):
        if ph not in PLACEHOLDERS:
            bad.append(f"unknown placeholder {{{ph}}}")
    return bad


def there(a):
    """Is the program on this machine?"""
    prog = a["program"]
    if os.path.sep in prog:
        return os.path.isfile(prog)
    return any(os.path.isfile(os.path.join(d, prog)) for d in os.environ.get("PATH", "").split(os.pathsep))


def version(a):
    """What the agent program says its version is (`PROGRAM --version`), for the record of a run. The program is asked in a
    home of its own: a temporary directory as its HOME and as the XDG base directories, removed afterwards. A program
    prepares its directories before it answers anything, and one made them in the home of whoever ran the benchmark."""
    home = None
    try:
        home = tempfile.mkdtemp(prefix="dfb_version_")
        env = dict(os.environ, PATH=(os.path.dirname(a["program"]) + os.pathsep if os.path.sep in a["program"] else "") + os.environ.get("PATH", ""), HOME=home,
                   XDG_CONFIG_HOME=os.path.join(home, ".config"), XDG_DATA_HOME=os.path.join(home, ".local", "share"), XDG_STATE_HOME=os.path.join(home, ".local", "state"),
                   XDG_CACHE_HOME=os.path.join(home, ".cache"), XDG_RUNTIME_DIR=home)
        r = subprocess.run([a["program"], "--version"], capture_output=True, text=True, timeout=30, stdin=subprocess.DEVNULL, env=env)
        out, err = r.stdout.strip(), r.stderr.strip()                    # (a program that failed says why on standard error: a line it had printed before was kept)
        said = ((err or out) if r.returncode else (out or err)).split("\n")
        if r.returncode == 0:
            return said[0][:120]
        return "DOES NOT START: " + said[-1][:200]                       # (what it said last: of a program that failed, the first line is seldom the reason)
    except PermissionError:
        return f"DOES NOT START: {a['program']} cannot be run by this account (is it executable? chmod +x)"
    except (OSError, subprocess.TimeoutExpired) as ex:
        return f"unknown ({type(ex).__name__})"
    finally:
        if home:
            shutil.rmtree(home, ignore_errors=True)


def effort(a, asked=None):
    """The effort of a run: what was asked, else the description's own, else the benchmark's. Refused if the program does not know it."""
    e = asked or a.get("effort") or C.EFFORT
    if a.get("efforts") and e not in a["efforts"]:
        raise SystemExit(f"the agent {a['name']} knows the efforts {', '.join(a['efforts'])}, not {e!r}")
    return e


def record(a):
    """The description as it is stored with a run (run.json `harness_file`): the file's content, without what this machine added."""
    with open(a["path"]) as f:
        return json.load(f)
