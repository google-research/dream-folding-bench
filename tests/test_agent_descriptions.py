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
"""Every agent description under agents/: it loads, it is well formed, it gives a session no credential and no more of
the machine than a session has, and a session can be planned with it for every kind of endpoint it names.

    python tests/test_agent_descriptions.py [WORD ...]          or: python -m pytest tests/test_agent_descriptions.py

Nothing is started here: no agent program, no model, no sandbox, no network. A description is data, and what a session
would be started with (command line, environment, settings files) is worked out by dfbench/session.plan(). So these
tests run on any machine, also for programs that are not installed there, and they hold a description that somebody adds
to the same rules as the ones that are here:

  - it passes agents.check(), names only placeholders the benchmark fills in, and none is left unfilled in a plan;
  - nothing of the examiner's environment that is a credential reaches a session, except through a `proxy` endpoint,
    which must say in `about` that the session holds the key;
  - the sandbox of a session it plans has the benchmark's rules and no other: one local port at most, and nothing readable
    under /proc, /dev, /sys, /run or /etc beyond what every session has;
  - what it prints is read by one of the kinds of stream that dfbench/streams.py and the manual name, or by a parser of
    its own;
  - a description that cannot be used yet, or was never run, says so with its first words (`dfb agents` prints those),
    and the documents that list the agents (README.md, agents/README.md) do not list it as if it worked.

Then the descriptions that were carried over or added without a published result are held to what was decided for them:
opencode (one provider of its own at the gateway, no web tool, the task text on standard input, its records read by its
own parser; a container of its own with that container's /proc readable, and nothing of the kind under the sandbox),
grok (the earlier description, its key through `proxy`) and antigravity (an endpoint of the Gemini interface; a
container of its own with pseudo-terminals and a port to listen on; tests/test_antigravity.py holds the rest of it). With
DFB_EARLIER_REPOSITORY set to a checkout of the earlier code that has them, grok is compared with its earlier form, and
antigravity in what it kept of it.
"""
import contextlib
import importlib.util
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))          # tests/, for the file run as a program
import support as T  # noqa: E402

from dfbench import agents, providers, session, streams  # noqa: E402
from dfbench import config as C  # noqa: E402

PORT, SECRET, MODEL, TEXT = "45678", "SECRETSECRET", "the-model", "the task text of the test"
WORKDIR = "/w/t000"
PLACEHOLDER = re.compile(r"\{([A-Z_]+)\}")
KINDS = ("claude", "gemini", "codex", "generic-json", "text")           # the kinds of stream dfbench/streams.py reads by name
# What every session's sandbox is given besides its own directories (dfbench/session.py): anything else under these
# places would be more of the machine than a session has.
STANDARD = {"/etc", "/sys/devices/system/cpu", "/dev/null", "/dev/urandom", "/dev/random", "/dev/zero"}
GUARDED = ("/proc", "/dev", "/sys", "/run", "/etc")
OPTIONS = {"--ro", "--rx", "--rw", "--rwx", "--rof", "--rxf", "--rwf", "--tcp-connect", "--cpus", "--fsize", "--chdir"}
# Variables of an examiner's environment that hold credentials (or name the file that does), besides the ones the
# providers name: each is planted with a made-up value, and none may reach a session that has a gateway.
CREDENTIALS = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN", "OPENAI_API_KEY", "CODEX_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "XAI_API_KEY",
               "OPENROUTER_API_KEY", "GOOGLE_APPLICATION_CREDENTIALS", "CODEX_AUTH_FILE", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "AZURE_API_KEY",
               "GITHUB_TOKEN", "GH_TOKEN", "HF_TOKEN", "EXA_API_KEY", "PARALLEL_API_KEY")


def names():
    """The descriptions of the checkout itself (not those of DFB_AGENTS_PATH)."""
    return sorted(n for n in os.listdir(C.AGENTS) if os.path.isfile(os.path.join(C.AGENTS, n, "agent.json")))


def load(name):
    return agents.load(os.path.join(C.AGENTS, name))


def raw(name):
    with open(os.path.join(C.AGENTS, name, "agent.json")) as f:
        return json.load(f)


def plan(a, api, effort=None, model=MODEL):
    """What a session of this description and this kind of endpoint would be started with. Nothing is started."""
    gate = api != "none"
    return session.plan(a, api, a["endpoints"][api], model, TEXT, WORKDIR, {}, 180, agents.effort(a, effort), 400, [4, 68], "t000", False, [], {},
                        PORT if gate else "", SECRET if gate and api != "proxy" else "", 0.0)


def every():
    """(name, description, kind of endpoint) of every endpoint of every description."""
    return [(n, a, api) for n in names() for a in [load(n)] for api in a["endpoints"]]


def program_line(cmd):
    """-> (the options of the sandbox, the command line of the agent program). The sandbox's own options end with the
    working directory and `--`; what an agent's command line holds is not looked at for that."""
    first = [k for k, x in enumerate(cmd) if x.endswith(os.path.join("sandbox", "llsandbox.py"))][0]
    k = cmd.index("--chdir") + 2
    assert cmd[k] == "--", cmd[:k + 1]
    return cmd[first + 1:k], cmd[k + 1:]


def looks_like_a_credential(variable):
    parts = variable.upper().split("_")
    return any(p in ("KEY", "APIKEY", "TOKEN", "SECRET", "PASSWORD", "PASSWD", "CREDENTIAL", "CREDENTIALS", "COOKIE") for p in parts) or parts[-2:] == ["AUTH", "FILE"]


@contextlib.contextmanager
def planted():
    """The examiner's environment with a made-up value in every variable that holds a credential. -> {variable: value}"""
    wanted = set(CREDENTIALS) | {p["key_env"] for p in providers.load().values() if p.get("key_env")}
    for n in names():
        d = raw(n)
        for e in [d] + [x for x in (d.get("endpoints") or {}).values() if isinstance(x, dict)]:
            wanted |= {v for v in e.get("pass_env", []) if looks_like_a_credential(v)}
    before = {k: os.environ.get(k) for k in wanted}
    values = {k: f"PLANTED-{k}-0123456789" for k in wanted}
    os.environ.update(values)
    try:
        yield values
    finally:
        for k, v in before.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# ------------------------------------------------------------------------------------------------ every description
def test_there_are_descriptions_and_each_loads_and_is_well_formed():
    assert {"claude-code", "gemini-cli", "codex", "baseline-extended"} <= set(names()), names()
    for n in names():
        a = load(n)
        assert agents.check(a) == [], f"{n}: {agents.check(a)}"
        assert a["name"] == n and a["dir"] == os.path.join(C.AGENTS, n), (n, a["name"], a["dir"])
        assert isinstance(a.get("about"), str) and len(a["about"]) > 40, f"{n}: `about` says what the program is and how it is set up"
        assert a.get("images") in ("yes", "no", "unknown"), f"{n}: `images` must say whether the model sees image files: yes, no or unknown"
        assert a["endpoints"] and all(isinstance(e, dict) for e in a["endpoints"].values()), n
        assert all(isinstance(x, str) for x in [a["program"], a["stream"], a.get("version", ""), a.get("effort", "")]), n
        if a.get("efforts"):
            assert a.get("effort") in a["efforts"], f"{n}: the effort of a run that names none must be one the program knows"
        if raw(n)["program"].startswith("{AGENT_DIR}"):                   # a program beside the description: it must be there, and runnable
            assert os.path.isfile(a["program"]) and os.access(a["program"], os.X_OK), f"{n}: {a['program']} is not an executable file"
        if ":" in a["stream"]:                                           # a parser of its own, beside the description
            assert callable(streams.parser(a["stream"], a["dir"])), n
            assert streams.parser(a["stream"], a["dir"])("not a record\n") is not None, n
        else:
            assert a["stream"] in KINDS, f"{n}: the stream kind {a['stream']!r} is not one dfbench/streams.py reads"


def test_the_kinds_of_stream_are_the_ones_the_reader_and_the_manual_name():
    """dfbench/streams.py reads five kinds of stream by name, and a parser of one's own beside a description. Its own
    documentation and the manual (agents/README.md, `stream`) name these and no other: a kind that stood for another one
    (`mini`, read as `generic-json`, which no description used) is gone."""
    import inspect
    said = streams.__doc__.split("`kind` is the `stream`", 1)[1].split("An event is", 1)[0]
    assert set(re.findall(r'"([A-Za-z.:-]+)"', said)) == set(KINDS) | {"FILE.py:FUNCTION"}, f"the documentation of dfbench/streams.py names other kinds than it reads: {said}"
    assert not [k for k in re.findall(r'"([a-z-]+)"', inspect.getsource(streams.parser)) if k not in KINDS], "the reader takes no kind for another"
    with open(os.path.join(C.AGENTS, "README.md")) as f:
        row = [x for x in f if x.startswith("| `stream` |")]
    assert len(row) == 1 and set(re.findall(r"`([A-Za-z.:-]+)`", row[0].split("|")[2])) >= set(KINDS) | {"FILE.py:FUNCTION"} and "`mini`" not in row[0], row
    for kind in KINDS:                                                   # every kind reads a line that is no record, and a record
        read = streams.parser(kind)
        assert isinstance(read("not a record\n"), list) and isinstance(read('{"type": "message", "content": "words"}\n'), list), kind


def test_every_placeholder_is_known_and_none_is_left_in_what_a_session_is_started_with():
    for n in names():
        with open(os.path.join(C.AGENTS, n, "agent.json")) as f:
            unknown = sorted(set(PLACEHOLDER.findall(f.read())) - set(agents.PLACEHOLDERS))
        assert not unknown, f"{n}: placeholders the benchmark does not fill in: {unknown} (it knows {', '.join(agents.PLACEHOLDERS)})"
    for n, a, api in every():
        cmd, env, files = plan(a, api)
        _, argv = program_line(cmd)
        given = dict(argv=argv, environment=[f"{k}={v}" for k, v in env.items()], files=[p + "\n" + t for p, t in files.items()])
        left = {where: sorted({m for x in what for m in PLACEHOLDER.findall(x) if m in agents.PLACEHOLDERS}) for where, what in given.items()}
        assert not any(left.values()), f"{n} ({api}): placeholders that were not filled in: { {k: v for k, v in left.items() if v} }"
        feed = a["endpoints"][api].get("stdin", a.get("stdin"))
        if feed is not None:                                             # the standard input is filled in by session.run(), with these four only
            assert set(PLACEHOLDER.findall(feed)) <= {"PROMPT", "MODEL", "EFFORT", "MINUTES"}, f"{n} ({api}): `stdin` may name PROMPT, MODEL, EFFORT and MINUTES"


def test_a_session_can_be_planned_with_every_description_for_every_kind_of_endpoint():
    offered = {api for p in providers.load().values() for api in p.get("apis", [])} | {"proxy", "none"}
    for n, a, api in every():
        assert api in offered, f"{n}: no provider of dfbench/providers.json offers the kind of endpoint `{api}`"
        cmd, env, files = plan(a, api)
        box, argv = program_line(cmd)
        assert argv and argv[0] and "--fsize" in box and "--cpus" in box, f"{n} ({api}): the program is started inside the sandbox, with its limits"
        assert box[box.index("--chdir") + 1] == WORKDIR and box[box.index("--rwx") + 1] == WORKDIR and box[box.index("--rw") + 1] == WORKDIR + ".private", (n, api)
        assert env["HOME"] == WORKDIR + ".private/home" and env["TMPDIR"] == WORKDIR + ".private/tmp", f"{n} ({api}): a session's home is its own, new directory"
        assert all(isinstance(k, str) and isinstance(v, str) for k, v in env.items()), f"{n} ({api}): every variable of the environment is text"
        assert all(os.path.isabs(p) and p.startswith(WORKDIR + ".private/") for p in files), \
            f"{n} ({api}): settings files are written into the session's private directory: {list(files)}"
        for path, text in files.items():
            if path.endswith(".json"):
                json.loads(text)                                         # a settings file that is JSON must still be JSON when it is filled in
        where = " ".join(argv) + " " + " ".join(env.values()) + " " + " ".join(files.values())
        if api == "none":
            assert "--tcp-connect" not in box, f"{n}: a session without a model has no network path at all"
        elif api == "proxy":
            assert box[box.index("--tcp-connect") + 1] == PORT and env["HTTPS_PROXY"] == f"http://127.0.0.1:{PORT}" and env["NO_PROXY"] == "", (n, api)
        else:
            assert box[box.index("--tcp-connect") + 1] == PORT, (n, api)
            assert f"127.0.0.1:{PORT}/{SECRET}" in where, f"{n} ({api}): nothing the program is given holds the gateway's address (port and secret)"
            assert not any(k.lower().endswith("_proxy") for k in env), f"{n} ({api}): a session with a gateway is given no proxy"
        if a.get("efforts"):                                             # every effort the description names can be planned with
            for effort in a["efforts"]:
                plan(a, api, effort)


def test_no_description_gives_a_session_a_credential():
    with planted() as values:
        for n, a, api in every():
            e = a["endpoints"][api]
            passed = list(a.get("pass_env", [])) + list(e.get("pass_env", []))
            keys = [v for v in passed if looks_like_a_credential(v)]
            cmd, env, files = plan(a, api)
            _, argv = program_line(cmd)
            where = "\0".join(argv) + "\0" + "\0".join(env.values()) + "\0" + "\0".join(files.values())
            reached = sorted(k for k, v in values.items() if v in where)   # (names only: a failure prints no value of the environment)
            if api == "proxy":
                about = (a.get("about", "") + " " + e.get("about", "")).lower()
                assert sorted(reached) == sorted(keys), f"{n}: its proxy endpoint passes {keys}, and the session got {reached}"
                assert not keys or ("session holds the key" in about), f"{n}: an endpoint that gives the session a key ({keys}) must say in `about`: the session holds the key"
                assert all(re.fullmatch(r"[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)+", h) for h in e["allow"]), f"{n}: `allow` names hosts of the model provider, one name each: {e['allow']}"
            else:
                assert not keys, f"{n} ({api}): `pass_env` names what looks like a credential ({keys}): a session with a gateway holds none"
                assert not reached, f"{n} ({api}): a credential of the examiner's environment reached the session: {reached}"
            # what a description itself gives as a key is a placeholder (the gateway holds the real one), never a key
            for source in (a.get("env", {}), e.get("env", {}), e.get("gateway_env", {})):
                for k, v in source.items():
                    if k.upper().rsplit("_", 1)[-1] in ("KEY", "TOKEN", "SECRET", "PASSWORD"):
                        assert v.startswith("none"), f"{n} ({api}): the variable {k} must hold a placeholder that begins with `none`, not a key"


def test_no_description_gives_a_session_more_of_the_machine_than_a_session_has():
    for n, a, api in every():
        for d in a.get("program_dirs", []):
            assert os.path.isabs(d.replace("{AGENT_DIR}", a["dir"]).replace("{PRIVATE}", WORKDIR + ".private")), f"{n}: `program_dirs` names directories by their whole path: {d}"
        options, _ = program_line(plan(a, api)[0])
        assert len(options) % 2 == 0 and set(options[0::2]) <= OPTIONS, f"{n} ({api}): the sandbox is given options it should not have: {sorted(set(options[0::2]) - OPTIONS)}"
        assert options[0::2].count("--tcp-connect") <= 1, f"{n} ({api}): a session may open ONE local port"
        for option, path in zip(options[0::2], options[1::2]):
            if not option.startswith("--r"):
                continue
            assert path != "/" and os.path.isabs(path), f"{n} ({api}): {option} {path}"
            assert path in STANDARD or not any(path == g or path.startswith(g + "/") for g in GUARDED), \
                f"{n} ({api}): the session could reach {path} ({option}): more of the machine than a session of the benchmark has"


def test_a_description_that_cannot_be_used_yet_or_was_never_run_says_so_first():
    """`dfb agents` prints the first words of `about`: the state of a description must be among them."""
    for n in names():
        a = load(n)
        about, readme = a["about"], os.path.join(a["dir"], "README.md")
        if "NOT USABLE" in about:
            assert about.startswith("NOT USABLE YET"), f"{n}: a description that cannot be used yet begins `about` with NOT USABLE YET"
            assert os.path.isfile(readme) and "NOT USABLE YET" in open(readme).read(), f"{n}: its README.md says why it cannot be used yet"
        elif "NOT TESTED" in about:
            assert about.startswith("NOT TESTED"), f"{n}: a description that was never run begins `about` with NOT TESTED"
    assert load("opencode")["about"].startswith("NOT USABLE YET") and load("grok")["about"].startswith("NOT TESTED")
    assert "NOT USABLE" not in load("antigravity")["about"] and "VERIFIED WITH A MODEL" in load("antigravity")["about"], "sessions with a model were made with it (tests/test_antigravity.py)"


def test_the_documents_list_no_description_as_if_it_worked_that_says_it_does_not():
    """README.md ("Add your agent", the sentence that begins "Included:") and the table of agents/README.md say which agents
    work. A description whose `about` begins NOT USABLE YET or NOT TESTED stands there as what it is."""
    marked = {n for n in names() if load(n)["about"].startswith(("NOT USABLE YET", "NOT TESTED"))}
    named = lambda text: set(re.findall(r"`([a-z-]+)`", text)) & set(names())
    with open(os.path.join(T.REPO, "README.md")) as f:
        included = " ".join(f.read().split("## Add your agent", 1)[1].split("Included:", 1)[1].split("\n\n", 1)[0].split())
    work, said, not_yet = included.partition("these five work")
    assert said and named(work) == {"claude-code", "codex", "gemini-cli", "mini", "antigravity"} and not named(work) & marked, f"README.md lists as working: {sorted(named(work))}"
    assert named(not_yet) == marked and "not usable or not tested yet" in not_yet, \
        f"README.md names {sorted(named(not_yet))} as not usable or not tested yet; the descriptions that say so: {sorted(marked)}"
    for n in marked:                                                     # where a description has a page of its own, the sentence points to it
        if os.path.isfile(os.path.join(C.AGENTS, n, "README.md")):
            assert f"`agents/{n}/README.md`" in not_yet, n
    with open(os.path.join(C.AGENTS, "README.md")) as f:
        rows = f.read().split("| agent | what | state |", 1)[1].split("\n\n", 1)[0]
    state = {m.group(1): m.group(2) for m in re.finditer(r"^\| `([a-z-]+)` \| .*? \| (.*) \|$", rows, re.M)}
    assert set(state) == set(names()), f"the table of agents/README.md has a row for every description: {sorted(set(names()) ^ set(state))}"
    for n in names():
        about = load(n)["about"]
        assert state[n].startswith("not usable yet") == about.startswith("NOT USABLE YET") and state[n].startswith("not tested") == about.startswith("NOT TESTED"), \
            f"agents/README.md says of {n}: {state[n]!r}; its description begins: {about[:40]!r}"


# ------------------------------------------------------------------------------------------------ opencode
def opencode_settings(api, model=MODEL, effort=None):
    a = load("opencode")
    cmd, env, files = plan(a, api, effort, model)
    (path, text), = files.items()
    return a, program_line(cmd), env, path, json.loads(text)


def test_opencode_is_given_one_provider_of_its_own_at_the_gateway():
    for api, package in (("anthropic", "@ai-sdk/anthropic"), ("openai-chat", "@ai-sdk/openai-compatible")):
        a, (box, argv), env, path, s = opencode_settings(api, model="some/model-1")
        assert path == WORKDIR + ".private/cfg/opencode.json" == env["OPENCODE_CONFIG"], "the settings file is in the session's private directory, and opencode is told where"
        assert list(s["provider"]) == ["bench"] == s["enabled_providers"], "one provider, its own, and no other is switched on"
        bench = s["provider"]["bench"]
        assert bench["npm"] == package, f"{api}: the interface opencode talks is chosen by its provider package"
        assert bench["options"]["baseURL"] == f"http://127.0.0.1:{PORT}/{SECRET}/v1" and bench["options"]["apiKey"].startswith("none"), "the address is the gateway, the key a placeholder"
        assert list(bench["models"]) == ["some/model-1"] and s["model"] == s["small_model"] == "bench/some/model-1", "the session's model, also for opencode's own side calls"
        assert argv[argv.index("--model") + 1] == "bench/some/model-1" and argv[argv.index("--variant") + 1] == a["effort"], argv
        assert bench["options"]["timeout"] is False and bench["options"]["headerTimeout"] >= 1800000 and bench["options"]["chunkTimeout"] >= 1800000, \
            "a model may think for many minutes before its first word: opencode waits as long as the gateway does"
        model = bench["models"]["some/model-1"]
        assert model["reasoning"] is True and "image" in model["modalities"]["input"] and a["images"] == "yes", "pictures a tool reads are passed to the model, and the description says so"
        assert "temperature" not in model, "no sampling setting is sent: the newest models refuse one"
    both = [opencode_settings(api)[4] for api in ("anthropic", "openai-chat")]
    for s in both:
        s["provider"]["bench"].pop("npm")
    assert both[0] == both[1], "the two endpoints differ in the provider package and in nothing else"


def test_opencode_is_one_agent_without_the_web_that_asks_nobody_and_remembers_nothing():
    a, (box, argv), env, path, s = opencode_settings("anthropic")
    rules = s["permission"]
    assert list(rules)[0] == "*" and rules["*"] == "allow", "the rule for everything comes first: opencode takes the LAST rule that fits a tool"
    assert all(rules[t] == "deny" for t in ("webfetch", "websearch", "task", "skill", "question")), "no web tool, no sub-agent, no skill, no question to a user"
    assert rules["external_directory"] == "allow" and rules["doom_loop"] == "allow" and "--auto" in argv, \
        "nothing asks for permission (the data of a session are links that lead out of its directory)"
    assert all(s["agent"][x]["disable"] is True for x in ("general", "explore")), "the built-in sub-agents are off, however they are asked for"
    assert s["share"] == "disabled" and s["autoupdate"] is False and s["plugin"] == [] and s["mcp"] == {} and s["instructions"] == []
    assert s["snapshot"] is False and s["lsp"] is False and s["formatter"] is False, "nothing that depends on what a machine happens to have installed"
    for switch in ("OPENCODE_DISABLE_PROJECT_CONFIG", "OPENCODE_DISABLE_AUTOUPDATE", "OPENCODE_DISABLE_MODELS_FETCH", "OPENCODE_DISABLE_DEFAULT_PLUGINS", "OPENCODE_DISABLE_LSP_DOWNLOAD",
                   "OPENCODE_EXPERIMENTAL_DISABLE_FILEWATCHER"):
        assert env[switch] == "true", switch
    assert "--pure" in argv and argv[argv.index("--format") + 1] == "json" and argv[argv.index("--title") + 1], argv
    assert not any(k.startswith("XDG_") for k in env) and env["HOME"] == WORKDIR + ".private/home", "opencode's home, data and state are the session's own directory: nothing carries over"
    # the task text: on the standard input, never on the command line (opencode would put a command-line argument in quotation marks)
    assert a["stdin"] == "{PROMPT}" and TEXT not in " ".join(argv) and argv[1] == "run", argv
    assert "default" in a["efforts"] and a["effort"] == "high", "`default` names no level to the model; a run that names none asks for high"


def refused(what):
    """What a call is refused with (the words of its SystemExit); fails when it is not refused."""
    try:
        what()
    except SystemExit as ex:
        return str(ex)
    raise AssertionError("it was not refused")


def test_opencode_asks_for_a_container_of_its_own_and_has_no_more_than_a_session_under_the_sandbox():
    """The program's runtime reads /proc/self/maps when it starts. A session may read nothing under /proc; in a container of
    its own a description may ask for that container's /proc. This one does, runs that way only, and under the sandbox
    it is given nothing of the kind: it is refused there, with the reason."""
    a, shipped = load("opencode"), raw("opencode")
    assert shipped["isolation"] == "container" and shipped["container"] == {"proc": True}, "a container of its own, and of its exceptions the one the program cannot start without"
    assert session.allowed(a, "container") == ["proc"], "under container isolation its sandbox is given --proc, and nothing else beyond the rules"
    said = refused(lambda: session.allowed(a, "sandbox"))
    assert "--isolation container" in said and "/proc" in said, f"under the sandbox a run of it is refused, with the way it runs: {said}"
    assert not [k for k in shipped if k.startswith("_")], "the note that named one more readable file is gone: the description says what it needs, in force"
    # by a path, its sandbox opens nothing under /proc under either isolation: the exception is an option of the sandbox, which session.py gives in a container only
    box, _ = program_line(plan(a, "anthropic")[0])
    assert not any(x.startswith("/proc") for x in box) and "--proc" not in box and "--pty" not in box, box
    # the program and ripgrep lie side by side in the image, where the description's install step puts them; a session may run both
    with open(os.path.join(a["dir"], "install.sh")) as f:
        step = f.read()
    program = re.findall(r"^PROGRAM=(\S+)", step, re.M)
    assert len(program) == 1 and shipped["program_dirs"] == [os.path.dirname(program[0])] == ["/opt/dfb/agents/extra/opencode/bin"], (program, shipped["program_dirs"])
    assert 'install -m 755 rg "$bin/rg"' in step and f"VERSION={shipped['version']}\n" in step, "the install step puts ripgrep beside the program, of the version the description was written for"
    assert box[box.index("/opt/dfb/agents/extra/opencode/bin") - 1] == "--rx", "its grep and glob tools run `rg`: the session may read and run that directory, and writes nothing there"
    readme = open(os.path.join(a["dir"], "README.md")).read()
    assert "/proc/self/maps" in readme and shipped["version"] in readme and "ripgrep" in readme and "docker/build.sh --agents opencode" in readme, \
        "the README says what stops it under the sandbox, with which version, and how the program gets into the image"


def record(kind, session_id="ses_1", **more):
    return json.dumps(dict(type=kind, timestamp=1, sessionID=session_id, **more))


def parser_file(name):
    """The parser beside a description (agents/<name>/stream.py), loaded anew as a module."""
    spec = importlib.util.spec_from_file_location("stream_of_" + name.replace("-", "_"), os.path.join(C.AGENTS, name, "stream.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_opencode_records_become_the_timeline():
    read = streams.parser(load("opencode")["stream"], load("opencode")["dir"])
    lines = [
        record("step_start", part={"type": "step-start"}),
        record("reasoning", part={"type": "reasoning", "text": "A helix first.", "time": {"start": 1000, "end": 3500}}),
        record("text", part={"type": "text", "text": "I build the chain.", "time": {"start": 1, "end": 2}}),
        record("tool_use", part={"type": "tool", "tool": "bash", "state": {"status": "completed", "input": {"command": "python build.py"}, "output": "wrote model.pdb\n",
                                                                           "attachments": [{"url": "data:..."}]}}),
        record("step_finish", part={"type": "step-finish", "reason": "tool-calls", "cost": 0,
                                    "tokens": {"total": 1160, "input": 100, "output": 40, "reasoning": 20, "cache": {"read": 700, "write": 300}}}),
        record("tool_use", part={"type": "tool", "tool": "read", "state": {"status": "error", "input": {"filePath": "x.txt"}, "error": "File not found"}}),
        record("step_finish", part={"type": "step-finish", "reason": "tool-calls", "cost": 0,
                                    "tokens": {"total": 60, "input": 50, "output": 10, "reasoning": 0, "cache": {"read": 0, "write": 0}}}),
        record("text", part={"type": "text", "text": "The model is in model.pdb.", "time": {"start": 3, "end": 4}}),
        record("step_finish", part={"type": "step-finish", "reason": "stop", "cost": 0,
                                    "tokens": {"total": 15, "input": 10, "output": 5, "reasoning": 0, "cache": {"read": 0, "write": 0}}}),
    ]
    ev = [e for line in lines for e in read(line + "\n")]
    assert [e["kind"] for e in ev] == ["think", "say", "tool", "result", "end", "tool", "result", "end", "say", "end"], [e["kind"] for e in ev]
    assert ev[0] == dict(kind="think", text="A helix first.", seconds=2.5) and ev[1] == dict(kind="say", text="I build the chain.")
    assert ev[2] == dict(kind="tool", name="bash", input='{"command": "python build.py"}') and ev[3] == dict(kind="result", text="wrote model.pdb\n", error=False)
    assert (ev[5]["name"], ev[6]) == ("read", dict(kind="result", text="File not found", error=True)), "a tool call that failed: the error is what came back"
    # a closing record after every call of the model, with the counts of the whole session so far; only the last one says the session ended by itself
    assert [(e["ok"], e["turns"], e["usage"]["model_calls"]) for e in ev if e["kind"] == "end"] == [(False, 1, 1), (False, 2, 2), (True, 2, 3)]
    assert [e.get("so_far") for e in ev if e["kind"] == "end"] == [True, True, None], \
        "the two after which opencode went on say that they hold the counts so far; the one that ends the session is its closing record, and has no such mark"
    last = ev[-1]
    assert last["final"] == "The model is in model.pdb." and last["cost_usd"] is None, "opencode names no cost for a model without prices: the benchmark's own rule works it out"
    u = last["usage"]
    assert (u["input"], u["cached"], u["cache_write"], u["output"], u["reasoning"]) == (460, 700, 300, 55, 20), u            # `input`: everything that was not read from the cache
    assert (u["input_tokens"], u["output_tokens"], u["total_tokens"]) == (1160, 75, 1235), u
    price = [3.0, 15.0, 0.3]                                             # the benchmark's rule for a cost (dfbench/session.py) reads these names
    assert round((u["input"] * price[0] + u["cached"] * price[2] + (u["total_tokens"] - u["input_tokens"]) * price[1]) / 1e6, 6) == round((460 * 3 + 700 * 0.3 + 75 * 15) / 1e6, 6)

    # a session that ends with an error of the provider: the words are kept, the address of the gateway (in the record's metadata) is not
    failed = read(record("error", "ses_2", error={"name": "APIError", "data": {"message": "this session's gateway serves the-model only", "statusCode": 403,
                                                                               "metadata": {"url": f"http://127.0.0.1:{PORT}/{SECRET}/v1/messages"}}}) + "\n")
    assert [e["kind"] for e in failed] == ["end"] and failed[0]["ok"] is False and failed[0]["final"] == "opencode: APIError 403 this session's gateway serves the-model only"
    assert failed[0]["error"] == "APIError 403 this session's gateway serves the-model only", "what opencode closed with, alone: the rule for sessions that are run again reads it"
    assert SECRET not in json.dumps(failed) and failed[0]["turns"] == 0, "the counts of one session are not those of another that is read at the same time"
    cut = read(record("step_finish", "ses_3", part={"reason": "length", "tokens": {"input": 1, "output": 2}}) + "\n")
    assert cut[0]["ok"] is False and "length" in cut[0]["final"], "an answer cut at the output limit ends the session, and not well"
    assert (cut[0]["final"], cut[0]["error"]) == ("[opencode: the model's answer ended with `length`]", "the model's answer ended with `length`"), cut[0]
    assert "so_far" not in failed[0] and "so_far" not in cut[0], "an error and a cut answer end a session: closing records"
    again = read(record("step_finish", "ses_4", part={"reason": "unknown", "tokens": {"input": 1, "output": 2}}) + "\n")
    assert (again[0]["ok"], again[0]["so_far"], again[0]["final"]) == (False, True, ""), "an answer that gives no reason for its end: opencode asks the model again, the session goes on"
    # what is no record: the program's own notices (it prints a crash of its runtime as plain text)
    assert read("panic(main thread): abort() called\n") == [dict(kind="other", record="panic(main thread): abort() called")] and read("\n") == [] and read("[1, 2]\n") == []
    assert read(record("something_new", part={})) and read(record("something_new", part={}))[0]["kind"] == "other"


def opencode_counts():
    """Two records of opencode that name no session, and the counts of the `end` events among events."""
    call = json.dumps(dict(type="tool_use", part={"tool": "bash", "state": {"status": "completed", "input": {}, "output": ""}}))
    finish = json.dumps(dict(type="step_finish", part={"reason": "tool-calls", "tokens": {"input": 100, "output": 10}}))
    return call, finish, lambda events: [(e["turns"], e["usage"]["model_calls"], e["usage"]["total_tokens"]) for e in events if e["kind"] == "end"]


def test_two_opencode_sessions_read_by_one_process_share_nothing():
    """The counts of a session are that session's alone. They were kept in the parser's file, by opencode's id of a session,
    and the examiner loaded the file once: records that named no id, of whichever session, were counted together."""
    stream = parser_file("opencode")
    call, finish, counts = opencode_counts()
    one, other = {}, {}                                                  # one loaded file, and a memory for each session
    stream.events(call, one)
    assert counts(stream.events(finish, one)) == [(1, 1, 110)] and counts(stream.events(finish, one)) == [(1, 2, 220)], "one session: its counts add up"
    assert counts(stream.events(finish, other)) == [(0, 1, 110)], "another session begins at nothing"


def test_an_opencode_session_cannot_make_its_reader_remember_ids_without_end():
    """The reader keeps the counts of a session by opencode's id of it. A session of the benchmark is one such id; a process
    of the session can print records of its own making, each with another id, and every one cost the examiner memory
    for as long as the session printed. The ids are bounded, and the session's own counts stay what they are."""
    stream, memory = parser_file("opencode"), {}
    call = lambda who: record("tool_use", who, part={"tool": "bash", "state": {"status": "completed", "input": {}, "output": ""}})      # noqa: E731
    finish = lambda who: record("step_finish", who, part={"reason": "tool-calls", "tokens": {"input": 100, "output": 10}})              # noqa: E731
    stream.events(call("the-session"), memory)
    for k in range(40 * stream.SESSIONS):
        made_up = stream.events(finish(f"made-up-{k}"), memory)
        assert [(e["kind"], e["usage"]["model_calls"]) for e in made_up] == [("end", 1)], "each is read, as a session of which nothing is remembered"
    assert 1 < stream.SESSIONS < 1000 and len(memory["sessions"]) == stream.SESSIONS and "the-session" in memory["sessions"]
    end = stream.events(finish("the-session"), memory)[0]
    assert (end["turns"], end["usage"]["model_calls"], end["usage"]["total_tokens"]) == (1, 1, 110), f"the session's own id keeps its counts: {end}"


def test_what_opencode_closed_with_stands_apart_from_the_agents_last_words():
    """An `end` event that ends a session, and not well, gives opencode's own words twice: in `final`, behind the agent's last
    message, and alone in `error`. The rule for sessions that are run again looks for the words of a broken connection in
    what a program closed with. Given `final`, it took an agent that had written of a connection error for a connection
    that failed, and the session earned a second attempt by its own words."""
    stream, memory = parser_file("opencode"), {}
    said = "The templates cannot be fetched here (connection error), so I fold from the sequence alone."
    stream.events(record("text", "ses_w", part={"text": said}), memory)
    cut = stream.events(record("step_finish", "ses_w", part={"reason": "length", "tokens": {"input": 1, "output": 2}}), memory)[0]
    assert (cut["ok"], cut["final"], cut["error"]) == (False, said + "\n[opencode: the model's answer ended with `length`]", "the model's answer ended with `length`"), cut
    assert "connection error" in cut["final"] and "connection error" not in cut["error"]
    # a session that ended well has no such word; nor have the counts so far
    well = stream.events(record("step_finish", "ses_w", part={"reason": "stop", "tokens": {}}), memory)[0]
    so_far = stream.events(record("step_finish", "ses_w", part={"reason": "tool-calls", "tokens": {}}), memory)[0]
    assert well["ok"] and "error" not in well and so_far["so_far"] is True and "error" not in so_far, (well, so_far)
    crashed = stream.events(record("error", "ses_w", error={}), memory)[0]
    assert (crashed["final"], crashed["error"]) == ("opencode: error", "error"), "an error record without words still says that the session ended with an error"


def test_the_examiner_reads_every_opencode_session_with_a_reader_that_shares_nothing():
    """The same as the examiner reads sessions: dfbench/session.py asks dfbench/streams.py for a reader once for every session.
    (This holds the two files to each other: the parser keeps one session's counts in the file itself, and streams.py owes
    every session the file loaded anew, or a memory of its own.)"""
    call, finish, counts = opencode_counts()
    a = load("opencode")
    first, second = streams.parser(a["stream"], a["dir"]), streams.parser(a["stream"], a["dir"])
    first(call)
    assert counts(first(finish)) == [(1, 1, 110)]
    assert counts(second(finish)) == [(0, 1, 110)], "the readers of two sessions share their counts: the records of one session are counted in the other (dfbench/streams.py)"


# ------------------------------------------------------------------------------------------------ grok and antigravity: carried over
def earlier(name):
    """The earlier form of a description, from a checkout of the earlier code (DFB_EARLIER_REPOSITORY); None if it is not there."""
    root = os.environ.get("DFB_EARLIER_REPOSITORY")
    path = os.path.join(root, "harnesses", name + ".json") if root else ""
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        return json.load(f)


def test_grok_holds_its_key_through_a_proxy_and_says_so():
    a = load("grok")
    assert list(a["endpoints"]) == ["proxy"] and a["endpoints"]["proxy"]["allow"] == ["api.x.ai"] and a["endpoints"]["proxy"]["pass_env"] == ["XAI_API_KEY"]
    assert a["about"].startswith("NOT TESTED") and "session holds the key" in a["about"] and a["images"] == "unknown" and "version" not in a
    name, _, api = providers.choose(a)
    assert (name, api) == ("proxy", "proxy"), "a run of it needs no provider to be named"
    cmd, env, files = plan(a, "proxy")
    _, argv = program_line(cmd)
    assert argv[:5] == ["grok", "-p", TEXT, "-m", MODEL] and not files
    for off in ("--disable-web-search", "--no-memory", "--no-subagents", "--no-auto-update", "--always-approve"):
        assert off in argv, off
    assert argv[argv.index("--disallowed-tools") + 1] == "WebSearch,WebFetch" and argv[argv.index("--max-turns") + 1] == "400"


def test_antigravity_is_pointed_at_the_gateway_as_a_gemini_endpoint():
    a = load("antigravity")
    assert list(a["endpoints"]) == ["gemini"] and not a["about"].startswith(("NOT USABLE YET", "NOT TESTED")) and "pseudo-terminal" in a["about"]
    assert a["images"] == "yes", "its file tool passes a picture to the model inside the tool's answer: seen at a stand-in for the model endpoint (its README)"
    assert a["isolation"] == "container" and a["container"] == {"devices": ["pty"], "listen": True} and session.allowed(a, "container") == ["listen", "pty"], \
        "it runs every command in a pseudo-terminal and listens on a local port of its own when a session starts: a container of its own, and those two exceptions"
    said = refused(lambda: session.allowed(a, "sandbox"))
    assert "pseudo-terminals" in said and "listen" in said and "--isolation container" in said, \
        f"under the sandbox, where a pseudo-terminal would be one of the whole account and a port one of the whole machine, a run of it is refused: {said}"
    assert "gemini-3.1-flash-lite-preview" in a["about"] and "gemini-3.8-flash" in a["about"], "the other models the program called on its own account are named"
    every_provider = providers.load()
    assert {n for n in every_provider if providers.api_for(a, every_provider[n])} >= {"vertex", "google"}
    cmd, env, files = plan(a, "gemini", "xhigh", "gemini-4-neon")
    _, argv = program_line(cmd)
    assert env["GOOGLE_GEMINI_BASE_URL"] == f"http://127.0.0.1:{PORT}/{SECRET}" and env["GEMINI_API_KEY"].startswith("none")
    assert argv[argv.index("--model") + 1] == "gemini-4-neon-xhigh" and argv[argv.index("--agent") + 1] == "solo", \
        "the model and its thinking level are one word; the session's own main agent"
    settings = json.loads(files[WORKDIR + ".private/home/.gemini/antigravity-cli/settings.json"])
    assert settings["modelProvider"] == "gemini" and settings["toolPermission"] == "always-proceed" and settings["trustedWorkspaces"] == [WORKDIR]
    assert set(settings["permissions"]["deny"]) >= {"read_url(*)", "execute_url(*)", "mcp(*)"}
    agent = files[WORKDIR + ".private/home/.gemini/config/agents/solo.md"]
    tools = re.findall(r"^  - (\w+)$", agent, re.M)
    assert tools and not [t for t in tools if any(w in t for w in ("web", "url", "subagent", "swarm", "workflow", "schedule", "browser"))], tools
    assert "mainAgent: true" in agent and "subagent: false" in agent
    readme = open(os.path.join(a["dir"], "README.md")).read()
    assert "What sessions with a model showed" in readme and "/dev/ptmx" in readme and a["version"] in readme
    # the program gets into the image by the install step beside the description, of that version and from the address the description names
    with open(os.path.join(a["dir"], "install.sh")) as f:
        step = f.read()
    assert f"VERSION={a['version']}\n" in step and a["install"]["url"] == re.search(r'^URL="(\S+)"$', step, re.M).group(1).replace("$VERSION", a["version"]), a["install"]
    assert "docker/build.sh --agents antigravity" in readme


def test_the_carried_over_descriptions_are_the_earlier_ones():
    """grok is the earlier description. antigravity was worked over for a container of its own (the task text on the standard
    input, the program's own time limit, a reader of its records, the tools by their present names, its updater off:
    tests/test_antigravity.py holds it to that); what it kept of the earlier form is held here."""
    old_grok, old_agy = earlier("grok"), earlier("antigravity")
    if old_grok is None and old_agy is None:
        T.skip("DFB_EARLIER_REPOSITORY names no checkout of the earlier code with harnesses/grok.json or harnesses/antigravity.json")
    if old_grok is not None:
        a = raw("grok")
        assert a["argv"] == old_grok["argv"] and a["endpoints"]["proxy"]["allow"] == old_grok["network"]["allow"] and a["endpoints"]["proxy"]["pass_env"] == old_grok["pass_env"]
        assert (a["program"], a["stream"], a["images"]) == (old_grok["program"], old_grok["stream"], old_grok["images"])
    if old_agy is not None:
        a = raw("antigravity")
        assert a["endpoints"]["gemini"]["gateway_env"] == old_agy["gateway_env"] and (a["program"], a["effort"], a["efforts"]) == (old_agy["program"], old_agy["effort"], old_agy["efforts"])
        settings, agent = "{PRIVATE}/home/.gemini/antigravity-cli/settings.json", "{PRIVATE}/home/.gemini/config/agents/solo.md"
        assert sorted(a["files"]) == sorted(old_agy["files"]) == sorted([settings, agent]) and a["files"][settings] == old_agy["files"][settings], "the same two files, the settings unchanged"
        body = lambda text: text.split("---\n", 2)[2]
        assert body(a["files"][agent]) == body(old_agy["files"][agent]), "the two sections of the program's own system prompt that the agent file puts back, word for word"
        common = [x for x in old_agy["argv"] if x in a["argv"]]
        assert common == ["{PROGRAM}", "--model", "{MODEL}-{EFFORT}", "--agent", "solo", "--output-format", "stream-json", "--dangerously-skip-permissions", "--disable-slash-commands",
                          "--print-timeout"] and "-p" not in a["argv"] and "{PROMPT}" not in a["argv"], "the command line but for the task text, which went to the standard input, and the time limit"


if __name__ == "__main__":
    T.main(globals())
