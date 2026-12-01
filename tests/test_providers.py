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
"""Providers and the interface a run uses (providers.py).

    python -m pytest tests/test_providers.py        or        python tests/test_providers.py

A provider offers kinds of endpoint, an agent program has endpoints for some of them, and a run takes the provider's first
that the agent has. Where that is the wrong one (a Gemini model on Vertex AI in an agent that also talks the Anthropic
interface), the run names the interface with its provider: `-m PROVIDER:INTERFACE/MODEL`. Checked here: how such a name
is read; that the named interface is the one used, and that one the agent and the provider do not both have is refused
with the ones they have; that a run's description gives the name back (`dfb run --dry-run`, a job file); that a session
is started with the gateway of that interface; that a run records the provider without the interface, the interface
beside it, and is one test under one name; and that what a provider's entry names beyond the chat interface's own
definition reaches its gateway. No model is called: the made-up agent program asks its gateway which models
there are, which the gateway answers itself, in the form of the interface it was started for.
"""
import contextlib
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import support as T  # noqa: E402

from dfbench import agents, jobs, providers, session  # noqa: E402
from dfbench import config as C  # noqa: E402

KEY = "TEST-KEY-of-the-made-up-provider"
PROGRAM = r'''#!/usr/bin/python3
"""A made-up agent program with endpoints for two interfaces, for the tests of the benchmark's own code. It uses no model:
it asks its gateway which models there are and prints what it was told and what it was given.

    program.py INTERFACE MODEL
"""
import json
import os
import sys
import urllib.request

if sys.argv[1:] == ["--version"]:
    print("two-interfaces 1.0")
    sys.exit(0)
with urllib.request.urlopen(os.environ["TWO_BASE_URL"] + "/v1/models", timeout=30) as r:
    listing = json.load(r)
print("GIVEN " + json.dumps(dict(api=sys.argv[1], model=sys.argv[2], listing=listing)), flush=True)
'''


def refused(f, *words):
    """f() must end with a message for the person who made the mistake, holding these words."""
    try:
        f()
    except SystemExit as ex:
        assert all(w in str(ex) for w in words), f"the message does not say {words}: {ex}"
        return str(ex)
    assert False, "a mistake was accepted in silence"


@contextlib.contextmanager
def environment(**values):
    """The examiner's environment with these variables for a while (None: without the variable)."""
    before = {k: os.environ.get(k) for k in values}
    try:
        for k, v in values.items():
            os.environ.pop(k, None) if v is None else os.environ.update({k: v})
        yield
    finally:
        for k, v in before.items():
            os.environ.pop(k, None) if v is None else os.environ.update({k: v})


def made_up_only(path):
    """The environment of the tests that start sessions: the made-up providers of the file `path` with their made-up key,
    and no credential of any other provider. A fault in the code under test then cannot send a session to a real one: a
    run that lost its provider is refused for want of credentials."""
    nowhere = os.path.join(os.path.dirname(path), "no-such-file.json")
    return environment(DFB_PROVIDERS=path, DFB_PROVIDERS_JSON=None, DFB_TEST_PROVIDERS_KEY=KEY, GOOGLE_APPLICATION_CREDENTIALS=nowhere, CODEX_AUTH_FILE=nowhere,
                       **{p["key_env"]: None for p in providers.load().values() if p.get("key_env") and p["key_env"] != "DFB_TEST_PROVIDERS_KEY"})


def two_interfaces(d):
    """A made-up agent program with endpoints for the Anthropic and the OpenAI chat interface, and a file of made-up
    providers: `two-ways` offers both interfaces (the Anthropic one first), `one-way` the OpenAI chat interface only.
    Nobody listens at their address: no call is passed on in these tests. -> (the agent's path, the providers file)"""
    a = os.path.join(d, "agents", "two-interfaces")
    os.makedirs(a, exist_ok=True)
    with open(os.path.join(a, "program.py"), "w") as f:
        f.write(PROGRAM)
    os.chmod(os.path.join(a, "program.py"), 0o755)
    at = {"gateway_env": {"TWO_BASE_URL": "http://127.0.0.1:{PORT}/{SECRET}"}}
    with open(os.path.join(a, "agent.json"), "w") as f:
        json.dump(dict(about="A made-up agent program of the tests with endpoints for two interfaces. No model of any kind.", program="{AGENT_DIR}/program.py",
                       argv=["{PROGRAM}", "{API}", "{MODEL}"], endpoints={"openai-chat": at, "anthropic": at}, stream="text", images="no"), f, indent=1)
    path = os.path.join(d, "providers.json")
    with open(path, "w") as f:
        json.dump({name: {"about": "A made-up provider of the tests.", "apis": apis, "url": "http://127.0.0.1:9", "key_env": "DFB_TEST_PROVIDERS_KEY"}
                   for name, apis in (("two-ways", ["anthropic", "openai-chat"]), ("one-way", ["openai-chat"]))}, f)
    return a, path


# ------------------------------------------------------------------------------------------------ the name
def test_a_model_is_named_with_its_provider_and_the_interface_of_the_run():
    with environment(DFB_PROVIDERS=None, DFB_PROVIDERS_JSON=None):
        assert providers.split("vertex/claude-fable-5-2") == ("vertex", "claude-fable-5-2")
        assert providers.split("vertex:openai-chat/gemini-4-neon") == ("vertex:openai-chat", "gemini-4-neon"), "the interface stands after the provider's name, before the first slash"
        assert providers.split("openrouter/qwen/qwen3-coder:free") == ("openrouter", "qwen/qwen3-coder:free"), "a colon in the model's name belongs to the model"
        assert providers.split("vertex:openai-chat/publisher/model-1") == ("vertex:openai-chat", "publisher/model-1")
        assert providers.split("qwen/qwen3-coder") == (None, "qwen/qwen3-coder") and providers.split("hub:qwen/qwen3-coder") == (None, "hub:qwen/qwen3-coder"), \
            "what stands before the first slash is a provider only if one has that name, with an interface or without"
        assert providers.split("vertex:openai-chat") == (None, "vertex:openai-chat") and providers.split("gemini-4-neon") == (None, "gemini-4-neon"), "no slash: a model's name"
        assert providers.split("gemini-4-neon", "vertex:openai-chat") == ("vertex:openai-chat", "gemini-4-neon"), "the same form for a provider that is given apart"
        assert providers.split("vertex:openai-chat/gemini-4-neon", "google") == ("google", "vertex:openai-chat/gemini-4-neon"), \
            "with a provider given apart the whole is the model's name"
        assert providers.split("vertex:/gemini-4-neon") == ("vertex", "gemini-4-neon"), "a colon with nothing after it names no interface"
        assert providers.split("proxy/some-model") == ("proxy", "some-model") and providers.split("none/x") == ("none", "x")
    assert providers.interface("vertex:openai-chat") == ("vertex", "openai-chat") and providers.interface("vertex") == ("vertex", None)
    assert providers.with_interface("vertex", "openai-chat") == "vertex:openai-chat" and providers.interface(providers.with_interface("chatgpt", "chatgpt")) == ("chatgpt", "chatgpt")
    assert providers.with_interface("none", "none") == "none" and providers.with_interface("proxy", "proxy") == "proxy", "the two ways without a provider have no interface to name"


def test_a_providers_name_holds_no_colon():
    d = T.scratch("providers_colon")
    path = os.path.join(d, "providers.json")
    with open(path, "w") as f:
        json.dump({"my:host": {"apis": ["openai-chat"], "url": "http://127.0.0.1:9"}}, f)
    with environment(DFB_PROVIDERS=path):
        refused(providers.load, "my:host", "PROVIDER:INTERFACE/MODEL")


# ------------------------------------------------------------------------------------------------ which interface a run uses
def test_a_run_uses_the_interface_it_names():
    mini, claude, codex, baseline = (agents.load(n) for n in ("mini", "claude-code", "codex", "baseline-extended"))
    with environment(DFB_PROVIDERS=None, DFB_PROVIDERS_JSON=None):
        name, p, api = providers.choose(mini, "vertex")
        assert (name, api) == ("vertex", "anthropic"), "without a name: the provider's first interface that the agent has (the wrong one for a Gemini model on Vertex AI)"
        name, p, api = providers.choose(mini, "vertex:openai-chat")
        assert (name, api, p["name"], p["credentials"]) == ("vertex", "openai-chat", "vertex", "adc"), \
            "the named interface, of the same provider; the provider's name has no interface in it"
        assert providers.choose(mini, "vertex:anthropic")[::2] == ("vertex", "anthropic") and providers.choose(mini, "openrouter:openai-chat")[::2] == ("openrouter", "openai-chat")
        # the agent programs of the published results: nothing changes for a run that names no interface
        assert providers.choose(claude, "vertex")[::2] == ("vertex", "vertex") == providers.choose(claude, "vertex:vertex")[::2]
        assert providers.choose(codex, "chatgpt")[::2] == ("chatgpt", "chatgpt") and providers.choose(claude, "vertex:anthropic")[::2] == ("vertex", "anthropic")
        assert providers.choose(baseline)[::2] == ("none", "none") == providers.choose(baseline, "none")[::2]
        # an interface that the two do not both have: refused, with the ones they have
        said = refused(lambda: providers.choose(mini, "vertex:gemini"), "vertex:gemini", "'gemini'", "the agent mini", "vertex:anthropic or vertex:openai-chat", "docs/models.md")
        assert "the provider vertex offers vertex, anthropic, gemini, openai-chat" in said and "the agent has endpoints for openai-chat, anthropic" in said, said
        refused(lambda: providers.choose(mini, "vertex:vertex"), "'vertex'", "vertex:anthropic or vertex:openai-chat")           # the provider has it, the agent has not
        refused(lambda: providers.choose(mini, "anthropic:openai-chat"), "the provider anthropic offers anthropic", "with this agent: anthropic:anthropic")
        refused(lambda: providers.choose(mini, "vertex:chat"), "'chat'", "vertex:anthropic or vertex:openai-chat")               # no interface of that name at all
        refused(lambda: providers.choose(mini, "google:gemini"), "the two have none in common")
        refused(lambda: providers.choose(baseline, "vertex:anthropic"), "the two have none in common")
        refused(lambda: providers.choose(mini, "nowhere:anthropic"), "no provider 'nowhere'")
        refused(lambda: providers.choose(mini, "google"), "the agent mini cannot talk to the provider google")
    # providers of one's own with one interface each do the same without the name (the checks of the minimal agent with real models use such a file)
    with environment(DFB_PROVIDERS=os.path.join(T.TESTS, "e2e", "providers_mini.json")):
        assert providers.choose(mini, "vertex-anthropic")[::2] == ("vertex-anthropic", "anthropic")
        assert providers.choose(mini, "vertex-openai-chat")[::2] == ("vertex-openai-chat", "openai-chat")
        assert providers.split("vertex-openai-chat/gemini-4-neon") == ("vertex-openai-chat", "gemini-4-neon")


def test_a_runs_description_gives_the_named_interface_back():
    from dfbench import cli, cli_run
    d = T.scratch("providers_description")
    ds = T.dataset(d)
    with environment(DFB_PROVIDERS=None, DFB_PROVIDERS_JSON=None):
        s = jobs.make(agent="mini", model="vertex:openai-chat/gemini-4-neon")
        assert (s["provider"], s["model"], s["name"]) == ("vertex:openai-chat", "gemini-4-neon", "gemini-4-neon_mini_set16_open-book_r1"), s
        assert jobs.make(agent="mini", model="gemini-4-neon", provider="vertex:openai-chat") == s, "the same run with the provider given apart"
        line = jobs.command(s)
        assert line[line.index("--model") + 1] == "vertex:openai-chat/gemini-4-neon", line
        assert cli_run.specs(cli.parser().parse_args(line[1:])) == [s], "the command line of the run describes the same run"
        with open(os.path.join(d, "jobs.toml"), "w") as f:
            f.write('[[runs]]\nagent = "mini"\nmodel = ["vertex/claude-fable-5-2", "vertex:openai-chat/gemini-4-neon"]\n')
        assert [(x["provider"], x["model"]) for x in jobs.from_file(os.path.join(d, "jobs.toml"))] == [("vertex", "claude-fable-5-2"), ("vertex:openai-chat", "gemini-4-neon")]
    # through the command itself: what is planned says the interface, and the line it prints starts the same run
    there = ["-d", ds, "--setting", "closed-book", "--evaluator", "none", "--dry-run", "-o", os.path.join(d, "runs")]
    env = {"DFB_PROVIDERS": "", "DFB_PROVIDERS_JSON": ""}
    r = T.dfb("run", "-a", "mini", "-m", "vertex:openai-chat/gemini-4-neon", *there, env=env)
    printed = [x for x in r.stdout.splitlines() if x.startswith("dfb run ")]
    assert r.returncode == 0 and "mini + gemini-4-neon through vertex (openai-chat)" in r.stdout, r.stdout + r.stderr
    assert len(printed) == 1 and " --model vertex:openai-chat/gemini-4-neon " in printed[0], r.stdout
    again = T.dfb(*printed[0].split()[1:], "--dry-run", "-o", os.path.join(d, "runs"), env=env)
    assert again.returncode == 0 and [x for x in again.stdout.splitlines() if x.startswith("dfb run ")] == printed, again.stdout + again.stderr
    r = T.dfb("run", "-a", "mini", "-m", "gemini-4-neon", "--provider", "vertex:openai-chat", *there, env=env)
    assert r.returncode == 0 and [x for x in r.stdout.splitlines() if x.startswith("dfb run ")] == printed, r.stdout + r.stderr
    r = T.dfb("run", "-a", "mini", "-m", "vertex/gemini-4-neon", *there, env=env)
    assert r.returncode == 0 and "through vertex (anthropic)" in r.stdout, r.stdout + r.stderr
    r = T.dfb("run", "-a", "mini", "-m", "vertex:gemini/gemini-4-neon", *there, env=env)
    assert r.returncode != 0 and "vertex:anthropic or vertex:openai-chat" in r.stderr and "Traceback" not in r.stderr, r.stdout + r.stderr
    assert not os.path.exists(os.path.join(d, "runs")), "--dry-run starts nothing and writes nothing"


# ------------------------------------------------------------------------------------------------ sessions and runs
def given(wd):
    """What the made-up program printed in a session: the interface and the model it was told, and its gateway's list of models."""
    return T.printed([x["line"] for x in T.read_jsonl(wd + ".trace/raw.jsonl")], "GIVEN")


def test_a_session_is_started_with_the_gateway_of_the_named_interface():
    T.needs_sandbox()
    d = T.scratch("providers_session")
    agent, path = two_interfaces(d)
    assert agents.check(agents.load(agent)) == []
    with made_up_only(path), T.core() as cpus:
        seen = {}
        for k, provider in enumerate(("two-ways", "two-ways:openai-chat", "two-ways:anthropic", "one-way")):
            wd = os.path.join(d, "sessions", f"t{k:03d}")
            res = session.run(agent, "the-model", "a task", wd, ro=dict(view=C.VIEW), minutes=1, cpus=cpus, who=f"t{k:03d}", search_tools=False, start_gap=0, provider=provider)
            assert res["ok"] and res["exit_code"] == 0, (provider, res, T.read_jsonl(wd + ".trace/raw.jsonl"))
            seen[provider] = (res["provider"], res["api"], given(wd))
            log = open(wd + ".trace/network.log").read()
            assert "GET /v1/models [answered here]" in log and KEY not in log, log
    assert seen["two-ways"][:2] == ("two-ways", "anthropic") and seen["two-ways:anthropic"][:2] == ("two-ways", "anthropic"), \
        "what is recorded: the provider without the interface, and the interface"
    assert seen["two-ways:openai-chat"][:2] == ("two-ways", "openai-chat") and seen["one-way"][:2] == ("one-way", "openai-chat"), seen
    for provider, (_, api, said) in seen.items():
        assert (said["api"], said["model"]) == (api, "the-model"), (provider, said)
        # the gateway answers "which models are there" itself, in the form of the interface it was started for
        if api == "anthropic":
            assert said["listing"]["data"][0]["type"] == "model" and said["listing"]["has_more"] is False, (provider, said)
        else:
            assert said["listing"]["object"] == "list" and said["listing"]["data"][0] == {"id": "the-model", "object": "model", "created": 0, "owned_by": "provider"}, (provider, said)
    with made_up_only(path):
        refused(lambda: session.run(agent, "the-model", "a task", os.path.join(d, "sessions", "t009"), minutes=1, start_gap=0, provider="two-ways:gemini"),
                "two-ways:anthropic or two-ways:openai-chat")
    assert not os.path.exists(os.path.join(d, "sessions", "t009")), "a session with an interface it cannot have is refused before anything is made"


def test_what_a_provider_has_beyond_the_chat_interface_reaches_its_gateway():
    """The gateway of the chat interface refuses every name at the top of a call, and every kind of part of a message, that
    the interface's own definition does not have, unless the provider's entry names it (`chat_names`, `chat_parts`;
    docs/models.md). An entry that named them told nobody: the gateway's command line did not carry them."""
    entry = dict(name="made-up", apis=["openai-chat", "anthropic"], url="https://api.example.com", key_env="MADE_UP_KEY", chat_names=["enable_search", "search_options"],
                 chat_parts="document_url")
    argv, _ = providers.helper(entry, "openai-chat", "model-a", "/x/port", "/x/log")
    assert argv[argv.index("--chat-names") + 1] == "enable_search,search_options" and argv[argv.index("--chat-parts") + 1] == "document_url", argv
    argv, _ = providers.helper(entry, "anthropic", "model-a", "/x/port", "/x/log")
    assert "--chat-names" not in argv and "--chat-parts" not in argv, "they are names of the chat interface: no other is told them"
    argv, _ = providers.helper(dict(entry, chat_names=[], chat_parts=None), "openai-chat", "model-a", "/x/port", "/x/log")
    assert "--chat-names" not in argv and "--chat-parts" not in argv, "a provider that names none: the interface's own definition, and nothing more"
    argv, _ = providers.helper(dict(name="cloud", apis=["openai-chat"], credentials="adc", chat_names=["extra_body", "google"]), "openai-chat", "model-a", "/x/port", "/x/log")
    assert argv[argv.index("--upstream") + 1] == "vertex" and argv[argv.index("--chat-names") + 1] == "extra_body,google", argv
    for name, p in providers.load().items():                             # the providers that come with the benchmark: each starts its gateway with what its entry says
        for api in [x for x in p.get("apis", []) if x in providers.WIRE]:
            argv, _ = providers.helper(p, api, "model-a", "/x/port", "/x/log")
            for key in ("chat_names", "chat_parts"):
                option = "--" + key.replace("_", "-")
                given = argv[argv.index(option) + 1].split(",") if option in argv else []
                assert given == (list(p.get(key) or []) if api == "openai-chat" else []), (name, api, key, given)
    # the gateway knows the two options under these names
    gateway = os.path.join(providers.SANDBOX, "gateway_api.py")
    said = subprocess.run([sys.executable, gateway, "--help"], capture_output=True, text=True, timeout=60, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1")).stdout
    assert "--chat-names" in said and "--chat-parts" in said, "dfbench/sandbox/gateway_api.py takes what providers.helper() gives it"
    about = T.read_json(os.path.join(providers.C.PACKAGE, "providers.json"))["_about"]
    assert "`chat_names`" in about and "`chat_parts`" in about and "docs/models.md" in about, "the file of providers says that an entry may name them"


def test_a_run_records_its_provider_and_its_interface_and_is_one_test():
    T.needs_run()
    d = T.scratch("providers_run")
    ds = T.dataset(d)
    agent, path = two_interfaces(d)
    with made_up_only(path):
        T.run("named", agent, d, ds, model="two-ways:openai-chat/the-model", only=["M1", "M2"], rerun="none")
        head = T.read_json(os.path.join(T.run_dir(d, "named"), "run.json"))
        assert (head["provider"], head["api"], head["model"]) == ("two-ways", "openai-chat", "the-model"), "the provider's name without the interface, the interface beside it"
        assert {r["provider"] for r in T.units(d, "named").values()} == {"two-ways"}
        for s in ("t000", "t001"):                                       # every session of the run got the interface the run was planned with
            wd = os.path.join(T.run_dir(d, "named"), "sessions", s)
            res = T.read_json(wd + ".trace/result.json")
            assert (res["provider"], res["api"], given(wd)["api"], given(wd)["listing"].get("object")) == ("two-ways", "openai-chat", "openai-chat", "list"), (s, res, given(wd))
        # the name stands for one test: the same model through another interface of the same provider is another
        refused(lambda: T.run("named", agent, d, ds, model="two-ways/the-model", only=["M1", "M2"], rerun="none"), "another test", "api: 'openai-chat' there, 'anthropic' now")
        refused(lambda: T.run("named", agent, d, ds, model="one-way/the-model", only=["M1", "M2"], rerun="none"), "another test", "provider: 'two-ways' there, 'one-way' now")
        again = T.run("named", agent, d, ds, model="the-model", provider="two-ways:openai-chat", only=["M1", "M2", "M3"], rerun="none")
        assert again["targets"] == 3 and T.read_json(os.path.join(T.run_dir(d, "named"), "sessions", "t002.trace", "result.json"))["api"] == "openai-chat", "the same test, continued"
        T.run("first", agent, d, ds, model="two-ways/the-model", only=["M1"], rerun="none")
        assert T.read_json(os.path.join(T.run_dir(d, "first"), "run.json"))["api"] == "anthropic" and given(os.path.join(T.run_dir(d, "first"), "sessions", "t000"))["api"] == "anthropic"


def test_parts_made_through_two_interfaces_are_not_put_together():
    """The name of a run stands for one interface, and so does a run that is put together from parts: parts of one model
    made through two interfaces of one provider are not the same test."""
    T.needs_run()
    from dfbench import run as R
    d = T.scratch("providers_merge")
    ds = T.dataset(d)
    agent, path = two_interfaces(d)
    runs = os.path.join(d, "runs")
    with made_up_only(path):
        T.run("chat", agent, d, ds, model="two-ways:openai-chat/the-model", only=["M1"], rerun="none")
        T.run("chat_too", agent, d, ds, model="two-ways:openai-chat/the-model", only=["M3"], rerun="none")
        T.run("messages", agent, d, ds, model="two-ways:anthropic/the-model", only=["M2"], rerun="none")
    whole = R.merge("one_interface", ["chat", "chat_too"], runs)        # parts of one test: put together, with the interface on record
    assert whole["targets"] == 2 and T.read_json(os.path.join(runs, "one_interface", "run.json"))["api"] == "openai-chat"
    refused(lambda: R.merge("two_interfaces", ["chat", "messages"], runs), "not the same test", "api")
    assert not os.path.exists(os.path.join(runs, "two_interfaces")), "a merge that is refused leaves nothing behind"


if __name__ == "__main__":
    T.main(globals())
