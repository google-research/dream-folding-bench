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
"""Model providers: where the model calls of a session go and how they are authorised (providers.json; docs/models.md).

    provider, model = split("vertex/claude-fable-5-2")         # "[PROVIDER[:INTERFACE]/]MODEL"; a model name may itself contain "/"
    name, p, api = choose(agent, provider)                     # the provider of a run and the kind of endpoint it uses
    argv, env = helper(p, api, model, port_file, log, options) # the process that stands between the session and the provider

A provider offers kinds of endpoint (`apis`), an agent program has endpoints for some of them, and a run uses the provider's
first that the agent has. A run that needs another names it with its provider: "vertex:openai-chat" (a Gemini model on
Vertex AI for an agent that also talks the Anthropic interface, which Vertex AI has for Claude models only).

A session holds no credential and can open one local port. Behind it stands, outside the sandbox, one of
    sandbox/gateway_vertex.py    Claude Code and Gemini CLI in their own Vertex AI mode
    sandbox/gateway_chatgpt.py   Codex CLI on a ChatGPT login
    sandbox/gateway_api.py       any program that talks the Anthropic, OpenAI or Gemini interface: to a provider with a key,
                                 or to Vertex AI with application-default credentials
    sandbox/proxy.py             a program that can only be given a key itself: it reaches the provider's hosts and nothing else
Every gateway serves the model under test only and refuses tools the provider would run (web search and the like).
"""
import json
import os
import sys

from . import config as C

WIRE = ("anthropic", "openai-responses", "openai-chat", "gemini")       # the public interfaces sandbox/gateway_api.py forwards
SANDBOX = os.path.join(C.PACKAGE, "sandbox")


def load():
    """-> {name: provider}: providers.json, then the file named by DFB_PROVIDERS, then `providers` of the machine file
    (inside a container, where the machine file of the machine that started it is not seen: DFB_PROVIDERS_JSON holds them)."""
    with open(os.path.join(C.PACKAGE, "providers.json")) as f:
        out = {k: v for k, v in json.load(f).items() if not k.startswith("_")}
    more = os.environ.get("DFB_PROVIDERS")
    if more:
        try:
            with open(more) as f:
                out.update({k: v for k, v in json.load(f).items() if not k.startswith("_")})
        except (OSError, ValueError) as ex:
            raise SystemExit(f"DFB_PROVIDERS names {more}, which cannot be read as a file of providers ({ex}; docs/models.md)")
    try:
        out.update(json.loads(os.environ.get("DFB_PROVIDERS_JSON") or "{}"))
    except ValueError as ex:
        raise SystemExit(f"DFB_PROVIDERS_JSON is not JSON ({ex})")
    out.update(C.MACHINE.get("providers") or {})
    for name, p in out.items():
        if ":" in name:                                                  # (taken for a provider and an interface, it would be looked for under the part before the colon)
            raise SystemExit(f"the provider {name!r} cannot have that name: after a colon stands the interface a run uses (PROVIDER:INTERFACE/MODEL; docs/models.md)")
        p["name"] = name
    return out


def interface(provider):
    """"PROVIDER[:INTERFACE]" -> (the provider's name, the interface a run names with it or None)."""
    name, _, api = str(provider).partition(":")
    return name, api or None


def with_interface(name, api):
    """A provider and the kind of endpoint a run uses with it, as choose() takes them back: "PROVIDER:INTERFACE". For the
    sessions of a run, which must all get the interface the run was planned and is recorded with."""
    return name if name == api and name in ("proxy", "none") else f"{name}:{api}"


def split(spec, provider=None):
    """"[PROVIDER[:INTERFACE]/]MODEL" -> (provider or None, model); the provider keeps the interface that was named with it
    ("vertex:openai-chat"). The part before the first "/" is a provider only if one has that name."""
    head, sep, rest = str(spec).partition("/")
    name, api = interface(head)
    if sep and not provider and (name in load() or head in ("proxy", "none")):      # (the two ways without a provider: agents/README.md)
        return (f"{name}:{api}" if api else name), rest
    return provider, str(spec)


def credentials(p):
    """-> (are the credentials of this provider on this machine?, what was looked for). Never reads a secret's value."""
    kind = p.get("credentials")
    if kind == "adc":
        adc = os.path.expanduser(os.environ.get("GOOGLE_APPLICATION_CREDENTIALS") or "~/.config/gcloud/application_default_credentials.json")
        return os.access(adc, os.R_OK), f"application-default credentials ({adc})"
    if kind == "codex-login":
        login = os.path.expanduser(os.environ.get("CODEX_AUTH_FILE") or "~/.codex/auth.json")
        return os.access(login, os.R_OK), f"the Codex login file ({login})"
    if p.get("key_env"):
        return bool(os.environ.get(p["key_env"])), f"the environment variable {p['key_env']}"
    return True, "no credentials needed"


def prepare(p):
    """Before the runs of a provider start: what its gateways and agent programs take from the environment, made complete.
    Vertex AI: the cloud project may be named by GOOGLE_CLOUD_PROJECT or by ANTHROPIC_VERTEX_PROJECT_ID (which Claude Code
    reads); either stands for both. -> None, or what is missing."""
    if p.get("credentials") == "adc":
        project = os.environ.get("GOOGLE_CLOUD_PROJECT") or os.environ.get("ANTHROPIC_VERTEX_PROJECT_ID")
        if not project:
            return "the cloud project: set GOOGLE_CLOUD_PROJECT"
        os.environ.setdefault("GOOGLE_CLOUD_PROJECT", project)
        os.environ.setdefault("ANTHROPIC_VERTEX_PROJECT_ID", project)
    return None


def api_for(agent, p):
    """The kind of endpoint a run of this agent with this provider uses: the provider's first that the agent can talk to."""
    for api in p.get("apis", []):
        if api in agent["endpoints"]:
            return api
    return None


def choose(agent, provider=None, model=None):
    """-> (name, provider, api). provider: a name, a name with the interface the run is to use ("vertex:openai-chat"), or
    None = the first usable one: the order the agent's description gives (`providers`), else providers.json's, restricted
    to providers whose credentials are here. The name that is given back, and recorded with a run, has no interface in it.
    model: the model as the run names it, for the words of one refusal. Where no provider is named and none the agent
    can use has credentials here, a name before a `/` of the model was no provider's (split), and the refusal says so.
    (A provider's name with a slip in it had become part of the model's name, and the refusal listed every provider
    and said nothing of the one that was meant.)"""
    every = load()
    for special in ("none", "proxy"):                                    # a program without a model, or one that holds its own key
        if special in agent["endpoints"] and (provider in (None, special)) and len(agent["endpoints"]) == 1:
            return special, {"name": special, "apis": [special]}, special
    if provider:
        if provider == "proxy" and "proxy" in agent["endpoints"]:
            return "proxy", {"name": "proxy", "apis": ["proxy"]}, "proxy"
        name, api = interface(provider)
        if name not in every:
            raise SystemExit(f"no provider {name!r}: there are {', '.join(every)} (docs/models.md says how to add one)")
        offers, both = every[name].get("apis", []), [x for x in every[name].get("apis", []) if x in agent["endpoints"]]
        if api and api not in both:                                      # the interface the run names: one that both have, or the run does not start
            raise SystemExit(f"{provider}: the interface {api!r} cannot be used with the agent {agent['name']}: the provider {name} offers {', '.join(offers) or 'none'}, "
                             f"the agent has endpoints for {', '.join(agent['endpoints'])}; "
                             + (f"with this agent: {' or '.join(f'{name}:{x}' for x in both)}" if both else "the two have none in common") + " (docs/models.md)")
        if not both:
            raise SystemExit(f"the agent {agent['name']} cannot talk to the provider {name}: it has endpoints for {', '.join(agent['endpoints'])}, "
                             f"the provider offers {', '.join(offers)}")
        return name, every[name], api or both[0]
    order = [n for n in agent.get("providers", []) if n in every] + [n for n in every if n not in agent.get("providers", [])]
    usable = [n for n in order if api_for(agent, every[n])]
    for n in usable:
        if credentials(every[n])[0]:
            return n, every[n], api_for(agent, every[n])
    if "proxy" in agent["endpoints"]:
        return "proxy", {"name": "proxy", "apis": ["proxy"]}, "proxy"
    head, slash, _ = str(model or "").partition("/")
    slip = (f". `{head}` is no provider here (`dfb providers` lists them): `{model}` was read as the name of a model, with no provider before it"
            if slash and interface(head)[0] not in every and head not in ("proxy", "none") else "")
    raise SystemExit(f"no credentials for any provider the agent {agent['name']} can use ({', '.join(usable) or 'none'}): "
                     + "; ".join(f"{n}: {credentials(every[n])[1]}" for n in usable) + " (docs/models.md)" + slip)


def helper(p, api, model, port_file, log, endpoint=None, fallback=()):
    """-> (command line, environment) of the process that stands between a session and its model, or (None, None) for a
    session without network. endpoint: the agent's description of this endpoint (its `gateway` options, the hosts of `proxy`).
    fallback: models served besides the one under test (the agent program's own fallback after a provider's safeguard)."""
    endpoint = endpoint or {}
    env = dict(os.environ)
    opts = endpoint.get("gateway") or {}
    if fallback:
        env["GATEWAY_FALLBACK_MODELS"] = ",".join(fallback)
    if opts.get("whole_answers"):
        env.setdefault("GATEWAY_WHOLE_ANSWERS", "1")
    common = ["--port-file", port_file, "--log", log]
    if api == "none":
        return None, None
    if api == "proxy":
        return [sys.executable, os.path.join(SANDBOX, "proxy.py"), *common, "--allow", ",".join(endpoint.get("allow", []))], env
    if api == "vertex":
        return [sys.executable, os.path.join(SANDBOX, "gateway_vertex.py"), *common, "--models", model], env
    if api == "chatgpt":
        return [sys.executable, os.path.join(SANDBOX, "gateway_chatgpt.py"), *common, "--models", model], env
    if api in WIRE:
        argv = [sys.executable, os.path.join(SANDBOX, "gateway_api.py"), *common, "--models", model, "--api", api]
        if p.get("credentials") == "adc":
            argv += ["--upstream", "vertex"]
        else:
            url = p.get("url")
            if isinstance(url, dict):                                    # a provider whose interfaces are at different addresses: {interface: address}
                url = url.get(api)
            if not url:
                raise SystemExit(f"the provider {p.get('name')} names no address (`url`) for the interface {api}")
            argv += ["--upstream", url]
            if p.get("key_env"):                                         # a model server of one's own may need no key
                argv += ["--key-env", p["key_env"], "--auth-header", p.get("auth_header", "Authorization"),
                         "--auth-prefix", p.get("auth_prefix", "Bearer " if p.get("auth_header", "Authorization") == "Authorization" else "")]
            for k, v in (p.get("headers") or {}).items():
                argv += ["--header", f"{k}: {v}"]
        if api == "openai-chat":                                         # what this provider's chat interface has beyond the interface's own definition: the
            for key in ("chat_names", "chat_parts"):                     # gateway refuses every other name at the top of a call and kind of part (docs/models.md)
                if p.get(key):                                           # (a list of names, or one text with commas between them)
                    argv += ["--" + key.replace("_", "-"), ",".join([p[key]] if isinstance(p[key], str) else [str(x) for x in p[key]])]
        for m in opts.get("also_models", []):                            # models the program itself calls besides (stated in its description)
            argv += ["--also", m]
        return argv, env
    raise SystemExit(f"no gateway for the endpoint kind {api!r}")
