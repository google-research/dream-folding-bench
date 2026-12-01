# Models and providers

A model is named `[PROVIDER[:INTERFACE]/]MODEL`. The provider says where the model's calls go and how they are
authorised; the model name is passed to the agent program as it is. (The interface is named only where a provider and
an agent have several in common: "The interface of a run", below.)

```
./dfb providers                                                  # the providers, and whether their credentials are on this machine
./dfb run -a claude-code -m vertex/claude-fable-5-2              # Claude on Vertex AI
./dfb run -a claude-code -m anthropic/claude-fable-5-2           # the same model with an Anthropic API key
./dfb run -a codex       -m chatgpt/gpt-6.2-sol                  # Codex on a ChatGPT login
./dfb run -a gemini-cli  -m google/gemini-4-neon                 # Gemini with a Gemini API key
./dfb run -a mini        -m openrouter/qwen/qwen3-coder          # any model behind an OpenAI-compatible endpoint
```

Without a provider (`-m claude-fable-5-2`) a run takes the first provider the agent can use whose credentials are on the
machine, and says which. The part before the first `/` is read as a provider only if a provider of that name exists, so
model names that contain `/` work. A provider's name that is misspelt, or one of a file that `DFB_PROVIDERS` no longer
names, is then part of the model's name; the plan of the run says so (`... is no provider here`), also with `--dry-run`.
Where the machine has the credentials of no provider the agent can use, there is no plan to say it in: the run stops
at `no credentials for any provider ...`, which names the providers the agent can use, and the name before the `/` that
is none of them.

A provider may offer several interfaces, and a run uses the first of them that its agent can talk. A run that needs
another names it with the provider, `PROVIDER:INTERFACE/MODEL` (the next section says when):

```
./dfb run -a mini        -m vertex:openai-chat/gemini-4-neon     # a Gemini model on Vertex AI, through the OpenAI chat interface
```

## Providers

| provider | credentials | interfaces |
|---|---|---|
| `vertex` | Google application-default credentials (`gcloud auth application-default login`) and `GOOGLE_CLOUD_PROJECT`; `GOOGLE_CLOUD_LOCATION`: `global` (default), `us`, `eu` or a region | the agents' own Vertex AI modes; Anthropic, Gemini and OpenAI-chat interfaces for agents without one |
| `chatgpt` | the login of the Codex CLI (`codex login`; `CODEX_AUTH_FILE`, by default `~/.codex/auth.json`) | Codex CLI |
| `anthropic` | `ANTHROPIC_API_KEY` | Anthropic |
| `openai` | `OPENAI_API_KEY` | OpenAI Responses, OpenAI chat |
| `google` | `GEMINI_API_KEY` | Gemini |
| `openrouter` | `OPENROUTER_API_KEY` | OpenAI chat |
| `xai` | `XAI_API_KEY` | OpenAI chat |

Which agent works with which provider: `./dfb agents`. An agent and a provider fit when the provider offers a kind of
endpoint the agent can talk to (`agents/README.md`).

### The interface of a run

A provider lists the interfaces it offers in an order (`./dfb providers`), and a run uses the first of them that its
agent has an endpoint for; `./dfb run ... --dry-run` prints which. For the three agent programs of the published
results that is the interface those results were made with.

It is the wrong one where a provider and an agent have several interfaces in common and the model is behind another
than the first. Vertex AI has the Anthropic interface for Claude models and the OpenAI chat interface for Gemini
models, and the agent `mini` talks both: a run of `vertex/gemini-4-neon` would ask for the Gemini model through the
Anthropic interface, and Vertex AI answers 404. Such a run names its interface after the provider, with a colon:

```
./dfb run -a mini -m vertex:openai-chat/gemini-4-neon
./dfb run -a mini -m gemini-4-neon --provider vertex:openai-chat          # the same run
```

The interfaces are the kinds of endpoint of `agents/README.md`: `anthropic`, `openai-responses`, `openai-chat`,
`gemini`, and `vertex` and `chatgpt` for the programs' own modes. One that the provider and the agent do not both have
is refused before anything starts, with the ones they have. (The colon stands between the two, so a provider's name
holds none.) With a run are recorded the provider's name (`provider`) and the interface (`api`); a run of the same name
through another interface is another test and is refused. The limits of a fleet count a run under its provider,
whatever interface it names (`docs/scaling.md`).

### Add a provider

A provider is a few lines of JSON: an address, the name of the environment variable that holds its key, and the
interfaces it offers. Put them into a file and name it in `DFB_PROVIDERS` (or under `"providers"` in the machine file):

```json
{
 "myhost": {"about": "A model server of our own with the OpenAI chat interface.",
            "apis": ["openai-chat"], "url": "http://10.0.0.5:8000",
            "key_env": "MYHOST_API_KEY", "auth_header": "Authorization", "auth_prefix": "Bearer "},
 "another": {"apis": ["anthropic", "openai-chat"],
             "url": {"anthropic": "https://api.example.com/anthropic", "openai-chat": "https://api.example.com"},
             "key_env": "ANOTHER_API_KEY", "auth_header": "Authorization", "auth_prefix": "Bearer "}
}
```

`url` is what stands before the interface's own path (`/v1/messages`, `/v1/responses`, `/v1/chat/completions`,
`/v1beta/models/...`); a provider whose interfaces are at different addresses gives one per interface. A model server
that needs no key leaves `key_env` out. Then `./dfb run -a mini -m myhost/my-model`.

**A provider with the OpenAI chat interface, and what it has of its own.** Many providers offer that interface, each
with request fields of its own, and some of those make the provider search the web or fetch a document (a switch at
the top of a call, a part of a message that names an address). The gateway cannot know the fields of a provider it has
never heard of. So for this interface it passes on the names at the top of a call and the kinds of part in a message
that the interface's own definition has (OpenAI's reference of `POST /v1/chat/completions`: `messages`, `model`,
`tools`, `temperature`, `reasoning_effort` and the like; parts of the kinds `text`, `image_url`, `input_audio`, `file`,
`refusal`), and refuses a call that holds any other: the answer names it (`name-enable_search`, `part-document_url`).
What a provider has beyond them is named in its entry, by whoever adds the provider and has read in the provider's
documentation that the field asks for nothing of that kind:

```json
{
 "myhost": {"apis": ["openai-chat"], "url": "http://10.0.0.5:8000", "key_env": "MYHOST_API_KEY",
            "chat_names": ["top_k", "chat_template_kwargs"], "chat_parts": ["video_url"]}
}
```

`chat_names` are names at the top of a call, `chat_parts` kinds of part in a message's content. A name or a kind that
an entry allows is passed on whole: the gateway does not look into it. Three things stay as they are whatever an
entry names. What stands in a part under `image_url`, `video_url`, `audio_url` or `file` must be data in the call
itself, never an address or an id. The switches the rule knows by name keep their own rule: `web_search_options` and
OpenRouter's `plugins` are refused, xAI's `search_parameters` passes only with the search off, and models named for the
provider to go on with (`models`) must be served ones. And in Google's own settings of a chat call to Vertex AI
(`extra_body.google`; an entry names `extra_body`), content kept at the provider and thresholds that make the filter
stricter are refused as in a Gemini call. The entries of `dfbench/providers.json` name nothing: a call with the fields
of the interface's own definition passes as it did. A program that adds a provider's own fields to its calls (the
minimal agent with `MINI_EXTRA_BODY`: `{"provider": {...}}` for OpenRouter) needs them named in that provider's entry;
an entry of the same name in a file of your own stands in place of the one in `dfbench/providers.json`.

## How a session reaches its model

A session holds no credential and has no network. It can open one local port. Behind that port, outside the sandbox,
stands a gateway of that one session. There are three gateways (`dfbench/sandbox/`):

| gateway | stands before | used by |
|---|---|---|
| `gateway_vertex.py` | Vertex AI | Claude Code and Gemini CLI in their own Vertex AI modes (the published results) |
| `gateway_chatgpt.py` | the backend of a ChatGPT login | Codex CLI (the published results) |
| `gateway_api.py` | a provider with a key, or Vertex AI | every program that talks the Anthropic, OpenAI or Gemini interface |

A session has a shell and knows its gateway's address: it can send the gateway any bytes, not only what its agent
program sends. So every rule below holds for every way of writing a request that the provider's parser would take, and
what a gateway cannot read as the provider would, it refuses. Each of the three gateways

- adds the credentials (the key, or a token from the application-default credentials or the login) and forwards the
  call to the provider; the key is read from the environment of whoever started the run and is never written anywhere.
  What the session sent as a credential, an account or a project is dropped;
- **serves the model under test only.** A call for any other model is refused, so a session cannot use a stronger model
  than the one it is scored as; so is a call whose body names another model besides, for the provider to go on with or
  to route the call to. Two stated exceptions, both recorded in the log and in the results: models an agent program
  itself must call (`gateway.also_models` in its description; `gateway_api.py` only), and a fallback model named by the
  run (`--fallback-model`; `docs/rules.md` says when it is served);
- **refuses every tool the provider would run for the model, and everything the provider would fetch for it**: web
  search, URL reading, code execution, remote MCP servers, image generation, and a picture, file or document given as
  anything but data in the call itself (in a part, as an item of its own at the top of the Responses interface's
  `input`, or in what such an item hands back of a tool the provider ran: the pictures of a `code_interpreter_call`,
  the files of a `file_search_call`). Functions the agent program runs itself, in the sandbox, are all a model gets;
- **refuses what the provider has kept and a call only names**, in every interface: a file or a picture by its id
  (`file_id`, a `source` of the kind `file`; a picture the provider made, by the id of the call that made it:
  `image_generation_call`), an earlier answer (`previous_response_id`), a conversation, an item by reference, a prompt
  kept there (`prompt`), content kept there (`cachedContent`, also among Google's settings of a chat call to Vertex
  AI), a container (in the Responses interface also the `container_id` of a `code_interpreter_call` item), and a call
  that is to go on at the provider when the session's connection has ended (`background`). What is kept there the
  gateway never saw, and it belongs to the account that pays, which other work may share. A session cannot put files
  there (the paths for that are not served). Of an answer of its own that the provider stores, a later call can name
  the items one by one, each in its own form, which may carry the item's id (a reasoning item by its id is how
  programs that keep `store` on send it back): that passes; the answer as a whole and an item by a bare reference do
  not. No agent program was seen to name such a thing: the recorded calls of real sessions of Claude Code, Gemini CLI,
  Codex and opencode pass the rule, and so does every item in the Codex CLI's own records of the published Codex
  sessions;
- **refuses a threshold that makes the provider's filter stricter than it is by itself** (`safetySettings` of a Gemini
  call that name a threshold other than `OFF` and `BLOCK_NONE`, or another way of measuring, in every Gemini route and
  in the request whose tokens are counted; a screening template of the project, `modelArmorConfig`). Settings that
  switch the filter off, as far as a caller can, pass. With thresholds of its own a call could have the
  provider refuse a prompt that it lets through otherwise, and the log would read `blocked SAFETY` like a refusal of
  the provider's own, which the rule for sessions that are run again goes by;
- holds one rule for all of this (`provider_side()` in `gateway_api.py`): all three gateways ask it. It refuses with
  the rest what it could not look into: a name twice in one object, a text that is not UTF-8, anything but a list of
  objects where the interface has a list (for the Gemini interface one object is read as a list of one, as Google's
  parser reads it), and a name the rule reads in another spelling (`Tools`, `file-data`). For the OpenAI chat
  interface it refuses besides every name at the top of a call and every kind of part that the interface's own
  definition does not have, unless the provider's entry names it ("Add a provider", above);
- refuses every other path of the provider (accounts, files, batches), and passes on nothing of a request that would
  have the provider read it as something else than the call the gateway checked: the gateway itself says that the body
  is JSON, a header that changes the method or names a paid tier is dropped, and no word of a request that holds a line
  break reaches the provider or the log. (A tier that a call names in its body, `service_tier` of the OpenAI and
  Anthropic interfaces, is passed on with the body: a gateway cannot tell an agent program's choice from a session's.)
  Where Google's front end reads the address of a call (Vertex AI, the Gemini interface) the address may say `?alt=sse`
  and nothing else, because that front end takes headers from an address too;
- sends calls to Vertex AI in the project and at the location of the run's own settings, whatever a call names:
  `GOOGLE_CLOUD_PROJECT` and `GOOGLE_CLOUD_LOCATION` (default `global`); a Claude call of Claude Code's own Vertex AI
  mode goes where the settings that program is given say (`ANTHROPIC_VERTEX_PROJECT_ID`, and `CLOUD_ML_REGION` where
  `GOOGLE_CLOUD_LOCATION` names no other place);
- reads a request within limits that are the same for the three: a body of at most 64 MB however it is sent (with a
  length in digits, in chunks, or compressed, where the expanded size counts) and of at most a million values, 256 MB
  of bodies held at a time (a body there is no room for waits), 64 requests at a time. A request beyond a limit is
  refused, and nothing of it is kept in memory. One that finds no place among the 64 is read and dropped before it is
  told so (503), so that a program in the middle of a large call gets the refusal and not a broken connection; a
  session that takes the places itself, with connections of its own, gains nothing by it (`docs/rules.md`);
- sends a request again while no answer has begun (endpoints under load drop long requests; an agent program gives a
  whole session up after a few such failures). The wait counts against the session's own time, and the program is told
  nothing meanwhile: the request is sent again after five seconds, then with gaps that grow to a minute, and no more
  once 25 minutes have passed since the call came. Then the program gets the gateway's own answer (502, `the model
  endpoint does not answer`), or the provider's last busy answer, and what it does with it is its own policy. An
  endpoint that takes a request and then says nothing is waited for longer: 30 minutes for the beginning of its answer
  by `gateway_api.py`, 10 minutes a try by `gateway_chatgpt.py`, and for as long as the session lasts by
  `gateway_vertex.py` (the last two as in the published runs). A session that ends before that leaves a call without a
  status in the log;
- keeps from the session what an answer tells about the account that pays, where it is known to stand: the provider's
  cookies; the headers that name the organisation or the project (`gateway_api.py`); an answer that repeats the
  gateway's key, which is not passed on at all (`gateway_api.py`; of an error that the endpoint broke off in the
  middle of the key, what came of the key is crossed out); the project and the quota project in an error of Vertex AI,
  which are crossed out (a session can cause such an error at will, by asking for its own model in a version that is
  not there); and, with a ChatGPT login, everything in the head of an answer but what a client needs to read it (that
  backend sends the subscription's used share, its plan and its credit with every answer). What still passes: a
  provider's rate-limit counters (the `x-ratelimit-...` and `anthropic-ratelimit-...` headers, which move with the
  calls of every session on the same account), and the words of a provider's error, which can name the organisation of
  a key. A session's program may write either into the session's own records;
- logs every call with its status, size and time (`sessions/tNNN.trace/network.log`, where the session cannot reach
  it). Bodies are not logged, and a line holds the address of a call without the session's secret: the log holds
  nothing that opens a gateway. (The secret stands in the gateway's `port` file beside the log, which is written for
  the examiner's account alone.) The first line names the gateway, the models it serves and the form of the log. A
  line says `blocked REASON` when the provider's filter refused the prompt and `finish REASON` when an answer ended in
  another way than the ordinary one; both are read from the structure of the answer (the named place of each response
  or stream event), never looked for among its bytes, where a model's own words stand too. A call that the endpoint
  failed has no ` -> `: its line says `!! ... after N tries` when no answer came in all the tries the gateway made,
  and `!! ... after N bytes of the answer` when an answer broke off on the endpoint's side. A call whose stream the
  session itself closed is an answered call, with `(the session closed the stream)` at the end of its line. The rule
  for sessions that are run again reads these marks and these lines (`docs/rules.md`). Requests that were refused get
  at most 600 lines a minute; what is beyond is counted in one line.

Where the three differ:

- **"Which models are there"**, which some programs ask before they begin. `gateway_api.py` answers it itself, with
  the served models and no other. `gateway_vertex.py` refuses it, like every request that is no model call.
  `gateway_chatgpt.py` passes it on to the backend, because the Codex CLI reads that catalog when it starts; the
  backend's answer names all its models, and a call for any but the session's is refused all the same.
- **A compressed request.** `gateway_api.py` reads gzip and passes the call on plain; any other compression is
  refused. `gateway_vertex.py` and `gateway_chatgpt.py` refuse every compressed body.
- **The address of a call.** `gateway_api.py` passes the query on for a provider with a key (without a key a program
  put there), but for the Gemini interface and for Vertex AI only `?alt=sse`. `gateway_vertex.py` takes `?alt=sse` on a
  Gemini call and nothing on a Claude call. `gateway_chatgpt.py` takes `?client_version=...` with the question for the
  model catalog, and nothing on a model call.
- **What is changed in a call.** With a key `gateway_api.py` passes a body on as it is; for Vertex AI it puts the call
  into Vertex AI's paths and bodies. `gateway_vertex.py` moves a picture that stands beside a tool's answer into the
  answer, where Vertex AI takes it (Gemini CLI sends it beside), and changes nothing else. `gateway_chatgpt.py` changes
  nothing.
- **A busy provider** (429, 5xx) is waited out by the gateway, except for calls of the Anthropic interface
  (`gateway_api.py`) and Claude calls (`gateway_vertex.py`): Claude Code waits by itself. `gateway_chatgpt.py` also
  keeps a request back while the account's usage limit is reached.
- **Counting tokens.** `gateway_api.py` forwards it for every interface that has it. `gateway_vertex.py` forwards a
  Gemini call that counts tokens and refuses Claude Code's (a path it does not serve). The Codex CLI has none.
- **The head of an answer.** `gateway_vertex.py` passes it on as it came. `gateway_api.py` leaves out the provider's
  cookies and the headers that name the organisation or the project. `gateway_chatgpt.py` passes on a fixed list and
  nothing else: the kind and the length of the content, the model that answered, the state of the turn, whether the
  answer was held back for a safety check, the version of the model list, the ids by which a request is found again.
- **An answer whose connection fails.** A provider that answers before it has read the whole request (a request too
  large for it, a limit that is reached) closes with the request unread, and the system resets the connection.
  `gateway_api.py` takes an answer that had come to its own end (its length, or the last of its chunks) for the
  answer, whatever its connection did: where it is passed on as it comes, where it is read before it is passed on (a
  busy answer; every answer of an endpoint with `whole_answers`), and where it came while the request was still being
  sent (the answer is read from the moment the request is written; seen over a plain connection, as to a model one
  hosts oneself: a TLS connection takes the whole request at once, and there the answer was read already).
  `gateway_vertex.py` and `gateway_chatgpt.py` read an answer to the close of the connection, as in the published runs:
  the session gets such an answer, and the call is on record as one the endpoint broke off (`!! ... after N bytes of
  the answer`); where `gateway_vertex.py` reads answers whole, the call is asked for again, and when the 25 minutes
  are over the session gets the answer.

What no gateway can see: a model that searches by itself whatever the request says (such a model is not one to name
to a run), and who made a call. A call a session sends by hand is served like a call of its agent program, if it is
one the program could have sent; so what the provider does to such a call (a filter's refusal, a safeguard's stop) is
in the log like any other.

`gateway_vertex.py` and `gateway_chatgpt.py` are the gateways the published results were made with. Both were hardened
afterwards, in the ways listed above that go beyond serving one model and refusing the tools the agent programs could
ask for; the agent programs' own requests pass as they did. `VERSIONS.md` says what was added and what that means for
the published runs, and `tests/parity/test_code_parity.py` lists every changed place of the two files with its reason.

Under container isolation (`--isolation container`, `docs/isolation.md`) the gateway is the same program with the same
rules, and it stays where it is: beside the benchmark's main process, in no session's container. A session's container
has no network but its own loopback, so the one port is carried into it through a unix socket by two relays
(`dfbench/sandbox/relay.py`). Outside, a relay listens on a socket file in the session's trace
(`sessions/tNNN.trace/net/gateway.sock`, there while the session lasts) and connects to the gateway's port. The
directory of that file is mounted into the session's container as `/run/dfb`, read-only, and the first process of the
container (`dfbench/sandbox/init.py`) starts the second relay there, which listens on `127.0.0.1` at the gateway's own
port number and connects to the socket. So the agent program is given the same address as under `sandbox`, the sandbox
inside the container allows it that one port and no unix socket, and every call still passes the gateway and meets the
same refusals. The relays pass bytes: they add, read and log nothing.

An agent program that cannot be pointed at an address of ours can be given its key and a proxy that lets it reach its
provider's hosts and nothing else (`proxy` in `agents/README.md`). That is weaker: the session holds the key, and the
proxy cannot see which model is called or whether a provider-run tool is asked for. Results made that way must say so.
The proxy's log takes 600 lines a minute, each of 340 bytes at most, and counts the rest in one line.

## Effort

`--effort` is passed to the agent program in the program's own words (`low` ... `max` for Claude Code and Codex, the
thinking level `LOW` ... `XHIGH` for Gemini CLI); the default is the one the agent's description names (`max` for Claude
Code and Codex; `HIGH` for Gemini CLI, the highest level every Gemini model has). The published results use the highest
level each model has: `XHIGH` for Gemini 4 Neon and Hydrogen, given with `--effort XHIGH`. The effort is part of what a result is a result of, and is stored with
every run.

## What a model costs

Agent programs that report a cost are taken at their word (`result.json`, `cost_usd`). For programs whose closing
record gives no cost and names all four of the token counts `input`, `cached`, `input_tokens` and `total_tokens`
(Gemini CLI, `mini`, `antigravity`, and `opencode` where it reports no cost itself), the cost is worked out from list
prices (`dfbench/prices.json`, each with the day it was read), at the price of a short request whatever its length.
Codex sessions get no cost, on a subscription or with a key: their token counts are recorded and not priced.

A model that `dfbench/prices.json` does not hold has no cost recorded: `cost_usd` and `cost_from` of its sessions are
null and the tables show no cost for it. Its tokens are recorded all the same (`tokens` in `result.json`), so the cost
can be worked out later. The file holds the prices that were read for the models of the published results, and no
price in it is an estimate. To add a model, put a line under `prices` there, with the model named as a run names it
(what follows the provider in `-m`): `"MODEL": [input, output, cached input]`, its list prices in US dollars per
million tokens; and say under `read` on which day and from which page they were read. Sessions made from then on have a
cost (`cost_from`: `token counts and list prices`). The rule reads the token counts under the names `input` (input
that was not read from a cache), `cached` (input read from it), `input_tokens` (both) and `total_tokens`, and takes
what the total holds beyond `input_tokens` for the answer and the reasoning: `input` at the input price, `cached` at
the price of cached input, the rest at the output price. Gemini CLI and `mini` report the four so, and the parsers of
`opencode` and `antigravity` give them so. A closing record of one's own harness must name all four: a record that
lacks one of them has no cost, and its counts stand in the result as they are. So a record with the chat interface's
own names (`prompt_tokens`, `completion_tokens`, `total_tokens`) is not priced (`agents/README.md`, "What the program
prints"; `VERSIONS.md` says what the published runs priced). The Codex CLI's record has no total: a Codex session has
no cost, whatever the file holds for its model (the entries of the GPT models are for the reader).
Where a provider asks more for long requests, `prices` holds the price of the shorter ones; the price of the longer
ones is noted under `long` and is not applied.
