# Agents

An agent is a program that runs a model in a loop with tools: Claude Code, Codex CLI, Gemini CLI, or one of your own.
The benchmark starts one such program per target, inside its sandbox, gives it the task text, and scores the `model.pdb`
it leaves. Each agent is described by one file, `agents/<name>/agent.json`. **Adding an agent is adding a directory;
no code of the benchmark names an agent.**

```
./dfb agents                    # the agents there are, whether each is installed, which providers it can use
./dfb agents claude-code        # one description, checked
./dfb run -a claude-code -m vertex/claude-fable-5-2
./dfb run -a path/to/my/agent.json -m openrouter/some/model     # a description of your own, anywhere
```

| agent | what | state |
|---|---|---|
| `claude-code` | Claude Code | every Claude result published with the benchmark (2.1.330, Vertex AI); the Anthropic API endpoint is checked through the gateway |
| `gemini-cli` | Gemini CLI | every Gemini result published with the benchmark (0.71.1, Vertex AI); the Gemini API endpoint is checked through the gateway |
| `agents/gemini-cli-one-model.json` | Gemini CLI with one model: an optional description beside the published one, given by its path or as `gemini-cli-one-model` | works, no published result: the published results were made with `gemini-cli`. It is that description with one difference. Gemini CLI makes model calls on its own account beside the agent's (its check for loops above all), and its own table names small models for them, which a session's gateway refuses; here every one of them names the model under test, at the run's thinking level. So the program's loop check works, and it can end a session: results made with this description are results of another entry. Checked against a stand-in for the model (`tests/test_gemini_one_model.py`) and with one real session of twenty minutes (Gemini 4 Neon: every call was answered by the model under test, none was refused, and the session was too short to come to a loop check) |
| `codex` | Codex CLI | every GPT result published with the benchmark (0.172.0, a ChatGPT login); the OpenAI API endpoint is written, not tested |
| `mini` | the benchmark's own minimal agent: one shell tool, any model behind an OpenAI- or Anthropic-compatible endpoint | works: tested with a Claude and a Gemini model on Vertex AI through the gateway, no published result (`agents/mini/README.md`) |
| `opencode` | opencode | not usable yet: the program aborts in the sandbox, where it may not read its own memory map. Its description asks for a container of its own with that container's `/proc` readable (`isolation` and `container`, below), and brings its program into the images (`docker/build.sh --agents opencode`); no session with a model has been made with it that way yet (`agents/opencode/README.md`) |
| `grok` | Grok Build CLI | not tested: written from its documentation, never run |
| `antigravity` | Antigravity CLI | works under container isolation only, no published result: four sessions of Gemini 4 Neon on Vertex AI through the gateway (1.5.18, the program of the session image), each on one target; two of 15 minutes and one of 45 ended by themselves and left a model that was scored, one of 3 minutes ran into its time limit. It runs every command in a pseudo-terminal and listens on local ports of its own when a session starts; a session has both under container isolation only: the description says so and asks for those two exceptions (`isolation` and `container`, below; `agents/antigravity/README.md`, "The port it listens on" and "What sessions with a model showed") |
| `baseline-extended` | no model: writes the chain as a straight strand | a floor for the scores; tests the pipeline in seconds |

A result is a result of an agent AND a model: the same model in another agent is another entry.

`./dfb doctor -a NAME` says whether an agent's program is on the machine and whether it starts inside a session: the
program is asked for its version (`PROGRAM --version`, which must end with exit code 0) once outside the sandbox and
once inside the sandbox a session of that agent gets. A run of an agent whose program does not start there is refused
before its first session, with what the program said. With `--isolation container` the question goes to the program of
the session image, in a container as a session of that agent gets it. The question shows that a program is there and
starts, not that it can hold a session: a program that needs more of the sandbox to begin a session than to say its
version answers it and still ends every session at once (the Antigravity CLI did, before a session could be given a
port to listen on).

`./dfb agents NAME` checks the form of a description: its fields, its fill-ins, where its program is. `problems: none`
does not say that a run will take it. Two descriptions pass the check and are refused later, each with the reason: one
without `endpoints`, which is read as a program that calls no model, by a run that names a provider (`cannot talk to
the provider`, before anything starts); and one with a variable that carries a key, by a run under container
isolation, when its first session starts ("No variable carries a credential", below). The list of `./dfb agents` says
of each program whether it is on the machine itself: a description that runs under container isolation only, whose
program is the session image's (`antigravity`, `opencode`), stands there as `NOT INSTALLED` on a machine whose sessions
can have it, and `./dfb doctor --isolation container -a NAME` is what says whether they can.

## Add your agent

1. Make `agents/myagent/agent.json` (or keep it anywhere and give its path to `--agent`):

   ```json
   {
    "about": "My agent, run headless. One agent, no web tool, no memory across sessions.",
    "program": "myagent",
    "argv": ["{PROGRAM}", "--model", "{MODEL}", "--prompt", "{PROMPT}", "--json"],
    "env": {"MYAGENT_HOME": "{PRIVATE}/cfg"},
    "endpoints": {
     "openai-chat": {"gateway_env": {"OPENAI_BASE_URL": "http://127.0.0.1:{PORT}/{SECRET}/v1",
                                     "OPENAI_API_KEY": "none-the-gateway-holds-the-credentials"}}
    },
    "stream": "generic-json",
    "images": "unknown"
   }
   ```

2. Check it and try it on one small target without databases (ten minutes, a few dollars at most):

   ```
   ./dfb agents myagent            # the description, checked
   ./dfb doctor -a myagent         # is the program here, and does it start inside a session (`myagent --version`, in the sandbox)
   ./dfb run -a myagent -m openrouter/some/model --setting closed-book --targets T1231 --minutes 10 --rerun none
   ./dfb show <the run's name>
   ```

   With the image (`./dfb --docker ...`) these commands run in a container that holds the image's own `agents/` and
   the image's programs: a directory made in this checkout is not there, and `./dfb --docker agents myagent` answers
   that there is no such agent. Give the description by path (`-a agents/myagent/agent.json`: its directory is mounted),
   or name the directory that holds it: `DFB_AGENTS_PATH=$PWD/agents ./dfb --docker agents myagent`. (In such a
   directory a description is `NAME/agent.json` or a file `NAME.json`, and every `.json` file at its top is taken for
   one: `./dfb agents` marks a description that cannot be used `NOT USABLE` and a file that cannot be read as one
   `NOT READABLE`, lists the others all the same, and ends with 1 where a file could not be read.) The program must be
   in the container too: a file beside the description
   (`"program": "{AGENT_DIR}/myagent"`), or a directory named in `DFB_AGENT_PROGRAMS` (looked through like PATH, before
   the image's own places, and mounted under its own path). A program of more than one directory needs each of them
   named there: what a description names in `program_dirs` is not mounted with it.
   Both settings work without the image too. Or build the program into the images: `docker/build.sh` takes
   `agents/myagent/` of this checkout with it, and `docker/build.sh --agents myagent` also runs the install step beside
   the description, `agents/myagent/install.sh`. That step puts the program below `/opt/dfb/agents/extra/myagent/` and
   names it in a line `PROGRAM=/opt/dfb/agents/extra/myagent/...`; the record of what the images hold,
   `docker/machine.docker.json`, names the same place as `HARNESS_MYAGENT` (`docker/README.md`, "How an agent program
   gets into the image"; `agents/opencode/install.sh` is an example).

3. Check the four things under "What must hold for every agent" below, then run it in full.

The program runs inside the sandbox: it can read and write its working directory and a private directory of its own
(`{PRIVATE}`), read the data of the setting, and connect to ONE local port, behind which the model is. It has no
terminal devices, no unix socket but pairs of its own making, no port to listen on, no other network and no credential
(the `proxy` kind of endpoint apart, below, which gives a program its key and the hosts of its provider). Three things
more a session can be given, and only under container isolation, where each session has a container of its own:
pseudo-terminals, a readable `/proc`, and a TCP port to listen on (`isolation` and `container` below). A program that
needs more than that cannot be an entry.

What the program finds when it starts: its current directory is the session's working directory (`{WORKDIR}`); `HOME`
is `{PRIVATE}/home` and `TMPDIR` is `{PRIVATE}/tmp`; `PATH` begins with the session's Python and holds `time_left`
and, where the setting has them, the search programs, then the directory of the program itself and the system's
(`/usr/local/bin`, `/usr/bin`, `/bin`); `USER` and `LOGNAME` are `agent`, `TERM` is `dumb`, `LANG` is `C.UTF-8`;
`SESSION_ENDS_AT` (a Unix time) and `SESSION_MINUTES` say when the session ends; the numeric libraries are told to
use the hardware threads of the session's core (`OMP_NUM_THREADS` and the like). The variables of the description are
laid over these. Where the sandbox stops a command of the session,
the command gets the system's own words: `Permission denied` for a path outside its directories and for another port,
`Operation not permitted` for a socket that is no TCP socket, so no name is ever looked up.

Under container isolation (`./dfb run --isolation container`; `docs/isolation.md`) a session has the same and no more,
in a container of its own. Three things follow for a description:

- **The program is the session image's**, not the machine's: the one that the image's record of its places names for
  the agent (`docker/machine.docker.json`, `HARNESS_<NAME>`), as for the three programs of the published results, or a
  program of the image's system. A program beside its description (`{AGENT_DIR}/file`) reaches the container with that
  directory, which is mounted read-only. A program that is on the machine only cannot run there, and a run of it is
  refused with the reason. It gets into both images by an install step beside its description and
  `docker/build.sh --agents NAME` (step 2 above), and the record then names its place.
- **The paths are the container's**, the same in every session: `{WORKDIR}` is `/work`, `{PRIVATE}` is `/session`. A
  settings file (`files`) can be written under these two and nowhere else.
- **No variable carries a credential.** A variable whose name ends in `_KEY`, `_TOKEN`, `_SECRET`, `_PASSWORD` or
  `_CREDENTIALS` is refused, unless its value is `none-the-gateway-holds-the-credentials`, the key that is none of the
  example above. So an agent with a `proxy` endpoint, which holds its provider's key itself, runs under `sandbox`
  isolation only.

## The description

| field | meaning |
|---|---|
| `about` | one paragraph: what the program is, how it is set up, with which version and model it was tested |
| `program` | the executable: a name on PATH, a path, or `{AGENT_DIR}/file` for a file beside the description. The setting `HARNESS_<NAME>` (name in capitals, `-` as `_`; environment or machine file) says where it is on a machine. A bare name without such a setting is looked for in the directories of `DFB_AGENT_PROGRAMS`, then at the place that another agent's setting `HARNESS_*` gives a program of that file name, where all such settings name one place (`gemini-cli-one-model` so runs the `gemini` that `HARNESS_GEMINI_CLI` names), then in the image's own places, and last on PATH. A relative path as `program` leads nowhere from the directory a session starts in, and a description with one is refused (write `{AGENT_DIR}/...`, a full path, or a bare name); a relative `HARNESS_<NAME>`, and a relative directory in `DFB_AGENT_PROGRAMS`, are read from the directory in which the command is given |
| `argv` | the command line. Filled in: `{PROGRAM}`, `{PROMPT}` (the task text), `{MODEL}`, `{EFFORT}`, `{TURNS}`, `{MINUTES}`, `{PRIVATE}` (a directory of the session for the program's own files), `{WORKDIR}`, `{AGENT_DIR}`, `{LINKED_DIRS}` (where the links in the working directory lead: data, viewer, evaluators; comma-separated), `{API}` (the kind of endpoint in use) and, with a gateway, `{PORT}` and `{SECRET}` (its address). An option whose value comes out empty is left out |
| `stdin` | optional: a text given to the program on its standard input, with `{PROMPT}`, `{MODEL}`, `{EFFORT}`, `{MINUTES}` filled in (`"stdin": "{PROMPT}"` for a program that reads its task there). A task text on the command line can be seen, and matched, by the commands of the agent itself: an agent that cleans up with `pkill -f WORD` ends its own program when WORD occurs in the text. A program that can read the text from its input is safe from that |
| `env` | environment variables of the program (same fill-ins) |
| `files` | files written before the session starts, for a program that takes settings from a file: path (with the fill-ins) -> text or JSON; in the content `{MODEL}`, `{EFFORT}`, `{TURNS}`, `{MINUTES}`, `{PRIVATE}`, `{WORKDIR}`, `{API}`, `{PORT}` and `{SECRET}` are filled in (a program whose turn limit is a setting takes it here) |
| `endpoints` | how the program is pointed at its model, one entry per KIND of endpoint it can talk to (next section) |
| `providers` | optional: the order in which providers are tried when a run names none |
| `effort`, `efforts` | optional: the effort a run has when none is given, and the values the program knows (a run with another value is refused). A description without `effort` runs at the benchmark's own default, `max`: a program with `{EFFORT}` in its command line is given that word, and the run records it |
| `pass_env` | variables copied from the environment of whoever starts the run. Never a key, except for a `proxy` endpoint |
| `program_dirs` | directories the program must read, if it is not under `/usr`. The installation of a Node program (`.../lib/node_modules/...`) is found without it |
| `isolation` | optional: `"container"` for a program that runs under container isolation only (`dfb run --isolation container`; `docs/isolation.md`), because it needs an exception of the next field. A run of it under `sandbox` isolation is refused, with the reason. A description without the field runs under either |
| `container` | optional: what a session of this program is given under container isolation that the sandbox alone refuses (`docs/isolation.md`, "The exceptions"). `{"devices": ["pty"]}`: the container's own pseudo-terminals (`/dev/ptmx`, `/dev/pts`), for a program that runs every command in one. `{"proc": true}`: reading the container's own `/proc`, for a runtime that reads `/proc/self/maps` when it starts; it shows the processes of the session and of no other, and besides the kernel's figures about the machine (processors, memory, load) and the container's table of mounts, which names where the session's directories lie on the machine, the name of its run with them. `{"listen": true}`: a TCP port to listen on, for a program that opens a local port of its own when a session starts. The program binds the port without naming a number (port 0; a bind to a number stays refused), and the kernel gives one of its range of local ports. Within that range a program can get the number it wants all the same (by the socket option `IP_LOCAL_PORT_RANGE`, for one); a number outside the range cannot be had. Without the option it can bind again until a number comes, which works for the numbers that a bind to the port 0 gives at all, the number of a gateway's port among them (`tests/test_llsandbox_options.py` holds both ways as a known limit). Nothing outside the session reaches the port: the container has no network. The session itself still connects to the number of its gateway's port and to no other, so it reaches what it listens on only where it listens on that number on another address of its loopback, and there it talks to itself; the gateway's own address stays taken. Under `sandbox` isolation none of the three is ever given: there they would be the terminals of the whole account, the processes of the whole machine, and a port on the machine's own addresses. Name one only if the program cannot work without it, and say so in `about`. What the sessions were given is recorded with the run and with every session (`container` in `run.json` and in `result.json`) |
| `stream` | what the program prints: `claude`, `gemini`, `codex` (the three programs' own JSON records), `generic-json` (one JSON record per line, read as well as its fields allow), `text`, or `FILE.py:FUNCTION` for a parser of your own beside the description (`FUNCTION(line) -> [event]`). "What the program prints", below, says what is read of each and what an event is, with an example of every record (`dfbench/streams.py` has the list of events in full); the file of such a parser is loaded anew for every session, so what it keeps between two lines is one session's |
| `images` | whether the program lets the model see image files: `yes`, `no`, `unknown` (below) |
| `version`, `install` | the version the description was tested with, and the public package it is installed from. The image installs the versions that `docker/Dockerfile` names as build arguments; a test holds the two equal for the agents of the published results. An agent of your own that should be in the images brings its own install step, `agents/<name>/install.sh` ("Add your agent", step 2) |

### Endpoints

A session holds no credential, with one exception: the `proxy` kind in the table below, where the program is given its
key and its calls go through a proxy that looks into none of them. Otherwise a session is given a local address as its
model endpoint; a gateway there, outside the sandbox, adds the credentials and forwards the call (`docs/models.md`). An
agent says which kinds of endpoint it can talk to and, for each, what tells the program where the endpoint is:

| kind | the program talks | used with the providers |
|---|---|---|
| `anthropic` | the Anthropic Messages interface (`POST /v1/messages`) | `anthropic`, `vertex`, any provider with that interface |
| `openai-responses` | the OpenAI Responses interface (`POST /v1/responses`) | `openai`, ... |
| `openai-chat` | OpenAI chat completions (`POST /v1/chat/completions`) | `openai`, `openrouter`, `xai`, `vertex`, self-hosted models, ... |
| `gemini` | the Gemini interface (`POST /v1beta/models/M:generateContent`) | `google`, `vertex` |
| `vertex` | the program's own Vertex AI mode (Claude Code, Gemini CLI) | `vertex` |
| `chatgpt` | Codex CLI on a ChatGPT login | `chatgpt` |
| `proxy` | the program can only be given a key itself: `{"allow": ["api.example.com"]}` lets the session reach these hosts and nothing else, with the keys named in `pass_env`. Weaker than a gateway: the session holds the key, and nothing stops it calling another model of that provider. Say so in `about`. Under `sandbox` isolation only: no key enters a session's container | - |
| `none` | no model at all | - |

Each entry may hold `gateway_env` (variables with `{PORT}` and `{SECRET}`: where the endpoint is, and a placeholder
key), `env`, `files`, `argv`, `stdin` and `pass_env` that apply only with that kind (a JSON file of an entry is laid
over the description's file of the same path, key by key, so an entry names only what it adds; a text file replaces it), and `gateway` options: `whole_answers`
(an answer is read to its end before any of it reaches the program: for a program that gives a session up on an answer
that breaks off) and `also_models` (models the program itself must call besides the one under test; they are served and
marked in the log; name them only if the program cannot work without).

A run uses the first kind its provider offers that the agent has (`./dfb run ... --dry-run` prints which). Where a
provider and an agent have several kinds in common and the model is behind another than the first, the run names the
kind with its provider: `-m vertex:openai-chat/gemini-4-neon` (`docs/models.md`).

What a program meets at its gateway: a call for another model than the session's, for a tool the provider would run,
on a path that is no model call, or with a name that the chat interface does not define is answered 403, and the
message says why. A call that fails before an answer begins is sent again by the gateway, for up to 25 minutes; then
the program gets 502, `the model endpoint does not answer`. An endpoint that takes a request and then says nothing is
waited for: 30 minutes for the beginning of its answer (the Codex gateway: 10 minutes a try), and by the gateway to
Vertex AI for as long as the session lasts. The rule for sessions that are run again takes the gateway's 502, where
the gateway's log says how calls ended, for the words of a broken connection, and that log decides it as it decides
them (`docs/rules.md`).

### What the program prints

`stream` says how the lines a program prints are read. The score does not depend on it. What a result holds beside the
score does: the turns, the tokens and the cost of a session, whether its program closed it as a success, its last
words, and what the rule for sessions that are run again reads of its end.

With `generic-json` every line is one JSON record. A session in four records, one of each kind that is read (what the
agent said, a tool call, what came back, the closing record):

```
{"type": "text", "text": "I build a first model from the sequence."}
{"type": "tool_use", "name": "shell", "input": {"command": "python3 build.py"}}
{"type": "tool_result", "content": "model.pdb written: 120 residues"}
{"type": "result", "subtype": "success", "is_error": false, "result": "model.pdb holds my model.", "num_turns": 2, "total_cost_usd": 0.02, "usage": {"input": 3400, "cached": 1200, "input_tokens": 4600, "total_tokens": 5000}}
```

The reader goes by the record's `type` (or `event`) and takes the fields from the record, or from its `item` where
that is an object:

| a record | is read as | with |
|---|---|---|
| whose type holds `tool_use`, `tool_call`, `command`, `exec` or `function_call`, or that has a `command` | a tool call | its name (`name`, `tool_name`) and what it was given (`command`, `input`, `args`, `parameters`) |
| whose type holds `result`, and that has `usage`, `stats` or `status` | the closing record | the fields listed below |
| whose type holds `tool_result` or `output` | what came back | the text |
| any other that has a text | what the agent said | the text |

The rows are tried from the top and the first that fits is taken, so the names matter: a record of the type
`tool_use_result` is read as a tool call, and a `tool_result` that carries a `status` as the closing record. The text
of a record is its `text`, `content`, `message`, `aggregated_output` or `output`, the first that is there.

Of the closing record these fields are read, each where the record has it:

- `is_error`: `true` where the program closes the session as a failure. `status` says it too (a success if it is
  `success` or `completed`, or not there), and one of the two is enough for a failure.
- `subtype`: why the program ended, where it is one of two words: `time_limit`, by itself because the session's time
  was over, or `loop_check`, by its own check for a conversation that goes in circles. The session's result then says
  `time limit` or `loop check` and not `ended`. Any other word is not read.
- `result`: the last words; where `is_error` is true, what the program says of the failure, which the rule for
  sessions that are run again reads. (A text under one of the names above goes before it as the last words.)
- `num_turns`: the turns as the program counts them. Without it the turns of a session are its tool calls.
- `total_cost_usd`: what the session cost, where the program knows it.
- `usage` (or `stats`): the token counts, an object. The last paragraph of this section says under which four names a
  cost is worked out from them.

A program that prints no closing record is recorded without one: a success where it ended with exit code 0, its turns
its tool calls, its last words the last thing the agent said, no tokens and no cost.

A program whose records say more brings a parser of its own: `"stream": "FILE.py:FUNCTION"`, a file beside the
description. `FUNCTION(line)` gives a list of events, each an object with a `kind`: `say` (`text`), `think` (`text`,
`seconds`), `tool` (`name`, `input`), `result` (`text`, `error`), `retry` (`status`, `error`, `attempt`), `other`
(`record`), and `end` for the closing record: `ok`, `turns`, `cost_usd`, `usage`, `final` (the last words), `error`
(what the program says of an end that is not ok) and `"ended": "time_limit"` where the program ended by itself because
the session's time was over, or `"ended": "loop_check"` where its own check for a conversation that goes in circles
ended it (the session's result then says `time limit` or `loop check` and not `ended`; no other value of `ended` is
read). The closing record of the example above, as such a function gives it:

```
[{"kind": "end", "ok": true, "turns": 2, "cost_usd": 0.02, "usage": {"input": 3400, "cached": 1200, "input_tokens": 4600, "total_tokens": 5000}, "final": "model.pdb holds my model."}]
```

What else is read of an event: `"delta": true` on a `say` marks a piece of a message, and the pieces are joined; an
`end` event with `"so_far": true` only keeps the counts so far and is no closing record (a parser may give one, with
`ok` false, after every call of the model, so that a session that is cut off keeps its turns and tokens). The `input`
of a tool call is a text, an object as its JSON. No event holds a `t`, the trace's own time. A line the parser fails
on stands in the timeline as `other`, with the fault, and the session goes on. The rule for sessions that are run
again reads `error`, or `final` where there is none (`docs/rules.md` gives the words by which it knows a broken
connection).

The cost of a session is the program's own where the closing record gives one (`total_cost_usd` of a `generic-json`
record, `cost_usd` of an `end` event). Else it is worked out from the token counts and the list price of the model
(`dfbench/prices.json`), and only where `usage` names all four of `input`, `cached`, `input_tokens` and
`total_tokens`: `input` (the tokens of the prompt that were not read from a cache) at the price of input, `cached` at
the price of cached input, and `total_tokens` less `input_tokens` at the price of output. A `usage` that lacks one of
the four has no cost, and stands in the result as it is.

## What must hold for every agent

An agent is a fair entry only if, inside a session:

1. **It cannot look anything up.** The sandbox gives a session no network path but the one to its model. That does not
   stop tools the PROVIDER runs for the model: web search, URL reading, code execution, "grounding". The gateways refuse
   every call that asks for one, and the program's own web tools must be switched off in its description (`argv`, `env`
   or `files`), so that the model is not even offered them. To check: look into the trace of a session
   (`sessions/tNNN.trace/raw.jsonl`) for the tools the model was offered and for refused calls
   (`sessions/tNNN.trace/network.log`, lines with `!!`).
2. **Nothing carries over between sessions.** The program's home and configuration are a fresh directory per session
   (`{PRIVATE}`); memory features are switched off where they exist. A session that is started again begins from nothing:
   the directories of the earlier attempt are put aside (`tNNN.attempt1` ...).
3. **One agent.** No sub-agents and no delegation to other models, unless a run says otherwise and reports it. What
   the benchmark does about it: a session's gateway serves the model under test and no other, so a call for another
   model is refused (`!! model not served` in `network.log`), and a description switches off the sub-agents and the
   helper agents its program has (`argv`, `env` or `files`). What it does not stop: a command of the agent can start
   the agent program itself a second time. That is a second conversation with the session's own model, through the
   session's own gateway, and the session's records do not count its calls or its tokens: the gateway's log then
   holds more answered calls than the records do. Seen with the Antigravity CLI against a stand-in for its model
   (`agents/antigravity/README.md`, "no further agent"; `tests/test_antigravity.py` holds it as a stated limit). Any
   program that a command of its session can start is open to the same; it was not tried with the others.
4. **Pictures.** The viewer writes a picture of a model and prints a text summary of it. A program whose file-reading
   tool passes an image file to the model lets the model SEE the picture; a program that does not leaves the model with
   the text summary. This changes what the agent has to judge its model by, so it is recorded: `images`. To find out for
   a program: ask it, in a directory with one PNG that shows a number named nowhere else, what the picture shows.

And the task text is never changed for an agent: every agent, model and setting gets the same text
(`prompts/README.md`), and its checksum is stored with every run.

## What is recorded, whatever the program

Every session, whatever the program, runs in the same sandbox, with the same data, cores and time limit, and leaves the
same trace (`dfbench/session.py`): every line the program printed (`raw.jsonl`), a timeline that is as good as the
program's records are understood (`events.jsonl`), and, independent of the program, every version of `model.pdb` and of
the session's own text files, every evaluator report, and the gateway's log of every model call. All of it within
bounds that no session of the published runs came near: a line of more than 33.5 million characters is cut, each of the
two files ends at the size a session's own files may have, and the versions kept of one session end at 4 GB of its
model and 200 MB of its notes and reports, the last version of every file excepted.
