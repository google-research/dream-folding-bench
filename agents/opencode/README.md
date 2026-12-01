# opencode

`opencode run`, the headless mode of opencode, the open-source terminal agent (npm package `opencode-ai`). It was
added to see whether an agent program is added to the benchmark with a description and nothing else. The answer has two
parts: the description, its settings file and its record reader were all that had to be written, and no line of the
benchmark names the program; and the program does not start in the benchmark's sandbox.

**State: NOT USABLE YET.** Under the sandbox one file stands between the program and a session, and it is not a file of
the program. With that file readable, everything below was checked end to end, under the sandbox. The description now
asks for the way the benchmark has since got for such a program: a container of its own for every session, with that
container's `/proc` readable (`"isolation": "container"`, `"container": {"proc": true}`). A run of it under the sandbox
is refused, with that reason. In such a container the program was seen without a model: it starts, and whole runs
against a stand-in for a provider went through for both interfaces ("In a container of its own", below). A session
with a model in such a container is what is left.

## What stops it

opencode is built with the Bun runtime. When it starts, the runtime's JavaScript engine needs to know where the stack of
its first thread is and asks the C library (`pthread_getattr_np`). For the first thread of a process, and for no other,
glibc answers that question by reading `/proc/self/maps`. A session of the benchmark may read nothing under `/proc`, so
the question fails, the engine's check of its own stack fails, and the runtime stops:

    Bun v1.4.4 (38afee6c8) Linux x64
    ...
    panic(main thread): abort() called
    oh no: Bun has crashed. This indicates a bug in Bun, not your code.

That is all a session prints, two milliseconds after its start. No model is called. The run records `no model
(infrastructure: the agent program never began)`, exit code -6, and under the rule for sessions that are run again it
starts the session a second time, with the same end. A trace of the system calls shows the refused call twice
(`openat(AT_FDCWD, "/proc/self/maps", O_RDONLY|O_CLOEXEC) = -1 EACCES`), and with that one file readable the same
command prints `1.19.6`.

What was tried:

- **Settings.** None of opencode can help: the runtime stops before any code of opencode runs.
- **Versions.** 1.0.224 (Bun 1.3.5), 1.14.17 (Bun 1.3.11), 1.18.0 (Bun 1.3.14) and 1.19.6 (Bun 1.4.4) all stop the same
  way. The builds for musl were not tried (they need that C library's loader, a system package).
- **Claude Code** is built with the same version of the runtime, but with another build of it (6634fc3b5), which does
  not read the file: it runs in the sandbox.
- `dfb doctor` and the check before a run did not see the fault when these trials were made: they asked the program
  for its version outside the sandbox, where it starts. They now ask once more inside the sandbox of a session
  (`agents/README.md`), so a run of a program that stops there is refused before its first session, with what the
  program printed; `--no-preflight` starts the run all the same, and its sessions then end as described above.

## What one more readable file would change

When these trials were made, `agent.json` held a note, `"_program_dirs": ["/proc/self/maps"]`. Named `program_dirs`, the
line gave the session's sandbox one more rule, for one file: the memory map of the agent program's own first process.
The sandbox itself was not changed. Measured with that rule, with a shell as the first process:

| who | reads | |
|---|---|---|
| the agent program | its own memory map | yes: that is what it needs |
| a command the agent runs | its own memory map | no |
| a command the agent runs | the memory map of the agent program | yes: the address ranges of that one process and the names of the files mapped there (the program, the C library, files of the session's own private directory) |
| anyone in the session | anything else under `/proc`: the environment, status, command line, mounts, network tables or control group of the agent program, any other process, the list of processes | no |

So nothing of the machine, of the examiner or of another session became readable; but it was one more thing than a
session of the benchmark has, and `agents/README.md` says that a program that needs more cannot be an entry. Whether a
session may have it was a decision about the benchmark, not about this description, so the line was never in force: the
end-to-end check of that time added it to a copy of the description and said so in everything it printed.

Two ways that need no new rule were not made here: a small library, loaded before the program (`LD_PRELOAD`), that
answers the C library's question from the stack limit instead of `/proc` (it needs a C compiler); and a build of the
runtime that does not ask, as Claude Code's does not.

The decision came with container isolation (`./dfb run --isolation container`; `docs/isolation.md`): a session then
runs in a container of its own, and a description may ask for that container's own `/proc` to be readable
(`"isolation": "container"` with `"container": {"proc": true}`; `agents/README.md`). This description now asks for it,
and the note is gone. Under the sandbox no session is given anything under `/proc`, and a run of this description
there is refused: "the agent opencode cannot run under `--isolation sandbox`".

## What was checked, with that file readable (opencode 1.19.6)

Three sessions with a model, as the benchmark ran them under the sandbox (the second and the third made by the test of
that time):

    ./dfb run -a COPY -m vertex-anthropic/claude-fable-5-2 --effort low -d casp16 --setting closed-book
              --evaluator geometry --targets T1231 --minutes 8 --start-gap 0 --rerun none

with `DFB_PROVIDERS=tests/e2e/providers_opencode.json` (Vertex AI behind the gateway's Anthropic interface, no key
anywhere) and COPY = the description of that time with the note in force.

| session | minutes of 8 | shell commands | calls of the model, all answered 200 | GDT_TS | TM-score | lDDT | tokens: not from the cache / from it / output |
|---|---|---|---|---|---|---|---|
| first | 0.9 | 3 | 4 | 12.2 | 0.116 | 14.3 | 24,167 / 28,057 / 4,455 |
| second | 2.6 | 2 | 3 | 15.5 | 0.155 | 15.8 | 14,752 / 23,226 / 4,675 |
| third | 0.8 | 1 | 2 | 17.4 | 0.177 | 16.5 | 23,604 / 0 / 4,025 |

Each session ended by itself, with exit code 0, a `model.pdb` with all heavy atoms, and a report of the evaluator for
every version of it. (The models are chains with guessed secondary structure: what the lowest effort makes of a minute
or two. The check is of the program, not of the score.) In every session:

- no call for another model, no tool of the provider, nothing refused by the gateway;
- every request offers the model the same seven tools, all run by opencode itself: `bash`, `edit`, `glob`, `grep`,
  `read`, `todowrite`, `write`. No web tool, no sub-agent tool;
- the first user message is the task text of the run, byte for byte;
- the request names `thinking: {type: adaptive}` with a summary of the reasoning and `output_config: {effort: low}`,
  the run's effort, and 32,000 output tokens;
- the trace holds what the agent said, a summary of its reasoning before each step, every command with what came back,
  and a closing record after each call of the model; no cost (below).

Without a model, against a stand-in for a provider behind the benchmark's own gateway (a scripted session: look
around, write a model, call the evaluator, have the viewer draw it, read the picture, find the model with each search
tool, keep a list and notes): the whole way from `dfb run` to the scored model, for both interfaces; each of the seven
tools works in the sandbox; the picture reaches the model, inside the tool's answer with the Anthropic interface and as
a `data:` address in a user message with the chat interface.

`tests/e2e/test_opencode_e2e.py` made these checks under the sandbox. It is now written for container isolation: the same
checks in a session's container, which need Docker and a session image that holds the program ("What a user must
install"), and are skipped without. `tests/test_agent_descriptions.py` holds the description to its settings without
starting anything.

## In a container of its own (opencode 1.19.6, without a model)

With a session image that was built with the program, under `--isolation container`:

- **It starts.** The image's check and the doctor ask the program for its version in a session's container, inside the
  sandbox, with the container's `/proc` readable and nothing else beyond the rules: `1.19.6`
  (`docker/check_image.sh`; `./dfb doctor --isolation container -a opencode`, also where the examiner itself runs in
  a container, `./dfb --docker doctor ...`).
- **A whole run of one target for each interface**, against the stand-in behind the benchmark's own gateway (the
  scripted session above):

      ./dfb run -a opencode -m standin/MODEL --effort low --isolation container -d DATASET --setting closed-book
                --evaluator geometry --minutes 3 --start-gap 0 --rerun none

  Each of the seven tools worked in the session's container, `grep` and `glob` with the ripgrep of the image; the
  picture reached the model, in the form of each interface; the model was written, kept as a version, evaluated and
  scored. The run's record and the session's say how the session was isolated and what it was given beyond the rules
  (`"isolation": "container"`, `"container": {..., "exceptions": ["proc"]}`), and the version in the run's record is
  the one the image's program says.

What `/proc` shows a session there, `docs/isolation.md` says: the processes of the session's container and no other,
and besides them the kernel's figures about the whole machine and the container's table of mounts, which names where
the session's directories lie on the machine. That is more than the one file of the trials above, and it is the cost
of running this program.

## What a user must install

A session in a container of its own runs the program of the session image, not one of the machine.
`docker/build.sh --agents opencode` builds both images with it: the install step beside this description, `install.sh`,
puts two programs side by side below `/opt/dfb/agents/extra/opencode/bin`, each pinned by a checksum, and the
description gives a session that directory to read and run (`program_dirs`):

1. **opencode**, version 1.19.6: one program, the file of the npm package of its platform (`opencode-linux-x64`).
2. **ripgrep** (`rg`), the static build of the public release 15.1.0. Without it opencode's `grep` and `glob` tools
   fail (`ripgrep execution failed`): outside a sandbox opencode would download it, and a session has no network.

Nothing else: the provider packages for both interfaces are inside the program. For the trials under the sandbox
reported above the two were on the machine: `npm install -g --prefix PREFIX opencode-ai@1.19.6` gives
`PREFIX/bin/opencode` (Node.js is needed for npm only), named to the benchmark as `HARNESS_OPENCODE=PREFIX/bin/opencode`,
with `rg` beside it or in `/usr/bin`. Asked for its version, opencode makes its (empty) directories in its home;
`dfb run` and `dfb doctor` ask it in a home of its own, which is removed afterwards.

## How it is set up

| setting | why |
|---|---|
| `OPENCODE_CONFIG` names a settings file in the session's private directory; `OPENCODE_DISABLE_PROJECT_CONFIG` | nothing in the working directory, or above it, is read as configuration or as instructions (`AGENTS.md`, `opencode.json`, `.opencode/`) |
| one provider, `bench`: its address is the session's gateway, its key a placeholder; `enabled_providers`; `model` and `small_model` are the session's model | no credential in the session, and no call for another model: opencode's own side calls go to the same model |
| each endpoint adds the provider package: `@ai-sdk/anthropic` or `@ai-sdk/openai-compatible` | the interface opencode talks |
| the model is declared with reasoning, tool calls, pictures as input, a context window of 200,000 tokens and 32,000 output tokens | the provider is the description's own, so opencode knows of a model what its entry says (its catalogue of models has no such provider, and fetching it is off). 200,000 is where opencode begins to compress a conversation, with the session's model; 32,000 is the most opencode asks for in one call whatever an entry says |
| permissions: everything allowed; `webfetch`, `websearch`, `task`, `skill`, `question` denied; `--auto` | no tool asks for permission; a denied tool is not offered to the model at all. The data of a session are links that lead out of its directory, which opencode would ask about |
| the sub-agents `general` and `explore` are disabled | one agent, however a sub-agent is asked for |
| `--title session` | without a title opencode asks the model for one, in a call of its own |
| the task text on standard input | as an argument of the command line opencode puts it in quotation marks and escapes the ones inside it; from its input it reaches the model unchanged |
| no time limit of a request, 30 minutes for an answer to begin and between two pieces of it | a model may think for many minutes; the gateway waits as long |
| `OPENCODE_EXPERIMENTAL_BASH_DEFAULT_TIMEOUT_MS=600000` | a command that names no time limit may run ten minutes (opencode's default is two). The model can name another for a command |
| off: sharing, the update check, the fetch of the model catalogue, plugins, language servers, formatters, file snapshots, the file watcher | nothing is fetched (a session has no network), and nothing depends on what a machine has installed |

Home, data, state and cache of opencode are in the session's private directory, new for every session: no memory
across sessions.

## What to know before a result is made with it

- **The effort is opencode's own rule.** `--effort` becomes opencode's model variant. Seen in its requests (at a
  stand-in): for `claude-fable-5-2` behind the Anthropic interface each of `low`, `medium`, `high`, `xhigh` and `max`
  becomes `output_config.effort` with adaptive thinking (opencode knows Claude 4.7 and later by name); for another
  name behind that interface `high` and `max` become a thinking budget of 15,999 and 31,999 tokens and `low` sends
  nothing; behind the chat interface `low`, `medium` and `high` become `reasoning_effort`. A level opencode has no
  variant for is LEFT OUT WITHOUT A WORD: `xhigh` and `max` behind the chat interface sent no effort at all. `default`
  names no level on purpose (for a model that refuses the parameter). Look at the first request of a session
  (`GATEWAY_DUMP=DIR`) before a result is made at another level than the ones seen.
- **32,000 output tokens a call, and an answer that reaches them ends the session.** The number is opencode's own
  ceiling, and with the Anthropic interface the model's reasoning counts against it. Seen at a stand-in: after an
  answer that was cut at the limit opencode makes no further call. At a high effort a long piece of reasoning can end
  a session that way.
- **The limits are the description's, not the model's.** A model with a smaller window or a smaller output limit, or
  one that takes no pictures, needs a copy of the description with its own numbers (`--agent path/to/agent.json`).
- **opencode's system prompt tells Claude models to use its Task tool** for searching, which the description takes
  away (one agent). The model is not offered the tool; the sentence stays.
- **No turn limit.** opencode takes none; `--max-turns` of a run does nothing. A session ends by itself or at the time
  limit.
- **Cost.** opencode names a cost only for a model whose prices its settings hold. The description holds none, so the
  cost comes from the benchmark's own price list (`dfbench/prices.json`) where the model has an entry, and is absent
  where it has none, as for `claude-fable-5-2`. The token counts are always recorded.
- **A session that is cut off** at the time limit keeps the tokens of the model calls it had finished: opencode prints
  no closing record, so the timeline has one after every call of the model, and the last one stands. One after which
  opencode went on (the model asked for a tool) is marked as the counts so far (`"so_far": true`): the rule for
  sessions that are run again looks for the error a program closed with, and passes over it.
- **A provider's safeguard.** Seen at a stand-in: when a safeguard stops an answer, opencode ends the session with
  `ContentFilterError: The response was blocked by the provider's content filter`. The rule for sessions that are run
  again looks for the words of the programs of the published results and does not know these: such a session counts
  as the agent's own end and is not run again, whether it had made a tool call or not. (The rule reads what opencode
  closed with from the timeline: the `error` of the last `end` event that is a closing record, which holds opencode's
  words without the agent's. Tried with made-up records, not with a provider.)
- **The chat interface was not run with a model**, and neither interface was run against a provider with a key.
