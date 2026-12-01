# mini: the benchmark's own minimal agent

For any model behind an OpenAI-compatible or an Anthropic-compatible endpoint: a model that has no agent program of
its vendor, or several models that are to be compared in one and the same plain agent.

```
./dfb run -a mini -m openrouter/qwen/qwen3-coder                      # OpenAI chat completions
./dfb run -a mini -m anthropic/claude-fable-5-2 --effort high         # Anthropic Messages
./dfb run -a mini -m vertex:openai-chat/gemini-4-neon                 # a provider with both interfaces: the one the model is behind, named
./dfb run -a mini -m myhost/my-model --setting closed-book --targets T1231 --minutes 10 --rerun none
```

`mini.py` is one file of standard-library Python. It runs inside the session's sandbox with the session's Python, so
it has what a session has: the working directory, one local port (the session's gateway), no credential.

## What it does

A plain loop.

1. The task text (read from standard input, unchanged) is sent to the model with a short text of the agent's own that
   says how its tool behaves (`SYSTEM` in `mini.py`; nothing in it is about the task).
2. The model has **one tool**, `shell`: `{"command": "...", "timeout": seconds}`. The command is run with `/bin/bash -c`
   in the working directory, with the session's environment (without the variables that say where the model is: a
   command that could call the model would be an agent beside this one). No login shell, no terminal, no input.
3. What the command printed (standard output and error together) goes back to the model, followed by one line:
   `[exit code 0, 1.3 s]`.
4. This goes on until the model sends a message without a tool call: the session is over, as the task text says. Or
   until the session's time is over (`SESSION_ENDS_AT`): the command under way is ended, the agent prints its closing
   record and ends by itself. A call of the model that is under way then gets five seconds more and no longer,
   whatever its endpoint still sends. (The benchmark ends a session from outside three minutes later; the other agent
   programs run into that, without a closing record.)

No web tool, no sub-agents, no memory across sessions, no pictures (`"images": "no"`): the viewer's text summary is what
the model has of a picture.

**Commands.** A command is ended after `timeout` seconds: 600 if the model names none, 1800 at most. It is ended with
its whole process group: first asked to end; what is left of the group two seconds later is killed (a job of the
command that writes its state when asked has those two seconds). A process that a command leaves in the
background on purpose (`nohup ... &`) goes on after the command has returned, and is ended with the session. Output of
more than 30000 characters is cut: the model gets the first 10000 and the last 20000 characters and, between them, a
line that says how much was left out. Several tool calls in one answer are run one after the other. A command that
cannot be started (longer than about 100000 characters, or with a NUL character in it) is not run, and the model is
told why.

The commands run beside the agent program, in the same sandbox, and may signal it. A command that signals every
process it may (`kill -TERM -1`) ends the agent too: it ends the command, prints its closing record (`subtype:
stopped`, with the turns and tokens so far) and the session is over. A signal that cannot be caught leaves the
session without a closing record: `kill -KILL` ends the agent, and the session, there and then; `kill -STOP` freezes
the agent until the benchmark ends the session from outside, three minutes after its time.

**Every call starts a new shell**: `cd` and variables do not carry over, files do. The agent's own text tells the model.

## Effort

`--effort` is sent as the interface's own parameter: `reasoning_effort` for OpenAI chat; for the Anthropic interface
`output_config.effort`, together with adaptive thinking (`thinking: {"type": "adaptive", "display": "summarized"}`).
The words are `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`; which of them an endpoint takes differs:

| endpoint | levels it takes |
|---|---|
| Anthropic interface, claude-fable-5-2 on Vertex AI (tried) | `low`, `medium`, `high`, `xhigh`, `max` |
| OpenAI chat interface of Vertex AI, gemini-4-neon (tried) | `minimal`, `low`, `medium`, `high`, `max` |
| other endpoints (not tried) | as their documentation says; the OpenAI API: `none` or `minimal` up to `high` or `xhigh`, by model |

A level an endpoint refuses is replaced by the nearest one it may know: `max`, then `xhigh`, then `high`; and `none`,
then `minimal`, then `low`. If that is refused too, no effort is named and the model works at its own. So the default,
`max`, stands for **the highest level the endpoint takes**, which is how the published results were run. Nothing
is replaced in silence: every refusal is a `notice` record in the trace, and the closing record says what was sent in
the end (`effort`). `run.json` holds the level that was asked for; a result of this agent must name the one that was
sent.

The same holds for the other parts of a request that not every endpoint with the Anthropic interface knows: the
request for summaries of the reasoning, adaptive thinking itself, the mark for the provider's cache, and the limit of
an answer (32000 tokens; an endpoint that allows less says so and is heard). Each is left out, or lowered, from the
moment an endpoint refuses it.

## A session of hours

**A conversation that grows too long is cut**, when its next request would have more than `MINI_CONTEXT_TOKENS` tokens
(200000 by default; counted from the characters of the conversation and the tokens the endpoint reported for the last
request). The cut goes down to 70 % of the limit, so that cuts are rare, in two steps:

1. the oldest outputs of commands are replaced, one after the other, by one line each:
   `[output removed by the agent program to shorten the conversation: it had 2412 characters]`. The model's own
   messages and its commands stay.
2. Only if that is not enough, the oldest steps are removed whole (the model's message, its commands and what they
   printed), and a line at the end of the task text says how many steps are gone.

The last two steps are never touched. The agent's own text tells the model from the start that this happens and that
what it needs later belongs in files. When an endpoint says that a conversation is too long for the model (its context
is smaller than the limit), the limit comes down to 80 % of the length that was refused and the conversation is cut in
the same way: the agent finds a model's context out by itself.

With the Anthropic interface there is one step before these two. The newer Claude models bind each reasoning block of
an answer to everything that stood before it, and to the reasoning block before it. The endpoint takes a conversation
without its oldest reasoning blocks; it refuses one in which anything else has changed before a reasoning block (seen
with claude-fable-5-2: `Invalid signature in thinking block. The block is bound to a different conversation`). So the
first output that is replaced costs every reasoning block of the conversation at once. The agent therefore makes room
with the reasoning blocks of the oldest answers first, as many as it needs, and the later ones stay; only when that is
not enough it goes on with the outputs as above, and then takes all reasoning blocks out. Should an endpoint refuse
reasoning blocks all the same, the agent takes them out on its word and asks again.

**Calls that fail for a while are made again**: status 408, 409, 425, 429 and every 5xx, a connection that breaks, an
answer that is not whole. The waits grow from a few seconds to about a minute, or are what the endpoint asks for
(`retry-after`, where it names a time: a second at least, five minutes at most; `0` is taken for no word, and the
waits grow). After 30 minutes of failures in a row the session is given up with a closing record that says why. A
call that is refused for good (a wrong key, a model that is not there, an account without credit) ends the session at
once. (The gateway in front of the agent sends a request again too, while no answer has begun; for the Anthropic
interface it leaves a busy endpoint to the agent.)

**One call may take 30 minutes**, counted over the whole call: what an endpoint sends to keep a connection open
while its model works does not make it longer. A call that got no whole answer in that time is not made again: it
has used the 30 minutes of failures up by itself, and the session is given up as with a connection that failed.
(Where the session can start no further thread, the status and headers of an answer are waited for with the time
limit of each read alone; the call is made all the same.)

**An answer cut off at the limit of the model's output** is dropped whole (a command in it may be half a command), the
model is told, and with the Anthropic interface the next answer may be twice as long (up to 128000 tokens). Three such
answers in a row end the session.

**A provider's safeguard** that ends an answer (`stop_reason: refusal`, `finish_reason: content_filter`) ends the
session: it is not asked again. The closing record says so in the words the benchmark's rule for second attempts
looks for, as it does for a failed connection (`docs/rules.md`).

## What it prints, and what the benchmark keeps

One JSON record per line; `parse.py` beside this file turns them into the benchmark's timeline (`"stream":
"parse.py:events"`).

| record | event of the timeline | |
|---|---|---|
| `init` | - | what the model is offered (`"tools": ["shell"]`) and the settings in use |
| `thinking` | `think` | the model's reasoning, where the endpoint shows it (Claude: summaries; `reasoning_content` or `reasoning` of an OpenAI-compatible endpoint) |
| `text` | `say` | what the model said |
| `tool_use` | `tool` | a command it asked for |
| `tool_result` | `result` | what it got back, word for word; `is_error` for a command that failed or was ended |
| `api_retry` | `retry` | a call that failed and is made again |
| `notice` | `other` | what the agent did by itself: a parameter the endpoint refused, a cut of the conversation |
| `result` | `end` | the closing record: `subtype` success, time_limit, stopped (ended by a signal, which `signal` names), refusal or error; `num_turns`; `usage`; `effort` as sent; `context_cuts` |

`usage` is the sum over all answered calls: `input_tokens` (all input), `input` (not read from a provider's cache),
`cached` (read from it), `cache_write` (written to it; Anthropic interface), `output_tokens` (reasoning included),
`reasoning_tokens` (where reported), `total_tokens`, `calls`. The agent knows no prices. The benchmark works a cost
out from these counts for a model that `dfbench/prices.json` has a price for; otherwise the cost of a run is not known.
A call that was under way when the time ran out is not counted.

A session that this agent ended at the session's time has `"stop": "time limit"` in the benchmark's results, like a
session that was ended from outside, and the tables count it "at the time limit": the benchmark reads the closing
record (`subtype: time_limit`; `ended` in the `end` event, with `ok` false). A session the model ended has
`"stop": "ended"`.

## Settings

| | |
|---|---|
| `MINI_CONTEXT_TOKENS` | the length at which a conversation is cut (default 200000). Lower it for a model with a smaller context, or to spend less |
| `MINI_MAX_TOKENS` | the most one answer may have, Anthropic interface (default 32000) |
| `MINI_EXTRA_BODY` | a JSON object added to every request, for what one provider wants besides: `{"provider": {"order": ["..."]}}` for OpenRouter, `{"chat_template_kwargs": {"enable_thinking": true}}` for a server of one's own, `{"max_tokens": 16000}` for an OpenAI-compatible endpoint whose own limit of an answer is small (the agent names none there). It adds to a request and replaces nothing the agent sets itself: the agent does not start when the object holds `model`, `messages`, `tools` or `reasoning_effort` (OpenAI chat), or `model`, `messages`, `tools`, `system`, `max_tokens`, `thinking` or `output_config` (Anthropic interface). The effort is `--effort`, the limit of an answer `MINI_MAX_TOKENS`. The gateway still refuses every tool a provider would run |

They are taken from the environment of whoever starts the run and are written into the first record of every session
(`init`: `context_tokens`, `max_tokens`, and `extra_body`, the object as it was given). So `MINI_EXTRA_BODY` must hold
no key: what a session printed is kept with its run (`raw.jsonl`), for everybody the run is shown to.

A provider is a few lines of JSON (`docs/models.md`). A run takes the first interface its provider offers that the
agent speaks, and this agent speaks two. So with a provider that offers both, and Vertex AI among them, a run names
the interface the model is behind where that is not the first:

```
./dfb run -a mini -m vertex/claude-fable-5-2                  # Vertex AI's first interface that this agent speaks: Anthropic
./dfb run -a mini -m vertex:openai-chat/gemini-4-neon         # a Gemini model is behind the OpenAI chat interface there
```

(A provider entry of one's own that offers one interface only does the same without the name: the checks of this
agent with real models use such entries, `tests/e2e/providers_mini.json`.)

Outside the benchmark the program runs by itself, which is the quickest way to try an endpoint:

```
MINI_BASE_URL=https://api.example.com MINI_API_KEY=... agents/mini/mini.py --api openai-chat --model my-model --minutes 10 < task.txt
```

## What holds for this agent (agents/README.md, "What must hold for every agent")

1. It cannot look anything up: it has no web tool, it asks the provider for none, and the gateway would refuse one.
2. Nothing carries over between sessions: it keeps nothing but the conversation in its memory.
3. One agent: one model, one conversation, and the model's commands do not get the model's address.
4. Pictures: the model sees none.

## What was tested

Without a model (`tests/test_mini_agent.py`): against a made-up endpoint for both interfaces that refuses what a real
one refuses. The conversation and the records; runs through the real sandbox and gateway with `dfb run` that end with
a scored model; a busy endpoint, a dead one, one that refuses for good; efforts and parameters an endpoint does not
take; cuts of the conversation and a model with a small context; reasoning blocks bound to their conversation; a
command that hangs, one ended by a signal, megabytes of output, a job left in the background; the time of the session,
in and outside the sandbox; answers cut off at the output limit and answers a safeguard ended. And
(`tests/test_mini_fixes.py`) an endpoint that keeps sending bytes without an answer, one that says "come again at
once" for ever, a setting that would replace the effort, a command with a NUL character, one that removes the
directory of temporary files, a job that saves its state when its command is ended, and the agent ended by a signal.

With real models, on Vertex AI behind the gateway, with application-default credentials and no key:

| | claude-fable-5-2, Anthropic interface | gemini-4-neon, OpenAI chat interface |
|---|---|---|
| one session through `dfb run` (`tests/e2e/test_mini_e2e.py`: closed-book, target T1231, 8 minutes, evaluator geometry, effort `low`) | ended by itself after 0.7 minutes: 1 tool call in 2 turns, a model of all atoms, GDT_TS 15.0; 8303 input tokens (1941 from the cache), 3895 output tokens. (A session before the last changes: 3.3 minutes, 2 tool calls, GDT_TS 15.1) | ended by itself after 7.0 minutes: 11 tool calls in 12 turns, a model of all atoms, GDT_TS 15.0; 165226 input tokens (127155 from the cache), 19571 output tokens; cost $0.43 by the list price. (Before the last changes: 6.7 minutes, 12 tool calls, GDT_TS 14.6) |
| efforts | `low` to `max` taken; `minimal` refused and replaced by `low` | `minimal` to `high` and `max` taken; `xhigh` refused and replaced by `high` |
| the conversation cut, with a limit of 2600 to 2900 tokens and a task of eight small steps (the program run by itself) | the oldest reasoning taken out alone; outputs replaced and steps removed, with all reasoning; 2 to 6 cuts in a session: every request taken | outputs replaced and steps removed, 3 times, with the provider's signatures on the tool calls: every request taken |
| which reasoning blocks may go (requests made by hand) | the oldest, the newest, or all: taken; one from the middle, or any after a changed output: refused | - |
| an answer cut off (`--max-tokens 300`) | dropped twice, the model told, the limit doubled twice, then a whole answer | not tried |

Seen with the provider's cache of the Anthropic interface on Vertex AI (location `global`): in a conversation of six
calls, two read nothing from the cache though the call before had written it; the others read all of it. The agent
marks the end of the conversation in every call; where a call is served is the provider's matter.

Not tested: any other provider or model (no key was used); a session of hours; a conversation that reaches the
default limit of 200000 tokens; a real endpoint that is busy for long.

## Limits

- Answers are not streamed. One answer must come within 30 minutes, and an endpoint must keep a call open that long.
- Endpoints that call themselves compatible differ. The agent sends an answer of the model back as it came, with
  whatever the provider put into it, and adapts to refusals that name `effort`, `thinking`, `display`,
  `cache_control`, `max_tokens` or the length of the conversation. Any other refusal ends the session with the
  endpoint's words in the closing record: try a new endpoint on one small target first.
- The last two steps of a conversation are never cut. A model whose context is smaller than the task text and two
  steps with long outputs (about 25000 tokens) cannot be taken through a long session.
