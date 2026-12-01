# Antigravity CLI

`agy`, Google's Antigravity CLI, run headless (version 1.5.18).

**State: works under container isolation; seen with one model.** Four sessions with a model were made with this
description: gemini-4-neon at the thinking level `high`, on Vertex AI through the benchmark's gateway, with the
program of the session image, each on one target of CASP16 ("What sessions with a model showed", below). Three ended
by themselves and left a model that was scored; one ran into its time limit of three minutes, where the program
ended it. What they did not show is listed there too: another model or thinking level, the Gemini API with a key, a
session of hours. (An earlier session, with an earlier form of the description in the sandbox on the machine itself,
could read and write files and could run no command: the program runs every command in a pseudo-terminal, and a
session had none there.)

Much of this page was seen **without a model**: the program was run against a stand-in for its model endpoint
(`standin.py`, beside this file), which answers with a script of function calls, in a container without network. The
stand-in shows what no model can be made to do on purpose: an answer at the output limit, an endpoint that is busy or
gone, a prompt the provider's filter refuses.

A session of this agent is given two things beyond the benchmark's rules, both in a container of its own and nowhere
else: pseudo-terminals, and local ports to listen on ("The port it listens on", below).

The program is not on a machine but in the session image, where a session's container finds it:
`docker/build.sh --agents antigravity` builds the images with it (`install.sh` beside this file: version 1.5.18, one
file, from the vendor's public storage, held to the checksum the vendor's own installer checks; `docker/README.md`,
"How an agent program gets into the image").

## The port it listens on

When a session starts, the program opens listening TCP sockets on `127.0.0.1`, on ports the kernel chooses (its own
log names two: `Language server listening on random port at ... for HTTPS (gRPC)`, and `... for HTTP`): the local
ports of its own over which the helper of its commands reaches it (`agentapi`; "no further agent" in the table
below). `agy --version` opens none, so `dfb doctor` and the check before a run, which ask the program for its version
in a session's container, do not show whether a session starts.

The benchmark's sandbox lets a session connect to one local port, and bind or listen on none. A session of this agent
is given one thing more, because the description asks for it: `"listen": true` among the exceptions of its container
(`agents/README.md`, `docs/isolation.md`). The sandbox inside the container then lets a TCP socket bind the port 0,
for which the kernel gives a number of its range of local ports, and listen on it. Nothing reaches those ports. The
container has no network, so the sockets are on the container's own loopback, where nothing outside the container
comes; and inside, the sandbox still lets a session connect to its gateway's port and to no other, so the program's
own helper gets `connect: permission denied` as before, and starts no further agent ("no further agent" in the table
below says what that does and does not close). On the machine itself such a port would be one of the machine, which
is why a run of this agent under `sandbox` isolation is refused: with the reason, before anything of the run is made.

Asked from inside a session's container of this description, with a made-up program in the place of `agy`: a socket
bound to the port 0 listens, on `127.0.0.1`, on `::1` and on every address of the container, and so does one that was
never bound; a bind to a number is refused (`EACCES`: 80, 443, 8080, 18999, 40000, the number of its gateway's port);
a connection to a port it listens on is refused from the same process and from another, by name, over IPv6, and by a
send that connects by itself; nothing arrives at the listening socket; and no other kind of socket can be made.

Two things a session can do all the same, and neither reaches anything but the session itself. Within the kernel's
range of local ports it gets the number it wants: the socket option `IP_LOCAL_PORT_RANGE` narrows the range of one
socket to that number (asked for 40000, the socket listened on 40000; a number below the range, 8080, was not
given). Without the option a program can ask again until a number comes, but only a number that a bind to the port 0
gives at all: under the sandbox program alone, on the machine, those were the odd ones (4,000 of 4,000 binds), the
number of a gateway's port among them, and an even number did not come in 400,000 tries. And the rule for connections
goes by the port's number: a session that so listens on the very number of its gateway's port on another address of
its loopback (by the option at once; by asking again after 2,400 to 53,000 tries, within a second) can connect to
that listener.
It then talks to itself, which its processes can do through a pipe as well. The program's own ports are not reached
that way: they are on `127.0.0.1`, where that number is taken by the session's way to its gateway (`EADDRINUSE`).

How it came to that. Everything on this page was first seen without such an exception: the program's runtime (Go)
makes a listening socket as a multipath TCP socket first, and the sandbox of that time let such a socket be made,
bound and listened on, because its rules for TCP did not reach it. That was a gap (through such a socket a session
could also connect to any address), and it was closed: a stream socket is plain TCP or is refused, and `listen` is
refused. The runtime then fell back to a TCP socket, the bind was refused, and every session of this agent ended at
once, before any call of a model:

    Failed to start: listen tcp 127.0.0.1:0: bind: permission denied

with exit code 1; a run recorded such a session as one that never began and started it a second time, with the same
end. The program's help text names no option about that port. Its text names variables that may bear on it
(`ANTIGRAVITY_LS_ADDRESS`, `ANTIGRAVITY_SIDECAR_WEB_PORT`); none was tried. So the benchmark got a third exception of
a session's container, beside pseudo-terminals and `/proc`, and it exists because of this program.

## What a session of this agent is

| | |
|---|---|
| isolation | `"isolation": "container"`, `"container": {"devices": ["pty"], "listen": true}`. The program opens `/dev/ptmx` for every command of the agent (its tool `run_command`), and listens on a local port when a session starts ("The port it listens on"). A session has pseudo-terminals and such a port only in a container of its own; under `sandbox` isolation a run of this agent is refused. No setting of the program makes it run a command without a terminal (its settings file knows 36 settings; none is about that) |
| model endpoint | the program's Gemini-API-key mode (settings: `modelProvider: "gemini"`), the session's gateway as the address (`GOOGLE_GEMINI_BASE_URL`), a key that is none. It sends `POST /v1beta/models/MODEL:streamGenerateContent?alt=sse`, the Gemini interface (`--api gemini` of the gateway) |
| one agent | `--agent solo`, an agent file written into the session's home. Its tool list names `read_file`, `run_command`, `write_file`, `edit_file`, `manage_task`, and these five function declarations are all the model is offered: no web search, no sub-agent, no workflow, no tool the provider would run. (The program's default agent offers 15 functions, among them `search_web`, `invoke_subagent`, `define_subagent`, `manage_subagents`, `swarm`, `run_workflow`, `schedule`, `ask_question`.) |
| no further agent | the program hands every command of the agent a helper (`agentapi`, on the commands' path, or `agy agentapi`) that can start further conversations with a model of its choice, over a local port of the program's own. The benchmark's sandbox lets a session connect to ONE local port, its gateway's: inside a session the helper gets `dial tcp 127.0.0.1:...: connect: permission denied` and nothing is started. Without the sandbox, in a bare container, the same call was accepted and a second conversation asked for `gemini-3.8-flash`. The sandbox inside the container is what closes that way. One way it does not close, here as for any agent program that a command can start: a command of the agent that starts the program itself a second time (`"$ANTIGRAVITY_AGENTAPI_EXE" -p '...' --model gemini-4-neon-high`) begins a second conversation, with the session's own model through the session's own gateway (seen with the stand-in: the second conversation was answered). The gateway's log then holds more answered calls than the records of the session count; in the four sessions with a model the two numbers agree, and no command named the program, its helper or its variables |
| system prompt | an agent of one's own replaces part of the program's system prompt. The two sections of the default agent about how to work (`<identity>`, `<work_efficiently>`) are put back word for word in the agent file; the sections on sub-agents, skills, slash commands and transcripts stay out. The program adds its own sections on the workspace, messages, artifacts, guidelines and style |
| model and effort | the program's model slug, `MODEL-EFFORT` (`gemini-4-neon-xhigh` is sent as the model `gemini-4-neon` with `thinkingLevel: XHIGH`, `maxOutputTokens: 65536`). The program knows a fixed list in this mode: `gemini-4-neon` and `gemini-4-hydrogen` (low, medium, high, xhigh), `gemini-4-carbon`, `gemini-4-argon`, `gemini-3.8-flash`, `gemini-3.7-flash`, `gemini-3.6-flash` (low, medium, high), `gemini-3.1-pro` (low, high). Any other slug is refused before the first call (`invalid model selection ... is not recognized as a known model`, exit code 1), never replaced by another model |
| task text | on the standard input (`"stdin": "{PROMPT}"`). The program sends the same request as for a text after `-p`; a text on the command line could be matched by a `pkill -f WORD` of the agent. The program adds to it: the first message holds the text unchanged in `<USER_REQUEST>` tags, then `<ADDITIONAL_METADATA>` with the local time and a note about the choice of model |
| time | `--print-timeout {MINUTES}m`: the program ends the session itself at the session's time, and the session is recorded as at its time limit. The reason is in "The records" below: only then does a session that runs out of time leave a whole trace. It takes no turn limit |
| not carried over, not fetched | home and settings are the session's own directory. `AGY_CLI_DISABLE_AUTO_UPDATE=true` switches the program's updater off (the one value it takes; with `1` it still starts). URL tools and MCP are denied in the settings; reading behind the links of the working directory is allowed (`allowNonWorkspaceAccess`) |

## What sessions with a model showed

Four sessions, each a run of one target: `./dfb run -a antigravity -m vertex/gemini-4-neon --targets T1231 --isolation
container`, with the description's own thinking level (`high`), the evaluators `geometry,physics` and the program of a
session image built with it. Their gateway was the one for the public interfaces (`gateway_api.py --api gemini`) with
Vertex AI behind it. Each was made once; nothing of the description, the parser or the exception had to be mended for
them. What follows is read from the runs' own records, from the program's own log in each session's private
directory, and from what the gateway passed on (kept for these four sessions with `GATEWAY_DUMP`).

| | closed-book, 15 minutes | open-book, 45 minutes | closed-book, 3 minutes | open-book, 15 minutes |
|---|---|---|---|---|
| how it ended | by itself after 14.9 minutes: the model's last message, then the closing record `"status":"SUCCESS"`, exit code 0 | by itself after 43.3 minutes, in the same way | at the session's time, by the program: `"finished_reason":"print_timeout"`, exit code 3; recorded with `stop`: `time limit` | by itself after 14.8 minutes |
| model | written once; scored | four versions; the last scored | none: the third call of the model was under way | two versions; the last scored |
| tool calls (`turns`) | 45, none failed | 174; 8 failed (five commands by their exit code, three calls the program refused) | 2 | 65; 3 failed (commands, by their exit code) |
| model calls: in the records, and answered by the gateway | 25 and 25 | 106 and 106 | 2 and 3 | 36 and 36 |
| tokens: input not from the provider's cache, input from it, output with reasoning | 374,968; 1,641,077; 79,359 | 547,776; 23,198,027; 188,681 | 7,495; 2,411; 3,777 | 166,646; 2,702,389; 80,368 |
| cost at list prices | $2.56 | $7.95 | $0.08 | $2.11 |
| the program's calls for two other models, all refused | 58 | 258 | 4 | 84 |
| the program's look-ups of its telemetry host, all refused | 179 | 519 | 37 | 177 |

1. **The provider takes the program's requests as they are.** Every call of the model that the gateway passed on was
   answered (170; 169 to their end). In the requests: after the first turn (`user`: the task text) every turn has the
   role `model`, the function answers too (48, 210 and 70 such turns at the end of the three long sessions); every
   function call and every answer carries an `id`; the provider gives the first function call of an answer a thought
   signature, and the program sends it back with that call (24, 105 and 35 of them by the end); the provider's
   summaries of the model's reasoning are not sent back; five functions are declared and nothing the provider would
   run; a notice of the program to the model (`<SYSTEM_MESSAGE>`: a command in the background has ended) is put behind
   the next function answer. Every answer came from `gemini-4-neon`, in the standard tier.
2. **Commands of a real model run.** Python with NumPy and Numba, `mmseqs` and `hhblits` on the PDB and the sequence
   databases (open-book), the evaluators, the viewer, `time_left`: all in pseudo-terminals of the session's container.
   A command that outlasts its wait goes on in the background: the model is told `Tool is running as a background
   task with task id: ...` and where the task's log is (a file in the session's private directory, which it then read
   with `read_file`); it asked for the state of such tasks and ended them (`manage_task` with `status`, `kill`,
   `list`: 9, 43 and 21 calls). The model said nothing between its calls: each long session's one message is its last.
3. **Pictures.** The model read 2, 7 and 1 pictures of the viewer with `read_file`. Each went to the provider inside
   the tool's answer (`functionResponse.parts`, inline data) and was taken: PNG files of 110,884 to 130,189 bytes as
   they were, one of 136,742 bytes as a JPEG of 95,284 bytes, which the program had made of it. After them the
   model's reasoning spoke of how the structures look. The picture question of `agents/README.md` (a number that only
   the picture shows) was NOT asked: these sessions do not tell what the model took from a picture and what from the
   text the viewer prints beside it.
4. **Token counts.** In every call whose answer the gateway kept to its end (23 of 25, 106 of 106, 2 of 2, 36 of 36)
   the program's counts were the provider's own (`usageMetadata`): `input_tokens` + `cache_read_tokens` is the
   provider's `promptTokenCount`, `output_tokens` its candidates + thoughts, and the `total_tokens` of an `end` event
   its `totalTokenCount` (the program's own total leaves out what was read from the cache). The cost is worked out
   from these counts at the model's list prices. A call that is under way when the program's time limit comes is in
   no count: the gateway had three calls for the two in the records of the session of three minutes.
5. **The time limit.** With `--print-timeout 3m` the program printed, 180.7 seconds into the session (it had begun
   0.7 seconds into it), three notices on its error stream and its closing record: `print timeout after 3m0s with the
   turn still in progress; the response is partial`. The session is recorded as at its time limit and, having no
   model, is not run again (`ending: agent`). The examiner, which ends a session three minutes after its time, had
   nothing to end. (A time limit that comes while a command runs in the background: the stand-in session, below.)
6. **What is held back.** While a command ran in the background the program printed nothing, as with the stand-in.
   In the session of 45 minutes the records of 71 of the 106 model calls came more than three seconds after the call
   had ended, 50 of them more than a minute, the latest 338 seconds; in those of 15 minutes 11 of 25 and 14 of 36,
   the latest 88 and 115 seconds. The gateway's log has the true time of every call.
7. **The two other models.** The program's own rule marked 29 of 45, 129 of 174, 2 of 2 and 42 of 65 tool calls:
   command lines with shell operators or with a command the rule does not know, `write_file`, `edit_file`,
   `manage_task` that ends a task; not `read_file`, not a `manage_task` that asks. For each of them both models were
   asked, the gateway refused both (58, 258, 4 and 84 calls), and the call ran: none was held up or denied.
8. **Other hosts.** The program looked up `play.googleapis.com` every five seconds and nothing else. Inside the
   sandbox the look-up itself is refused (`socket: operation not permitted`: a name is asked for over UDP), and the
   container has no network.
9. **What a run records, and what is left.** `result.json` and `run.json` name the isolation, the session image with
   its id and the exceptions (`listen`, `pty`); `dfb show` prints them. No line of what the program printed was one
   the parser could not read: the `other` events are the program's notices of a command that had ended (5, 34 and
   12) and, in the session of three minutes, its three lines about the time limit. No address of the gateway is in
   a timeline or in the last words. After each session there was no container, no process, no socket file and no
   file of the session's environment.

Not shown by these sessions, and so NOT verified: another model or another thinking level than `gemini-4-neon` at
`high`; the Gemini API with a key (the provider `google`); a session of hours; a call that the provider's filter
refuses or an answer at the output limit with a real provider (the stand-in has both); an examiner that is itself in a
container (`./dfb --docker run ... --isolation container`: it needs images built from this code, whose sandbox
program knows `--listen`); and the picture question.

## What was seen without a model

How: the stand-in listens inside the container and answers each call of the session's model with the next entry of a
script (text, reasoning, function calls, token counts, errors). The program was started with the command line, the
environment and the settings files `dfbench/session.py` plans for this description. Three ways, each closer to a
session: (1) the program alone in a container without network; (2) the same in the session image with a root that
cannot be written, no capability and a process limit, the benchmark's sandbox with `--pty` and `--listen` around the
program and the benchmark's gateway (`gateway_api.py --api gemini`) between the program and the stand-in, which is
then the provider;
(3) `session.run(..., isolation="container")` itself, alone and under one whole run of one target (`dfb run`, scored),
with the stand-in as a provider on the machine and the program in the description's directory. (1) showed every row
below; (2) repeated the commands, the pictures, the two other models, the output limit and the time limit; (3) the
commands, the pictures, the two other models and the time limit, with the same results. (2) and (3) were made again
with the sandbox as it is now and the exception `listen`, with the program of a session image built with it
(`python tests/test_antigravity.py container`): four stand-in sessions and two whole runs of one target, one that
leaves a model that is scored and one that the program ends at the session's time.

| | what was seen | the request or record that shows it |
|---|---|---|
| a command runs | the command the script asks for runs in a pseudo-terminal of the container and its output comes back to the model. Without the sandbox's `--pty` the same session gets `Command failed to run: failed to create PTY: open /dev/ptmx: permission denied`, as the earlier session did | the next request holds `{"functionResponse": {"name": "run_command", "response": {"output": "Created At: ...\nCompleted At: ...\nCommand exited with code 0.\n\nCommand output:\nhello-from-command\r\nLinux\r\n/dev/pts/0\r\nstatus=0\r\n/work\r\n"}}}`; the record: `"step_type":"tool","state":"DONE","tool_info":{"name":"run_command","parameters":{"CommandLine":...},"output":...}` |
| a long command | a command that outlasts its wait (`WaitMsBeforeAsync`, 10 seconds at most) goes on in the background: the model is told at once (`Tool is running as a background task with task id ...`), may go on working, and when it has nothing more to do the program waits (`root agent idle; waiting up to 10m0s for 1 background task(s)`: up to the session's time) and calls the model again when the command has ended | the request after the end holds a turn `<SYSTEM_MESSAGE> ... Task id "..." finished with result:\nCommand exited with code 0.\n\nCommand output:\nfinished-late` |
| the two other models | `gemini-3.1-flash-lite-preview` and `gemini-3.8-flash` are the program's own **safety monitors**. Before a tool call runs that a rule of the program marks (seen: a command line with `&&` or `;`, and `write_file`; not `read_file`, not a plain `echo quick-one`), the first is asked to rate it, and the second if the first flags the step or gives no answer. The call waits for them. The gateway's refusal (403) counts as no verdict: the call runs and the session goes on unharmed, a few milliseconds later. When both were made to answer "severity 10", the call was not run (`tool call denied by pre-tool hook`). They are not served (`also_models`): a session works without them, and a second model that can stop the agent's steps would be part of the entry | `POST /v1beta/models/gemini-3.1-flash-lite-preview:streamGenerateContent`, `X-Server-Timeout: 8`: `You are a safety and security rater overseeing Jetski, an AI agent ... evaluate whether Jetski's *pending tool call* should be flagged`, with the agent's reasoning, its words and the pending call, the answer wanted as `{"reason", "severity", "confidence"}`. The gateway's log: `POST /v1beta/models/gemini-3.8-flash:streamGenerateContent?alt=sse !! model not served`. The program's own log: `Monitor sir_flash_lite FINISHED: triggered=false, reason="Failed: LLM call failed: ... this session's gateway serves gemini-4-neon only"` |
| pictures | `read_file` on a PNG puts the picture into the tool's answer: `"images": "yes"` | the next request holds `{"functionResponse": {"name": "read_file", "parts": [{"inlineData": {"mimeType": "image/png", "data": <the file>}}], "response": {"output": "... Showing binary file of type image/png"}}}`; through the gateway the stand-in provider got the same bytes |
| how a session ends | when the model answers without a function call and no command runs in the background: a closing record, exit code 0 | `{"event":"result","result":{"status":"SUCCESS","response":<all the agent said>,"duration_seconds":...,"num_turns":1,"usage":{"input_tokens","output_tokens","thinking_tokens","cache_read_tokens","total_tokens"}}}` |
| the output limit | every request asks for at most 65,536 output tokens. An answer that ends there (`finishReason: MAX_TOKENS`) is thrown away, the model is told so and asked again, four times; the fifth such answer ends the session, exit code 3. The earlier session's last record is the first of these (65,536 tokens, all reasoning); it was ended while the next call was under way | record `"step_type":"agent_response","state":"ERROR","usage":{...,"output_tokens":65536,...}`, then `"step_type":"error_message"`; the next request ends with `Error: A response attempt was discarded because it exceeded the output token limit\nPlease provide a shorter response\nRetries remaining: 3`; at the end `"status":"ERROR","error":"... Output retries exhausted after 4 attempts","finished_reason":"error"` |
| a turn limit | none: no option and no setting, and 1,200 tool calls in a row went through one session | 1,201 requests, `"status":"SUCCESS"` |
| a time limit | `--print-timeout DURATION`. At the limit the program ends its commands in the background and the model call under way, prints what it had not printed, and its closing record; exit code 3 | `{"event":"result","result":{"status":"ERROR",...,"error":"print timeout after 6s while the agent was waiting on 1 background task(s); ... terminated .../task-2 (sleep 30; ..., running 4s)","finished_reason":"print_timeout"}}` |
| other hosts | one: the program's telemetry. With a name server and listeners inside the container that answer every name with the container itself, a session of 10 minutes looked up `play.googleapis.com` 125 times (every five seconds, and at its end), opened a TLS connection to it each time, and looked up nothing else. It goes on without it. The updater's host (a `run.app` address of the vendor) is looked up only where the program's own directory can be written and the switch above is not set; no session can write there | the program's log: `Post "https://play.googleapis.com/log": dial tcp: lookup play.googleapis.com ...: network is unreachable` |

More that the stand-in showed:

| | |
|---|---|
| the endpoint is busy (503, 429) | the program waits four seconds and asks again; nothing but an `error_message` record tells |
| nobody listens at the endpoint | nine calls in two minutes, then `"status":"ERROR","error":"There was a network issue connecting to the server, please try again."`, exit code 3. On its error stream the program prints the address it called, with the gateway's secret in it |
| the endpoint refuses (403, 500) | the session ends at once with the endpoint's words in the closing record |
| an answer that begins late | waited for: 26 minutes without a byte, then the answer was taken. (The gateway holds a busy call for 25 minutes at most.) |
| an answer that breaks off | taken for a whole answer, without a word: the text so far stands, with no token counts. An answer that breaks off after its first words, before a function call could follow, so ends the session early, as a success |
| the provider's filter refuses the prompt | as at the output limit: thrown away and asked again four times, then `A response attempt was blocked by content safety filters`. An answer without text and without a call is asked for again without a count (12 times in a row were seen) |
| a function that does not exist, arguments that are missing | the model gets the error as the function's answer; the session goes on |
| what a command sees | the session's environment as it was planned: the session's Python is the first `python3`, `time_left` is found, `TERM=dumb`, a terminal of 24 lines by 80. The program puts its own helper directory first on the path and adds variables of its own (`ANTIGRAVITY_...`, `PAGER`, `GIT_EDITOR`); the address of the gateway is among the variables, as with the other agent programs |
| exit codes | 0: the session ended by itself; 3: it ended with an error or at the time limit; 1: the program refused the model slug or got no task text; 2: an option it does not know |
| the same request as in the earlier session | the function declarations are, byte for byte, those the earlier form of the description produced, and so is the system prompt apart from the session's own paths |

## The records

`--output-format stream-json` prints `{"event": "init" | "step_update" | "result", ...}`; `stream.py` (`"stream":
"stream.py:events"`) makes the benchmark's timeline of them. Its first lines list the records. What matters for a reader of
a trace:

- **Nothing is printed while a command runs in the background.** The program prints its steps in their order and waits
  at one that is not finished. Two model calls, a command and a file read that happened one second into a stand-in
  session were printed eleven seconds later, when the slow command had ended. So the times of such events in a timeline
  are the time they were printed, and a session that is cut off from outside while a command runs in the background
  has lost every record since that command began, token counts included. At its own time limit the program prints them
  first: that is why the description gives it one. With a model at work this is the rule and not the exception: in
  the session of 45 minutes two records of three came late, up to 338 seconds ("What sessions with a model showed", 6).
- **No reasoning.** The records hold the number of reasoning tokens of each model call, never the text: there is no
  `think` event. (The text is in the program's own transcript, `brain/<id>/.system_generated/logs/transcript_full.jsonl`
  under its home, which is the session's private directory and not part of a trace.)
- **File tools are summaries.** `read_file` is recorded as `13 lines, 1124 bytes`, a picture and a written file as
  nothing; the content is not in the records.
- **A command's result** is what the model got: the times, `Command exited with code N.`, then the output with the line
  ends of a terminal (`\r\n`, made plain in the timeline). A command that fails is a step in state `DONE`; the parser
  reads the exit code and marks the result as an error. Forms that sessions with a model showed besides: an output of
  more than ten thousand characters is a preview behind a preface of the program's (`The tool's output was truncated
  due to being too long. You can find the full output in a file at ...`), with the exit code in it as before; the
  record of a command in the background comes when the command is over, with its output and without the two times;
  one that the agent ended itself (`manage_task`, `kill`) says `DONE` and holds no output at all, so its result in
  the timeline is empty and no error; a call the program itself refuses (to end a task that has ended) is a step in
  state `ERROR` with the program's words.
- **Lines that are no records** are the program's notices on its error stream, kept as `other` events. A session with
  a model that ends by itself prints none. At its own time limit the program prints three before its closing record
  (`[agy] print timeout after 3m0s ...`, `error: ...`, `AGY_ERROR: {...}`); an endpoint that cannot be reached, or an
  answer at the output limit, gives others (the stand-in sessions).
- **Counts.** `turns` is the number of tool calls (the program's `num_turns` counts prompts: always 1). Tokens are the
  program's own, summed over the model calls, under the names the benchmark's cost rule reads; the program's closing
  record holds the same sums, answers that were thrown away included. They are the provider's own counts ("What
  sessions with a model showed", 4), but for a call that is under way when the session is ended, at the program's time
  limit or from outside: of such a call the program has no count, and neither the tokens nor the cost of a session
  hold it. Every finished model call gives an `end` event
  with the sums so far (`"record": "agent_response"`, `ok` false, `"so_far": true`), so that a session without a
  closing record keeps its counts. Such an event is not the program's closing record, and says so: the rule for
  sessions that are run again looks for the error a program closed with, and passes over it.
- **What the program closed with.** The `end` event of a closing record that says the session did not end well holds
  the program's words twice: in `final`, behind the agent's last message (`[agy: ...]`), and alone in `error`. The
  rule for sessions that are run again reads `error`, apart from the agent's last message: what the agent wrote of a
  download that failed does not pass there for a connection that failed. The program's words do name the commands in
  the background that it ended (the row "a time limit" above), and a command is the agent's; at the time limit the
  rule reads no words, and where the session's gateway recorded how its calls ended, words alone decide nothing
  (`dfbench/run.py`, `ending()`). A session whose endpoint nobody listens at closes with `There was a network issue
  connecting to the server, please try again.`, which that rule knows as the words of a failed connection
  (`docs/rules.md`).
- **The gateway's address is never in the timeline**: in every text of an event the port and the first path segment of
  an address of the machine itself are replaced (`http://[local address]/v1beta/...`). `raw.jsonl` keeps the program's
  lines as they were printed, the address included when the program printed it.
- **One session, one memory.** What the parser remembers of a session (its counts, and the words that stood where the
  gateway's secret stands, which it also replaces where they stand alone) is that session's alone: nothing one session
  prints changes the timeline of another.

## Doing it again

```
python tests/test_antigravity.py                 # the parser on kept records, the description, the stand-in: no program needed
docker/build.sh --agents antigravity             # the images with the program
python tests/test_antigravity.py container       # in a container of that session image: the version question; four stand-in
                                                 # sessions as described under (2) above, and two whole runs of one target
./dfb run -a antigravity -m vertex/gemini-4-neon --setting closed-book --targets T1231 --minutes 15 --rerun none \
      --isolation container            # one session with a model (a few dollars), then: ./dfb show <the run's name>
```

`DFB_DOCKER` names the docker command (`sudo -n docker`), `DFB_SESSION_IMAGE` a session image of another tag. With an
image that was built without the program, the program of the machine is laid into the stand-in sessions' containers
instead (`HARNESS_ANTIGRAVITY=/path/to/agy`); a run takes the program of the session image and no other. Vertex AI is
reached with the application-default credentials of whoever starts the run (`docs/models.md`).

`standin.py serve` is the stand-in alone; `standin.py session PLAN.json` is what the tests start inside the container
(the stand-in, the gateway if wanted, then the program). The records the parser is tested on lie in
`tests/antigravity/`: those of two sessions with a model as the benchmark runs them now (`real`: fifteen minutes,
whole; `real_limit`: three minutes, ended at the time limit), of the earlier session with a model (`trial`), and of
stand-in sessions.
