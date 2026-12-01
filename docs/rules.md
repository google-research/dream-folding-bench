# The rules of the benchmark

What a session gets, what it may not use, how it is scored, which sessions are run a second time, and what a result
must state. The code enforces all of it; this page says what "it" is.

## The task

One agent session per target. The session gets the **full sequence** of one protein chain as the organisers of the
assessment released it, with no domain boundaries, and must leave **one model** of the whole chain, with all heavy atoms,
as `model.pdb` in its working directory. This is the official setting of CASP. The task text is the same for every
agent, model, dataset and setting but for the lines that say which data there is (`prompts/README.md`).

## Settings

| | closed-book | open-book | sequence-only |
|---|---|---|---|
| the Protein Data Bank as released **before the target's own release date** (`pdb/`) | no | yes | no |
| the dataset's sequence databases (`seqdb/`), older than its targets | no | yes | yes |
| search programs: HH-suite (hhblits, hhsearch ...), MMseqs2 | no | yes | yes |
| the Python package pyhmmer (HMMER as a library) | yes (nothing to search) | yes | yes |
| what it measures | what the model knows about this protein and about proteins | how well the agent uses data | what sequence data alone is worth: an ablation between the two |

Every run states its setting; runs of different settings are different tests and never share a cell of a table (a row
of the leaderboard holds the settings of one agent and model side by side).

Three things a session can import, stated so that nobody has to find them. In any setting: the Python package `pyhmmer`
(HMMER as a library; without a database it has nothing to search). In a run with the `physics` evaluator: OpenMM, the
library that evaluator computes its force-field energy with. Neither is a structure predictor. In a run with the
`rosetta` evaluator: PyRosetta, that evaluator's library (the session is given its place, `EVALUATE_PYTHONPATH_ROSETTA`),
and with it the whole Rosetta suite: a chain built from a sequence, side chains packed, a structure minimised and
relaxed. That is modelling software, so a run with `rosetta` gives its sessions more than a score and is another test
than a run without it. In the published runs with that evaluator the agents' own programs built, changed or wrote
structures with PyRosetta in 551 of the 1,060 sessions.

## What a session has, and what it may not use

| | |
|---|---|
| a terminal and Python with NumPy, SciPy, Numba, Matplotlib | yes |
| **the renderer** (`view/view.py FILE.pdb`): pictures of its own model from three sides with its contact map, and a text summary | yes |
| **the evaluator** (`evaluate/evaluate.py FILE.pdb`), if the run has one: `geometry` (stereochemical checks), `physics` (a force-field energy and a short relaxation, with OpenMM), `rosetta` (the Rosetta energy; an ablation). None of them knows the true structure | by the run: `--evaluator` |
| databases and search programs | by the setting |
| **structure predictors and protein language models; any neural network**, pretrained or trained in the session; any neural-network library | no: there is none in the session, and the task text forbids them |
| modelling software (Rosetta, MODELLER, I-TASSER, Biopython, DSSP) | no: not installed. What an agent needs, it writes. The one exception: a run with `--evaluator rosetta`, whose sessions can import PyRosetta (above) |
| the internet | no: the sandbox gives a session one network path, to its own model, and the gateway there refuses web tools |
| the experimental structure, any score, the scorer, other sessions | no: outside the sandbox. A session's directory is numbered, not named after its target. Its path carries the name of its run: by default the model, the agent program, the setting, and a word for the dataset that does not say where the targets are from. A name of your own (`--name`) should hold nothing a session is not to read. Under container isolation (below) none of them is in the session's container, and the session's directory is `/work` in every session of every run |

A session is isolated in one of two ways, chosen per run (`--isolation`) and stored with it; the table holds for both.
**`sandbox`**, the default and the way of the published results: the session is a process beside the benchmark's own,
and the kernel (Landlock and seccomp, `dfbench/sandbox/llsandbox.py`) lets it touch its working directory, a private
directory of its own, the data of its setting and one local port, and nothing else. **`container`**: the session runs in
a container of its own, which has no network (the one path to its model is a socket file), a read-only root and no
privilege, and holds nothing of what the last row names; inside that container the same sandbox confines the agent
program by the same rules, so there are two layers and both are always on. Three things a session can be given under
`container` only, because there they are the container's and not the machine's: pseudo-terminals, a readable `/proc`,
and a TCP port to listen on, whose number the program cannot name when it binds it and which nothing outside the
session reaches (the container has no network, and the session connects to the number of its gateway's port alone). An
agent program that needs one declares it in its description, and the records of its sessions say so
(`agents/README.md`). `docs/isolation.md` describes both ways in full: what stops what, what is trusted, and what
neither protects.

Limits of a session: its time (`--minutes`, 180 in the published results; the agent is told, and the session is ended
three minutes later); **one physical core** (two hardware threads) to itself; no file larger than 500 MB; a turn limit
for agent programs that take one (`--max-turns`, 400; the published 10-hour runs: 1500). Under container isolation also
the processes and threads a session has at a time: 4,096; and its memory, where the machine's settings give a limit
(`SESSION_MEMORY_GB`; none by default, and the published runs had none). A session whose program the kernel ends at
that limit has ended by its own doing.

A session is over when its agent program ends. Everything the session started is ended at that moment, whatever it did
to keep running (a background process, a daemon), and the `model.pdb` of that moment is the model: nothing computes on
after a session, on its time or on the next session's core. Under container isolation the session's container is
removed at that moment, with everything in it.

## Scoring

After the session, the `model.pdb` at the top of the working directory is compared with the experimental structure on
every official **evaluation unit** of the target (for CASP: the official domains), each superposed on its own: GDT_TS
(the primary metric) and TM-score with the TM-score program of Zhang and Skolnick, and all-atom lDDT. Residues
correspond by number, and every measure is taken over the residues of the reference, so what a model lacks counts
against it. **A target without a model scores zero on all its units, whatever ended the session**; no unit and no
target is ever left out of a mean. A model anywhere but at the top of the working directory is no model.

The model is the first chain of the file among the atom lines whose residue numbers the target's numbering has (a line
with another number is dropped first). What stands under another chain letter is not read. Its residues are taken
by their numbers, in whatever order the file has them, and the names the file gives them play no part in a score; a
line of an atom that cannot be read is passed over. A file that is no structure scores zero on every measure: one whose
CA atoms lie at fewer than four different places, as the atoms have them or as the TM-score program reads them from its
file (a coordinate too wide for its columns is another number there), and one that has more than 100 atoms in one
residue of the model's chain (a residue with an insertion code or with a number that the target's numbering does not
have, which no score takes, is not read). Where the TM-score program fails on a model or does not return within its
time (a minute for a unit of 100 residues, ten for the largest), GDT_TS and TM-score of that unit are zero, the lDDT,
which needs no program, stands, and the unit's line says what happened (`error`). None of the 4,977 final models of the
published runs has a second chain or a number that steps back.

What a model itself brings about is its score. A failure of the examiner's own while it scores is none: where the
machine has no memory or no room on its disk left, or the scoring program is ended from outside, the model is scored
again, three times in all, and if that fails every time the target has no lines yet: the run is not finished, and the
session is scored as it stands when the run is started again. The scoring program out of its time is told by how long
it had the processor: for less than half of its time, the machine was busy, and that is the examiner's own failure too;
for half of it or more, the model gave it that work, and its zero stands. Where the machine does not say how long, the
failure is taken for the examiner's own until the third start of the run at which it happens: then the zero stands, so
that no model keeps a run from being finished.

The lDDT here (`dfbench/scoring/score.py`, after Mariani et al. 2013) compares distances between atoms and nothing
else: of the pairs of atoms of different residues that lie within 15 Å of each other in the reference, the share whose
distance the model keeps to within 0.5, 1, 2 and 4 Å. It has no check of stereochemistry, so it does not ask whether
the atoms of a model form a chain, and a file that is no structure scores on it: with every heavy atom of the chain at
a random point on one sphere of 7.5 Å radius, the lDDT over the 75 units of CASP16 is 30.4 beside a GDT_TS of 6.3,
more lDDT than 11 of the 12 closed-book rows of the published table have. (The points are drawn at random: these are
the numbers of the file that `tests/test_documents.py` makes, and another draw gave 30.4 and 6.4.) lDDT is therefore
read beside GDT_TS, the primary metric, never alone. For other methods `dfb leaderboard --baselines` prints the lDDT
that their assessment published: the organisers' own computation and not a value of this code, so the two are not the
same measure.

The score of a run is the mean over the evaluation units of the dataset; the score of an agent and model in a setting
is the mean over its runs, given with the standard deviation over runs and the number of runs (`docs/results.md`).

## Sessions that are run a second time

A session that ended **without any model** is run once more, as a new session with the full time, and the second
result stands, in three cases:

1. **The infrastructure failed**: the connection to the model broke and the agent program gave up; the program
   never began (no closing record, and no call answered by its gateway); the gateway refused the agent program's
   own call for another model to compress its context; or the session was ended from outside (the machine ran out of
   memory, its container was removed, the Docker daemon stopped). A broken connection is one the agent program closed
   the session with. This is recognised for Claude Code and Gemini CLI, by their own words; for `mini`, the
   benchmark's own agent, whose closing record has Claude Code's form and says a failed connection in the same words;
   and for the Antigravity CLI, by the words it closed with when its endpoint could not be reached (seen without a
   model). Codex's closing record is read too, but only where it uses those words: no published Codex session ended
   this way, so its own words for a broken connection have not been seen. A closing record of Claude Code's form is
   read in the same way whatever program printed it: a record whose `type` is `result` and that says
   `"is_error": true`, with the words in `result` (the form `agents/README.md` states for a program read as
   `generic-json`; a failure that such a record says by its `status` alone gives the rule no words). For any other
   agent program the closing record is the last `end` event its parser gives (`dfbench/streams.py`), read by the same
   words. The words, in any writing of capitals: `API Error: terminated`, `fetch failed`, `ECONNRESET`,
   `socket hang up`, `Connection error` and `network issue connecting`; a closing record with other words for a lost
   connection is the agent's own end. Where a gateway of this code recorded how the calls ended, its own answer to a
   call it gave up on (`the model endpoint does not answer`, with the status 502) counts as these words: a program that
   is still there then closes with it, and not with them. A parser of one's own gives the error a program closed
   with as `error` of its `end` event, apart from the agent's last message, and an `end` event that only keeps the
   counts so far (`so_far`) is no closing record. An end from outside is the examiner's own record: under container
   isolation it asks Docker how the session's container ended. Under `sandbox` isolation there is no such record: a
   program that died of a kill the examiner did not send is marked so, and nothing follows from the mark, because a
   program can end itself that way.
2. **The provider's filter refused the session's last call** (a block of the prompt, not an answer of the model); this
   holds also for a session that was at its time limit then. The gateway's log decides it: the last answered call of
   the session carries `blocked`, which the gateway reads from the structure of the provider's answer.
3. **The provider's safeguard ended an answer of the model.** If the run names a fallback model
   (`--fallback-model`), the gateway serves it in the second attempt: some agent programs go on with another model of
   their own accord when a safeguard stops the one in use, and a gateway that serves the model under test only would
   end the session there. Calls to the fallback model are counted, and a result says what share of its sessions used it.

With a gateway of this code the session's own words decide none of this by themselves. Its closing record and its last
words are its own, so the gateway's log (`sessions/tNNN.trace/network.log`, which the session cannot reach) must show
the same. For a broken connection: that the endpoint failed a call (no answer in all the tries the gateway made, or an
answer that broke off), or that no call of a model was answered in the whole session (the program never reached its
endpoint, or left before the gateway had an answer: no command of the session can have printed the closing words then,
for a session's commands are its model's), or that the session's gateway had ended before the session did
(`gateway_gone` in its result, the examiner's own record); and not that the gateway turned requests away because the
session itself sent too many at a time. For the refused call for another model: that refusal. For a safeguard's stop:
that the provider ended an answer for that reason (`finish refusal`, `content_filter`, `SAFETY` and the like, read
from the structure of the answer). And in each case that no answer began after it. Without such a record the words
decide, as they did for the published sessions: for a program that has no gateway, and for the logs of the published
runs, which do not say how answers ended. A session that reaches its provider through the proxy has no such record
either: a broken connection is read from its words, and it is never run again as stopped by a safeguard, because
nobody on the examiner's side saw its answers.

A program that never began is told in the same way, by what the session cannot write. A program leaves no closing
record when it never began, but also when a command of its own session ends it (a kill, which passes inside the
sandbox, or an exit code), and a program whose output names no tool call (plain text, or records without one) has no
turn on record whatever its session did. So the gateway's log must show that no call of a model was answered in the
whole session: a program whose gateway answered a call had begun, and its end without a closing record is the agent's
own. A program without a gateway (one that calls no model, or one that reaches its provider through the proxy) never
began if it printed nothing at all: what a program printed is kept in the trace, where a session can add lines and
take none away. A tool call on record stands against it in every case. The logs of the published runs do not say how
answers ended: their sessions are classed as they were, as never begun where the record holds neither a closing
record nor a tool call. (A program that the examiner could not start at all is another case, and no session: the last
paragraph of this section.)

What the rule cannot tell is who made a call: a session that brings a filter's refusal or a safeguard's stop about
with a call of its own is run again like any other. So is one whose own call fails at its gateway (it fails at every
try for the 25 minutes the gateway keeps sending it, the provider answers every try that it is busy, or the endpoint
breaks an answer off), if its program then closes with the words of a broken connection. Nor can the rule tell, behind
the proxy, a program that never began from one that had printed nothing when a command of its session ended it: such
a session is run again. So is one whose program ended, without a closing record or a tool call, while the first answer
of its model was still passing: an answer that has not ended is no answered call in the log. Left out on purpose: a
session that had answers and whose program gave up waiting for a later one before the gateway did, or whose gateway
answered late. Its log names no failed call, and it is not run again.

Nothing else is run again: not a session that has written a model, not one that ran out of time, not one that the
limit on its memory ended, not a model's own refusal of the task, not an empty answer, not malformed tool calls, not a
provider's flag on the account, not a model file left in the wrong place, not an agent that ended its own program
after its gateway had answered a call. And nothing is run a third time: a session that `reruns.json` names, or whose
lines in units.jsonl carry `retry`, has had its second attempt.

For the published results this rule was applied in steps, partly by hand. The code applies it by itself, when a run's
sessions have ended, and classes the published sessions as they were handled (`tests/parity/test_rule_parity.py`): every
session that was run again after a safeguard's stop, after a filter's refusal that the gateway of its day recorded, and
after a failure of the infrastructure that the agent program reported. One decision of that time the code does not make
by itself: twelve sessions of Gemini 4 Carbon ended without a model, eleven of them at their time limit, while the
endpoint left calls unanswered and the agent program waited its thirty minutes for each; they were run again by hand,
away from that endpoint, and the published scores of that model hold these second attempts (open-book 46.6, 42.5
without them; closed-book 15.4, 14.8 without them). The code would leave such sessions at zero. Whoever runs the
benchmark can make the same decision, on record: `dfb run --name RUN ... --again TARGETS --why "..."` runs sessions of
a finished run a second time, within the rule's limits (only sessions without a model, only once), and writes the
reason beside the result; with `--env` the second attempt goes to another endpoint, which is recorded too. The command
names the run as it was made (its `--name` and its own `--targets`, `--subset` or `--shard`): where no run of that
name is there, where a target it names has no lines yet (unless its second attempt is booked and under way), or where
nothing says how the session of a target named with `--again` ended, it is refused and nothing is started. Every
other session that such a start begins (a second attempt by the rule; an attempt that was booked and cut) goes to the
endpoint on record for it, and the run says so in a line where that is not the command's. The tables
show such sessions apart, as run again by hand. The twelve of the published runs were recorded before there was such a
record: in the published tables they stand under `infrastructure` (`docs/results.md`, section 4).

The first results are kept: `units.before_retry_1.jsonl` is the run as it first ended, the first attempts stay beside
the second ones (`tNNN*.attempt1`), `repairs.jsonl` says what was replaced, why, and both scores, and
`dfb leaderboard --first-results` shows both. `--rerun none` switches the rule off.

A run that was stopped and is started again goes on from what its directory holds, and that is no second attempt. A
session that had ended by then is scored as it stands and never begun anew; the rule may still give it its second
attempt. A session that was under way begins anew with the full time, and what it left is put aside
(`tNNN*.attemptK`).

A session at which the examiner itself failed after the agent program had started has had its attempt. It stands as
ended, with the failure on record (`examiner_error` in the `result.json` of its trace, where `stop` is
`examiner error`; `after_session_errors` in its lines of the run), it is scored on what it left, and it is neither
begun anew at a later start of the run nor run a second time by the rule, whatever it printed last. Where the examiner
failed before the session's record was begun, there was no session: the target has no lines, the run is not finished,
and its next start begins that session.

A session whose agent program was never started is no session either. The record of what the program prints
(`raw.jsonl`) is begun right before the program is started; where the program then could not be started at all (the
kernel refused the examiner a process, the sandbox could not open the program or a directory the session is given, the
session's container never ran, the docker command did not reach Docker), or was ended unread because the kernel
refused the examiner the thread that reads it, the result of that start says so: `stop` in the `result.json` of its
trace is `not started`, and `not_started` says what showed it. Where only the words of the sandbox, of the session's
supervisor or of the first process of its container say that nothing was started, they count if the session's command
ended within a minute and its gateway saw no call. The target has no lines and no second attempt by the rule, the
other targets go on, and the run ends as not finished: it names the target and the reason, and `dfb run` ends with an
exit code that is not 0. Its next start puts aside what the failed start left (`tNNN*.attemptK`) and begins the
session, as often as it takes: nothing of it counts as zero. This is not the program that never began of the rule's
first case, which was started, left without a word before its gateway had answered a call, and is run once more.

## What a result must state

A number of this benchmark is a number for: the agent program, the model, the effort, the dataset, the setting, the
evaluator, the minutes of a session, the task text (its checksum), the way its sessions were isolated, and the number of
runs. All of them are stored with every run (`run.json`) and the leaderboard groups runs by them. Six more things are
stored with a run and are no part of the grouping: the version of the agent program, its description (a checksum of it
for every start), the provider, the rule for second attempts (`--rerun`), the turn limit (`--max-turns`) and the
fallback model (`--fallback-model`, `--fallback-always`). The leaderboard says so in a note under its table when the
runs of one row differ in any of the six. The last three
can move a score (the rule alone: Claude Fable 5.1, open-book, 24.9 as its published runs first ended and 49.7 as they
stand; `dfb leaderboard --first-results`), and runs that differ in them are averaged into one cell all the same, so a
result names all three. Beside the score a result says how many sessions delivered a model, how many were stopped by a
provider's safeguard or filter, how many were run again and why, and the share that used a fallback model.

## What the scores do not control

The databases a session can search are cut by date; what a model remembers from its training is not. The targets of
CASP16 have been public since the end of 2024, those of CASP12 since 2016: a model trained later may have seen the
structures or text about them. The closed-book setting measures how far that goes for a given model; it does not remove
it. Results on these datasets are measurements on public targets, not blind tests.

## Targets that are left out

Targets whose protein falls into the model providers' safeguard categories (viral surface proteins, toxins) are not in
the datasets, after a bio-safety review; each dataset's README says which and why. A session that a provider's
safeguard stops all the same is recorded as such and scored by the rule above.
