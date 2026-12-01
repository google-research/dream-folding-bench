# Results: what a run leaves behind, and what the numbers are

This page describes every file and field of a run directory, the exact definition of every number that
`dfb leaderboard`, `dfb table`, `dfb show` and `dfb curve` print, and how runs are grouped. The code is in
`dfbench/report/`; nothing in it writes into a run directory.

```
dfb leaderboard [RUNS_DIR ...] [-d DATASET [--subset NAME]] [--setting S] [--evaluator E] [--minutes M] [--isolation I]
                [--metric gdt_ts|tm|lddt] [--by GROUPING] [--first-results] [--baselines | --all-baselines]
                [--format text|md|csv|json] [--out FILE]
dfb table RUN1 RUN2 ... [-d DATASET] [--json]            runs side by side, with paired differences to the first
dfb show RUN [-d DATASET] [--json]                       one run: its test, every target, how each session ended
dfb curve RUN ... [--minutes 15,30,60] [-d DATASET] [--json]    the score over time
```

`RUN` is a run's directory, or its name under the runs directory (`-o DIR`; default `./runs`). `RUNS_DIR` is a directory
that holds runs, or a run's own directory. `-d DATASET` of the three commands about single runs names the dataset of runs
that recorded theirs by a path which leads nowhere on this machine (section 3, "The dataset of a board").

## 1. A run directory

`dfb run` writes `<runs>/<name>/`. Units of the scores: `gdt_ts`, `gdt_ha`, `lddt`, `lddt_ca` are 0 to 100; `tm` is 0 to 1.

```
run.json                     what was run (written at every start of the run)
run.lock                     held while a process makes the run; no content
targets.json                 {"t000": target, ...}: which session directory is which target
evaluate/                    the evaluator programs the sessions were given (runs with evaluators)
no_pdb/                      what a sequence-only session gets in place of the structure database
units.jsonl                  one line per evaluation unit: the scores, and how the unit's session went
summary.json                 run.json and a few totals, written when every target of a start is scored
reruns.json                  the targets whose session got a second attempt (written before the attempt starts)
units.before_retry_K.jsonl   units.jsonl as it was before the K-th pass of second attempts
repairs.jsonl                one line per pass of second attempts: what was replaced, why, both scores
units_rescored.jsonl         written by `dfb rescore`: the units scored again
sessions/tNNN                the workspace as the session left it (model.pdb at its top, if it wrote one)
sessions/tNNN.private        home, configuration and temporary files of the agent program (the session's own to write)
sessions/tNNN.trace          the examiner's record of the session, with the log of its gateway
fleet.json, worker.log       only in runs made through `dfb fleet`: the node, the code version, the command the run was
                             started with there, when, the checksum of what was brought home; and what the worker printed
sessions/tNNN.scored.pdb     the model as it was scored: model.pdb with the residue numbers of the references
sessions/tNNN*.attemptK      an earlier attempt at that target, put aside whole and never continued
```

`NNN` is the place of the target in the dataset. A target keeps its directory through every start of the run.

A workspace holds links to what its session could read besides its own files: `view`, `evaluate`, `pdb`, and one per
sequence database under `seqdb/`. In a run under `sandbox` isolation they name the places on the examiner's side. In a
run under `container` isolation they name the places inside the session's container (`/opt/dfb/tools/view`,
`/tools/evaluate`, `/data/pdb`, `/data/seqdb/<name>`), which was removed when the session ended: on the examiner's side
these links lead nowhere, or to whatever lies under the same path there, and the examiner follows none of them.

### run.json

| field | meaning |
|---|---|
| `name` | the run's name, which is its directory |
| `dataset` | the dataset: a name under `datasets/`, or the path that was given |
| `dataset_md5` | checksum of the dataset's `set.json` when the run started |
| `setting` | `open-book`, `closed-book` or `sequence-only` |
| `harness` | the agent program: the name of its description (`agents/<name>/agent.json`) |
| `harness_version` | the first line of what the program prints for `--version`, at the last start of the run. Under container isolation it is the program of the session image that is asked, in a container as a session gets it |
| `harness_file` | the agent's description as it was loaded at the last start |
| `harness_md5` | the checksum of `harness_file` without its `about` texts, at the last start: what tells one description of an agent program from another |
| `model` | the model id given to the agent program |
| `provider`, `api` | where the model's calls went, and the kind of endpoint used |
| `effort` | the reasoning effort given to the agent program. For a program that takes none (no `{EFFORT}` in its description) this is the default word, which the program never sees; `result.json` then has null |
| `evaluators` | the evaluators the sessions could call, in order; `[]` for none |
| `minutes` | the time a session was told it has; it is ended three minutes later |
| `turns` | the turn limit, for agent programs that take one |
| `isolation` | how the sessions were isolated: `sandbox` or `container` (`docs/isolation.md`) |
| `container` | only in a run under container isolation: `image` (the session image the sessions' containers were made from), `image_id` (the id of that image on the machine, which is a checksum of its content), `exceptions` (what the agent's description had its sessions given that the sandbox alone refuses: `listen`, `proc`, `pty`; `[]` for none), `memory_gb` (the most memory a session's container may use, the machine's setting `SESSION_MEMORY_GB`; null for no limit) |
| `prompt_md5` | checksum of the task text before a target is filled in |
| `data` | what the sessions had: `pdb` (a sentence, or null), `seqdb` (names), `search_programs` (true or false) |
| `endpoint_env` | the settings the gateway took its location and tier from. In a run made by `dfb merge`: those of its parts where all had the same, and null where they differ (each record of `start_records` has its part's). A second attempt that went elsewhere has its own in `reruns.json`; so has every second attempt of a run whose record names none (null), and every one that a start with `--again` makes in a run whose record has no such field (a run made by earlier code: that start leaves the record without one, where the plain command writes the endpoint of its own start into it) |
| `fallback`, `fallback_always` | models the gateway served besides the one under test in second attempts (or always) |
| `rerun` | the rule for second attempts: `paper` or `none`. The rule of the last start |
| `shard` | `[i, n]` if the run is part i of n of the targets, else null |
| `parts` | only in a run made by `dfb merge`: the names of the runs it was put together from. It stays when the merged run is started again (a session of it run again by hand) |
| `targets_planned`, `units_planned` | how many targets and units the run was started for |
| `started`, `starts` | Unix time of the first start, and of every start |
| `start_records` | one record per start, in the order of `starts`: `t` (when it began) and what may differ from one start of a run to the next, as that start had it: `harness_version`, `harness_md5`, `code`, `bench_version`, `rerun`, `file_limit`, `isolation`, and under container isolation `image_id` and `memory_gb`. The fields of the same names at the top of run.json are those of the last start. Of a start made by code that did not keep this, the record holds the time alone. In a run made by `dfb merge`: the records of its parts, each with `part` and, where the part's record names one, with the `endpoint_env` of that part |
| `shared_cores` | false: every session had a physical core of its own |
| `file_limit`, `session_threads` | the largest file a session could write, in bytes (at the last start); hardware threads of a session |
| `bench_version`, `code` | the version of this code, and the build or commit that made the run, at the last start |
| `target_set`, `databases` | as the earlier form wrote them: the dataset; false for closed-book, true otherwise |

### units.jsonl

One line per evaluation unit. The lines of one target are written together when its session has ended and is scored, in
the order in which sessions ended. What belongs to the session is the same on every line of the target. If a unit stands
twice, the last line counts.

| field | level | meaning |
|---|---|---|
| `unit`, `target` | unit | the evaluation unit and its target |
| `length` | target | length of the target's sequence |
| `gdt_ts`, `tm` | unit | GDT_TS and TM-score of the final model on this unit (TM-score program, normalised by the reference) |
| `gdt_ha` | unit | GDT_HA from the same program call |
| `lddt`, `lddt_ca` | unit | all-atom lDDT and CA-only lDDT, times 100. This lDDT compares distances between atoms and has no check of stereochemistry: a file that is no structure reaches about 30 on it (section 4, "Scores") |
| `model` | session | true if a regular file `model.pdb` was at the top of the workspace when the session ended |
| `atoms_per_residue` | session | heavy atoms per residue of the final model (6.5 or more counts as an all-atom model) |
| `versions` | session | how many versions of `model.pdb` were kept during the session |
| `versions_scored` | session | only where not every kept version was scored after the session (`dfbench/run.py`: at most 200, spread over the session, the last among them, within a time): how many were |
| `best_version_gdt_ts` | unit | the largest GDT_TS of any version on this unit |
| `minutes` | session | wall-clock minutes from the start of the agent program to its end |
| `turns` | session | turns as the agent program counts them (for a Claude Code session that printed several closing records: their sum); else, and where the program's word is no number, the number of tool calls seen |
| `cost_usd` | session | what the session cost, as the program reported it or computed from its token counts and list prices (section 4, "Sessions": Cost); null if neither. A program's word that is no number counts as none |
| `stop` | session | how the session ended, as in its `result.json` (below): `ended`, `time limit` or `no closing record`, and the names this code has besides (`loop check`, `memory limit`, `killed from outside`, `examiner error`). Never `not started`: a target whose agent program was never started has no lines |
| `ending` | session | why it ended, in the terms of the rule for second attempts: `model`, `infrastructure`, `filter`, `safeguard`, `agent` |
| `retry` | session | only on lines of a second attempt: its reason (`infrastructure`, `filter`, `safeguard`; `by hand` for a decision of whoever ran the benchmark, `dfb run --again`) |
| `fallback_calls`, `model_calls` | session | only if the session called a fallback model: those calls, and all its calls |
| `last` | session | the first 160 characters of the session's last words, if it left no model |
| `safeguard` | session | a mark set at run time: the gateway's log showed the provider's filter refuse the session's last call (`blocked`), or the rule for second attempts gave the session the ending `safeguard`. In a run of the earlier form: `blocked`, or the last words held `safeguard`, `flagged for possible` or `biological risk`, also where they were the agent's own. The tables do not use it (section 4, "Sessions") |
| `error` | unit | the scorer's error if the model could not be scored on the unit: the TM-score program failed on it or did not return in its time, or the scorer cannot read the file (more atoms in one residue of the model's chain than any protein has). GDT_TS, GDT_HA and TM-score are then 0; the lDDT, which needs no program, is computed where the file could be read, and is 0 where it could not. The tables say how many such units a run has (section 4, "Scores"). A failure of the examiner's own while it scores (the machine refused a process or memory, a disk was full) writes no line: the target stays undone and is scored at the next start of the run (`dfbench/run.py`) |
| `after_session_errors` | session | only if a step after the session failed (scoring the versions, pruning): what failed |
| `class` | unit | the unit's class, if the dataset has classes |
| `session` | session | the session directory, `tNNN` |
| `setting`, `provider`, `harness`, `model_name`, `target_set`, `databases`, `evaluators` | run | copies from run.json (`evaluators` joined by commas, `none` if empty) |

A unit of a target without a model is in the file with `gdt_ts` 0, `tm` 0, `lddt` 0.

### summary.json

`run.json` without `harness_file`, and: `targets`, `units` (lines of units.jsonl), `gdt_ts_mean`, `gdt_ts_median`,
`tm_mean`, `tm_median`, `lddt_mean` (over all lines; absent where a line has no lDDT, which only a merge of runs of the
earlier form gives), `targets_without_model`, `all_atom_models`, `sessions_stopped_by_safeguard` (the run-time mark),
`minutes_median`, `cost_usd` (sum, rounded to a whole number), `sessions_run_again` (targets; only where a session was
run again), `units_with_error` (the unit lines with an `error`, where there are any). The commands on this page read
none of it: they compute from units.jsonl. A run has it while every target of its last start is scored: a start that
finds one of its targets without lines removes it before a session begins, one that takes lines out of units.jsonl
for second attempts removes it before the first of them begins, and it is written anew when every target of the start
is scored (a run without it counts as not finished: `dfb merge`, the fleet). A start that names only some of the
targets of a run writes it when those are scored, also where others have no lines yet: its `targets` is then smaller
than its `targets_planned` (`dfb merge` asks the lines too, the fleet the number of units). A start that finds a
target without lines removes the summary before it is on record itself (targets.json, run.json): cut at any point,
such a start leaves no summary of an earlier start beside a record that names its targets. A run can so be without
a summary though every target on its record is scored (a start that was cut right after it removed the summary, or
between its last line and its summary): the next start writes it.

### Second attempts: reruns.json, units.before_retry_K.jsonl, repairs.jsonl

`docs/rules.md` says which sessions get a second attempt. `reruns.json` is `{target: {"kind", "why", "t", "kept",
"recorded"}}`: the reason (`infrastructure`, `filter`, `safeguard` or `by hand`), its sentence, when, the name of the file that
keeps the run as it was, and whether the line in `repairs.jsonl` is written; and `endpoint_env`, the settings the
attempt's gateway takes, where the attempt goes to another endpoint than the one the run's record names (one by hand
with `--env`, or from a shell that names another location or tier, or none where the record names one), and for every
second attempt where the record names no endpoint (a merged run whose parts were made at different endpoints; a run
made by earlier code, at a start with `--again`). Whichever start begins the attempt takes its endpoint from there. A
target whose lines carry `retry` has had its second attempt whether or not `reruns.json` names it (a run of the earlier
form has no such file): it gets no further one. `units.before_retry_1.jsonl` is the whole units.jsonl as the run first
ended. A line of `repairs.jsonl`: `{"t", "retry": "second attempt", "targets", "why": {target: "<kind>: <sentence>"},
"gdt_ts_before": {target: [per unit]}, "gdt_ts_after", "run_mean_before", "run_mean_after", "kept"}`, and
`"endpoint_env": {target: settings}` for the targets whose entry in `reruns.json` names an endpoint (one without a
setting, `{}`, is an endpoint too: the gateway's default). In a run made by `dfb merge` the lines are those of its
parts, each with `part` (the name of the part); `run_mean_before` and `run_mean_after` of such a line are the part's
means, not the run's. The first attempt's directories stay as `tNNN.attempt1`, `tNNN.private.attempt1`,
`tNNN.trace.attempt1`, `tNNN.scored.pdb.attempt1`.

A run that is started again after an interruption continues with the targets not yet scored. A session that had ended
by then (its trace holds `result.json`) and was not scored yet is scored as it stands and never begun anew; the rule
may still give it its second attempt. A session that was under way begins from nothing; what it left is put aside as
`.attemptK` too.

### units_rescored.jsonl

Written by `dfb rescore RUN`: the lines of units.jsonl with `gdt_ts`, `tm`, `gdt_ha`, `lddt`, `lddt_ca` computed again
from the kept models, and `gdt_ts_recorded` (what the run had). `error` is the rescoring's own: where the TM-score
program failed on a model, the line has GDT_TS, TM-score and GDT_HA 0 beside an lDDT that is a measure, and says why.
The command prints one record per run (`run`, `units`, `largest_gdt_ts_difference`, `gdt_ts_mean`, `lddt_mean`; where
lines have `error`, `units_with_error`, and where some of them are of units the run had scored without one, `failed`:
how many) and ends with exit code 1 where a run has `failed`. A failure of the examiner's own (no process, no memory, a
full disk, the program killed or out of its time on a busy machine) is tried again as for the lines of a run; where it
stays, the command ends with the reason and writes nothing for that run. A reference structure that is not on the
machine ends the command before a model is scored, with the units that lack one. A model that the run itself could
not read and recorded as zero with its `error` (a file that is no structure, or one its session left unreadable) is
that zero here too: it counts under `units_with_error`, not under `failed`. A record of the run that cannot be read
(run.json, targets.json, a line of units.jsonl) ends the command with a sentence that names it, before a model is
scored; so does a line whose unit has no session in targets.json or is no unit of the dataset.

### sessions/tNNN.trace

| file | content |
|---|---|
| `result.json` | the session's closing record (below) |
| `versions.jsonl` | one line per scored version of the model (every kept version, or 200 spread over the session where it kept more): `{"file", "t" (seconds since the program started), "minute" (t / 60, one decimal), "units": {unit: GDT_TS}, "gdt_ts" (mean over the target's units), "tm"}` |
| `models/` | every version of `model.pdb`: `vNNN.pdb`, `vNNN.scored` (renumbered for the scorer), `index.jsonl` `{"file", "name", "t", "bytes", "atoms"}` |
| `raw.jsonl` | every line the program printed: `{"t", "line"}`. What a session prints is bounded on the examiner's side (`dfbench/session.py`): a very long line is kept cut, with `cut`, and the file ends with a note at the size a session's own files may have |
| `events.jsonl` | the same as a timeline that does not depend on the program: `{"t", "kind", ...}`, kind = `say`, `think`, `tool`, `result`, `retry`, `end`, `other` (an `other` event with `reader` is a line the program's reader failed on) |
| `files/` | every version of the `.md` and `.txt` files at the top of the workspace: `NAME.vNNN`, `index.jsonl`. No link is followed. The versions are kept within a budget per session: one that was passed over leaves a gap in the numbers, and the line of the next kept one says how many (`passed_over`) |
| `evaluations/` | every report an evaluator gave the session: `NNN.txt`, `index.jsonl` `{"file", "t", "bytes", "first", "complete"}` |
| `evaluations_all/` | the report of every evaluator except physics on every version, made after the session: `vNNN.txt`. They are made on the examiner's side with the Python of the sessions: a run under container isolation on a machine that has none leaves them out, and says so |
| `workspace.jsonl` | once a minute: `{"t", "files", "bytes"}` of the workspace, with `"whole": false` where that is not all of it (what lies more than 64 directories down is not counted; nor what a walk that was itself refused something did not reach) |
| `network.log`, `port` | the log of the session's gateway (one line per request: below) and the gateway's address |
| `net/`, `relay` | only while a session under container isolation is under way: the directory its container has as `/run/dfb`, with the socket to its gateway (`net/gateway.sock`; `docs/models.md`) and the file of the session's environment (`net/env.json`, for the examiner's account alone), and the file by which the relay behind that socket says that it listens. `net/` is there for a session whose agent program calls no model too. Both are taken away when the session ends: the trace of a finished session is the same under both isolations |
| `pruned.json` | only if large files were removed after scoring (`--prune-mb`), from the workspace or from the private directory: which (a file of the private directory by its path from the workspace, `../tNNN.private/...`), and their sizes. Gemini CLI's own record of a session's chat, which the tables read, is never removed; where an earlier version of this code removed it, the tables do not know whether that session ended on an empty answer |

A version is kept when the content of `model.pdb` has changed, the file is a regular file of at most 20 MB, and it holds
at least 20 `ATOM` records. The workspace is looked at every four seconds. (`atoms` in `models/index.jsonl` counts the
`ATOM` records that begin a line after the first: a file whose first line is one counts one fewer. No score uses it.)

`result.json`:

| field | meaning |
|---|---|
| `ok` | the program's closing record says success; without one: exit code 0 and not ended by the time limit |
| `final` | the final text of the closing record, else the last thing the agent said |
| `minutes`, `turns`, `cost_usd` | as in units.jsonl |
| `cost_from` | `the program`, `token counts and list prices`, or null |
| `tokens` | the program's own record of its token use; its shape differs from program to program. A copy made by `dfb publish` with this code holds of it the numbers under their names, and nothing else |
| `exit_code` | exit code of the program. A program that a signal ended has minus the signal's number under `sandbox` isolation; under `container` it has 128 plus that number, as the first process of its container reports it. A session that the examiner ended at the time limit has -9 under both |
| `stop` | `time limit` if the session was ended at its limit, or if its agent program ended by itself because the session's time was over and said so in its closing record (`mini` does, and a program read as `generic-json` whose closing record says `"subtype": "time_limit"`; the three programs of the published results have no such record and run into the limit); `ended` if there is a closing record or the exit code is 0; else `no closing record`. Besides (`dfbench/session.py`): `loop check` if the program ended itself by its own loop check and said so; `memory limit` if the kernel ended the program at the limit on memory the session was given; `killed from outside` if the program died of a kill the examiner did not send (a mark and no more: a program can end itself that way); `examiner error` if the examiner itself failed at the session after the agent program had started (the run level writes this result, with `examiner_error`); `not started` if the agent program was never started (with `not_started`: what showed it): there was no session, the target has no lines, and the next start of the run begins it (`docs/rules.md`). `dfb show` counts the sessions with `time limit` as "at the time limit" |
| `harness`, `model`, `provider`, `api` | as the run |
| `effort` | as the run; null if the agent program takes none |
| `isolation` | how the session was isolated: `sandbox` or `container` |
| `container` | only under container isolation: `image` (the session image its container was made from), `image_id` (the id of that image, which is a checksum of its content), `exceptions` (what the session was given that the sandbox alone refuses, as the agent's description declared it: `listen`, `proc`, `pty`; `[]` for none), and where the machine sets a limit on a session's memory `memory_gb` (with `out_of_memory` if the kernel ended a process of the container for memory). `image`, `image_id`, `exceptions` and `memory_gb` stand in run.json too |
| `blocked_calls`, `blocked` | only if the gateway's log shows calls the provider's filter refused: how many, and the reason of the last call if that one was refused |
| `fallback_calls`, `model_calls` | only if the session called a fallback model |
| `also_calls`, `model_calls` | only if the session called a model that its agent program itself needs besides the one under test (`gateway.also_models` in the agent's description): those calls, and all its calls |
| `ending`, `ending_reason`, `attempt` | added when the session is scored: the ending as in units.jsonl, its sentence, 1 or 2 |
| `not_kept` | only where the bounds on what a session prints and keeps left something out of the trace or of this record: what, and how much (`dfbench/session.py`) |
| `ended_from_outside` | only for a session in a container that ended by neither its program's doing nor the examiner's (the machine ran out of memory, its container was removed, the Docker daemon stopped): what Docker reported. The rule for second attempts takes such a session for a failure of the infrastructure |
| `not_started` | only where `stop` is `not started`: what showed that the agent program was never started (the examiner could not start the session's command, or what reads it; Docker has no record that the session's container ran, or its command did not reach Docker at all; the sandbox, the supervisor or the first process of the container said that it starts nothing, at once and before the session's gateway saw a call) |
| `examiner_error` | only where `stop` is `examiner error`: the examiner's own failure at this session, which had begun. Such a result holds no `minutes`, `turns`, `cost_usd`, `cost_from`, `tokens` or `exit_code` (null); what says who ran is as in any result (`harness`, `model`, `effort`, `provider`, `api`, `isolation`, and `container` under container isolation) |
| `gateway_gone` | true, and only there, where the session's gateway (in a container: or the relay to it) had ended before the session did: the program's calls then failed, and the gateway's log has no line that says why. The rule for second attempts takes this record for that line: a session without a model whose program then closed with the words of a broken connection is run again (`docs/rules.md`) |

### sessions/tNNN.private

`home/`, `cfg/`, `tmp/`: home, configuration and temporary files of the agent program, with the program's own record of
the session. Everything here is the session's to write; nothing the examiner decides by lies here.

The session's gateway keeps its `port` file and its log in the trace (`sessions/tNNN.trace/network.log`), which the
session cannot reach. Its first line is `gateway starts: {...}` (the gateway, the models it serves, the form of the
log). Then one line per request (`HH:MM:SS  12.3s POST /path -> 200, N bytes`), with `, blocked REASON` where the
provider's filter refused the call, `, finish REASON` where an answer ended in another way than the ordinary one
(`refusal`: a safeguard's stop) and `[fallback model]` where a fallback model was served. Requests that were refused get
at most 600 lines a minute; what is beyond is counted in one line. (Runs of the earlier form have both files in
`tNNN.private`, and their log has neither the first line nor `finish`.) The commands on this page read `network.log` and
the agent programs' chat records only to count; they print nothing from them.

What lies in `tNNN.private` is read as the examiner's watch reads a workspace (`dfbench/report/sessions.py`): no link is
followed at any level below that directory, nothing is waited for (a pipe under the name of a file is passed over), only
a plain file is read, and of it a bounded piece: of a chat record the last 64 MB at most. Of the directory of one session
as a whole, all its files together, at most 64 names are opened (files and directories), 132 MB read and 4 MB of them
parsed as records (`sessions.ALLOWANCE`); what lies beyond is not looked at. A session that leaves a link, a pipe, a file
without end or any number of files there changes nothing but what the tables say of that session itself.

## 2. The earlier form of a run directory

The published runs were made by the code this benchmark grew from. Their directories have the same layout with fewer
fields. Every command reads both forms; the differences are handled in `dfbench/report/runs.py` and `sessions.py`.

| the earlier form | how it is read |
|---|---|
| run.json has no `setting` | from the task text: the checksum `prompt_md5` is looked up among the task texts of the published runs (`PUBLISHED_TEXTS`: the six kinds of run in `results/published`, open-book and closed-book) and the texts this code gives the dataset's settings. If it is none of them: `databases` false is closed-book, true is open-book. The earlier form wrote `databases` true for every setting with data, so a run of that form is read as sequence-only only where its task text is the one this code gives that setting; no published run is |
| run.json has no `dataset` | `target_set`; a run without that too belongs to the one dataset that has all its targets |
| run.json has no `isolation` | `sandbox`: every run made before there was container isolation, the published runs among them, was isolated that way |
| units.jsonl has no `lddt`, `gdt_ha`, `lddt_ca` | from `units_more.jsonl` (written after the run), else from `units_rescored.jsonl` where its `gdt_ts_recorded` equals the unit's `gdt_ts`. A run with neither has no lDDT; `dfb rescore` makes the second file |
| `started` is the last start, not the first; no `starts` | used only to tell which gateway a run had (section 4, "Sessions") |
| targets.json numbers the targets of the run itself from `t000` | everything that reads a run joins by target and unit, never by `tNNN`. `dfb run` finds the session of a target by the target's place in the dataset: a start that names a target which such a run numbers otherwise, or whose number another target has there, is refused before anything is written (the run is not continued with it, and no session of such a target is run again) |
| one run in two directories with different targets | the parts count as one run (section 3) |
| a session was replaced by the session of another run | `repairs.jsonl` has a line with a sentence as the reason; `retry` on the unit lines names that run; there is no `reruns.json` |
| runs were repaired before they were called finished | `units.before_repair_1.jsonl` is then the run as it first ended; the replaced sessions have no line in `repairs.jsonl` and are found by their kept attempts (section 4, "Sessions") |
| units were scored again after the run, in place (one published run, `gemini31pro_gp_dboff_r3`: the two units of T1298, whose model the scorer of that day could not read and recorded as 0) | `rescored.jsonl` has one line per target: `{"t", "target", "session", "why", "before": {unit: [GDT_TS, TM-score]}, "after": {unit: [GDT_TS, TM-score]}, "kept"}`. `units.before_rescore_K.jsonl`, named by `kept`, is the whole units.jsonl as it stood before, and the unit lines that were scored again carry `"rescored": true`. Nothing reads the three: the units count as they stand. Scoring a unit again is no second attempt of its session, so `--first-results` shows the same value. This code scores no unit again in place: `dfb rescore` writes beside the run (`units_rescored.jsonl`). Of the three, the copy of that run in `results/published` holds the kept file and the marked lines; a copy made with this code holds `rescored.jsonl` too |
| no `ending`, `provider`, `session`, `class`, `fallback_calls` in units.jsonl; no `provider`, `api`, `ending`, `attempt`, `fallback_calls` in result.json | not needed: the outcome of a session is decided from its records, a fallback model from the gateway's log |
| no `dataset_md5`, `data`, `turns`, `rerun`, `shard`, `fallback`, `code`, `bench_version`, `targets_planned`, `units_planned` in run.json | not known for these runs. A run.json without `bench_version` is taken as the earlier form |

A copy of a run without its sessions (`dfb publish`) is read like the run. What needs the sessions' own records is then
taken from the copy's `sessions.jsonl`: `dfb publish` writes `outcome`, `fallback`, `again` and `restarted` of every
session there (`dfbench.report.sessions.lines(run)`), decided from the full run; the last words of a session without a
model as the run gives them (`last`: up to 400 characters, where the unit line has 160); and how many attempts it had
(`attempts`: the one that stands and those kept beside it). A copy without the first four shows `-` in the columns that
need them, which means not known; one without `last` shows the words of the unit line. Of every session that the run's
targets.json names, a copy holds the scores of its versions (`versions.jsonl`) where the run has them, also where it
holds no closing record of that session (`dfb publish` leaves out one that is half written or nested too deep): the
score over time of a copy is that of its run.

Of what an agent program said of itself, a copy made with this code holds what is a number: `turns` and `cost_usd`
where they are numbers (else null), and of the token record (`tokens` in `result.json` and `sessions.jsonl`) the numbers
under their names, at most three levels deep and 64 in all. The record is the program's closing record, any JSON of any
size: copied whole, it carried a session's own text into a copy.

The notes of a run are the texts that whoever made it, or the code for them, wrote about it: `why` and `note` in
`repairs.jsonl`, `reruns.json` and `rescored.jsonl`, and the `about` texts of `run.json`. A copy has them word for word,
unless it was made with `dfb publish --reword OLD NEW`: then it holds `reworded.json`, `{"about", "reworded": [{"file",
"field", "places", "now"}]}`, which names every file and field in which words of a note were replaced, in how many
places, and the words that stand there now. Nothing but notes is ever reworded, and a rewording after which the tables
would read another reason in a `why` (section 4, "Run again, by reason") is refused.

## 3. How runs are grouped

**Which directories are runs.** Under each given directory, every directory that holds a `run.json`, at most two levels
down. Directories whose name begins with `.` or `_` are not looked into. A directory with a run.json and no units.jsonl
is listed under "Not read" with the reason. So is a run in which a score is no number (a GDT_TS, TM-score or lDDT in
units.jsonl or in a kept first result that is `NaN`, a word, an integer too large to be a number, or missing where it
must stand): it is named with the file and the unit, and the other runs are read.

**What stands beside the scores.** The minutes, the cost and the turns of a session, the atoms per residue and the
number of versions of its model are used as numbers: summed, compared, printed. The cost and the turns are the agent
program's own word. A value among these that is no number (a text, a list, `NaN`, a negative or an absurdly large one)
is taken as not recorded: it is in no sum and no median, it is shown as `-`, and the run stays in the tables, since its
scores are the examiner's. A note under the table names the run, the field and the targets (`no_numbers` in the JSON
output). In the same way `dfb curve` leaves out a record of `versions.jsonl` whose minute or score is no number, and
says how many.

**The test.** What a run tested is read from its run.json, never from its name: agent (`harness`), `model`, `effort`,
dataset, setting, `evaluators`, `minutes`, the checksum of the task text, and how its sessions were isolated
(`isolation`; `sandbox` where a run.json does not say). Runs that agree in all nine are the same test. Six more things
are stored with a run, say what was run and are not part of the test: the version of the agent program
(`harness_version`), its description (the command line, the environment and the settings files its sessions are started
with: `harness_md5`, a checksum of `harness_file` without its `about` texts; a row gives the first eight characters),
the provider the model was reached through, the rule for second attempts (`rerun`), the turn limit (`turns`) and the
fallback model (`fallback`, `fallback_always`). Runs that differ in them stand in one cell and are averaged; a row whose
runs differ in one of them says so in a note under the table, with every value its runs have (`agent_versions`,
`descriptions`, `providers`, `rules`, `turn_limits`, `fallbacks` of a row in the JSON output). The note names a row by
its model and, where other rows of the board have the same model, by what tells them apart there: the agent program and
the columns in which they differ (effort, evaluators, time limit, task text, isolation). For the version, the
description and the rule every start of a run counts (`start_records`), not the last alone. A run that recorded no
checksum of its description, or none of the last three, as the published ones, has `not recorded` there: nothing is
worked out from `harness_file`, which is the description of a run's last start (VERSIONS.md says in which published
runs the descriptions differ).

**Rows and cells.** A row of the leaderboard is one agent, model, effort, list of evaluators, time limit, task text and
isolation. Its settings stand side by side; each is a cell, and the runs of a cell are the same test. A task text is
"standard" when its checksum is that of the text this code gives the dataset, setting and evaluators; runs with any
other text form rows of their own, marked with the first eight characters of the checksum. The isolation is named where
a board holds runs that were not made in the sandbox: in a column of its own where the rows differ in it, in the line
above the table where all are of one kind. A board of sandbox runs alone, as the published runs are, does not name it.

**One run.** A run directory that holds every evaluation unit of its dataset is one run. Directories of the same test
that hold different targets and together every unit are the parts of one run, and count as one run: runs started with
`--shard I/N` or with different `--targets`. Parts with a `shard` record are put together only with parts of the same
N. Parts named `RUN_partIofN`, as job files and the fleet name them, go with the other parts of their own `RUN` first,
where those hold every unit, and before that with those of their own `RUN` in the same directory (two machines give the
parts of one command the same names); all other parts (named by hand) are put together in the order of their names. A run made by
`dfb merge` names its parts in `parts`; those directories are not counted again beside it. Where all of them are there,
the merged run is read from them (a session that was run again in a part after the merge is known there alone), unless
a session of the merged run itself was run again after the merge (`dfb run --name RUN --again ...`): a unit line of it
is then of a second attempt that its part does not have, and the merged run's own directory is read.

**The same run twice.** Two directories with the same test, the same `name` and `started` in run.json and the same
scores of every unit are one run (a copy made by `dfb publish` beside the run it was made from). It is counted once,
from the directory that holds the sessions' records, and the other is named below the tables.

**Two runs of one name.** The same command on two machines gives two runs the same default name. Found together (two
runs directories given, or one that holds a directory per machine) they are two runs, and each is named with the
directory it lies in: `NAME [DIRECTORY]`. So is a run with a part whose name a part of another run has too, whole or
not: a half that is listed alone says whose half it is.

**Runs that are not complete.** A run, or a set of parts, that does not hold every unit is never counted in any mean.
It is listed below the table with the units it has, its GDT_TS over those units, and, in the present form, whether it
was started for these targets only or has units that are not scored yet.

**A subset.** With `-d DATASET --subset NAME` the board is over the units of a named subset of the dataset's targets
(`datasets/<name>/subsets.json`). A run then counts when it holds every unit of the subset, and every number is over
those units.

**The dataset of a board.** One board per dataset found; `-d` gives one. The units and targets are those of the
dataset on this machine. A run whose dataset is not here is listed under "Not read". A run that recorded its dataset by
a path which leads nowhere here (a dataset of one's own on another machine; `~/...` in a copy, where `dfb publish` took
a home directory out) is a run of the dataset whose `set.json` has the checksum the run recorded (`dataset_md5`): the
one named with `-d`, else one under `datasets/`. `dfb table`, `dfb show` and `dfb curve` take `-d` for the same purpose.
A counted run whose `dataset_md5` differs from the dataset here is named in a note.

`--setting`, `--evaluator` (`none`, or a comma-separated list), `--minutes` and `--isolation` leave out the runs of
every other kind.

## 4. The numbers

### Scores

- **A unit's scores** are stored when the session is scored (`docs/rules.md`, "Scoring"). They are used as stored;
  nothing is rounded before a mean.
- **The score of a run**: the mean over the evaluation units of the dataset, each unit once. A target with four units
  weighs four times a target with one. The units of a target without a model are in the mean with 0.
- **The score of a cell**: the mean over its runs of their scores; the sample standard deviation over the runs
  (divisor n - 1; none for one run); the number of runs. Printed `mean ± deviation (runs)`, GDT_TS and lDDT with one
  decimal, TM-score with two.
- **lDDT** of a cell is over the runs that have an lDDT for every unit. If that is fewer runs than the cell has, their
  number stands beside it; if none, `-`. The measure is this benchmark's own all-atom lDDT (`dfbench/scoring/score.py`;
  `docs/rules.md`, "Scoring"): it compares distances between atoms and has no check of stereochemistry, so it does not
  ask whether the atoms form a chain. A file that is no structure reaches about 30 on it (every heavy atom at a random
  point of one sphere, over the 75 units of CASP16, beside a GDT_TS of about 6: `docs/rules.md` has the measurement),
  which is more than 11 of the 12 closed-book rows of the published main table have. lDDT is read beside GDT_TS, never
  alone; every table that shows the column says so under it.
- **Units whose scoring failed.** A unit line with an `error` holds a GDT_TS and a TM-score of 0 that are no score of a
  model: the examiner could not score what the session left. Its lDDT, which needs no program, is the scorer's where the
  TM-score program failed and the file could be read, and 0 where the file could not be read. The unit is in every mean
  as the line has it. A note under the table names the runs that have such units and the units (`scoring_errors` in the
  JSON output); `dfb show` marks the target and gives their number, `dfb table` gives it per run.
- **Average**: (open-book score + closed-book score) / 2 of the ranking measure, where a row has both.
- **Rank**: by the open-book score of the measure named with `--metric` (default GDT_TS), best first. Rows without an
  open-book score follow without a number, ordered by their sequence-only score, then their closed-book score. If no
  row has an open-book score, the table is ranked by the first of sequence-only, closed-book that has scores.
- **`--first-results`**: the same mean for the runs as they first ended. Every unit is taken from the earliest kept
  file that has it (`units.before_repair_1.jsonl`, `..._2`, then `units.before_retry_1.jsonl`, `..._2`), and as it
  stands if no kept file has it. For a run in which nothing was run again this is the run as it stands. A run of the
  earlier form in which a session was run again has no lDDT of its first state (its kept files hold none). With
  `--metric lddt` the first-ended value of a cell is then over its other runs: their number stands beside it where that
  is not every run of the cell, and `-` where no run has one.

### Scores by class (`--by GROUPING`)

A grouping divides the targets or the units of a dataset into classes (`datasets/<name>/groups.json`, section 5). The
rule is the grouping's own:

- level `target` (CASP16 `template availability`): the score of a target in a run is the mean over its units; the score
  of a class in a run is the mean over the targets of the class, each target once.
- level `unit` (CASP12 `class` and `track`): the score of a class in a run is the mean over the units of the class.

The cell is the mean over the runs of the class's score. One table per setting; the column `all` is the score of the
cell. The measure is the one named with `--metric`. A run has a score of a class only where every unit of the class has
a value: a run that stored lDDT for some of its units has none for the classes of the others, as it has none over all
units.

### Reference predictors (`--baselines`)

Published scores of other methods on the same units, from the file the dataset names as `baselines`. A predictor's
score is the mean over the units of the board for which the file has a value, and that number of units is printed
(`73 of 75`). lDDT is published on a scale of 0 to 1 and shown times 100. With `--by`: the same rule as above, over
the targets or units it has. These scores are the organisers' own (for CASP: GDT_TS by LGA), not this benchmark's
scorer's, and the methods did not work under this benchmark's rules. Their lDDT in particular is the one their
assessment published and not the measure of the runs' lDDT column, which checks no stereochemistry: the two columns are
not to be read against each other, and the table says so.

Which predictors are shown is the dataset's `baselines_shown` (section 5): for CASP16 the best group among those with a
first model for every unit, AlphaFold 3 and ColabFold; for CASP12 the five best servers with a first model for every
unit and the five best human groups with one for every unit of the targets open to all groups. `--all-baselines` shows
every group that meets those conditions.

### Sessions

A session is one target of one run. Per cell, over all its runs:

- **Sessions**, **With model**: the targets, and those whose line has `model` true.
- **Stopped, Declined, Empty.** Decided when the table is made, by one function for every session
  (`sessions.outcome`), from the session's `result.json`, the log of its gateway and the agent program's own record:
  1. *stopped*, with or without a model: a provider's safeguard or filter ended the session, by what the examiner's side
     recorded of it. `result.json` has `blocked` (the gateway saw the provider's filter refuse the last call); or the
     gateway's log, where it says how answers ended (its first line names the form), shows an answer that the provider's
     safeguard ended (`, finish REASON` with one of the reasons of `run.STOPPED_BY_SAFEGUARD`) and no answer that began
     after it; or, with such a log, the session was given the ending `safeguard` or `filter` when it was scored. The log
     is read as the rule for second attempts reads it (`run.ending`). The session's last words decide nothing there: they are its
     own, and a session that only writes `biological risk` at its end is not stopped. A session without a gateway (an
     agent program that calls no model, or one that holds its own key and goes through the proxy) is never counted as
     stopped: nobody on the examiner's side saw an answer of its model. Only where a gateway's log does not say how
     answers ended, as in the published runs, are the last words read: the session is stopped if they contain one of
     `safeguards flagged`, `gateway serves`, `flagged for possible`, `biological risk`.
  2. otherwise, if the session ended by itself (`ok`, `stop` = `ended`) more than five minutes before its time limit,
     the last record of the model in Gemini CLI's chat file is looked at. If it has no content, no tool call and fewer
     than 16 output tokens, the session ended on an *empty answer*. Three of the published runs had a gateway that
     did not log a filter's refusal (runs of the earlier form started before `BLOCKS_RECORDED_FROM`); there such a
     record with reasoning tokens counts as *stopped*.
  3. *declined*: no model, not stopped, and the last words contain one of the phrases in `sessions.DECLINES`
     ("can't provide", "cannot help", "I must decline", ...).
  4. *empty*: no model, an empty answer by step 2, not stopped, not declined.
  The mark `safeguard` in units.jsonl is not used.
- **Rest**: the score of a run over the units of the targets whose session was neither stopped, declined nor empty;
  then the mean over the runs.
- **Run again, by reason**: sessions that were replaced by a second attempt, counted once per replacement.
  Present form: the targets in `reruns.json` and `repairs.jsonl`, by their recorded reason; where a directory has
  neither file, by the `retry` of the unit's own line. Earlier form: every target of every line of `repairs.jsonl`,
  the reason from its sentence (one that names the fallback model: `safeguard`; one that names a filter or a safeguard
  otherwise: `filter`; anything else: `infrastructure`); and every kept attempt `tNNN.trace.attemptK` beyond those
  lines that has a `result.json`: `infrastructure` (the earlier form repaired runs before it called them finished, and
  wrote no line for that). Any other kept attempt is a session that was begun again after an interruption, or what a
  start of the run left that could not start the agent program (`stop` = `not started`): counted apart (`restarted` in
  the JSON output; `dfb show` says "begun again"), not as a rerun. `by hand` is counted where it is on record, which the present
  form writes (`dfb run --again`). The twelve sessions of the published runs that were run again by a decision made by
  hand (`docs/rules.md`) were recorded before there was such a record: their sentences in `repairs.jsonl` are read like
  every other of the earlier form, and in the published tables they stand under `infrastructure`.
- **Fallback**: sessions that called a fallback model: the gateway's log of the session holds `[fallback model]` (the
  log in the trace; in a run of the earlier form, and only there, the one in the session's own directory); without the
  log, `fallback_calls` on the unit line. A row is marked `‡` when this is 5% or more of the sessions of all its cells
  together.
- **Minutes**: the median over the sessions that have a value; 0.0, a session that ended within seconds, is one.
- **Cost**: for each run the sum of the `cost_usd` its sessions recorded; then the mean over the runs that recorded
  any. Beside it, how many sessions have a record, where that is not all. Nothing is estimated. Agent programs that
  report no cost have none, unless their closing record names all four token counts that a cost is worked out from
  and `dfbench/prices.json` lists the model (`docs/models.md`); Codex sessions have none. A cost that is no number
  counts as not recorded ("What stands beside the scores", section 3).

`-` in these columns means that the run directory does not hold what the number needs.

### dfb table

Over the evaluation units that every given run has (parts of one run given together are one run): mean and median
GDT_TS, mean TM-score, mean lDDT, and the paired difference to the first run: for every common unit its GDT_TS minus the
first run's; the mean of these differences, and their standard error (sample standard deviation / square root of the
number of units). No unit is left out for how its session ended. Of each run as a whole, whatever units the other runs
have: the number of its units, its targets with a model, its all-atom models (`atoms_per_residue` 6.5 or more); where a
run holds units that are not in every run, the line above the table says so. Below the table: what each run tested
where the runs are of different tests, how many of the common units of a run carry an error of the scoring, and what
stands beside its scores and is no number.

### dfb show

The run's test with how its sessions were isolated (under container isolation also the session image and the exceptions
the sessions were given), its scores over the units of its dataset that it has, the totals of the sessions as in the
leaderboard, and one line per target: the mean of GDT_TS, TM-score and lDDT over the target's units, whether there is a
model, atoms per residue, versions, minutes, turns, cost, `stop`, how the session ended (stopped by a safeguard or filter,
declined by the model, empty answer; else `no model` with the run's own `ending`; `[scoring error]` where a unit of the
target carries one), the reasons it was run again, and its score before that. Below the table: what is no number beside
the scores, and the last words of the sessions without a model, each on one line of at most 200 characters. `--json`
adds the scores of every unit.

### dfb curve

The score over time, from `versions.jsonl`:

- the score held by a unit at minute m is the GDT_TS of the last version of the model written at or before m (by its
  `minute`), and 0 if there is none;
- the curve of a run at m is the mean of that over the units of its dataset;
- runs of the same test are also averaged, minute by minute, over the runs that are complete.

`final` is the score of the run. It can differ from the last point: a session is ended three minutes after its time
limit, and a version written in those minutes is not held at the limit. A run that is not complete is shown over the
units it has and is in no mean. Default minutes: 15, 30, 60, 90, 120, 150, 180, then every hour up to the time limit
(the hours of its first week, where a limit is longer), and the limit itself.

A session whose unit lines say that versions were kept (`versions` above 0) and whose `versions.jsonl` is not in the
directory (a copy of the scores alone, a merged run without the parts its sessions are links into) counts 0 as well,
which is too low: the command says below the table how many such sessions a run has (`sessions_without_versions` in
the JSON output). A copy made by `dfb publish` has these files.

## 5. Files the tables read besides the runs

- `dfbench/models.json`: model id to the name shown and the organisation; `_agents` does the same for agent programs.
  What is not listed is shown by its id.
- `datasets/<name>/groups.json`: `{grouping: {"about", "level": "target" | "unit", "order": [classes],
  "of": {target or unit: class}}}`. CASP16: `template availability`, per target, with the best hit behind each class
  (`best_hit`) and the search and the rule in `about`. CASP12: `class` (the organisers' class of a unit) and `track`
  (`all groups`: the unit's target was open to human groups and servers; `server only`). If the file names no `class`
  and the dataset's description has `classes`, `--by class` uses the field of `set.json` named there, per unit.
- The baselines file, named by `baselines` in `datasets/<name>/dataset.json`: `{"groups": {code: {"name", "kind",
  "units": {unit: [values]}}}, "columns": [...]}`. The values are in the order of `columns` (default `gdt_ts`, `tm`,
  `lddt`); null where nothing was published.
- `baselines_shown` in `dataset.json`: a list of `{"group": code, "name": the name shown}` for one group, and
  `{"best": N, "kind": K, "units": {grouping: class}}` for the N best groups (of that kind, if given) among those with a
  value for every unit (of that class, if given), ranked by their mean GDT_TS over those units.

## 6. Output

`--format text` prints the tables; `md` the same as Markdown tables; `csv` one line per row and setting (`kind` =
`row`; with `--first-results` also the first-ended value and the number of runs it is over, `first_<measure>` and
`first_<measure>_runs`), per reference predictor (`baseline`) and per run that is not complete (`incomplete`); `json`
everything that was computed, unrounded: per dataset `rows` (each with `settings`: the cells, with `per_run` values,
`first`, `by`, `sessions`), `baselines`, `incomplete`, `inside` (parts of merged runs), `copies` (a run found twice),
`other_dataset_version`, `no_numbers`, `scoring_errors`, and `not_read` for what could not be read. `--out FILE` writes
the output to a file.

Names, versions and last words in these outputs are the words of agent programs and sessions. In the text forms (`text`,
`md`, `csv`, and what `dfb show`, `dfb table` and `dfb curve` print) every character that a terminal would act on
instead of showing it (the escape character and the other control characters, the characters that turn the direction of
a line) is printed as `?`, or as a space if it is one: no text of a session moves a cursor or rewrites a row. JSON keeps
every character, each such one as its `\uXXXX` escape.
