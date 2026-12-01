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
"""One run of the benchmark: every target folded once by one agent session, then scored.

    summary = run(name, agent="claude-code", model="claude-fable-5-2", dataset="casp16", setting="open-book")

SETTING (the official CASP setting). Each target is folded ONCE from its FULL sequence, with no domain boundaries, by one
agent session; the one model is scored on every official evaluation unit of the target with the official TMscore program
(GDT_TS, TM-score) and with lDDT; a target without a model scores 0 on its units. What a session has to work with is the
setting of the run:
    open-book       the PDB as released before that target's own release date, the dataset's sequence databases, the search programs
    closed-book     no database of any kind and no search program: what the model knows and what it can compute
    sequence-only   the sequence databases and the search programs, but no structure database
No specialised protein folding model in any setting: the session's Python has no neural-network library, the task forbids
structure predictors and protein language models, and the session has no network path except to the model that runs it.

COMPUTE. Every session has one physical core to itself (cores.py), so runs are comparable.

ISOLATION. What stands between a session and everything it must not reach is chosen per run (docs/isolation.md):
    sandbox         every session is a process of the examiner, confined by the kernel sandbox: the way of the published results
    container       every session runs in a container of its own, with the same kernel sandbox inside it (needs Docker and the
                    session image: `dfb doctor --isolation container`)
It is part of what a run is: recorded with the run, and a run of the same name under the other isolation is another test.

Nothing of the scoring reaches a session: sessions get a sequence only, and their directories are numbered (t000, ...).

SESSIONS RUN AGAIN (the rule of the published results, `rerun="paper"`). A session that ended without any model is run
ONCE more, and the second result stands, in three cases: the infrastructure failed (the connection to the model broke and
the agent program gave up, or the program never began); the provider's filter refused the session's last call; the
provider's safeguard ended an answer of the model (then, if the run names a fallback model, the gateway serves the agent
program's own fallback to it in the second attempt, and its share of the calls is recorded). Nothing else is run again
(a model's own refusal, an empty answer, malformed tool calls, a model file in the wrong place, the time limit), and
nothing a second time. The run as it first ended stays in `units.before_retry_1.jsonl`, the first attempts stay beside the
second ones as `tNNN*.attempt1`, and `repairs.jsonl` says what was replaced and why.

A RUN THAT IS STARTED AGAIN (it was stopped or killed, or the machine went down) goes on from what its directory holds;
that is no second attempt. A target whose lines are in units.jsonl is done. A session that had ENDED and was not yet
scored (its trace holds result.json, which a session writes last) stands: it is scored as it is and never begun anew;
the rule may still give it its second attempt. A session that was under way is put aside whole (`tNNN*.attemptK`) and
begun anew with the full time, never continued.

A FAILURE OF THE EXAMINER'S OWN is no session's score. Where a model cannot be scored because the machine refused a
process or memory, a disk was full, or the scoring program was killed or ran out of its time, the scoring is tried
again; where it keeps failing the target gets NO lines, the others go on, the run ends as not finished and says so, and
its next start scores the session as it stands. (A model that cannot be read is the session's own doing: zero, with
the error in its lines, and the summary counts such lines. So is a model that kept the scoring program working for its
whole time; and, where nothing says who kept the program from returning, at the third start at which it happens: no
model keeps a run from being finished.) A session at which the examiner itself failed after the agent program had
started stands, with the failure on record, and is not begun anew.

A SESSION WHOSE AGENT PROGRAM WAS NEVER STARTED is no session. The kernel refused the examiner a process, the sandbox
could not open the program or a directory the session is given, the session's container never ran: the result of the
session says so (`stop`: `not started`, and in `not_started` what showed it; session.py). Its target gets NO lines, the
others go on, the run ends as not finished and says why, and its next start begins the session: what the start that
failed left is put aside (`tNNN*.attemptK`), and is never read as a session that ended. (Read as one, it stood in the
run at zero for good, and the run counted as finished.)

Files: <runs>/<name>/units.jsonl (one line per evaluation unit), summary.json, run.json (agent, model, provider, setting,
limits, checksum of the task text), targets.json (which directory is which target), sessions/tNNN (the workspace as the
session left it) and sessions/tNNN.trace (session.py: everything the session printed and did, every version of its model
and of its text files, and versions.jsonl: the score of every version, or of two hundred spread over the session where
it kept more). docs/results.md describes every field.
"""
import builtins
import fcntl
import glob
import hashlib
import json
import os
import re
import shutil
import signal
import statistics
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from . import __version__
from . import agents
from . import config as C
from . import cores
from . import datasets
from . import providers
from . import session
from . import tasktext

RERUN = ("paper", "none")
ISOLATIONS = ("sandbox", "container")                # how a session is isolated (session.py, container.py); a run without the record is of the first
# The words with which an agent program closes a session whose connection to the model failed (the last: the Antigravity
# program's, for an endpoint it could not reach).
CONNECTION = ("api error: terminated", "fetch failed", "econnreset", "socket hang up", "connection error", "network issue connecting")
# The words with which this code's gateways answer a call that the endpoint left unanswered in all their tries (a 502:
# sandbox/gateway_*.py). A program closes with them beside the status, and not with the words of a broken connection;
# ending() takes them for those where the gateway's log says how calls ended, and so must show that call.
GAVE_UP = "the model endpoint does not answer"
# How a gateway's log names an answer that the provider's safeguard ended (`, finish REASON`): the Anthropic interface's stop
# reason, the OpenAI interfaces' finish reason, the Gemini interface's finish reasons for content the provider does not give out.
STOPPED_BY_SAFEGUARD = ("refusal", "content_filter", "SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "IMAGE_SAFETY", "IMAGE_PROHIBITED_CONTENT", "MODEL_ARMOR")
# What follows a session is bounded, so that no session keeps a worker of its run for hours after it has ended. The final
# model is always scored. Of the versions of the model (the trace keeps one whenever the file changes), at most VERSIONS are
# scored and given to the evaluators: spread over the session, the last among them. No published session kept more than 175.
VERSIONS = 200
VERSIONS_SECONDS = 1800          # the longest the scoring of a session's versions may take, and again the evaluators' reports on them
# A model whose scoring fails by the examiner's own doing (examiners_own) is scored again: so many times in all, a pause
# before the second time and three times that pause before the third. No published run recorded such a failure.
SCORE_TRIES = 3
SCORE_WAIT = 10.0
# The one such failure that a model can bring about as well as a busy machine: the scoring program does not return within
# its time (TIMED_OUT: how the scorer says so in a unit's `error`). The scorer says how long the program had the
# processor (LATE): for half of its time or more, the model gave it that much work, and its zero stands at once; for
# less, the machine was busy with other things. Where the scorer does not say, and the program does not return at so
# many starts of a run, the scorer's result stands too, so that no model keeps a run from ever being finished.
TIMED_OUT = "the TM-score program did not return within"
LATE = re.compile(re.escape(TIMED_OUT) + r" (\d+) s \(it had the processor for (\d+) s of them\)$")
NOT_SCORED_STARTS = 3


def evaluate_dir(run_dir, evaluators):
    """The directory a session gets as `evaluate/`: the caller and the evaluators of this run, nothing else."""
    out = os.path.join(run_dir, "evaluate")
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    for name in ["evaluate"] + list(evaluators):
        shutil.copy(os.path.join(C.PACKAGE, "evaluators", name + ".py"), os.path.join(out, name + ".py"))
    os.chmod(os.path.join(out, "evaluate.py"), 0o755)
    return out


def no_pdb_dir(run_dir):
    """What a session of the sequence-only setting gets as `pdb/`: a directory with one note and no structure."""
    out = os.path.join(run_dir, "no_pdb")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "README.txt"), "w") as f:
        f.write("This session has no structure database: no Protein Data Bank entry, no sequence of one.\n")
    return out


def fold(workdir, rec, text, minutes, agent, model, effort, who, cpus, dataset, setting, evaluators=(), evaluate=None, provider=None, fallback=(),
         turns=C.TURNS, no_pdb=None, start_gap=None, gateway_env=None, isolation="sandbox", run_label=None):
    """One agent session on one target. -> (path of model.pdb or None, result of the session).
    text: the task text of the run (tasktext.task_text), before the target is filled in. setting: what the session has to
    work with (see above). evaluators: names of the evaluators the session may call (evaluators/README.md), in the directory
    `evaluate`; () = none: the agent judges its model by what it can work out itself. isolation: how the session is isolated
    (ISOLATIONS); run_label: under `container`, what the containers of this run's sessions are found by (run_label())."""
    names = (workdir, workdir + ".private", workdir + ".trace", workdir + ".scored.pdb")
    if any(os.path.lexists(d) for d in names):                           # an earlier attempt at this session (a run that was interrupted, a session
        # that is run again). If its examiner died without ending it (a kill, the machine's memory), its agent program and its
        # gateway may still be alive, on the core this session is about to get: they are ended first.
        session.sweep(workdir + ".private")
        _end_gateway_of(workdir)
        k = 1                                                            # put aside under one number, never continued: no session starts with the
        while any(os.path.lexists(f"{d}.attempt{k}") for d in names):    # files, notes or time of another
            k += 1
        for d in names:
            if os.path.lexists(d):
                os.rename(d, f"{d}.attempt{k}")
    prompt = tasktext.fill(text, rec, minutes, min(C.CORES, len(cpus)))
    ro = dict(view=C.VIEW)
    if setting == "open-book":
        ro.update(datasets.seqdb(dataset), pdb=datasets.pdb_view(dataset, rec["release_date"]))
    elif setting == "sequence-only":
        ro.update(datasets.seqdb(dataset), pdb=no_pdb)
    rx, env = [], {}
    if evaluators:
        ro["evaluate"] = evaluate
        rx = [evaluate] + [d for n in evaluators for d in C.EVALUATORS[n]["rx"]]
        env = {"EVALUATE_PYTHONPATH_" + n.upper(): C.EVALUATORS[n]["pythonpath"] for n in evaluators if C.EVALUATORS[n]["pythonpath"]}
    res = session.run(agent, model, prompt, workdir, ro=ro, minutes=minutes, effort=effort, turns=turns, who=who, cpus=cpus,
                      search_tools=setting != "closed-book", rx=rx, more_env=env, provider=provider, fallback=fallback, start_gap=start_gap,
                      gateway_env=gateway_env, isolation=isolation, run_label=run_label)
    return model_of(workdir), res


def model_of(workdir):
    """The model a session left: `model.pdb` at the top of its workspace, a file of its own (a link is none). -> its path, or None."""
    model_file = os.path.join(workdir, "model.pdb")
    return model_file if os.path.isfile(model_file) and not os.path.islink(model_file) else None


def never_started(res):
    """Does this result of a session say that its agent program was never started (session.py, NOT STARTED: `stop` is
    `not started`, and `not_started` says what showed it)? Then there was no session: it has no score, it does not
    stand as a session that ended, and its target stays undone until a start of the run can begin it."""
    return isinstance(res, dict) and res.get("stop") == "not started"


def _ended(workdir, booked=False):
    """The result of the session of this workspace, if that session had ENDED when an earlier start of the run was cut
    before its lines were written: session.run() writes result.json into the trace as the last thing it does, when the
    session is over. -> its result, or None: no session of this workspace has ended.
    Such a session stands: it is scored as it is and not begun anew; the rule may still give it its second attempt.
    (Begun anew, a session that had delivered its model was replaced by a new one, and nothing in the run's records
    said so: a worker that was stopped while it scored the sessions that had just ended at their time limit.)
    booked: a second attempt of this target is on the books (reruns.json). Then the first attempt, which ended and was
    scored, lies in the workspace until the second begins, and is the session to be REPLACED: only a second attempt
    stands. It is told by the `attempt` that a result gets when its session is scored (one() in run()); before that, by
    the first attempt, which ended too and was put aside when the second began (fold())."""
    try:
        with open(os.path.join(workdir + ".trace", "result.json")) as f:
            res = json.load(f)
    except (OSError, ValueError):                                        # (none; or one that was being written when the run was cut: that session is begun anew)
        return None
    if not isinstance(res, dict) or not os.path.isdir(workdir):          # (a copy of the run without its workspaces: what the session left is not here to be scored)
        return None
    if never_started(res):                                               # (the record of a start that failed: no session has ended here, and this start begins it)
        return None
    if not booked:
        return res
    if "attempt" in res:
        return res if res["attempt"] != 1 else None
    return res if glob.glob(glob.escape(workdir) + ".trace.attempt*/result.json") else None


def _end_gateway_of(workdir):
    """End a gateway that still stands for the session of this workspace (its command line names the session's port file)."""
    ports = {os.path.join(workdir + ".trace", "port").encode(), os.path.join(workdir + ".private", "port").encode()}
    for x in os.listdir("/proc") if os.path.isdir("/proc") else []:
        if x.isdigit() and int(x) != os.getpid():
            try:
                with open(f"/proc/{x}/cmdline", "rb") as f:
                    words = f.read().split(b"\0")
                if b"--port-file" in words and ports & set(words):
                    os.kill(int(x), 9)
            except OSError:
                continue


def _write(path, text):
    """A file of a run is replaced as a whole: written beside, then given its name, so that a kill leaves the old content or the new."""
    tmp = f"{path}.tmp.{os.getpid()}.{threading.get_ident()}"
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _rows(path, mend=True):
    """The lines of a units file. A last line that does not parse was being written when the run was killed: it is taken
    out of the file (its target is then scored again from what its session left), and counted. -> ([row], lines dropped).
    mend=False: the file is only read (a start that may yet be refused writes nothing)."""
    try:
        with open(path) as f:
            lines = f.read().split("\n")
    except OSError:
        return [], 0
    rows, bad = [], 0
    for line in lines:
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except ValueError:
            bad += 1
    if bad and mend:
        _write(path, "".join(json.dumps(r) + "\n" for r in rows))
    return rows, bad


def _settle(run_dir, had):
    """Bring the files of a run in line with its book of second attempts (reruns.json), whatever a kill left undone.
    A second attempt is booked first, then the run as it first ended is kept (units.before_retry_K.jsonl), then the lines
    of the booked targets are taken out of units.jsonl so that they are folded once more. Each step is one replacement of
    a file; this function repeats, in order, those that are not done. -> nothing."""
    units = os.path.join(run_dir, "units.jsonl")
    waiting = {t: h for t, h in had.items() if not h.get("recorded", True)}
    for kept in sorted({h.get("kept") for h in waiting.values() if h.get("kept")}):
        if not os.path.exists(os.path.join(run_dir, kept)) and os.path.exists(units):
            _write(os.path.join(run_dir, kept), open(units).read())      # (its booked targets still have their first lines: they are taken out below)
    rows, _ = _rows(units)
    first = [r for r in rows if r["target"] in waiting and not r.get("retry")]
    if first:
        try:                                                             # the summary of the run as it stood goes first: with lines taken out the run is not
            os.remove(os.path.join(run_dir, "summary.json"))            # finished, and a start that was cut here left a summary that said more than the lines held
        except OSError:
            pass
        _write(units, "".join(json.dumps(r) + "\n" for r in rows if not (r["target"] in waiting and not r.get("retry"))))


def atoms_per_residue(model):
    """Heavy atoms per residue of a model: about 4-5 = backbone only, about 7-8 = all atoms."""
    res, atoms = set(), 0
    with open(model, errors="replace") as f:
        for line in f:
            if line.startswith("ATOM") and line[76:78].strip() != "H" and not line[12:16].strip().startswith("H"):
                atoms += 1
                res.add(line[21:26])
    return round(atoms / len(res), 2) if res else 0.0


def renumber(model, positions, out):
    """The agent numbers residues 1..L along the sequence it was given; the scorer wants the target's own numbering."""
    with open(model, errors="replace") as f, open(out, "w") as g:
        for line in f:
            if line.startswith(("ATOM", "HETATM")):
                try:
                    k = int(line[22:26])
                    if not 1 <= k <= len(positions) or positions[k - 1] is None:
                        continue
                    line = line[:22] + "%4d" % positions[k - 1] + line[26:]
                except ValueError:
                    continue
            g.write(line)
    return out


def score(model, rec, out):
    """-> {evaluation unit: {"GDT_TS", "TM_score", ...}} of a model against each unit of its target (zeros without a model).
    Whatever fails on a unit is a zero with `error`. (The code of the published results, word for word; the lines of a run
    are made with score_for_a_run(), which tells a failure of the examiner's own from the model's doing.)"""
    from .scoring.score import evaluate
    scored = renumber(model, rec["numbering"], out) if model else None
    res = {}
    for u in rec["units"]:
        s = dict(GDT_TS=0.0, TM_score=0.0)
        if scored:
            try:
                s = evaluate(scored, u["reference_path"], u["ranges"])
            except Exception as ex:
                s = dict(GDT_TS=0.0, TM_score=0.0, error=repr(ex)[:200])
        res[u["unit"]] = s
    return res


class NotScored(Exception):
    """A model could not be scored, by a failure of the examiner's own and at every try (score_for_a_run()): it has no score yet."""


class NotStarted(Exception):
    """The agent program of a session was never started (never_started()): there was no session, and its target has no lines yet."""


def examiners_own(failure):
    """Is this failure of the scoring the examiner's own, and not the doing of the model that was scored? failure: what
    score() keeps of it in `error` (the exception as Python writes it, which begins with the name of its kind), or the
    exception itself. The examiner's own: the kernel refused a process or memory, a disk was full, a reference could
    not be opened, the scoring program was killed from outside or ran out of its time on a busy machine. None of these
    says anything about the model. Written down as its score, they turned the models of sessions that had ended into
    zeros (a neighbour on the machine had used up its processes), and no later start of the run scored them again.
    What a model itself brings about stays its own: a file that cannot be read as a structure, and a scoring program
    that fails on what it was given (it ends with a code, or by a signal of its own)."""
    text = failure if isinstance(failure, str) else repr(failure)
    kind = text.split("(", 1)[0].strip()
    if kind == "CalledProcessError":
        return text.startswith(f"CalledProcessError(-{int(signal.SIGKILL)},")      # (ended from outside: a kernel short of memory ends a process this way)
    late = LATE.match(text)
    if late:                                                             # out of its time with the processor for less than half of it: the machine's doing, not the model's
        return 2 * int(late.group(2)) < int(late.group(1))
    known = getattr(builtins, kind, None)
    return kind == "TimeoutExpired" or text.startswith(TIMED_OUT) or (isinstance(known, type) and issubclass(known, (OSError, MemoryError)))


def score_for_a_run(model, rec, out, tries=None, scorer=None):
    """score() for the lines of a run: a failure of the examiner's own (examiners_own) is no score of the model. The model
    is then scored again, `tries` times in all (default: SCORE_TRIES; SCORE_WAIT says how long between them), and if it
    fails every time NotScored is raised, with what failed. Everything else is as score() gives it: zeros without a
    model, a zero with `error` on a unit where the model's own doing made the scoring fail. The model's own file that
    cannot be opened is the session's doing too, and is raised as it is.
    The NotScored that is raised has `stands`: the scorer's own result of the last try where nothing failed but that the
    scoring program did not return in its time and the scorer did not say whose doing that was (_out_of_time()); else None.
    scorer: what gives the result of one try, called as score() is (default: score(); rescore() gives _as_scored)."""
    try:
        from .scoring.score import TMSCORE_BIN
    except ImportError as ex:                                            # (asked before a run starts: `dfb doctor`; a run started without that check)
        raise NotScored(f"the scorer cannot be loaded ({ex}): it needs numpy and scipy in the examiner's Python (`dfb setup`)")
    tries, failed, stands = max(1, SCORE_TRIES if tries is None else tries), None, None
    for k in range(tries):
        if k:
            time.sleep(SCORE_WAIT * 3 ** (k - 1))
        if model and not os.path.exists(TMSCORE_BIN):                    # (no waiting makes it come)
            raise NotScored(f"the scoring program is not here ({TMSCORE_BIN}): dfbench/scoring/build.sh builds it, `dfb setup --yes` copies it out of the image")
        try:
            res = (scorer or score)(model, rec, out)
        except OSError as ex:
            if isinstance(ex, PermissionError) and ex.filename == model:
                raise
            failed, stands = repr(ex), None                              # (the copy with the target's numbering could not be written: a full disk)
            continue
        own = [str(s["error"]) for s in res.values() if s.get("error") and examiners_own(str(s["error"]))]
        if not own:
            return res
        failed, stands = own[0], res if all(x.startswith((TIMED_OUT, "TimeoutExpired(")) and not LATE.match(x) for x in own) else None
    never = NotScored(f"its model could not be scored in {tries} tries: {' '.join(failed.split())[:200]}")
    never.stands = stands
    raise never


def _out_of_time(trace, never):
    """A model that has no score because the scoring program did not return within its time, at every try, and nothing
    says whose doing that was (never: the NotScored of score_for_a_run(), with the scorer's result in `stands`). A busy
    machine does that; so can a model, and one that did it at every start kept its run from ever being finished. The
    starts at which it happened are counted in the session's trace (not_scored.json). -> the scorer's result at the
    NOT_SCORED_STARTS-th such start: then it stands as the model's own. Before that, and for every other failure of the
    examiner's own, `never` is raised again."""
    if getattr(never, "stands", None) is None:
        raise never
    note = os.path.join(trace, "not_scored.json")
    try:
        with open(note) as f:
            n = int(json.load(f)["starts"]) + 1
    except (OSError, ValueError, KeyError, TypeError):
        n = 1
    if n < NOT_SCORED_STARTS:
        _write(note, json.dumps(dict(starts=n, why=str(never))))
        raise NotScored(f"{never} (start {n} of this run at which that happened: at start {NOT_SCORED_STARTS} the scorer's result stands, zero for the program's measures)")
    return never.stands


def versions_kept(trace):
    """The lines of a trace's index of model versions (trace/models/index.jsonl: one line per version the session's watch
    kept), in the order they were written; [] for a trace without one."""
    try:
        with open(os.path.join(trace, "models", "index.jsonl")) as f:
            return f.read().splitlines()
    except OSError:
        return []


def spread(n, most=None):
    """Which of the n versions a session kept are worked on after it, and in which order. -> their places (0: the first
    version). At most `most` of them (default: VERSIONS), spread evenly over the session, the last and the first among
    them. The order leaves what is done spread over the session wherever the work is cut off: the last version, the
    first, the one in the middle, the middles of the two halves, and so on."""
    k = min(n, max(1, VERSIONS if most is None else most))
    places = [n - 1] if k == 1 else sorted({round(i * (n - 1) / (k - 1)) for i in range(k)})
    order, spans = [len(places) - 1] + [0] * (len(places) > 1), [(0, len(places) - 1)]
    while spans:
        lo, hi = spans.pop(0)
        if hi - lo > 1:
            order.append((lo + hi) // 2)
            spans += [(lo, order[-1]), (order[-1], hi)]
    return [places[i] for i in order] if n > 0 else []


def _chosen(lines):
    """The versions of a session's model that are worked on after it: -> the line of the index of each, in the order of
    spread(), until the time for them is used (VERSIONS_SECONDS, counted from the first one; the first one, which is
    the last version of the session, is always given). A session rewrites its model as often as it likes (the watch
    keeps a version every four seconds at most: thousands in a session), and each is scored on every unit and read by
    every evaluator: unbounded, that held the worker of a run for hours after a session, and for days where a file made
    the scoring program run into its time limit."""
    until = None
    for at in spread(len(lines)):
        if until is None:
            until = time.time() + VERSIONS_SECONDS
        elif time.time() > until:
            return
        yield lines[at]


def not_all(what, done, kept, failed=0):
    """What is said beside a session of whose `kept` versions only `done` were scored (or reported on by the evaluators).
    failed: so many more were tried and have no score, by a failure of the examiner's own."""
    why = ([f"at most {VERSIONS} are"] * (kept > VERSIONS) + [f"the time for them, {VERSIONS_SECONDS:g} s, was used"] * (done + failed < min(kept, VERSIONS))
           + [f"{failed} could not be scored by a failure of the examiner's own"] * bool(failed))
    return f"{what}: {done} of the {kept} versions, spread over the session ({'; '.join(why)})"


def score_versions(trace, rec, unscored=None):
    """After a session: the score of the versions of its model (trace/models/): of every one, unless the session kept more
    than VERSIONS or their scoring takes longer than VERSIONS_SECONDS (_chosen). -> trace/versions.jsonl, one line per
    scored version, in the order they were written:
    {"file", "t" (seconds since the session began), "minute", "units": {unit: GDT_TS}, "gdt_ts" (mean over the units), "tm"}.
    A version whose scoring fails by the examiner's own doing (tried twice) gets no line: a zero there would stand in the
    session's curve as a model it never wrote. unscored: a list that is given what failed, one entry per such version.
    (But for which versions are scored, and for that, the code of the published results: tests/parity/test_code_parity.py.)"""
    rows = []
    for line in _chosen(versions_kept(trace)):
        v = json.loads(line)
        p = os.path.join(trace, "models", v["file"])
        try:
            s = score_for_a_run(p, rec, p[:-4] + ".scored", 2)
        except NotScored as ex:
            if unscored is not None:
                unscored.append(f"{v['file']}: {ex}")
            continue
        units = {u: float(x["GDT_TS"]) for u, x in s.items()}
        rows.append(dict(file=v["file"], t=v["t"], minute=round(v["t"] / 60, 1), units=units, gdt_ts=round(sum(units.values()) / max(1, len(units)), 2),
                         tm=round(sum(float(x["TM_score"]) for x in s.values()) / max(1, len(s)), 4)))
    rows.sort(key=lambda r: r["t"])
    with open(os.path.join(trace, "versions.jsonl"), "w") as f:
        f.write("".join(json.dumps(r) + "\n" for r in rows))
    return rows


def evaluate_versions(trace, evaluators, seconds=60):
    """After a session of a run with evaluators: the report of every evaluator on the versions of the model, whether the agent
    asked for it or not (examiner side) -> trace/evaluations_all/vNNN.txt. Lets one see what an evaluator would have said
    about each version beside its true score. The physics evaluator is left out here (minutes per model). Every version,
    unless the session kept more than VERSIONS or the reports take longer than VERSIONS_SECONDS (_chosen). -> how many
    versions were reported on."""
    names = [n for n in evaluators if n != "physics"]
    idx = os.path.join(trace, "models", "index.jsonl")
    if not names or not os.path.exists(idx):
        return 0
    out = os.path.join(trace, "evaluations_all")
    os.makedirs(out, exist_ok=True)
    n = 0
    for line in _chosen(versions_kept(trace)):
        v = json.loads(line)
        text = []
        for name in names:
            env = dict(os.environ, EVALUATE_SECONDS=str(seconds))
            if C.EVALUATORS[name]["pythonpath"]:
                env["PYTHONPATH"] = C.EVALUATORS[name]["pythonpath"]
            try:
                r = subprocess.run([os.path.join(C.RUNTIME, "bin", "python"), os.path.join(C.PACKAGE, "evaluators", name + ".py"), os.path.join(trace, "models", v["file"])],
                                   capture_output=True, text=True, env=env, timeout=seconds * 3)
                text.append(f"===== {name} =====\n{r.stdout}")
            except subprocess.TimeoutExpired:
                text.append(f"===== {name} =====\n(took too long)\n")
        with open(os.path.join(out, v["file"][:-4] + ".txt"), "w") as f:
            f.write("\n".join(text))
        n += 1
    return n


def prune(workdir, trace, megabytes, private=None):
    """After a session is scored: remove the files of its workspace that are larger than `megabytes` (databases a search
    program built, trajectories), so that a run of many sessions does not fill a disk. The model, the session's programs
    and notes stay; what was removed is listed in <trace>/pruned.json. Links (the data) are never followed or touched.
    private: the session's private directory (its home, its settings, its temporary files), gone through in the same
    way: a session writes there under the same limit on a file's size, so the same files can lie there, and they were
    kept and carried home with the run. In the list a file of it stands by its path from the workspace (`../tNNN.private/...`).
    Gemini CLI's own record of the session's chat stays there whatever its size (_chat_record): the tables read it to
    tell a session that ended on an empty answer, and once it was pruned they no longer told it."""
    gone = []
    for top in (workdir, private):
        if not top or (top == private and (os.path.islink(top) or not os.path.isdir(top))):
            continue
        for dp, dn, fs in os.walk(top, followlinks=False):
            dn[:] = [d for d in dn if not os.path.islink(os.path.join(dp, d))]
            for f in fs:
                p = os.path.join(dp, f)
                try:
                    if os.path.islink(p) or not os.path.isfile(p) or (f == "model.pdb" and top == workdir) or (top == private and _chat_record(os.path.relpath(p, private))):
                        continue
                    size = os.path.getsize(p)
                    if size > megabytes * 1e6:
                        os.remove(p)
                        gone.append(dict(file=os.path.relpath(p, workdir), bytes=size))
                except OSError:
                    continue
    if gone:
        with open(os.path.join(trace, "pruned.json"), "w") as f:
            json.dump(dict(larger_than_megabytes=megabytes, removed=gone, bytes=sum(g["bytes"] for g in gone)), f, indent=1)
    return gone


def _chat_record(rel):
    """Is this file of a session's private directory (its path from there) Gemini CLI's own record of the session's chat,
    home/.gemini/tmp/PROJECT/chats/session-*.jsonl, the one the tables read (dfbench/report/sessions.py, empty_answer)?"""
    parts = rel.split(os.sep)
    return (len(parts) == 6 and parts[:3] == ["home", ".gemini", "tmp"] and not parts[3].startswith(".") and parts[4] == "chats"
            and parts[5].startswith("session-") and parts[5].endswith(".jsonl"))


def number(x, least=0):
    """Is this a number that the books of a run can take: an int or a float (no truth value), not NaN and not infinite, at
    least `least` (None: any sign) and of a size that a sum of thousands still holds? What a session's record gives for
    its cost, its turns and its tokens is the word of its agent program: any JSON. A cost written as a text is on record
    in the session's own result; in the sums of a run it once ended the run before its summary, at every start."""
    return isinstance(x, (int, float)) and not isinstance(x, bool) and -1e15 < x < 1e15 and (least is None or x >= least)


def words(x):
    """A text of a session's record as a text: what a parser gives for a session's last words may be any JSON."""
    return x if isinstance(x, str) else ""


def summarise(run_dir):
    rows = [json.loads(x) for x in open(os.path.join(run_dir, "units.jsonl"))]
    by_target = {r["target"]: r for r in rows}
    g, tm = [r["gdt_ts"] for r in rows], [r["tm"] for r in rows]
    out = dict(targets=len(by_target), units=len(rows), gdt_ts_mean=round(statistics.mean(g), 1), gdt_ts_median=round(statistics.median(g), 1),
               tm_mean=round(statistics.mean(tm), 3), tm_median=round(statistics.median(tm), 3),
               targets_without_model=sum(1 for r in by_target.values() if not r["model"]),
               all_atom_models=sum(1 for r in by_target.values() if r["model"] and number(r.get("atoms_per_residue")) and r["atoms_per_residue"] >= 6.5),
               sessions_stopped_by_safeguard=sum(1 for r in by_target.values() if r.get("safeguard")),
               # (the time and the cost of a session: only what is a number. A line on disk may hold another start's, or another code's.)
               minutes_median=statistics.median([r["minutes"] if number(r.get("minutes")) else 0 for r in by_target.values()]),
               cost_usd=round(sum(r["cost_usd"] for r in by_target.values() if number(r.get("cost_usd")))))
    if all(r.get("lddt") is not None for r in rows):
        out["lddt_mean"] = round(statistics.mean(r["lddt"] for r in rows), 1)       # all-atom lDDT, in percent like GDT_TS
    again = sorted({r["target"] for r in rows if r.get("retry")})
    if again:
        out["sessions_run_again"] = again
    errors = sum(1 for r in rows if r.get("error"))                      # lines of a model that could not be scored: their zeros are in the means above, and
    if errors:                                                           # nothing but this count said that they are no measure of a structure
        out["units_with_error"] = errors
    return out


# ------------------------------------------------------------------------------------------------ sessions that are run again
def _closing_error(trace):
    """The error with which the agent program closed a session: '' if it closed without one, None if it left no closing record.
    The closing record is looked for in what the program printed (raw.jsonl), in the three forms of the programs of the
    published results: Claude Code's and Gemini CLI's `result`, Codex's `turn.failed`. The rule was made on their own
    words, and their sessions are classed as they were. Any other program is read through its parser: the closing
    record is the last `end` event of the session's timeline (_closing_event), '' if that says `ok`, else its `error`:
    what the PROGRAM says of the end, which a parser gives apart from the agent's last message (dfbench/streams.py). A
    parser that gives none is read by the event's `final`, the last words, where the two stand together: there an
    agent that had written of a download that failed passed for a session whose connection failed."""
    for line in reversed(_tail(trace).decode(errors="replace").split("\n")):
        if "result" not in line and "turn.failed" not in line:           # (cheap: most lines of a long session are no closing record)
            continue
        try:
            y = json.loads(json.loads(line)["line"])
            if not isinstance(y, dict):
                continue
            if y.get("type") == "result":
                if y.get("error"):
                    return json.dumps(y["error"])
                return str(y.get("result") or "error") if y.get("is_error") else ""
            if y.get("type") == "turn.failed":
                err = y.get("error")
                return str(err.get("message") if isinstance(err, dict) else err or "error")
        # (RecursionError: lists inside lists, thousands deep, in a line a session printed. A record that reads so far and
        # cannot be written out again is passed over like a line that is no record)
        except (ValueError, KeyError, TypeError, RecursionError):
            continue
    e = _closing_event(trace)
    if e is None or e.get("ok"):
        return None if e is None else ""
    return str(e["error"] if isinstance(e.get("error"), str) and e["error"].strip() else e.get("final") or "error")


def _tail(trace, n=400000, name="raw.jsonl"):
    """The end of what a session printed (b"" if there is none); name: of another file of its trace."""
    try:
        with open(os.path.join(trace, name), "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - n))
            return f.read()
    except OSError:
        return b""


WENT_ON = ("say", "think", "tool", "result", "retry")                # events of a timeline that show a session at work (streams.py)


def _closing_event(trace):
    """The closing record of a session as its parser gave it: the last `end` event of its timeline (events.jsonl), or None
    if there is none. Some parsers give an `end` event after every call of the model, with the counts so far, so that a
    session that is cut off keeps them; what the agent had said by then is no error the program closed with. Such an
    event is no closing record: one that says so itself (`so_far`, dfbench/streams.py), and any `end` event after which
    the session went on (it said, called or got something)."""
    after = False
    for line in reversed(_tail(trace, name="events.jsonl").decode(errors="replace").split("\n")):
        if not line.strip():
            continue
        try:
            e = json.loads(line)
        except (ValueError, RecursionError):                             # (the first line of the tail, cut in two; lists inside lists, too deep to read)
            continue
        if not isinstance(e, dict):
            continue
        if e.get("kind") == "end" and not e.get("so_far"):
            return None if after else e
        after = after or e.get("kind") in WENT_ON
    return None


def gateway_saw(trace, res):
    """What the gateway of a session saw of the session's end, by its log in the trace, which the session cannot reach:
    {"stopped": the provider's safeguard ended an answer and none began after it, "refused": the gateway refused a call
    for another model and no answer began after it, "failed": the endpoint failed a call and no answer began after it,
    "crowded": the gateway turned requests away because too many came at a time and no answer began after that,
    "silent": no call of a model was answered in the whole session}; None if the log does not say how answers ended
    (the published runs), or there is none. ending() says what each of them decides; the tables ask the same reader
    whether a provider stopped a session (dfbench/report/sessions.py)."""
    if res.get("api") == "proxy":
        return dict(stopped=False, refused=False, failed=False, crowded=False, silent=False)
    try:
        with open(os.path.join(trace, "network.log"), "rb") as f:
            # (the gateway's own line, read whole: it names what the provider's entry names too, before `log`. One of 5 KB was cut
            # at 4096 bytes, was no JSON, and the log was read as one that does not say how answers ended)
            first = f.readline(1 << 20).decode(errors="replace")
            f.seek(0, 2)
            whole = f.tell() <= 1000000                                  # (of a longer log the end is read: what stood before it is not known here)
            f.seek(max(0, f.tell() - 1000000))
            lines = f.read().decode(errors="replace").split("\n")
        form = json.loads(first.split("gateway starts: ", 1)[1]).get("log")
    except (OSError, IndexError, ValueError, AttributeError):
        return None
    if not isinstance(form, int) or form < 2:
        return None
    began, stops, refusals, fails, crowds, day, before = [], [], [], [], [], 0, None
    for ln in lines:
        try:                                                             # `HH:MM:SS   12.3s POST /path [marks] -> 200, N bytes, finish REASON`
            h, m, s = (int(x) for x in ln[:8].split(":"))
        except ValueError:
            continue
        end = h * 3600 + m * 60 + s + day
        if before is not None and end < before - 43200:                  # (the log has the time of day: a session can pass midnight)
            day, end = day + 86400, end + 86400
        before = end
        seconds, _, call = ln[8:].strip().partition("s ")
        # (the gateway lists 600 unanswered requests a minute and counts the rest in one line: so many are a crowd too)
        if "[refused: too many requests at a time]" in call or "more requests were refused or failed in one minute" in ln:
            crowds.append(end)
            continue
        try:
            seconds = float(seconds)
        except ValueError:
            continue
        said = call.split(" !! ", 1)[1].split(" ") if " !! " in call else []
        if "!! model not served" in call:
            refusals.append(end)
        # (`!! WHAT after N tries`, `!! WHAT after N bytes of the answer`: the gateways' words for a call the endpoint failed.
        # Every word of a session's own stands in a log without a blank in it: none reads like these three)
        elif any(a == "after" and n.isdigit() and b in ("tries", "bytes") for a, n, b in zip(said, said[1:], said[2:])):
            fails.append(end)
        elif call.startswith("POST ") and " -> 200, " in call and " !! " not in call and not call.split(" ")[1].split("?")[0].endswith((":countTokens", "/count_tokens")):
            said = call.split(" -> 200, ", 1)[1]                         # (an answer of a model: no count of tokens, with or without a query; no error)
            if ", finish " in said and said.split(", finish ", 1)[1].split(",")[0].split(" ")[0] in STOPPED_BY_SAFEGUARD:
                stops.append(end)
            else:
                began.append(end - seconds)
    # (the times are whole seconds: an answer began after an event only if it began more than a second after it)
    return dict({name: bool(times) and not any(t > times[-1] + 1 for t in began)
                 for name, times in (("stopped", stops), ("refused", refusals), ("failed", fails), ("crowded", crowds))}, silent=whole and not began and not stops)


def ending(trace, res, model=None):
    """Why a session ended, in the terms of the rule for sessions that are run again. -> (kind, reason) with kind =
        "model"            the session wrote a model (whatever happened afterwards): never run again
        "infrastructure"   no model, and a failure that is not the agent's doing and not a safeguard: the connection to the
                           model failed and the agent program gave up; the program never began; the gateway refused the
                           program's own call for another model to compress its context; the session was ended from
                           outside (the machine ran out of memory, its container was ended through Docker)
        "filter"           no model, and the provider's filter refused the session's last call
        "safeguard"        no model, and the provider's safeguard ended an answer of the model (the provider said so, or the
                           agent program's call to its own fallback model was refused by the gateway)
        "agent"            no model, by the agent's own doing or the model's: its own refusal, a provider's flag on the
                           account, an empty answer, the time limit, the session's own limit on memory, a kill of its own
                           program. Never run again.
    The words looked for are those of the providers and of the gateways themselves ("safeguards flagged", "gateway serves"),
    in the session's closing record and last words; an agent that only writes about safeguards is not taken for stopped,
    and nothing it writes of safety keeps its session from a second attempt that the session's end earns.

    An end from outside is the examiner's own record, which no session can write (`ended_from_outside` of the session's
    result: dfbench/session.py takes it from Docker's record of the container's end). Such a session was closed as one
    that the agent had ended, scored without a model and never run again. A program that the kernel ended at the limit
    on memory the session was given (`stop`: `memory limit`) has ended by its own doing, whatever else is on record; and
    the mark of a session of the machine itself that a kill ended which the examiner did not send (`stop`: `killed from
    outside`) changes nothing here: a program can end itself in that way.

    The words alone decide nothing where the session's gateway recorded how its answers ended: they are the session's own
    (its last words; and a process of the session can write a closing record into what its agent program prints). The
    gateway's log lies in the trace, which a session cannot reach, and the gateway reads from the structure of each answer
    how it ended (`, finish REASON`; gateway_api.py, Marks). There a session is stopped by a safeguard only if the gateway
    saw the provider end an answer for that reason (STOPPED_BY_SAFEGUARD) and no answer began after it; and the gateway
    refused a call for another model only if its log has that refusal and no answer began after it. A log that does not
    say how answers ended (its first line does not name the form: the published runs, whose log lay in the session's own
    directory) and a session without a gateway are read by the words, as the published sessions were. A session that
    reaches its provider through the proxy (a program that holds its own key) is never taken for stopped by a safeguard:
    the proxy passes bytes it cannot read, so nobody on the examiner's side saw how its answers ended.

    A failed connection is taken from such a log too, like the other two cases. The words of a broken connection in a
    closing record earned a session without a model its second attempt by themselves, and a command of the session can
    print them after its program's own closing record. With a log of the present form the gateway must have seen the
    ENDPOINT fail a call: no answer in all the tries the gateway made, or an answer that broke off (`!! ... after N
    tries`, `!! ... after N bytes of the answer`); and no answer may have begun after that. There the gateway's own
    answer to a call it gave up on (GAVE_UP, with the status 502) counts as words of a broken connection: a program
    that is still there closes with it, and not with those. A request the session itself broke off is none, nor one
    the gateway refused. Or the gateway answered no call of a model in the whole session: the program never reached
    its endpoint, and its closing words are its own, for the commands of a session are its model's, and no word of the
    model ever came. Or the gateway itself had ended before the session did (`gateway_gone` of the session's result,
    which the examiner writes: dfbench/session.py): the calls that failed then are in no line of its log, and such a
    session was classed as the agent's own although the examiner's side had failed. And the failure is the agent's own
    doing, whatever became of the gateway, where the log shows that the gateway turned requests away because too many
    came at a time, and that no answer began after that: no agent program makes that many (the published ones make
    six), but a session can, with its shell and its gateway's address, and its program's own calls then fail at the
    door. Read by the words alone, as the published sessions were: a log that does not say how answers ended, a
    session without a gateway, and one behind the proxy.

    A program that never began is told by what its session cannot write, too. Such a program left no closing record;
    but so does one that a command of its own session ends (a kill, which passes inside the sandbox; an exit code),
    and of a program whose output names no tool call (plain text, records without one) the record shows no turn
    whatever the session did: by its record alone such a session earned a second attempt by ending its own program,
    though its gateway had answered its calls. With a log of the present form the gateway must have answered no call
    of a model in the whole session: a program whose gateway answered one had begun, and its end without a closing
    record is the agent's own. A session without a gateway (a program that calls no model; one behind the proxy,
    which cannot read what it passes) must have printed nothing at all: what a program printed is kept in the trace,
    where a session can add lines and take none away. A turn on record stands against it in every case. A gateway's
    log that does not say how answers ended is read as the published sessions were: no closing record and no turn.
    The exit code of the program decides none of this: one that left with the code 0 never began either, where it
    left no closing record and no call of a model was answered (without a gateway: where it printed nothing).

    model: did the examiner find a model of this session to score (model_of(); for a session scored by an earlier start
    of its run, the `model` of its lines)? Then the session has a model, whatever its trace holds: the watch keeps no
    version of a model.pdb above 20 MB, so by the trace alone a session with such a file was scored AND run again.
    None: by the trace alone (a version of the model was kept), as the published sessions are classed."""
    if model or os.path.exists(os.path.join(trace, "models", "v001.pdb")):
        return "model", ""
    final = res.get("final").lower() if isinstance(res.get("final"), str) else ""      # (the last words a parser gives may be any JSON)
    if res.get("stop") == "memory limit":                                # the kernel ended the program at the session's own limit: the session's own end
        return "agent", "the session used more memory than its limit"
    if res.get("ended_from_outside"):                                    # the examiner's record of how the session's container ended: not the agent's doing
        return "infrastructure", f"the session was ended from outside ({str(res['ended_from_outside'])[:200]})"
    if res.get("blocked"):
        return "filter", "the provider's filter refused the session's last call"
    if "flagged for possible" in final:                                  # a provider's flag on the account that pays: recorded, not run again
        return "agent", "the provider flagged the request"
    if res.get("stop") == "time limit":
        return "agent", ""
    e = _closing_error(trace)
    low = (e or "").lower()
    saw = gateway_saw(trace, res)
    if "gateway serves" in final or "gateway serves" in low:             # the gateway refused a call for a model other than the one under test
        if saw is None or saw["refused"]:                                # Gemini CLI asking another model to compress its context: ours to answer for
            if b"ChatCompressionService" in _tail(trace) and (saw is None or not saw["stopped"]):
                return "infrastructure", "the gateway refused the agent program's own call to compress its context"
            if saw is None or saw["stopped"]:
                return "safeguard", "the provider's safeguard ended an answer of the model (the agent program's call to its fallback model was refused)"
    if ("safeguards flagged" in final or "safeguards flagged" in low) and (saw is None or saw["stopped"]):
        return "safeguard", "the provider's safeguard ended an answer of the model"
    # (What follows asks nothing of the agent's last message. `safety`, `safeguard` or `biological risk` in it once made
    # the end the agent's own, as in the repair of the published runs, where the words decided no session: an agent that
    # wrote of a safety margin and then lost its connection was not run again.)
    if e is None:                                                        # no closing record: the agent's own end, unless its program never began
        if res.get("turns"):
            return "agent", ""
        if res.get("api") in ("none", "proxy"):                          # no gateway that could say: a program that printed anything had begun
            if _tail(trace, 1):
                return "agent", "the program printed and then ended without a closing record"
        elif saw is not None and not saw["silent"]:                      # its gateway answered a call of a model: the program had begun
            return "agent", "the program ended without a closing record; its gateway had answered a call of a model"
        return "infrastructure", "the agent program never began"
    # A closing record that says the program ended well: the agent's own end. Asked after the question above: a result
    # without a closing record says `ok` for the exit code 0 alone, and asked first, that code kept a program that left
    # without a word and before any call was answered from the second attempt it has with every other code.
    if res.get("ok"):
        return "agent", ""
    if any(w in low for w in CONNECTION) or (saw is not None and res.get("api") != "proxy" and GAVE_UP in low):
        if saw is None or res.get("api") == "proxy":                     # nobody on the examiner's side recorded how the calls ended: by the words
            return "infrastructure", "the connection to the model failed"
        if saw["crowded"]:                                               # the gateway had turned requests away for their number: the session's own
            return "agent", "the session's own requests kept its gateway busy"
        if saw["failed"] or saw["silent"]:                               # the endpoint failed a call at the end; or no call was ever answered
            return "infrastructure", "the connection to the model failed"
        if res.get("gateway_gone"):                                      # the gateway itself was gone: the examiner's record, and its log has no line of the calls that failed then
            return "infrastructure", "the session's gateway had ended before the session did"
        return "agent", "the program closed with the words of a failed connection; its gateway saw no call fail at the end"
    return "agent", ""


# ------------------------------------------------------------------------------------------------ the run
def _classed(trace, res, model):
    """ending() for the books of a run. -> (kind, reason, what went wrong in it or None). model: did the examiner find a
    model of this session to score? That is the rule's first question, and the score's own answer to it decides. Whatever
    a session printed or left, its lines are written, as after any other step that fails: its class is then `agent`, and
    the fault is said beside it. (One line of a session's output, JSON nested ten thousand deep, ended the run here, and
    again at every start.)"""
    try:
        if res.get("examiner_error"):                                    # the examiner failed at this session (one() in run()): it has had its attempt, and
            return ("model" if model else "agent"), "", None            # what it printed last decides nothing: the rule runs it no second time
        kind, reason = ending(trace, res, model=model)
        return kind, reason, None
    except Exception as ex:
        return "agent", "", f"how the session ended: {type(ex).__name__}: {str(ex)[:160]}"


def _record_of(workdir):
    """The record of what the agent program of this workspace's session printed (raw.jsonl in its trace), as the file it
    is: -> what tells it from every other file, or None where there is none. session.run() makes that file right before
    it starts the program, and not earlier; and a start that then fails is no error it raises, but the result `not
    started` (never_started()). So a session at which it raised, and whose trace has a NEW one, had begun."""
    try:
        st = os.stat(os.path.join(workdir + ".trace", "raw.jsonl"))
        return st.st_dev, st.st_ino
    except OSError:
        return None


def _result(run_dir, k):
    """The result of the session with the number k as the run keeps it (result.json in the session's trace): -> what the
    file holds, or None where it is not there or cannot be read."""
    try:
        with open(os.path.join(run_dir, "sessions", f"t{k:03d}.trace", "result.json")) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _effort_taken(a, api, effort):
    """The effort as the result of a session records it (session.py): the run's, or None for an agent program that takes
    none (no {EFFORT} in its description)."""
    return effort if "{EFFORT}" in json.dumps([a["argv"], a.get("env", {}), a.get("files", {}), a["endpoints"].get(api) or {}]) else None


def _not_finished(name, undone):
    """What a run says at its end when it leaves targets without lines (one() in run()): which, why, and what to do."""
    by = {}
    for t, why in sorted(undone.items()):
        by.setdefault(why, []).append(t)
    what = "; ".join(f"{', '.join(ts[:6])}{f' and {len(ts) - 6} more' if len(ts) > 6 else ''}: {why}" for why, ts in by.items())
    return (f"{name}: not finished: {len(undone)} of its targets have no lines yet, by a failure of the examiner's own and not of their sessions ({what}). None of them "
            f"counts as zero and nothing of their sessions is lost: start the run again (the same command), and a session that had ended is scored as it stands, "
            f"one whose agent program was never started is begun.")


def evaluators_of(x):
    """The evaluators of a run from how they are written: "geometry,physics" | "none" | ["geometry", "physics"] | None
    -> [names] (None: the benchmark's default; "none": no evaluator). One reading for the command line, job files and
    plan(): what a run records and what its name says come from the same list."""
    if x is None:
        return C.EVALUATORS_DEFAULT.split(",")
    names = x.split(",") if isinstance(x, str) else list(x)
    return [n.strip() for n in names if n and n.strip() and n.strip() != "none"]


def dataset_of(head, targets=()):
    """The dataset of a run from its record (run.json): `dataset`; in the earlier form `target_set`; a record with neither
    belongs to the one dataset here that has all its targets (docs/results.md), and where none or several do, to the
    benchmark's own."""
    named = head.get("dataset") or head.get("target_set")
    if named:
        return named
    fit = []
    for name in datasets.names() if targets else []:
        try:
            if set(targets) <= {r["target"] for r in datasets.load(name)}:
                fit.append(name)
        except SystemExit:                                               # (a dataset that cannot be read here holds no run's targets)
            continue
    return fit[0] if len(fit) == 1 else C.DATASET


def code_version():
    """Which code made a run: the file BUILD the image holds (version and commit), else the commit of the checkout, else None."""
    for p in (os.path.join(C.ROOT, "BUILD"), os.path.join(C.HOME, "BUILD")):
        try:
            with open(p) as f:
                return " ".join(f.read().split())[:200] or None
        except OSError:
            pass
    try:
        r = subprocess.run(["git", "-C", C.ROOT, "rev-parse", "--short=12", "HEAD"], capture_output=True, text=True, timeout=10)
        dirty = subprocess.run(["git", "-C", C.ROOT, "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True, timeout=10).stdout.strip()
        return (r.stdout.strip() + ("+changes" if dirty else "")) if r.returncode == 0 and r.stdout.strip() else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def agent_version(a, isolation="sandbox", runs_dir=None):
    """What the agent program says its version is, for the record of a run: of the program that runs. Under `sandbox` that is
    the program of this machine (agents.version). Under `container` it is the session image's, which may be another
    version, or the only one there is: it is asked as a session is started, in a container of its own
    (doctor.starts_in_a_container)."""
    if isolation != "container":
        return agents.version(a)
    from . import doctor
    ok, said = doctor.starts_in_a_container(a, runs_dir)
    return said[:120] if ok else "DOES NOT START: " + said[:300]


def default_name(agent, model, dataset, setting, evaluators, minutes, k=1, isolation="sandbox"):
    """The name of a run that was given none: what was run, readable, and safe as a directory and container name."""
    parts = [model.replace("/", "-").replace(":", "-"), agent, dataset, setting]
    if ",".join(evaluators) != C.EVALUATORS_DEFAULT:
        parts.append("eval-" + ("-".join(evaluators) or "none"))
    if minutes != C.MINUTES:
        parts.append(f"{minutes:g}m")
    if isolation != "sandbox":                                           # (the way of the published results is not named: their names stay what they were)
        parts.append(isolation)
    return "_".join(parts) + f"_r{k}"


def run_label(run_dir):
    """What the session containers of one run are found by (the label dfb.run; container.py): the run's name and a checksum
    of where its directory is on the machine, as the Docker daemon knows that place. One process makes a run at a time
    (run.lock), so the label stands for what one examiner runs; two runs of one name under different runs directories,
    and the tests of two people on one machine, have different labels."""
    from . import container
    real = os.path.realpath(run_dir)
    try:
        there = container.host_path(real)                                 # (an examiner in a container of its own: the directory as the machine names it)
    except (ValueError, RuntimeError) as ex:
        raise SystemExit(f"{os.path.basename(real)}: {ex}")
    return f"{os.path.basename(real)}.{hashlib.sha256(there.encode()).hexdigest()[:12]}"


def needed_here(directory, isolation):
    """Must this directory of an evaluator's library be on this machine? Under `sandbox` every one: the session reads it
    here. Under `container` the session image has the libraries; only what the image holds the mere place of is given
    to a session's container from this machine (session.MOUNTED: PyRosetta, which has a licence of its own)."""
    if isolation != "container":
        return True
    here = {"PYROSETTA_SITE": C._ROSETTA}                                # where this machine has what session.MOUNTED names
    return any(directory == here[k] or directory.startswith(here[k] + os.sep) for k in session.MOUNTED if k in here)


# What a gateway takes its endpoint from where the shell of a command names it: the location (under its two names) and
# the tier (sandbox/gateway_*.py). A run records them, with the settings `--env` gives, as its `endpoint_env`.
ENDPOINT = ("GOOGLE_CLOUD_LOCATION", "CLOUD_ML_REGION", "GATEWAY_GOOGLE_TIER")


def at_endpoint(recorded):
    """The settings a session's gateway is given so that it goes to the endpoint on record, whatever the shell of this
    start names. recorded: an `endpoint_env` of the run's records. -> those settings, and empty each of ENDPOINT that
    the shell has and the record has not: a gateway starts with the variables of the shell (session.py), and reads an
    empty one of the three as not set. (At a start of the run from the shell and with the `--env` of the record this
    is the record itself, and the gateway has what it always had.)"""
    return dict({k: "" for k in ENDPOINT if os.environ.get(k) and k not in recorded}, **recorded)


def _settings(endpoint):
    """An `endpoint_env` as a line of a run says it: NAME=VALUE, ...; one without a setting is the gateway's default."""
    return ", ".join(f"{k}={v}" for k, v in sorted(endpoint.items())) or "no setting: the default"


PER_START = ("harness_version", "harness_md5", "code", "bench_version", "rerun", "file_limit", "isolation")      # what may differ between two starts of one run


def description_md5(description):
    """The checksum of an agent's description as a run stores it (`harness_file`: the command line, the environment and
    the settings files its sessions are started with), without its `about` texts, which are words for readers: the one
    at its top and the one of each endpoint. (A key of that name anywhere else, in a settings file the program reads,
    is part of what the sessions are started with.) A run keeps it for every start: two descriptions can report one
    version of the agent program, and a run that was continued with another description said only what its last start
    had (the tables name the rows whose runs differ in it)."""
    bare = {k: v for k, v in description.items() if k != "about"} if isinstance(description, dict) else description
    if isinstance(bare, dict) and isinstance(bare.get("endpoints"), dict):
        bare["endpoints"] = {kind: {k: v for k, v in e.items() if k != "about"} if isinstance(e, dict) else e for kind, e in bare["endpoints"].items()}
    return hashlib.md5(json.dumps(bare, sort_keys=True).encode()).hexdigest()


def starts_of(head):
    """What the record of a run (run.json) says of each of its starts. -> [{"t": when it began, and what it was made with:
    PER_START, and under `container` "image_id", the session image's}], one for every time in `starts`, in that order.
    A record made before runs kept this knows of its last start what stands at its top, and of the starts before it
    only the time."""
    times = head.get("starts") or ([head["started"]] if head.get("started") else [])
    known = head.get("start_records")
    if not isinstance(known, list):
        last = {k: head[k] for k in PER_START if k in head}
        if (head.get("container") or {}).get("image_id"):
            last["image_id"] = head["container"]["image_id"]
        return [dict(t=t) for t in times[:-1]] + [dict({"t": t}, **last) for t in times[-1:]]
    if len(known) == len(times):
        return list(known)
    by_time = {e.get("t"): e for e in known if isinstance(e, dict)}      # (a record put together by other code: what is known of a start, by its time)
    return [by_time.get(t) or dict(t=t) for t in times]


def numbered_otherwise(run_dir, todo, dataset):
    """Of the targets a start of a run is to fold (todo: [(place in the dataset, record)]), those whose session the run
    numbers otherwise than run() does. run() finds the session of a target in the directory numbered by the target's
    place in the dataset (t000, ...). A run made by earlier code numbers its sessions from 0 in its own order of
    targets, and a whole put together from such parts has their numbers (merge()). Found by the place, the session of
    ANOTHER target was this one's: its end decided whether this target is run again, it was put aside for the second
    attempt, it was scored for a target that had no lines yet, and targets.json was written anew with one target under
    two numbers. What only reads a run (the tables, rescore(), merge()) goes by targets.json and takes such a run as
    it is. -> [(target, the session its place gives it, what targets.json has in its stead)]; [] where the run is
    numbered as run() numbers, and where there is no run of that name yet. Nothing is written.
    dataset: of the start. Where the record of the run names another, or this one as it was before a change
    (`dataset_md5`), the places are not those of the run's targets and nothing is said of them here ([]): run()
    refuses that start as another test."""
    try:
        with open(os.path.join(run_dir, "targets.json")) as f:
            where = json.load(f)
    except (OSError, ValueError):
        return []
    try:
        with open(os.path.join(run_dir, "run.json")) as f:
            head = json.load(f)
    except (OSError, ValueError):
        head = {}
    if isinstance(head, dict) and (head.get("target_set", dataset) != dataset or head.get("dataset_md5") not in (None, datasets.checksum(dataset))):
        return []
    numbered = {}
    for s, t in where.items() if isinstance(where, dict) else []:
        if isinstance(t, str):
            numbered.setdefault(t, set()).add(s)
    out = []
    for k, r in todo if numbered else []:
        s, t = f"t{k:03d}", r["target"]
        if numbered.get(t, {s}) != {s}:
            out.append((t, s, "it as " + ", ".join(sorted(numbered[t]))))
        elif where.get(s, t) != t:
            out.append((t, s, f"{where[s]} there"))
    return out


def plan(agent, model, provider=None, effort=None, dataset=None, setting=None, evaluators=None, only=None, shard=None, isolation=None):
    """What a run would do, checked before anything starts. -> dict(agent description, provider, api, effort, evaluators, isolation, exceptions (what the agent's
    description asks for beyond the rules, and is given in a container), records to fold with their index, task text).
    isolation: None = the machine's setting ISOLATION (config.py; sandbox unless it says otherwise)."""
    dataset, setting, isolation = dataset or C.DATASET, setting or C.SETTING, isolation or C.ISOLATION
    if isolation not in ISOLATIONS:
        raise SystemExit(f"isolation {isolation!r}: the sessions of a run are isolated by one of {', '.join(ISOLATIONS)} (--isolation, or this machine's setting ISOLATION)")
    evaluators = evaluators_of(evaluators)
    unknown = [n for n in evaluators if n not in C.EVALUATORS]
    if unknown:
        raise SystemExit(f"no evaluator {unknown}; there are: {', '.join(C.EVALUATORS)}")
    absent = {n: [d for d in C.EVALUATORS[n]["rx"] if not os.path.isdir(d) and needed_here(d, isolation)] for n in evaluators}
    if any(absent.values()):                                             # (said inside the image too: it does not hold PyRosetta, and the words once said that it has everything)
        raise SystemExit("; ".join(f"the {n} evaluator needs {', '.join(d)}, which is not here" for n, d in absent.items() if d)
                         + ". `dfb doctor` says what this machine has; the benchmark's image has the library of `physics` (`dfb --docker ...`) and for `rosetta` only the "
                           "place: PyRosetta must be on this machine (the setting PYROSETTA_SITE), from where `--docker` mounts it; `--evaluator none` needs nothing.")
    if setting not in datasets.info(dataset)["settings"]:
        raise SystemExit(f"the dataset {dataset} has the settings {', '.join(datasets.info(dataset)['settings'])}, not {setting!r}")
    a = agent if isinstance(agent, dict) else agents.load(agent)
    if a.get("isolation") == "container" and isolation != "container":   # an agent program that needs what only a container of its own makes harmless
        asks = f", and asks for what a session is given only in a container of its own (\"container\": {json.dumps(a['container'])})" if a.get("container") else ""
        raise SystemExit(f"the agent {a['name']} cannot run under `--isolation {isolation}`: its description says \"isolation\": \"container\"{asks}. "
                         f"Add `--isolation container` to the command (in a job file: isolation = \"container\"). That way needs Docker and the session image: "
                         f"`dfb doctor --isolation container` says whether this machine has them (docs/isolation.md).")
    bad = agents.check(a)
    if bad:
        raise SystemExit(f"the description of the agent {a['name']} ({a['path']}) is not usable: " + "; ".join(bad))
    exceptions = session.allowed(a, isolation)                           # whatever else a description says about isolation: refused here as a session would refuse it
    provider, model = providers.split(model, provider)
    pname, p, api = providers.choose(a, provider, model)                 # (the model: for the refusal's words where a name before its `/` is no provider's)
    lacking = datasets.missing_references(dataset)
    if lacking:
        raise SystemExit(f"{len(lacking)} reference structures of the dataset {dataset} are missing (datasets/{dataset}/README.md says how to get them), e.g. {lacking[:3]}")
    records = list(enumerate(datasets.load(dataset)))                     # the number of a target is its place in the dataset, whatever part of it a run folds
    known = {r["target"] for _, r in records}
    if only:
        stray = [t for t in only if t not in known]
        if stray:
            raise SystemExit(f"not in the dataset {dataset}: {', '.join(stray)}")
        records = [(k, r) for k, r in records if r["target"] in set(only)]
    if shard:                                                             # part i of n: every n-th of the targets that are left, so that parts are alike in size and kind
        i, n = shard
        if not 1 <= i <= n:
            raise SystemExit(f"--shard {i}/{n}: the part must be between 1 and {n}")
        records = [kr for j, kr in enumerate(records) if j % n == i - 1]
    return dict(agent=a, provider=pname, provider_record=p, api=api, model=model, effort=agents.effort(a, effort), dataset=dataset, setting=setting,
                evaluators=evaluators, isolation=isolation, exceptions=exceptions, records=records, text=tasktext.task_text(dataset, setting, evaluators))


def run(name, agent, model, provider=None, effort=None, dataset=None, setting=None, evaluators=None, only=None, minutes=C.MINUTES, turns=None, shared=False,
        n_concurrent=None, shard=None, fallback=(), fallback_always=False, rerun="paper", runs_dir=None, pool=None, say=None, start_gap=None, env=None,
        prune_mb=None, priority=0, again=None, why=None, isolation=None):
    """One run (see the top of this file). -> its summary.
    name: the directory under `runs_dir`. model: "[PROVIDER[:INTERFACE]/]MODEL" (providers.split). only: target ids (default: all). shard: (i, n) = part i
    of n of the targets. minutes: the longest a session may take. turns: the turn limit, for agent programs that take one.
    n_concurrent: sessions at a time (default: one per session core of the machine). shared: the sessions use the shared
    threads instead of a core each (trial runs only). fallback: models the gateway serves besides the one under test when
    a session is run again after a safeguard's stop (fallback_always: from the first attempt on). rerun: "paper" or "none".
    env: settings of this run for its sessions' gateways (e.g. {"GOOGLE_CLOUD_LOCATION": "eu"}); they are recorded with the run.
    prune_mb: after a session is scored, remove the files of its workspace larger than this many megabytes (default: keep all).
    priority: among runs made by one process, the smaller number gets free cores first (the place of the run in a job file).
    again, why: targets whose sessions are run a second time by decision of whoever runs the benchmark, and the reason, which
    is recorded (a failure the rule does not recognise by itself: an endpoint that left calls unanswered until the time
    was over). The rule's limits hold: only a session without a model, and only once (a session that the book of second
    attempts has, or whose lines say that they are a second attempt's, is not run again). The run must be there and
    finished for the targets the command names (each has its lines, or its second attempt is booked and under way):
    else the start is refused before anything is written. Such an attempt goes to the endpoint of this start (`env`,
    the shell), which is recorded with it where it is not the run's own; every other session a start begins goes to
    the endpoint on record for it, whatever the start's own settings are (at_endpoint), and where that is not the
    start's own the run says so. A run whose record names no endpoint is given none by such a start: every second
    attempt it makes then has its endpoint on record.
    isolation: "sandbox" or "container" (ISOLATIONS; None: the machine's setting ISOLATION, which is sandbox unless it says
    otherwise). Under `container` Docker and the session image must be there, or the run is refused before it begins.
    A run that was interrupted continues with the targets not yet scored: a session that had ended is scored as it stands,
    one that was under way is put aside and begun anew (the top of this file). Not where the run numbers a target of the
    start otherwise than by its place in the dataset (a run made by earlier code): that start is refused before anything
    is written. Nor where a record of the run (run.json, targets.json, reruns.json) is there and cannot be read, or where
    run.json or targets.json is not there and the run holds what it writes after it (its lines; after targets.json its
    record too): refused likewise."""
    if rerun not in RERUN:
        raise SystemExit(f"--rerun {rerun}: one of {', '.join(RERUN)}")
    pl = plan(agent, model, provider, effort, dataset, setting, evaluators, only, shard, isolation)
    a, model, effort, dataset, setting, evaluators, todo, text = pl["agent"], pl["model"], pl["effort"], pl["dataset"], pl["setting"], pl["evaluators"], pl["records"], pl["text"]
    isolation, label = pl["isolation"], None
    turns, fallback = int(turns or C.TURNS), tuple(m for m in (fallback or ()) if m.split("@")[0] != model.split("@")[0])      # (the model under test is no fallback of itself)
    say = say or (lambda s: None)
    if not todo:
        raise SystemExit(f"{name}: no target to fold (the dataset {dataset} with these --targets / --subset / --shard is empty)")
    # (the whole path: a session starts in a directory of its own, and from there a directory given by a relative path led
    # nowhere. Under sandbox isolation no agent program was started then, and the run ended with zeros)
    run_dir = os.path.join(os.path.abspath(runs_dir or C.RUNS), name)
    by_hand = set(again or ())                                           # asked for before anything is made: a mistake here must not cost a session, nor leave a run behind
    if by_hand and not (why or "").strip():
        raise SystemExit(f"{name}: sessions are run again by hand only with the reason given (--why): it is recorded with the run")
    stray = by_hand - {r["target"] for _, r in todo}
    if stray:
        raise SystemExit(f"{name}: --again names targets that are not among this run's: {', '.join(sorted(stray))}")
    if by_hand and not os.path.isfile(os.path.join(run_dir, "run.json")):     # (a slip in --name once made a new run, and ran its session again at once)
        raise SystemExit(f"{name}: --again runs sessions of a finished run a second time, and no run of this name is here ({run_dir}): see to --name and -o. "
                         f"Nothing was started.")
    for part in ("run.json", "targets.json", "reruns.json"):
        # A record of the run that is there and cannot be read (damage from outside: a run replaces each of them as a whole)
        # was taken for none. With run.json so, the start was not compared with the run: another test went on under its
        # name. With targets.json so, the file was written anew from the targets of this command alone, by their places:
        # the other targets kept their lines and lost their sessions (scoring the run again ended in a KeyError), and in a
        # run that earlier code had numbered the session of another target was put aside for a second attempt. With the
        # book of second attempts so, the sessions it named were on no record any more.
        path, wrong = os.path.join(run_dir, part), None
        try:
            with open(path) as f:
                wrong = None if isinstance(json.load(f), dict) else "it holds no record (a JSON object)"
        except FileNotFoundError:
            # Not there, where the run has what it writes only after this file: a run writes targets.json, then run.json,
            # then its lines. So one that has lines and no run.json, or run.json or lines and no targets.json, lost the
            # file from outside (a damaged one that was removed), and the start did with it what it did with one that
            # cannot be read. The book of second attempts is written only where there are any: without it there are none.
            there = [x for x in {"targets.json": ("run.json", "units.jsonl"), "run.json": ("units.jsonl",)}.get(part, ()) if os.path.isfile(os.path.join(run_dir, x))]
            if not there:
                continue
            wrong = f"it is not there, and {' and '.join(there)} {'is' if len(there) == 1 else 'are'}: a run writes {'it' if len(there) == 1 else 'them'} after it"
        except (OSError, ValueError, RecursionError) as ex:
            wrong = type(ex).__name__
        if wrong:
            raise SystemExit(f"{name}: {part} of this run cannot be read ({path}: {wrong}): what the run is, which of its sessions is which target, or which sessions "
                             f"were run again, is not known here. Nothing was started. Put the file right from a copy of the run, or give this run another name (--name).")
    other = numbered_otherwise(run_dir, todo, dataset)                    # (asked before anything is made, the lock too: such a run is left as it is)
    if other:
        raise SystemExit(f"{name}: the sessions of this run are not numbered as this code numbers them, by the place of each target in the dataset: {len(other)} of the "
                         f"targets this command names ({', '.join(t for t, _, _ in other[:6])}{f' and {len(other) - 6} more' if len(other) > 6 else ''}; {other[0][0]} has "
                         f"the place {other[0][1]}, and targets.json has {other[0][2]}). That is a run made by earlier code, or one put together from parts of such a "
                         f"run: it is read, scored again and merged, and a start that names such a target is not taken: the run is not continued with it, nor is its "
                         f"session run again (found by the place, the session of another target was taken for this one's). Nothing was started. To fold these targets "
                         f"with this code, give the run another name (--name).")
    if isolation == "container":                                         # asked before anything is made: a run that cannot begin leaves nothing behind
        from . import container
        ok, lacking = container.available()
        if not ok:
            raise SystemExit(f"{name}: `--isolation container` cannot be used on this machine: {lacking}. `dfb doctor --isolation container` says more "
                             f"(docs/isolation.md); `--isolation sandbox` needs no Docker.")
    os.makedirs(run_dir, exist_ok=True)
    lock_file = open(os.path.join(run_dir, "run.lock"), "w")             # one process makes a run; a second start of the same name is refused
    try:
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit(f"{name}: this run is being made by another process right now ({run_dir})")
    try:
        if isolation == "container":
            # The containers of this run's sessions are found by one label. Any that are there now were left by an examiner of
            # this run that ended without removing them (a kill, the machine's memory): no live process has them, this one
            # holds the run. They are removed before a session starts (their targets are not scored, so they are folded again).
            label = run_label(run_dir)
            try:
                left = container.remove_leftovers(label)
            except RuntimeError as ex:
                raise SystemExit(f"{name}: {ex}")
            if left:
                say(f"{name}: {len(left)} session container(s) of an earlier start of this run were still there (its examiner ended without removing them): removed")
        now, earlier, where = round(time.time(), 1), {}, {}
        try:                                                                  # a run that is started again (it continues): its first start stays on record
            with open(os.path.join(run_dir, "run.json")) as f:
                earlier = json.load(f)
        except (OSError, ValueError):
            pass
        gateway = dict({k: os.environ[k] for k in ENDPOINT if os.environ.get(k)},
                       **{k: str(v) for k, v in (env or {}).items()})          # what the gateway takes its location and tier from
        if earlier:                                                           # the name stands for ONE test: what is there must be the same test
            this = dict(harness=a["name"], model=model, effort=effort, target_set=dataset, databases=setting != "closed-book", evaluators=evaluators, minutes=minutes,
                        prompt_md5=tasktext.checksum(text), setting=setting, provider=pl["provider"], api=pl["api"], turns=turns, fallback=list(fallback),
                        fallback_always=bool(fallback_always), dataset_md5=datasets.checksum(dataset), endpoint_env=gateway, isolation=isolation)
            if again:                                                         # a second attempt by hand may go to another endpoint (away from the one that
                this.pop("endpoint_env")                                      # failed): recorded with the attempt, and the run's own stays as it was
            elif earlier.get("parts") and "endpoint_env" in earlier and earlier["endpoint_env"] is None:      # (merge(): the parts' endpoints differ)
                raise SystemExit(f"{name}: this run was put together from parts whose sessions went to different endpoints (`endpoint_env` of the starts in its run.json), "
                                 f"so it has no endpoint of its own to go on at. Its sessions are run again by hand (--again TARGETS --why ...), each with its endpoint "
                                 f"on record; anything else is a run of another name.")
            was = dict(earlier, isolation=earlier.get("isolation") or "sandbox")      # (a run recorded before there was a choice was made in the sandbox)
            differ = [k for k, v in this.items() if k in was and was[k] != v]
            if differ:
                raise SystemExit(f"{name}: a run of this name exists and is another test ({', '.join(f'{k}: {was[k]!r} there, {this[k]!r} now' for k in differ)}). "
                                 f"Give this run another name (--name), or remove {run_dir}.")
        try:
            with open(os.path.join(run_dir, "targets.json")) as f:
                where = json.load(f)
        except (OSError, ValueError):
            pass
        book = os.path.join(run_dir, "reruns.json")                          # which targets have had their second attempt: written BEFORE it starts
        try:
            with open(book) as f:
                had = json.load(f)
        except (OSError, ValueError):
            had = {}
        need = {r["target"]: {u["unit"] for u in r["units"]} for r in datasets.load(dataset)}
        if by_hand:
            # A decision by hand is for a run that is finished: every target this command names has its lines, or its second
            # attempt is booked and under way (a start with --again that was cut and is given again). The first pass folds
            # whatever has no lines: a command without the run's own --targets, --subset or --shard began every other target
            # of the dataset first, and a part grew into the targets of the other parts. Asked before anything is written
            # (the files are only read): a start that is refused is none, and is on no record.
            lines, have = _rows(os.path.join(run_dir, "units.jsonl"), mend=False)[0], {}
            for r in lines:
                have.setdefault(r["target"], set()).add(r["unit"])
            booked = {t for t, h in had.items() if not h.get("recorded", True)}
            without = sorted(r["target"] for _, r in todo if r["target"] not in booked and not need[r["target"]] <= have.get(r["target"], set()))
            if without:
                raise SystemExit(f"{name}: --again runs sessions of a finished run a second time, and {len(without)} of the targets this command names have no lines in "
                                 f"this run yet ({', '.join(without[:6])}{f' and {len(without) - 6} more' if len(without) > 6 else ''}). Give the command the run's own "
                                 f"--targets, --subset or --shard; or finish the run first, with the same command without --again and --why. Nothing was started.")
            # ... and only a session without a model is run again: where neither the lines of the run nor the record of the
            # session say whether it left one (a copy of a run without its sessions, a run put together from parts that were
            # moved since), the command once did nothing, said nothing and ended well.
            known = set(had) | {x["target"] for x in lines if x.get("model") or x.get("retry")}      # (run again already, or with a model: the loop below says so)
            unread = sorted(r["target"] for k, r in todo if r["target"] in by_hand and r["target"] not in known and _result(run_dir, k) is None)
            if unread:
                raise SystemExit(f"{name}: --again names {', '.join(unread)}, and how {'its session' if len(unread) == 1 else 'their sessions'} ended cannot be read here "
                                 f"(no result.json in the trace of the session, sessions/tNNN.trace: a copy of the run without its sessions, or a run put together from parts "
                                 f"that are no longer where they were). Only a session that left no model is run again, and nothing here says so. Nothing was started.")
        where.update({f"t{k:03d}": r["target"] for k, r in todo})             # every target ever folded under this name keeps its directory
        head = dict(name=name, target_set=dataset, harness=a["name"], harness_version=agent_version(a, isolation, runs_dir or C.RUNS), model=model, effort=effort,
                    endpoint_env=earlier["endpoint_env"] if (again and "endpoint_env" in earlier) else gateway,
                    minutes=minutes, databases=setting != "closed-book",
                    evaluators=evaluators,
                    shared_cores=shared,
                    started=earlier.get("started") or now,
                    harness_file=agents.record(a), harness_md5=description_md5(agents.record(a)),
                    prompt_md5=tasktext.checksum(text),
                    # what the earlier form of this file did not have
                    dataset=dataset, dataset_md5=datasets.checksum(dataset), setting=setting, provider=pl["provider"], api=pl["api"], turns=turns,
                    data=dict(pdb="the PDB as released before each target's release date" if setting == "open-book" else None,
                              seqdb=[d["name"] for d in datasets.info(dataset)["seqdb"]] if setting != "closed-book" else [],
                              search_programs=setting != "closed-book"),
                    fallback=list(fallback), fallback_always=bool(fallback_always),
                    rerun=rerun, shard=list(shard) if shard else None, file_limit=C.FILE_LIMIT, session_threads=C.CORES, bench_version=__version__,
                    isolation=isolation,
                    code=code_version(), starts=(earlier.get("starts") or ([earlier["started"]] if earlier.get("started") else [])) + [now],
                    targets_planned=len(where), units_planned=sum(len(r["units"]) for r in datasets.load(dataset) if r["target"] in set(where.values())))
        # A record that names no endpoint (a run made by earlier code) is given none by a decision by hand, whose command may
        # go elsewhere: nobody recorded where the run's own sessions went. Each second attempt of such a start has its endpoint
        # in the book (below). (The endpoint of the command was written down as the run's own, and the rule's attempts at
        # that start, which went there too, had no record of it.)
        if again and "endpoint_env" not in earlier:
            del head["endpoint_env"]
        if isolation == "container":                                          # what the sessions' containers are made from, and what the agent program is
            head["container"] = dict(image=C.SESSION_IMAGE, image_id=container.image_id(), exceptions=list(pl["exceptions"]),      # given beyond the rules (its description's `container`)
                                     memory_gb=C.SESSION_MEMORY_GB)        # the most memory a session's container may use (this machine's setting; None: no limit)
        if earlier.get("parts"):                                              # a run that was put together from parts (merge) and is started again (a session
            head["parts"] = earlier["parts"]                                  # run again by hand) stays their whole: without the record the tables took it and its parts for two runs
        # What may differ from one start of a run to the next stands at the top of this record as the LAST start had it. Each
        # start's own is kept beside the times of the starts: a run continued by another version of the agent program, by
        # other code or under another file limit said only what its last start was made with.
        head["start_records"] = starts_of(earlier) + [dict({"t": now, **{k: head[k] for k in PER_START}},
                                                           **({k: head["container"][k] for k in ("image_id", "memory_gb")} if isolation == "container" else {}))]
        # A start that finds one of its targets without its lines: the summary of an earlier start goes BEFORE this start is
        # on record (targets.json and run.json, next). It went only before the first session (below): a start that was cut
        # between its record and that point (a kill; a disk that was full when the evaluators were copied) left the summary
        # of a first look in a run whose record named more targets, and such a run counts as finished for having one.
        # (Read without mending: the lines are made whole below, where the question is asked once more.)
        scored = {}
        for r in _rows(os.path.join(run_dir, "units.jsonl"), mend=False)[0]:
            if isinstance(r, dict) and isinstance(r.get("target"), str) and isinstance(r.get("unit"), str):
                scored.setdefault(r["target"], set()).add(r["unit"])
        if any(not need[rec["target"]] <= scored.get(rec["target"], set()) for _, rec in todo):
            try:
                os.remove(os.path.join(run_dir, "summary.json"))
            except OSError:
                pass
        _write(os.path.join(run_dir, "targets.json"), json.dumps(where))      # (each file is replaced as a whole: a kill leaves the old one or the new)
        _write(os.path.join(run_dir, "run.json"), json.dumps(head, indent=1))
        evaluate = evaluate_dir(run_dir, evaluators) if evaluators else None
        # The evaluators' reports on every version of a model are made on the examiner's side, with the Python of the sessions.
        # An examiner beside session containers need not have one: the sessions' is in their image. The reports are then left
        # out, and that is said once, instead of an error beside every session.
        reports = isolation != "container" or os.path.isfile(os.path.join(C.RUNTIME, "bin", "python"))
        if not reports and [n for n in evaluators if n != "physics"]:
            say(f"{name}: the evaluators' reports on every version of a model (evaluations_all in a session's trace) are left out: they are made with the Python of "
                f"the sessions, which is not on this machine ({C.RUNTIME}); the sessions have theirs in their containers")
        no_pdb = no_pdb_dir(run_dir) if setting == "sequence-only" else None
        classes = datasets.classes(dataset)[0]
        torn = _rows(os.path.join(run_dir, "units.jsonl"))[1]                # (read before _settle, which reads the file too and would take a cut-off line out unsaid)
        _settle(run_dir, had)                                                # what a kill between the steps of a second pass left undone
        rows = _rows(os.path.join(run_dir, "units.jsonl"))[0]
        have = {}
        for r in rows:
            have.setdefault(r["target"], set()).add(r["unit"])
        short = sorted(t for t in have if t in need and not need[t] <= have[t])      # lines for only some of a target's units: the write was cut short
        if short:                                                            # (a full disk): the target is not done, and its lines go
            rows = [r for r in rows if r["target"] not in short]
            _write(os.path.join(run_dir, "units.jsonl"), "".join(json.dumps(r) + "\n" for r in rows))
        if torn or short:
            say(f"{name}: units.jsonl was cut short ({torn} broken line(s)" + (f"; {', '.join(short)} had lines for only some of their units" if short else "")
                + "): what was cut is taken out, and those targets are scored again from what their sessions left")
        done = {r["target"] for r in rows}
        # Targets to fold: the summary of an earlier start goes before a session begins. A run that was finished for some
        # targets and was started under its name for more (a first look with --targets, then the whole run) kept the summary
        # of the first start while the new sessions ran, and for good where the start was cut: fewer targets than the run
        # was to hold, in a run that counts as finished for having a summary.
        if any(rec["target"] not in done for _, rec in todo):
            try:
                os.remove(os.path.join(run_dir, "summary.json"))
            except OSError:
                pass
        # The endpoint of a session is the one on record for it, whichever start begins it: the run's own, or the one its
        # booked second attempt names (below). Each start once gave every session it began the settings of its own command:
        # one with `--again T --env ...` sent the rule's second attempts there too, with no record; and a second attempt by
        # hand that was cut and continued by the plain command went to the run's endpoint under a record that named the other.
        # (No endpoint of the run's own: a whole of parts made at different endpoints, merge(); a record of earlier code that names none.)
        own = head["endpoint_env"] if isinstance(head.get("endpoint_env"), dict) else gateway

        def endpoint_of(t):
            named = (had.get(t) or {}).get("endpoint_env")
            return named if isinstance(named, dict) else own

        lock = threading.Lock()
        pool = pool or cores.CorePool()                                       # the session cores of this machine that no live session holds
        workers = max(1, min(int(n_concurrent or len(pool.cores)), len(pool.cores)))
        endings = {}

        def tell(words):                                                     # a progress line that cannot be printed (the reader of a pipe is gone) ends no run
            try:
                say(words)
            except OSError:
                pass

        undone = {}                                                          # targets that this start leaves without lines, by a failure of the examiner's own: {target: what failed}

        def one(k_rec, retry=None):
            """One target, to its lines (finish()). A failure of the examiner's own at one target never ends the run: the
            target is left without lines, that is said, and the others go on. The next start of the run does the target:
            a session that had ended is then scored as it stands, and one whose agent program was never started is
            begun. (A refusal, SystemExit, holds for every session of the run and ends it, as it did.)"""
            try:
                finish(k_rec, retry)
            except Exception as ex:
                t = k_rec[1]["target"]
                with lock:
                    undone[t] = " ".join((str(ex) if isinstance(ex, (NotScored, NotStarted)) else f"{type(ex).__name__}: {str(ex)[:200]}").split())
                tell(f"{name} {t}: NOT SCORED, by a failure of the examiner's own ({undone[t]}): no lines are written for it, and nothing counts as zero")

        def finish(k_rec, retry=None):
            k, rec = k_rec
            if rec["target"] in done and not retry:
                return
            wd = os.path.join(run_dir, "sessions", f"t{k:03d}")
            second = retry or (had.get(rec["target"]) or {}).get("kind")      # the kind of its second attempt, if this is one
            # A session that had ended when an earlier start of the run was cut stands, and is scored as it is (_ended). Never
            # the session that this start has just booked for a second attempt (retry): that one is what is replaced.
            res = None if retry else _ended(wd, rec["target"] in had)
            stood = res is not None
            if stood:
                model_file = model_of(wd)
            else:
                to = endpoint_of(rec["target"])
                if to != gateway:                                             # said: the settings of a command are the endpoint of the attempts by hand it books, and
                    # of no other session it begins (a booked attempt that was cut and is named again with another --env went where the book said, in silence)
                    tell(f"{name} {rec['target']}: its session goes to the endpoint on record for it ({_settings(to)}), which is not the one of this command ({_settings(gateway)})")
                # A core of its own: taken from the cores no live session holds, and given back when the session has ended.
                lease = None if shared else pool.acquire(priority)
                before = _record_of(wd)                                       # (of a session of an earlier start that was cut off, if one lies here: fold() puts it aside)
                try:                                                          # (the provider with the run's interface: a session takes the one its run was planned with)
                    model_file, res = fold(wd, rec, text, minutes, a, model, effort, f"t{k:03d}", C.SHARED_CORES if shared else lease[0], dataset, setting, evaluators, evaluate,
                                           providers.with_interface(pl["provider"], pl["api"]), fallback if (fallback_always or second == "safeguard") else (), turns, no_pdb,
                                           start_gap, at_endpoint(to), isolation, label)
                except Exception as ex:
                    # The examiner itself failed at this session. Where the agent program had not been started, there is no
                    # session: the target stays undone (one()). Where it had, the session has had its attempt, whatever the
                    # examiner ran into afterwards (seen: a closing record whose numbers were no numbers): it is put on
                    # record as ended, is scored on what it left, and is never begun anew. A program can print what its
                    # reader fails on, and begun anew at every start of the run it had as many attempts as it liked.
                    # (The record has every field a session's own result has, those it cannot know as null: docs/results.md.)
                    if _record_of(wd) in (None, before):
                        raise
                    res = dict(ok=False, final="", minutes=None, turns=None, cost_usd=None, cost_from=None, tokens=None, exit_code=None, stop="examiner error",
                               examiner_error=f"{type(ex).__name__}: {str(ex)[:300]}", harness=a["name"], model=model, effort=_effort_taken(a, pl["api"], effort),
                               provider=pl["provider"], api=pl["api"], isolation=isolation,
                               **({"container": {k: v for k, v in head["container"].items() if k != "memory_gb" or v}} if isolation == "container" else {}))
                    model_file = model_of(wd)
                    _write(os.path.join(wd + ".trace", "result.json"), json.dumps(dict(res, attempt=2 if second else 1), indent=1))
                finally:
                    if lease:
                        pool.release(*lease)
                if never_started(res):                                        # there was no session (the top of this file): the target stays undone (one()),
                    raise NotStarted(words(res.get("not_started")).strip()[:400] or "its agent program was never started")      # with no lines and no second attempt
            # The mark `safeguard` of a session: the provider's filter refused its last call (the gateway's record), or the rule
            # below takes it for stopped by a safeguard. Never its own last words alone: a session that wrote about safeguards
            # was marked, and counted in the summary, as one that a provider had stopped.
            refused = bool(res.get("blocked"))
            after = []
            if res.get("examiner_error"):
                after.append(f"the examiner failed at this session ({words(res['examiner_error'])[:300]}): it is scored on what it left, and the rule runs it no second time")
            try:
                scores = score_for_a_run(model_file, rec, wd + ".scored.pdb")
            except NotScored as ex:                                           # the examiner's own failure, at every try: no score, so no lines (one())
                scores = _out_of_time(wd + ".trace", ex)                      # (raised again, but for a model the program has not returned on at start after start)
                after.append(f"the scoring program did not return within its time on this model at {NOT_SCORED_STARTS} starts of the run: its measures are zero, as the scorer gives them")
            except Exception as ex:                                           # a model the examiner cannot even read (a file made unreadable): no model
                scores = {u["unit"]: dict(GDT_TS=0.0, TM_score=0.0, error=repr(ex)[:200]) for u in rec["units"]}
                after.append(f"the model could not be read: {type(ex).__name__}: {str(ex)[:160]}")
            apr, versions, reported, failed, unscored = 0.0, [], 0, set(), []
            for what, step in (("atoms per residue", lambda: atoms_per_residue(model_file) if model_file else 0.0),
                               ("scores of the versions", lambda: score_versions(wd + ".trace", rec, unscored)),      # the score along the way (examiner side; the session never saw one)
                               ("evaluator reports of the versions", lambda: evaluate_versions(wd + ".trace", evaluators) if reports else 0),
                               ("pruning", lambda: prune(wd, wd + ".trace", prune_mb, wd + ".private") if prune_mb else None)):
                try:                                                          # a failure of what follows a session must not lose the session: its score is
                    out = step()                                              # written all the same, and the failure is said beside it
                except Exception as ex:
                    after.append(f"{what}: {type(ex).__name__}: {str(ex)[:160]}")
                    failed.add(what)
                    continue
                if what == "atoms per residue":
                    apr = out
                elif what == "scores of the versions":
                    versions = out
                elif what == "evaluator reports of the versions":
                    reported = out
            # The versions the session kept, and those of them that were worked on (score_versions, _chosen): said where they differ.
            kept = max(len(versions_kept(wd + ".trace")), len(versions))
            if len(versions) < kept and "scores of the versions" not in failed:
                after.append(not_all("scores of the versions", len(versions), kept, len(unscored)) + (f": {unscored[0]}" if unscored else ""))
            if reported < kept and reports and [n for n in evaluators if n != "physics"] and "evaluator reports of the versions" not in failed:
                after.append(not_all("evaluator reports of the versions", reported, kept))
            kind, reason, fault = _classed(wd + ".trace", res, bool(model_file))
            if fault:
                after.append(fault)
            refused = refused or kind == "safeguard"                          # (also a session whose program went on with a model the gateway does not serve)
            if retry is None and rec["target"] in had:                        # a second attempt that an interruption cut short: this is it
                retry = had[rec["target"]].get("kind") or "second attempt"
            endings[rec["target"]] = (kind, reason)
            try:                                                              # how the session ended, in the terms of the rule above, beside its result
                _write(os.path.join(wd + ".trace", "result.json"), json.dumps(dict(res, ending=kind, ending_reason=reason or None, attempt=2 if retry else 1), indent=1))
            except OSError:
                pass
            lines = []
            counted = {key: res.get(key) if number(res.get(key)) else None for key in ("minutes", "turns", "cost_usd")}      # (the program's word: numbers, or nothing)
            for unit, s in scores.items():
                row = dict(unit=unit, target=rec["target"], length=rec["length"], gdt_ts=float(s["GDT_TS"]), tm=float(s["TM_score"]),
                           model=bool(model_file), atoms_per_residue=apr, versions=kept,
                           best_version_gdt_ts=max([v["units"].get(unit, 0.0) for v in versions] or [0.0]),
                           minutes=counted["minutes"], turns=counted["turns"], cost_usd=counted["cost_usd"], stop=res.get("stop"),
                           safeguard=refused, harness=a["name"], model_name=model, target_set=dataset, databases=setting != "closed-book", evaluators=",".join(evaluators) or "none",
                           error=s.get("error"), last=words(res.get("final"))[:160] if not model_file else None,
                           # what the earlier form of this file did not have
                           gdt_ha=float(s.get("GDT_HA", 0.0)), lddt=round(100 * float(s.get("lDDT", 0.0)), 2), lddt_ca=round(100 * float(s.get("lDDT_CA", 0.0)), 2),
                           setting=setting, provider=pl["provider"], session=f"t{k:03d}", ending=kind)
                if len(versions) < kept:                                   # (not every version was scored: the best of them is the best of those that were)
                    row["versions_scored"] = len(versions)
                if classes.get(unit) is not None:
                    row["class"] = classes[unit]
                if res.get("fallback_calls"):
                    row.update(fallback_calls=res["fallback_calls"], model_calls=res.get("model_calls"))
                if retry:
                    row["retry"] = retry
                if after:
                    row["after_session_errors"] = after
                lines.append(json.dumps(row) + "\n")
            with lock, open(os.path.join(run_dir, "units.jsonl"), "a") as f:   # all lines of a target in one write: a kill leaves all of them or none whole
                f.write("".join(lines))
                f.flush()
                os.fsync(f.fileno())
            bad = sorted({" ".join(str(s["error"]).split()) for s in scores.values() if s.get("error")})      # (units whose zero is no measure of a structure)
            tell(f"{name} {rec['target']}: " + (f"GDT_TS {statistics.mean(float(s['GDT_TS']) for s in scores.values()):.1f}" if model_file else f"no model ({kind}{': ' + reason if reason else ''})")
                 + (f", {counted['minutes']} min" if counted["minutes"] is not None else ", time not known") + (" [run again]" if retry else "")
                 + (" [its session had ended before this start of the run: scored as it stands]" if stood else "")
                 + (f" [zero on {sum(1 for s in scores.values() if s.get('error'))} of {len(scores)} units because the model could not be scored there: {bad[0][:160]}]" if bad else ""))

        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(one, todo))

        # Sessions that are run again (the rule at the top of this file): once, after the others have ended.
        again = {}

        with_model = {r["target"] for r in rows if r.get("model")}           # of the sessions an earlier start scored: those it found a model of
        # ... and those whose lines say that they are second attempts (`retry`). In a run of this code the book has each of
        # them. A run made by earlier code has no book (its sessions were replaced by those of another run), and a copy of a
        # run can be without the file: there the book alone was asked, and the rule, or a decision by hand, ran a session
        # that had been run again once more.
        replaced = {r["target"] for r in rows if r.get("retry")}

        def how_it_ended(k, t):
            """Of a session that an earlier start of this run scored: read from what it left, by the test one() had then."""
            if t in with_model:                                              # (the lines of the run say it, whatever the session left; and a copy of a run
                return "model", ""                                           # may hold no session: asked by hand, such a target got no answer at all)
            res = _result(run_dir, k)
            if res is None:
                return None, None
            return _classed(os.path.join(run_dir, "sessions", f"t{k:03d}.trace"), res, False)[:2]

        for k, rec in todo:
            t = rec["target"]
            if t not in by_hand or t in undone:                              # (a target without lines has nothing to be replaced: it is scored first, at the next start)
                continue
            kind = (endings.get(t) or how_it_ended(k, t))[0]
            if kind == "model":
                tell(f"{name} {t}: has a model: not run again (a session that delivered a model stands)")
            elif t in had or t in replaced:
                tell(f"{name} {t}: was run again once already: not a second time")
            elif kind is not None:
                again[t] = ("by hand", why.strip(), (k, rec))
        if rerun == "paper":
            for k, rec in todo:
                t = rec["target"]
                if t in had or t in replaced or t in again or t in undone:
                    continue
                kind, reason = endings.get(t) or how_it_ended(k, t)          # (scored by an earlier start of this run: read how its session ended)
                if kind in ("infrastructure", "filter", "safeguard"):
                    again[t] = (kind, reason, (k, rec))
        if again:
            n = 1
            while os.path.exists(os.path.join(run_dir, f"units.before_retry_{n}.jsonl")):
                n += 1
            # Where a second attempt goes: one by hand to the endpoint of this start (away from the one that failed), one by the
            # rule to the run's own. Booked with the attempt where it is not the run's own (so every one, where the run's record
            # names none), and whichever start then begins the attempt takes it from the book (endpoint_of).
            had.update({t: dict(dict(kind=kind, why=reason, t=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), kept=f"units.before_retry_{n}.jsonl", recorded=False),
                                **(dict(endpoint_env=to) if to != head.get("endpoint_env") else {}))
                        for t, (kind, reason, _) in again.items() for to in [gateway if kind == "by hand" else own]})
            _write(book, json.dumps(had, indent=1))                          # booked first; then the run as it first ended is kept and the booked lines taken
            _settle(run_dir, had)                                            # out (a kill between these steps is made good by the next start)
            tell(f"{name}: {len(again)} sessions are run again ({', '.join(f'{t}: {v[0]}' for t, v in again.items())})")
            with ThreadPoolExecutor(workers) as ex:
                list(ex.map(lambda v: one(v[2], retry=v[0]), again.values()))
        # What was replaced, why, and both scores: one line per pass of second attempts, written when its sessions are all scored
        # (also by a later start of the run, if this one is cut short in between).
        open_ = {}
        for t, h in had.items():
            if not h.get("recorded", True):
                open_.setdefault(h.get("kept"), []).append(t)
        for kept, ts in sorted(open_.items(), key=lambda x: str(x[0])):
            new = _rows(os.path.join(run_dir, "units.jsonl"))[0]
            if not all(any(u["target"] == t and u.get("retry") for u in new) for t in ts) or not kept or not os.path.exists(os.path.join(run_dir, kept)):
                continue                                                     # a second attempt that has not been scored yet: its line follows when it has
            old = _rows(os.path.join(run_dir, kept))[0]
            by = lambda rows, t: [round(u["gdt_ts"], 1) for u in rows if u["target"] == t]
            if not any(x.get("kept") == kept and x.get("targets") == sorted(ts) for x in _rows(os.path.join(run_dir, "repairs.jsonl"))[0]):
                # (else: the line was written by a start that was killed before it could note so in the book)
                with open(os.path.join(run_dir, "repairs.jsonl"), "a") as f:
                    f.write(json.dumps(dict(t=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), retry="second attempt", targets=sorted(ts),
                                            why={t: f"{had[t].get('kind')}: {had[t].get('why')}" for t in ts}, gdt_ts_before={t: by(old, t) for t in ts},
                                            gdt_ts_after={t: by(new, t) for t in ts}, run_mean_before=round(statistics.mean(u["gdt_ts"] for u in old), 1),
                                            run_mean_after=round(statistics.mean(u["gdt_ts"] for u in new), 1), kept=kept,
                                            # (the endpoint of every attempt whose book entry names one. Also one with no setting at all, the gateway's
                                            # default: asked by its truth, such an attempt was in the book and not in this line)
                                            **({"endpoint_env": {t: had[t]["endpoint_env"] for t in ts if isinstance(had[t].get("endpoint_env"), dict)}}
                                               if any(isinstance(had[t].get("endpoint_env"), dict) for t in ts) else {}))) + "\n")
            for t in ts:
                had[t]["recorded"] = True
            _write(book, json.dumps(had, indent=1))
        if undone:                                                           # (the books of the second attempts are in order; what is missing is lines)
            try:                                                             # a summary of an earlier start no longer says what the run holds, and a run
                os.remove(os.path.join(run_dir, "summary.json"))            # with one counts as finished (merge, the fleet)
            except OSError:
                pass
            raise SystemExit(_not_finished(name, undone))
        summary = dict(head, **summarise(run_dir))
        summary.pop("harness_file", None)
        _write(os.path.join(run_dir, "summary.json"), json.dumps(summary, indent=1))
        return summary
    finally:
        if label:                                                        # however the run ends: no container of its sessions stays behind (each session
            try:                                                         # removes its own; this is for one that could not)
                container.remove_leftovers(label)
            except Exception as ex:                                      # (said, and never in the way of what the run itself has to say)
                try:
                    say(f"{name}: {ex}")
                except OSError:
                    pass
        lock_file.close()


# ------------------------------------------------------------------------------------------------ parts of a run, and scoring again
def _record_whole(d, part, absent=None):
    """A record of a run for a command that only reads the run (rescore(), merge()): run.json, targets.json, the book of
    second attempts. -> what it holds; `absent` for a file that is not there, where one is given. One that is not there,
    cannot be read (half written, too deep to read, a file that does not open) or is no record ends the command with a
    sentence, before anything is written: read as it came, each ended these commands with a Python error. Of run.json
    what names the run's dataset must be a name: the command opens it."""
    path = os.path.join(d, part)
    try:
        with open(path) as f:
            x = json.load(f)
    except FileNotFoundError:
        if absent is not None:
            return absent
        raise SystemExit(f"{d}: not a run (no {part})")
    except (OSError, ValueError, RecursionError) as ex:
        raise SystemExit(f"{d}: {part} cannot be read ({type(ex).__name__}). Nothing was written.")
    if not isinstance(x, dict):
        raise SystemExit(f"{d}: {part} holds no record (a JSON object). Nothing was written.")
    named = (x.get("dataset") or x.get("target_set")) if part == "run.json" else None
    if named and not isinstance(named, str):
        raise SystemExit(f"{d}: run.json names no dataset (its `dataset` or `target_set` is no text). Nothing was written.")
    return x


def _lines_whole(d, part="units.jsonl", numbers=(), also=()):
    """The lines of a file of a run for a command that only reads the run (rescore(), merge()). -> [line]; [] for a file
    that is not there. A line that cannot be read or is no record ends the command with a sentence that names it,
    before anything is written: a last line that a kill cut in half (the next start of the run takes it out), or damage
    from outside. So does a line of units.jsonl that does not name its target and its unit, or has not what the
    command takes from it: under each name of `numbers` a number, and something under each name of `also`. An empty
    line is none."""
    path, rows = os.path.join(d, part), []
    try:
        with open(path) as f:
            for k, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except (ValueError, RecursionError) as ex:
                    raise SystemExit(f"{path}, line {k}: cannot be read ({type(ex).__name__}): the run was cut while it wrote the line, or the file was damaged. "
                                     + ("A start of the run under its own name takes a line that was cut out and scores its target again. " if part == "units.jsonl" else "")
                                     + "Nothing was written.")
                if not isinstance(r, dict):
                    raise SystemExit(f"{path}, line {k}: not a line of a run (no record). Nothing was written.")
                if part == "units.jsonl" and not (isinstance(r.get("target"), str) and isinstance(r.get("unit"), str) and all(number(r.get(key), None) for key in numbers)
                                                  and all(key in r for key in also)):
                    raise SystemExit(f"{path}, line {k}: not the line of a unit (a record with its `target` and its `unit`"
                                     + "".join(f", `{key}` as a number" for key in numbers) + "".join(f", `{key}`" for key in also) + "). Nothing was written.")
                rows.append(r)
    except FileNotFoundError:
        return []
    except OSError as ex:
        raise SystemExit(f"{path} cannot be read ({type(ex).__name__}). Nothing was written.")
    return rows


def _named_targets(d, where):
    """targets.json as {session: target} for a command that only reads the run: a value that is no name (a list where
    the target belongs) ends the command with a sentence."""
    odd = sorted(s for s, t in where.items() if not isinstance(t, str))
    if odd:
        raise SystemExit(f"{d}: targets.json names no target for {', '.join(odd[:6])}{f' and {len(odd) - 6} more' if len(odd) > 6 else ''} (a value that is no name). "
                         f"Nothing was written.")
    return where


def merge(name, parts, runs_dir=None):
    """Put the parts of one run (started with --shard on several machines, or with different --targets) together as the run
    `name`. The parts must be the same test (same agent, model, effort, dataset, setting, evaluators, time, task text and isolation),
    each must be finished, and no target may be in two of them: all of this is checked before anything is written, so a
    merge that is refused leaves nothing behind. So is whether each part can be read: its run.json, its targets.json,
    its lines and what it holds of second attempts (_record_whole, _lines_whole); one that cannot ends the command
    with a sentence that names it. Session directories are linked, not copied. The record of the whole
    names an endpoint (`endpoint_env`) where every part had the same and none (null) where they differ; each start in
    its `start_records` has its part's. -> the summary of the whole."""
    root = runs_dir or C.RUNS
    dirs = [p if os.path.isdir(p) else os.path.join(root, p) for p in parts]
    heads = [_record_whole(d, "run.json") for d in dirs]                 # (one that is not there: "not a run (no run.json)")
    for d, h in zip(dirs, heads):                                        # (the whole names its parts by their names)
        if not isinstance(h.get("name"), str):
            raise SystemExit(f"{d}: run.json does not name its run (no `name` that is a text). Nothing was written.")
    same = ("harness", "model", "effort", "target_set", "databases", "evaluators", "minutes", "prompt_md5", "setting", "provider", "api", "turns", "fallback",
            "fallback_always", "dataset_md5")
    for h in heads[1:]:
        diff = [k for k in same if k in h and k in heads[0] and h.get(k) != heads[0].get(k)]
        if (h.get("isolation") or "sandbox") != (heads[0].get("isolation") or "sandbox"):      # (a part without the record was made in the sandbox)
            diff.append("isolation")
        if diff:
            raise SystemExit(f"{h['name']} is not the same test as {heads[0]['name']}: {', '.join(diff)} differ")
    out = os.path.join(root, name)
    if os.path.lexists(out):
        raise SystemExit(f"{out} exists already")
    targets, seen, lines, links, repaired, books = {}, {}, [], [], [], []
    for d, h in zip(dirs, heads):
        where = _named_targets(d, _record_whole(d, "targets.json"))
        rows = _lines_whole(d, numbers=("gdt_ts", "tm"), also=("model",))    # (what the summary of the whole is made of: summarise())
        # (the part's record of what was run again, read here, where nothing is written yet. A book that could not be read
        # was passed over, and the whole had none of that part's)
        repaired.append(_lines_whole(d, "repairs.jsonl"))
        books.append(_record_whole(d, "reruns.json", absent={}))
        scored = {r["target"] for r in rows}
        unscored = sorted(set(where.values()) - scored)
        if unscored or not os.path.exists(os.path.join(d, "summary.json")):      # a part that an interruption left: the whole would look finished with fewer targets
            raise SystemExit(f"the part {h['name']} is not finished" + (f" ({len(unscored)} of its targets are not scored, e.g. {unscored[0]})" if unscored else " (no summary.json)")
                             + ": start it again under its own name first")
        for t in sorted(scored):
            if t in seen:
                raise SystemExit(f"the target {t} is in more than one part ({seen[t]} and {h['name']})")
            seen[t] = h["name"]
        for s, t in sorted(where.items()):
            new = s
            while new in targets:                                        # parts made by an earlier form of the code number their own targets from 0
                new = f"t{int(new[1:]) + 500:03d}"
            targets[new] = t
            for entry in sorted(os.listdir(os.path.join(d, "sessions"))) if os.path.isdir(os.path.join(d, "sessions")) else []:
                if entry == s or entry.startswith(s + "."):               # the session, its private directory, trace, scored model, and every earlier attempt
                    links.append((os.path.join(d, "sessions", entry), new + entry[len(s):]))
        lines += [json.dumps(r) + "\n" for r in rows]
    tmp = f"{out}.merging.{os.getpid()}"                                 # written beside, then given its name: the name never stands for half a run
    os.makedirs(os.path.join(tmp, "sessions"))
    try:
        for src, dst in links:                                           # a part under the same runs directory is linked by its place relative to the
            real, top = os.path.realpath(src), os.path.realpath(root)    # whole: the links then hold wherever that directory is mounted or moved to
            inside = real.startswith(top + os.sep)
            os.symlink(os.path.relpath(real, os.path.join(top, name, "sessions")) if inside else real, os.path.join(tmp, "sessions", dst))
        with open(os.path.join(tmp, "units.jsonl"), "w") as f:
            f.writelines(lines)
        with open(os.path.join(tmp, "targets.json"), "w") as f:
            json.dump(targets, f)
        try:
            units_planned = sum(len(r["units"]) for r in datasets.load(dataset_of(heads[0], targets.values())) if r["target"] in set(targets.values()))
        except SystemExit:                                               # a dataset that is not here: the units the parts scored
            units_planned = len(lines)
        head = dict(heads[0], name=name, parts=[h["name"] for h in heads], shard=None, started=min(h.get("started") or 0 for h in heads),
                    starts=sorted(x for h in heads for x in (h.get("starts") or [])), targets_planned=len(targets), units_planned=units_planned,
                    # every start of every part, each with its part and the endpoint of that part: the top of this record is the first part's (they may differ in
                    # what is no part of the test)
                    start_records=sorted(({**e, **({"endpoint_env": h["endpoint_env"]} if "endpoint_env" in h and "endpoint_env" not in e else {}), "part": h["name"]}
                                          for h in heads if h.get("starts") for e in starts_of(h)), key=lambda e: e.get("t") or 0))
        # ... but for the endpoint: the parts of one run are made at different ones (a fleet under limits gives each the endpoint
        # with the most room), and the top of the whole named the first part's for the sessions of all. It names one where
        # every part had the same; where they differ, none (null), and a later start takes it so (run()).
        ends = [h["endpoint_env"] for h in heads if "endpoint_env" in h]
        if ends:
            head["endpoint_env"] = ends[0] if len(ends) == len(heads) and all(e == ends[0] for e in ends) else None
        with open(os.path.join(tmp, "run.json"), "w") as f:
            json.dump(head, f, indent=1)
        # What was run again in the parts, and the whole as it first ended: kept with the whole, so that it stands alone.
        if any(os.path.exists(os.path.join(d, "units.before_retry_1.jsonl")) for d in dirs):
            with open(os.path.join(tmp, "units.before_retry_1.jsonl"), "w") as f:
                for d in dirs:                                           # a part in which nothing was run again first ended as it stands
                    first = os.path.join(d, "units.before_retry_1.jsonl")
                    f.writelines(open(first if os.path.exists(first) else os.path.join(d, "units.jsonl")))
        book = {}
        with open(os.path.join(tmp, "repairs.jsonl"), "w") as f:
            for h, passes, had in zip(heads, repaired, books):
                f.writelines(json.dumps(dict(x, part=h["name"])) + "\n" for x in passes)
                book.update(had)
        if not os.path.getsize(os.path.join(tmp, "repairs.jsonl")):
            os.remove(os.path.join(tmp, "repairs.jsonl"))
        if book:
            with open(os.path.join(tmp, "reruns.json"), "w") as f:
                json.dump(book, f, indent=1)
        summary = dict(head, **summarise(tmp))
        summary.pop("harness_file", None)
        with open(os.path.join(tmp, "summary.json"), "w") as f:
            json.dump(summary, f, indent=1)
        os.rename(tmp, out)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return summary


def _as_scored(scored, rec, out=None):
    """score() of the copy a run keeps of a model as it was scored (sessions/tNNN.scored.pdb, renumbered already), for
    score_for_a_run(): every unit of its target, and whatever fails on a unit a zero with `error`, as score() gives it."""
    from .scoring.score import evaluate
    res = {}
    for u in rec["units"]:
        try:
            res[u["unit"]] = evaluate(scored, u["reference_path"], u["ranges"])
        except Exception as ex:
            res[u["unit"]] = dict(GDT_TS=0.0, TM_score=0.0, error=repr(ex)[:200])
    return res


def rescore(name, runs_dir=None):
    """Score the final models of a finished run again with this code's scorer, without touching the run's own files:
    -> <run>/units_rescored.jsonl (the lines of units.jsonl with GDT_TS, TM-score, GDT_HA and lDDT computed anew) and the
    largest difference of GDT_TS to what the run recorded. For runs made by earlier code (which did not store lDDT), and to
    check that a scorer built elsewhere gives the same numbers.
    A model is scored as for the lines of a run (score_for_a_run): a failure of the examiner's own is tried again, and
    where it stays nothing is written and the command ends with what failed. Where the scoring program fails by the
    model's doing, the unit's line has the zero and the rescoring's own `error`; the record counts such lines
    (units_with_error) and, apart, those of units the run had scored without one (failed): a scorer that fails where the
    run's did not is not the run's scorer. (Such a zero stood beside the run's own `error`, null, and only the largest
    difference said that anything was wrong; a process the kernel refused ended the command with a traceback.)
    A reference structure that is not on this machine ends the command before a model is scored, with the units that
    lack one. A model that the run could not read and wrote down as zero for it is that zero here too. A record of the
    run that cannot be read (run.json, targets.json, a line of units.jsonl), and a line whose unit has no session in
    targets.json or is no unit of the dataset, end the command with a sentence before a model is scored."""
    d = name if os.path.isdir(name) else os.path.join(runs_dir or C.RUNS, name)
    head = _record_whole(d, "run.json")
    where = {t: s for s, t in _named_targets(d, _record_whole(d, "targets.json")).items()}
    recs = {r["target"]: r for r in datasets.load(dataset_of(head, where))}
    rows = _lines_whole(d, numbers=("gdt_ts",))                          # (the score a line recorded: the largest difference is counted from it)
    if not rows:                                                         # (an empty file gave an empty units_rescored.jsonl, and then a Python error)
        raise SystemExit(f"{d}: not a run with results (no line in units.jsonl). Nothing was written.")
    # (a line whose target has no session in targets.json, or is no target of the dataset, or whose unit is none of its
    # target's: each ended the command with a Python error, the last after every model was scored)
    units_of = {t: {u["unit"] for u in rec["units"]} for t, rec in recs.items()}
    stray = sorted({f"{r['unit']} ({r['target']})" for r in rows if r["target"] not in where or r["unit"] not in units_of.get(r["target"], ())})
    if stray:
        raise SystemExit(f"{d}: {len(stray)} of the units in units.jsonl belong to no session of targets.json or to no target of the dataset, e.g. {', '.join(stray[:3])}. "
                         f"Nothing was written (units_rescored.jsonl is as it was).")
    # The references its models are scored against, asked for before one is opened (as a run asks, in plan()). One that is
    # not here was taken for a failure of the examiner's own: tried three times with the waits between, and then said
    # without the file, with advice for a machine short of processes.
    refs = {u["unit"]: u["reference_path"] for rec in recs.values() for u in rec["units"]}
    lacking = sorted({r["unit"] for r in rows if r.get("model") and r["unit"] in refs and not os.path.isfile(refs[r["unit"]])})
    if lacking:
        raise SystemExit(f"{d}: {len(lacking)} reference structures that its models are scored against are missing here (datasets/README.md says how to get them), "
                         f"e.g. {', '.join(lacking[:3])}. Nothing is written (units_rescored.jsonl is as it was).")
    out, worst, failed = [], 0.0, 0
    cache = {}
    for r in rows:
        t = r["target"]
        if t not in cache:
            kept = os.path.join(d, "sessions", where[t] + ".scored.pdb")       # the model as it was scored (renumbered), kept beside the session
            mf = os.path.join(d, "sessions", where[t], "model.pdb")
            tmp = os.path.join(d, "sessions", where[t] + ".rescored.pdb")
            try:
                if not r.get("model"):                                   # the session ended without a model: a file that is there now was written
                    cache[t] = score(None, recs[t], None)                # after its end (by a process it left behind) and is no submission
                elif os.path.isfile(kept):
                    cache[t] = score_for_a_run(kept, recs[t], None, scorer=_as_scored)
                elif os.path.isfile(mf) and not os.path.islink(mf):
                    try:
                        cache[t] = score_for_a_run(mf, recs[t], tmp)
                    except PermissionError as ex:
                        # A model that the session left unreadable: the run wrote it down as the model's zero, with the error
                        # (run()), and so does this. Said to be a failure of the examiner's own, such a run could be scored
                        # again on no machine. Only where the run's own lines have that zero: a file that the run could read
                        # and this command cannot is not the session's doing.
                        if ex.filename != mf or not r.get("error"):
                            raise
                        cache[t] = {u["unit"]: dict(GDT_TS=0.0, TM_score=0.0, error=repr(ex)[:200]) for u in recs[t]["units"]}
                else:
                    raise SystemExit(f"{d}: the model of {t} is not here (neither sessions/{where[t]}.scored.pdb nor sessions/{where[t]}/model.pdb): this copy of the run cannot be scored again")
            except (NotScored, OSError) as ex:
                raise SystemExit(f"{d}: {t}: {' '.join(str(ex).split())[:300]}. That is a failure of the examiner's own, and no score of the model: nothing is written "
                                 f"(units_rescored.jsonl is as it was). Start the command again where the machine has what it lacked (processes, memory, room on its "
                                 f"disk, time for the scoring program).")
            finally:
                if os.path.lexists(tmp):
                    os.remove(tmp)
        s = cache[t][r["unit"]]
        worst = max(worst, abs(float(s["GDT_TS"]) - r["gdt_ts"]))
        out.append(dict(r, gdt_ts=float(s["GDT_TS"]), tm=float(s["TM_score"]), gdt_ha=float(s.get("GDT_HA", 0.0)), lddt=round(100 * float(s.get("lDDT", 0.0)), 2),
                        lddt_ca=round(100 * float(s.get("lDDT_CA", 0.0)), 2), gdt_ts_recorded=r["gdt_ts"], error=s.get("error")))
        failed += bool(s.get("error")) and not r.get("error")
    with open(os.path.join(d, "units_rescored.jsonl"), "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in out)
    record = dict(run=os.path.basename(d.rstrip("/")), units=len(out), largest_gdt_ts_difference=round(worst, 3),
                  gdt_ts_mean=round(statistics.mean(r["gdt_ts"] for r in out), 2), lddt_mean=round(statistics.mean(r["lddt"] for r in out), 2))
    errors = sum(1 for r in out if r["error"])
    if errors:
        record["units_with_error"] = errors
    if failed:
        record["failed"] = failed
    return record
