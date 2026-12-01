#!/bin/bash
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
# Everything about this repository that one machine can check without a model and without the data:
#
#     scripts/check_release.sh [--word NAME ...]
#
#   1. the tests: of the benchmark's own code, of the data scripts and of the image's files (the three places pyproject.toml
#      names; tests/README.md says what each file checks and needs). A test skips, with its reason, what a machine
#      lacks; the step says first what this machine has of
#        the sandbox, the scorer, the reference structures     the tests that run a session, score a model, use real targets
#        Docker and the session image                          the tests of container isolation, which start real containers
#                                                              (DFB_DOCKER names the docker command, e.g. "sudo -n docker")
#        the code and the runs of the published results        the comparisons with them (DFB_EARLIER_REPOSITORY names a
#                                                              checkout of that code, DFB_EARLIER_RUNS and
#                                                              DFB_EARLIER_RUNS_CASP12 the directories of the runs)
#   2. every job file expands to runs, and every agent description is usable. A dry run needs what its runs are planned
#      with: the reference structures of the file's dataset and the libraries of its evaluators. A file for which this
#      machine lacks some of it is not expanded, and the step says what is missing
#   3. the whole pipeline with the agent that needs no model: sandbox, trace, scoring, a second attempt, the leaderboard;
#      its score must be the one the baseline has on these targets. Needs what a closed-book run of CASP16 needs (the
#      sandbox, the Python of the sessions, the scorer, the reference structures; `./dfb doctor --setting closed-book`
#      lists it): on a machine that lacks some of it the step is not run, and says what is missing
#   4. nothing in the files git holds looks like a person's or a machine's own (scripts/check_private.py; arguments of
#      this script go to it: --word NAME for names of other machines the work was done on)
# What a machine lacks is no failure of the code: the script goes on, and its last lines name what it asks of the machine
# and did not find (step 1: the needs tests/support.py machine() reports; steps 2 and 3: what the job files and the
# pipeline need). A test that skips for anything else is in pytest's own list of skipped tests. A release is checked on a
# machine where those last lines name nothing; pytest's list says what was still skipped there.
# Needs a Python that has pytest, numpy and scipy: DFB_PYTHON names it (default: python3). The tests and ./dfb then run
# under that one Python. DFB_CHECKS="2 3 4" runs those steps only (the tests take some minutes).
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
python="${DFB_PYTHON:-python3}"
# The steps, one word each. (Looked at word by word: `234`, or a value of one space, passed a check of the characters,
# chose no step, and the script ended `passed` without having run anything.)
checks=" "
for c in ${DFB_CHECKS:-1 2 3 4}; do
    case "$c" in [1-4]) checks="$checks$c ";; *) checks=" "; break;; esac
done
[ "$checks" != " " ] || { echo "DFB_CHECKS: the steps are 1 2 3 4, with a space between them, not '${DFB_CHECKS:-}'" >&2; exit 2; }
say() { printf '\n== %s\n' "$*"; }
want() { case "$checks" in *" $1 "*) return 0;; esac; return 1; }
ran=""                                                                    # the steps that were run
: > "$tmp/left.txt"                                                       # what this machine did not check, one line each

if want 1; then
say "1. the tests"
# (./dfb goes on with the sessions' Python where this one lacks numpy or scipy: the tests would then run under another Python than the pipeline below)
"$python" -c 'import pytest, numpy, scipy' 2>/dev/null || { echo "the tests need pytest, numpy and scipy, and $python lacks one of them: DFB_PYTHON=/a/python/that/has/them scripts/check_release.sh" >&2; exit 1; }
# What the tests can do on this machine, as they themselves ask it (tests/support.py); what is not here they skip.
PYTHONPATH=tests PYTHONDONTWRITEBYTECODE=1 "$python" - "$tmp/left.txt" <<'MACHINE'
import sys
import support as T
with open(sys.argv[1], "a") as left:
    for need, here, words in T.machine():
        print(("   NOT HERE  " if here is False else "   ") + f"{need}: {words}")
        if here is False:
            left.write(f"step 1, the tests, {need}: {words}\n")
MACHINE
"$python" -m pytest -q -p no:cacheprovider
ran="$ran 1"
fi

if want 2; then
say "2. the job files and the agent descriptions"
for f in configs/*.toml; do
    grep -q '^\[\[runs\]\]' "$f" || continue                              # (the example of a nodes file is no job file)
    if ./dfb run -c "$f" --dry-run > "$tmp/dry.txt" 2> "$tmp/dry.err"; then
        n=$(grep -c '^dfb run' "$tmp/dry.txt" || true)
        if [ "$n" = 0 ]; then
            cat "$tmp/dry.txt"
            cat "$tmp/dry.err" >&2
            echo "$f: its dry run names no run" >&2
            exit 1
        fi
        echo "$f: $n runs"
    else
        # A dry run plans as a run does, and ends as one where this machine lacks the reference structures of the file's
        # dataset or the library of one of its evaluators: no fault of the file (step 3 has the same rule). Every other
        # end is one. (Any end of a dry run ended the whole check here, before steps 3 and 4 and without the last lines:
        # on a machine with the references of one dataset alone, and on every machine without the evaluators' libraries.)
        lacking=$(awk '/^[0-9]+ reference structures of the dataset [^ ]+ are missing/ {printf "%s%s", sep, $0; sep = "; "}
                       /^the [a-z]+ evaluator needs .*, which is not here/ {sub(/\. `dfb doctor` says what this machine has.*/, ""); printf "%s%s", sep, $0; sep = "; "}' "$tmp/dry.err")
        if [ -z "$lacking" ]; then
            cat "$tmp/dry.txt"
            cat "$tmp/dry.err" >&2
            exit 1
        fi
        echo "$f: not expanded: this machine lacks what its runs are planned with: $lacking"
        echo "step 2, the job file $f was not expanded: $lacking" >> "$tmp/left.txt"
    fi
done
for a in $(./dfb agents | awk 'NF && $1 !~ /^A$/ {print $1}' | grep -v '^$' | head -50); do
    [ -f "agents/$a/agent.json" ] || continue
    ./dfb agents "$a" | tail -1 | sed "s/^/$a: /"
done
ran="$ran 2"
fi

if want 3; then
say "3. the pipeline, with the agent that needs no model"
if ./dfb run -a baseline-extended -m none -d casp16 --setting closed-book --evaluator none --subset v0 --minutes 1 --start-gap 0 -k 2 -o "$tmp/runs" > "$tmp/run.txt" 2> "$tmp/run.err"; then
    cat "$tmp/run.err" >&2
    tail -3 "$tmp/run.txt"
    ./dfb leaderboard "$tmp/runs" -d casp16 --subset v0 | head -8         # (a board without --subset counts only runs of the whole dataset)
    # Exit codes do not tell a scorer that fails: its rows get 0.0 with an `error`, and the run ends well all the same. The
    # straight chain of the baseline has one score on these 20 targets, on every machine: the whole chain (dataset,
    # references, sandbox, scorer) is held to it, in both runs, and no row may carry an error.
    score="GDT_TS 7.3, TM-score 0.074, lDDT 4.4; 20 of 20 targets with a model"
    if [ "$(grep -c "_r[12]: $score" "$tmp/run.txt")" != 2 ]; then
        echo "NOT the baseline's score on these targets, which is, for each of the two runs: $score" >&2
        exit 1
    fi
    "$python" - "$tmp/runs" <<'ROWS'
import glob, json, sys
bad = [(f.split("/")[-2], r["unit"], r["error"]) for f in sorted(glob.glob(sys.argv[1] + "/*/units.jsonl")) for r in map(json.loads, open(f)) if r.get("error")]
for run, unit, error in bad[:5]:
    print(f"{run} {unit}: {str(error)[:200]}", file=sys.stderr)
sys.exit(f"{len(bad)} rows of the two runs carry an error: the scorer failed on them" if bad else 0)
ROWS
    ran="$ran 3"
else
    # A run says, before its first session, what it needs and this machine lacks: the reference structures of its
    # dataset (one sentence), and everything else as the rows `dfb doctor` prints. What a machine lacks is no fault of
    # the code. A description or a program of the repository that does not work is one (the rows that begin with
    # `agent`), and so is every other way a run can fail.
    lacking=$(awk '/^this machine lacks what these runs need:/ {on = 1; next} /^`dfb doctor` says more/ {on = 0}
                   on && /^  / && !/^  agent / {sub(/^  /, ""); printf "%s%s", sep, $0; sep = "; "}
                   /^[0-9]+ reference structures of the dataset [^ ]+ are missing/ {printf "%s%s", sep, $0; sep = "; "}' "$tmp/run.err")
    if [ -z "$lacking" ]; then
        tail -20 "$tmp/run.txt"
        cat "$tmp/run.err" >&2
        exit 1
    fi
    echo "   not run: this machine lacks what the step needs: $lacking"
    echo "step 3, the pipeline with the agent that needs no model: this machine lacks $lacking" >> "$tmp/left.txt"
fi
fi

if want 4; then
say "4. nothing private in what git holds"
"$python" scripts/check_private.py "$@"
ran="$ran 4"
fi

ran="${ran# }"
if [ -z "$ran" ]; then say "no step was run (asked for:${checks% })"
elif [ "$ran" != "1 2 3 4" ]; then say "passed (of the four steps, only: $ran)"
elif [ -s "$tmp/left.txt" ]; then say "the four steps passed, with parts that this machine could not check"
else say "all checks passed"; fi
if [ -s "$tmp/left.txt" ]; then
    echo "Not checked on this machine, which lacks what it needs (no failure; a release is checked where nothing is listed here):"
    sed 's/^/  /' "$tmp/left.txt"
fi
