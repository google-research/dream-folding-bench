#!/usr/bin/env python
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
"""Does the rule for sessions that are run again, as this code applies it by itself, do what was done for the published runs?

    DFB_EARLIER_RUNS=/path/to/the/runs python tests/parity/test_rule_parity.py

For the published results the sessions to run again were chosen in steps, some by hand (docs/rules.md has the rule). This
code decides by itself, when a session ends (dfbench/run.py, ending()). Here every session of the published CASP16 runs
whose FIRST attempt ended without a model is classed by ending(), from the kept first attempt, and the class is compared
with what was in fact done with the session (repairs.jsonl of its run):

    safeguard       every session that was run again with the fallback model served must be classed so, and no other
    filter          every session that was run again after a provider's filter refused it must be classed so, except the four
                    named in NOT_LOGGED: their runs' gateway did not yet write a refusal into its log (the agent program's
                    own record told it then)
    infrastructure  every session classed so was run again; the sessions that were run again for that reason and are NOT
                    classed so are the twelve named in BY_HAND: sessions of one model that ended without a model, eleven at
                    their time limit and one by itself, while the endpoint left calls unanswered and the agent program
                    waited its thirty minutes for each (the setting this code ships; nothing was corrected). They were run
                    again by hand, away from that endpoint; the rule does not cover them (docs/rules.md; `dfb run --again`
                    does the same on record)
Both lists are exact: one session more or fewer in either fails the test.
Skipped when the published runs are not on this machine.
"""
import collections
import glob
import json
import os
import re
import sys

NEW = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, NEW)
ROOT = os.environ.get("DFB_EARLIER_RUNS") or ""
BY_HAND = ({("carbon_gp_dboff_r3", s) for s in ("t000", "t007", "t011", "t023")} | {("carbon_gp_dbon_r2", "t012")}
           | {("carbon_gp_dbon_r3", s) for s in ("t011", "t012", "t015", "t016", "t024", "t029", "t051")})
NOT_LOGGED = {("argon_gp_dboff_r1", "t004"), ("argon_gp_dboff_r1", "t013"), ("hydrogen_gp_dboff_r1", "t002"), ("neon_gp_dboff_r1", "t022")}


def table():
    """-> ({(class by this code, what was done): count}, {the same: [examples]})."""
    from dfbench import run as R
    runs = sorted(d for d in os.listdir(ROOT) if re.fullmatch(r"[a-z0-9]+_(gp|ros|none)_db(on|off)_r[123]", d))
    tab, where_ = collections.Counter(), collections.defaultdict(list)
    for run in runs:
        rd = os.path.join(ROOT, run)
        try:
            where = json.load(open(os.path.join(rd, "targets.json")))
        except (OSError, ValueError):
            continue
        why = {}
        if os.path.exists(os.path.join(rd, "repairs.jsonl")):
            for line in open(os.path.join(rd, "repairs.jsonl")):
                rec = json.loads(line)
                for t in rec.get("targets", []):
                    w = (rec.get("why") or {}).get(t, "").lower()
                    why[t] = "fallback" if "fallback" in w else "filter" if ("filter" in w or "safeguard" in w) else "infrastructure"
        for s, t in where.items():
            attempts = sorted(glob.glob(os.path.join(rd, "sessions", s + ".trace.attempt*")), key=lambda p: int(p.rsplit("attempt", 1)[1]))
            first = attempts[0] if attempts else os.path.join(rd, "sessions", s + ".trace")
            try:
                res = json.load(open(os.path.join(first, "result.json")))
            except (OSError, ValueError):
                continue                                                 # an attempt that had not ended when its run was started again: a restart, no rerun
            if os.path.exists(os.path.join(first, "models", "v001.pdb")):
                continue
            kind, _ = R.ending(first, res)
            done = why.get(t) or ("again, without a record" if attempts else "not again")
            tab[(kind, done)] += 1
            where_[(kind, done)].append((run, s, res.get("stop")))
    return tab, where_


def check():
    """-> what is not as the top of this file says: [text]."""
    tab, where_ = table()
    wrong = []
    for (kind, done), n in tab.items():
        if done == "fallback" and kind != "safeguard":
            wrong.append(f"{n} sessions were run again with the fallback model but are classed {kind}: {where_[(kind, done)][:3]}")
        if kind == "safeguard" and done != "fallback":
            wrong.append(f"{n} sessions are classed safeguard but were {done}: {where_[(kind, done)][:3]}")
        if kind == "filter" and done != "filter":
            wrong.append(f"{n} sessions are classed filter but were {done}: {where_[(kind, done)][:3]}")
        if kind == "infrastructure" and done == "not again":
            wrong.append(f"{n} sessions are classed infrastructure but were not run again: {where_[(kind, done)][:3]}")
        if kind == "agent" and done in ("infrastructure", "filter"):
            known = BY_HAND if done == "infrastructure" else NOT_LOGGED
            got = {(x[0], x[1]) for x in where_[(kind, done)]}
            if got != known:
                wrong.append(f"the sessions that were run again ({done}) and are classed agent are not the known ones: more {sorted(got - known)[:3]}, fewer {sorted(known - got)[:3]}")
    if not tab[("safeguard", "fallback")] or not tab[("filter", "filter")] or not tab[("infrastructure", "infrastructure")]:
        wrong.append(f"the published runs should hold sessions of every kind: {dict(tab)}")
    return wrong, tab


def test_the_rule_classes_the_published_sessions_as_they_were_handled():
    if not os.path.isdir(ROOT):
        try:
            import pytest
            pytest.skip("the published runs are not on this machine (DFB_EARLIER_RUNS names their directory)")
        except ImportError:
            return
    wrong, _ = check()
    assert not wrong, "\n".join(wrong)


if __name__ == "__main__":
    if not os.path.isdir(ROOT):
        sys.exit("skipped: the published runs are not on this machine (DFB_EARLIER_RUNS names their directory)")
    wrong, tab = check()
    for (kind, done), n in sorted(tab.items()):
        print(f"{n:5d}  classed {kind:15s} in fact: {done}")
    for w in wrong:
        print("WRONG ", w)
    print("RESULT:", "the rule classes the published sessions as they were handled" if not wrong else f"{len(wrong)} DIFFERENCES")
    sys.exit(1 if wrong else 0)
