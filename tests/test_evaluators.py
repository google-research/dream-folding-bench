#!/usr/bin/env python3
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
"""Do the evaluators run inside a session's sandbox, and only the ones the run was given?

    python -m pytest tests/test_evaluators.py        or        python tests/test_evaluators.py [MODEL.pdb]

A session started the way a run starts one (run.fold) writes a model into its workspace and calls
`evaluate/evaluate.py model.pdb` there exactly as an agent would: once in a session that was given every evaluator this
machine has, once in a session that was given the geometry evaluator alone. Checked: the evaluators that were given
ran to the end without an error, the others are not there at all, the report is kept in the workspace and, out of the
session's reach, in the trace; and the examiner's side can report on every version of the model afterwards.

The model is a made-up one (a helix of twenty alanines with standard bond lengths and angles), or the file named on the
command line. `physics` needs OpenMM and `rosetta` needs PyRosetta on the machine: without them the test runs with what
is there (geometry needs nothing but the Python of the sessions).
"""
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import support as T  # noqa: E402

from dfbench import config as C  # noqa: E402
from dfbench import run as R  # noqa: E402

ORDER = ("geometry", "physics", "rosetta")
SIGN = {"geometry": "COMPLETENESS", "physics": "THE MODEL AS IT STANDS", "rosetta": "Rosetta energy units"}       # a line each report has when it ran to its end
MODEL = {"file": None}                                                   # a model given on the command line instead of the made-up one
PROBE = r'''
import json, os, subprocess
with open("model.pdb", "w") as f:
    f.write(MODEL_TEXT)
def call(*more):
    r = subprocess.run(["evaluate/evaluate.py", "model.pdb", *more], capture_output=True, text=True)
    return dict(out=r.stdout, err=r.stderr[-800:], code=r.returncode)
print("CALLS " + json.dumps(dict(all=call(), only=call("--only", "geometry"), absent=call("--only", ABSENT), files=sorted(os.listdir("evaluate")),
                                 kept=sorted(os.listdir("evaluations")))))
'''


def place(a, b, c, bond, angle, torsion):
    """The point d with |cd| = bond, the angle b-c-d = angle and the dihedral a-b-c-d = torsion (degrees)."""
    angle, torsion = math.radians(angle), math.radians(torsion)
    sub = lambda u, v: [u[i] - v[i] for i in range(3)]                                                    # noqa: E731
    cross = lambda u, v: [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]      # noqa: E731
    unit = lambda u: [x / math.sqrt(sum(y * y for y in u)) for x in u]                                    # noqa: E731
    bc = unit(sub(c, b))
    n = unit(cross(sub(b, a), bc))
    m = cross(n, bc)
    d = [-bond * math.cos(angle), bond * math.sin(angle) * math.cos(torsion), bond * math.sin(angle) * math.sin(torsion)]
    return [c[i] + d[0] * bc[i] + d[1] * m[i] + d[2] * n[i] for i in range(3)]


def helix(n=20, phi=-57.0, psi=-47.0):
    """An alpha-helix of n alanines with standard bond lengths and angles, all heavy atoms: a model the evaluators can find nothing malformed in."""
    N, CA = [0.0, 0.0, 0.0], [1.458, 0.0, 0.0]
    Cx = place([0.0, 1.0, 0.0], N, CA, 1.525, 111.0, phi)
    lines, k = [], 1
    for i in range(1, n + 1):
        nxt = place(N, CA, Cx, 1.329, 116.2, psi)
        for name, xyz in (("N", N), ("CA", CA), ("C", Cx), ("O", place(N, CA, Cx, 1.231, 120.5, psi + 180.0)), ("CB", place(Cx, N, CA, 1.521, 110.5, -122.6))):
            lines.append("ATOM  %5d  %-3s ALA A%4d    %8.3f%8.3f%8.3f  1.00  0.00           %s\n" % (k, name, i, *xyz, name[0]))
            k += 1
        ca = place(CA, Cx, nxt, 1.458, 121.7, 180.0)
        N, CA, Cx = nxt, ca, place(Cx, nxt, ca, 1.525, 111.0, phi)
    return "".join(lines) + "TER\nEND\n"


def here():
    """The evaluators this machine can give a session: the ones whose libraries are on it."""
    return [n for n in ORDER if all(os.path.isdir(x) for x in C.EVALUATORS[n]["rx"])]


def session_with(d, evaluators, name):
    """One session that was given these evaluators. -> (what the probe saw, the workspace)"""
    run_dir = os.path.join(d, "runs", name)
    os.makedirs(run_dir)
    evaluate = R.evaluate_dir(run_dir, evaluators)
    if MODEL["file"]:
        with open(MODEL["file"]) as f:
            text = f.read()
    else:
        text = helix()
    absent = next((n for n in ORDER if n not in evaluators), "no-such-evaluator")
    code = PROBE.replace("MODEL_TEXT", json.dumps(text)).replace("ABSENT", json.dumps(absent))
    rec = dict(target="X1", sequence="A" * 20, length=20, release_date="2020-01-01")
    wd = os.path.join(run_dir, "sessions", "t000")
    with T.core() as cpus:
        R.fold(wd, rec, code, 6, T.PROBE, "none", None, "t000", cpus, "casp16", "closed-book", evaluators=evaluators, evaluate=evaluate, start_gap=0)
    return T.printed([x["line"] for x in T.read_jsonl(wd + ".trace/raw.jsonl")], "CALLS"), wd


def sections(report):
    """-> {evaluator: its part of a report}."""
    out = {}
    for n in ORDER:
        if f"===== {n} =====" in report:
            out[n] = report.split(f"===== {n} =====", 1)[1].split("\n=====", 1)[0]
    return out


def check(evaluators, name):
    T.needs_sandbox()
    d = T.scratch("evaluators_" + name)
    seen, wd = session_with(d, evaluators, "run")
    assert seen["files"] == sorted(["evaluate.py"] + [n + ".py" for n in evaluators]), f"only the evaluators of the run are in the session's evaluate/: {seen['files']}"
    assert seen["kept"] == ["001.txt", "002.txt"], f"every report is kept in the workspace: {seen['kept']}"
    for k, call in (("001.txt", "all"), ("002.txt", "only")):
        with open(os.path.join(wd, "evaluations", k)) as f, open(os.path.join(wd + ".trace", "evaluations", k)) as g:
            report = f.read()
            assert report == g.read(), "the trace keeps the report as the session got it, where the session cannot change it"
        want = evaluators if call == "all" else ["geometry"]
        parts = sections(report)
        assert sorted(parts) == sorted(want), f"{k}: reports of {sorted(parts)}, the call asked for {want}"
        for n in want:
            assert "ended with an error" not in parts[n] and SIGN[n] in parts[n], f"the {n} evaluator did not run to its end inside the sandbox:\n{parts[n][-1500:]}"
        assert report.rstrip().endswith(f"(complete: {len(want)} of {len(want)} evaluators)"), f"{k} is not complete:\n{report[-600:]}"
        assert report.startswith("file: model.pdb\nmd5: ") and seen[call]["code"] == 0 and f"evaluations/{k}" in seen[call]["out"].split("\n")[0], seen[call]["err"]
        assert all(f"===== {n} =====" in seen[call]["out"] for n in want), "what was printed holds the reports too"
    if not MODEL["file"]:
        assert "nothing malformed found" in sections(open(os.path.join(wd, "evaluations", "001.txt")).read())["geometry"], "the made-up helix is well formed"
    assert seen["absent"]["code"] != 0 and "no evaluator of that name here" in seen["absent"]["err"] and not os.path.exists(os.path.join(wd, "evaluations", "003.txt")), \
        f"an evaluator the run was not given cannot be called: {seen['absent']}"
    # the examiner's side, after the session: every evaluator but physics on every version of the model
    made = R.evaluate_versions(wd + ".trace", evaluators)
    assert made == 1, f"{made} versions were reported on; the session wrote one"
    with open(os.path.join(wd + ".trace", "evaluations_all", "v001.txt")) as f:
        parts = sections(f.read())
    assert sorted(parts) == sorted(n for n in evaluators if n != "physics") and all(SIGN[n] in parts[n] for n in parts), sorted(parts)
    return evaluators


def test_every_evaluator_this_machine_has_runs_in_the_sandbox():
    ran = check(here(), "all")
    if len(ran) < len(ORDER):
        print(f"(not on this machine, so not tried: {', '.join(n for n in ORDER if n not in ran)})")


def test_a_session_with_one_evaluator_has_no_other():
    check(["geometry"], "geometry")


if __name__ == "__main__":
    given = [x for x in sys.argv[1:] if os.path.isfile(x)]
    if given:
        MODEL["file"] = os.path.abspath(given[0])
        sys.argv.remove(given[0])
    T.main(globals())
