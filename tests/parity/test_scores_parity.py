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
"""Does this code's scorer give the scores that published runs recorded?

    DFB_EARLIER_RUNS=DIR [DFB_EARLIER_RUNS_CASP12=DIR] python -m pytest tests/parity/test_scores_parity.py -s
    DFB_EARLIER_RUNS=DIR [DFB_EARLIER_RUNS_CASP12=DIR] python tests/parity/test_scores_parity.py

DFB_EARLIER_RUNS names a directory of finished runs (of this code or of the earlier one: both have the same layout),
DFB_EARLIER_RUNS_CASP12 one more, for the runs of the CASP12 experiment. Skipped when neither is set. Nothing is written
into those directories.

1. A sample of sessions from a Claude run, a Gemini run, a Codex run and a CASP12 run (the first of each kind that is
   there; DFB_PARITY_SAMPLE sessions of each, default 5): the final model as it was kept (`sessions/tNNN.scored.pdb`) is
   scored against every evaluation unit of its target with this code's scorer and this checkout's references. GDT_TS and
   TM-score must equal what the run recorded (units.jsonl) exactly; GDT_HA and lDDT must equal what was computed for
   the published tables (units_more.jsonl, or the run's own lines where it has them). Where the session's workspace
   is there, its model.pdb is also taken through the whole path of a run (renumbering, then scoring).
2. `dfb rescore` on one whole published run, through links in the tests' directory: the largest difference is 0.
3. EVERY final model of every published run (the runs of results/published whose kept models are in the directories
   given) is scored again on every unit of its target. Each score must equal the published line (results/published/
   <run>/units.jsonl and units_more.jsonl): GDT_TS, TM-score, GDT_HA, lDDT and CA-lDDT, to the last digit; and a unit of a
   session without a model must be zero there. This is what holds the scorer to the published tables when it is
   changed. It takes a while (an hour of one processor; one published model alone keeps the scoring program busy for
   three minutes): DFB_PARITY_WORKERS says how many models are scored at once (default: every processor this process
   may use), DFB_PARITY_QUICK=1 leaves this part out.
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import support as T  # noqa: E402

from dfbench import datasets  # noqa: E402
from dfbench import run as R  # noqa: E402

KINDS = (("a Claude run", lambda h: h.get("harness") == "claude-code" and h.get("target_set") == "casp16"),
         ("a Gemini run", lambda h: h.get("harness") == "gemini-cli" and h.get("target_set") == "casp16"),
         ("a Codex run", lambda h: h.get("harness") == "codex" and h.get("target_set") == "casp16"),
         ("a CASP12 run", lambda h: h.get("target_set") == "casp12"))


def earlier_runs():
    """-> {name: directory} of the finished runs in the directories DFB_EARLIER_RUNS and DFB_EARLIER_RUNS_CASP12 name (skips if there are none)."""
    roots = [d for k in ("DFB_EARLIER_RUNS", "DFB_EARLIER_RUNS_CASP12") for d in (os.environ.get(k) or "").split(os.pathsep) if d]
    if not roots:
        T.skip("DFB_EARLIER_RUNS is not set: it names the directory of finished runs to compare with (DFB_EARLIER_RUNS_CASP12: that of the CASP12 runs)")
    out = {}
    for root in roots:
        for name in sorted(os.listdir(root)) if os.path.isdir(root) else []:
            d = os.path.join(root, name)
            if all(os.path.isfile(os.path.join(d, f)) for f in ("run.json", "targets.json", "units.jsonl", "summary.json")):
                out.setdefault(name, d)
    if not out:
        T.skip(f"no finished run in {', '.join(roots)}")
    return out


def of_each_kind(runs):
    """-> [(kind, name, directory, run.json)]: of each kind the run with the most units (whole runs before trials; the first
    by name among equals), of those whose dataset and references are in this checkout."""
    out, heads = [], {name: T.read_json(os.path.join(d, "run.json")) for name, d in runs.items()}
    for kind, fits in KINDS:
        fitting = [name for name, h in heads.items() if fits(h) and h.get("target_set") in datasets.names() and not datasets.missing_references(h["target_set"])]
        if fitting:
            sizes = {name: len(T.read_jsonl(os.path.join(runs[name], "units.jsonl"))) for name in fitting}
            name = min(fitting, key=lambda n: (-sizes[n], n))
            out.append((kind, name, runs[name], heads[name]))
    return out


def recorded(d):
    """-> ({unit: line of units.jsonl}, {unit: the further scores that were computed for it})."""
    rows = {r["unit"]: r for r in T.read_jsonl(os.path.join(d, "units.jsonl"))}
    more = {}
    if os.path.isfile(os.path.join(d, "units_more.jsonl")):
        more = {r["unit"]: r for r in T.read_jsonl(os.path.join(d, "units_more.jsonl"))}
    for u, r in rows.items():                                            # a run of this code has them in its own lines
        if "lddt" in r and u not in more:
            more[u] = r
    return rows, more


def test_the_kept_models_of_published_sessions_score_as_recorded():
    T.needs_scorer()
    from dfbench.scoring.score import evaluate
    runs = earlier_runs()
    chosen = of_each_kind(runs)
    if not chosen:
        T.skip("none of the runs is of a dataset whose references are in this checkout")
    sample, d0 = int(os.environ.get("DFB_PARITY_SAMPLE") or 5), T.scratch("parity_scores")
    wrong, report = [], []
    for kind, name, d, head in chosen:
        recs = {r["target"]: r for r in datasets.load(head["target_set"])}
        where = {t: s for s, t in T.read_json(os.path.join(d, "targets.json")).items()}
        rows, more = recorded(d)
        with_model = sorted({r["target"] for r in rows.values() if r["model"] and os.path.isfile(os.path.join(d, "sessions", where[r["target"]] + ".scored.pdb"))})
        n = min(sample, len(with_model))                                  # so many of them, spread over the set
        picked = with_model if n == len(with_model) else [with_model[round(k * (len(with_model) - 1) / max(1, n - 1))] for k in range(n)]
        units = lddts = whole_path = 0
        for t in sorted(set(picked)):
            kept = os.path.join(d, "sessions", where[t] + ".scored.pdb")
            for u in recs[t]["units"]:
                s, r = evaluate(kept, u["reference_path"], u["ranges"]), rows[u["unit"]]
                units += 1
                if (s["GDT_TS"], s["TM_score"]) != (r["gdt_ts"], r["tm"]):
                    wrong.append(f"{name} {u['unit']}: GDT_TS {s['GDT_TS']} and TM-score {s['TM_score']} here, {r['gdt_ts']} and {r['tm']} recorded")
                m = more.get(u["unit"])
                if m:
                    lddts += 1
                    here = (s["GDT_HA"], round(100 * s["lDDT"], 2), round(100 * s["lDDT_CA"], 2))
                    if here != (m["gdt_ha"], m["lddt"], m["lddt_ca"]):
                        wrong.append(f"{name} {u['unit']}: GDT_HA, lDDT, lDDT_CA {here} here, {(m['gdt_ha'], m['lddt'], m['lddt_ca'])} recorded")
            model = os.path.join(d, "sessions", where[t], "model.pdb")
            if os.path.isfile(model) and not os.path.islink(model):       # the session's own file, through renumbering and scoring as a run does it
                whole_path += 1
                for u, s in R.score(model, recs[t], os.path.join(d0, f"{name}_{t}.scored.pdb")).items():
                    if (s["GDT_TS"], s["TM_score"]) != (rows[u]["gdt_ts"], rows[u]["tm"]):
                        wrong.append(f"{name} {u}, from the session's model.pdb: GDT_TS {s['GDT_TS']} and TM-score {s['TM_score']} here, {rows[u]['gdt_ts']} and {rows[u]['tm']} recorded")
        without = [r for r in rows.values() if not r["model"]]
        if [r for r in without if (r["gdt_ts"], r["tm"]) != (0.0, 0.0)]:
            wrong.append(f"{name}: a target without a model has a score that is not zero")
        report.append(f"{kind}: {name}, {len(set(picked))} sessions, {units} units: GDT_TS and TM-score as recorded" + (f"; GDT_HA and lDDT as recorded on {lddts} units" if lddts else "; no lDDT on record")
                      + (f"; {whole_path} also from the session's model.pdb" if whole_path else "") + f"; {len({r['target'] for r in without})} targets without a model at zero")
    print("\n".join(report))
    missing = [kind for kind, _ in KINDS if kind not in [c[0] for c in chosen]]
    if missing:
        print("(not among the runs given, so not compared: " + ", ".join(missing) + ")")
    assert not wrong, f"{len(wrong)} scores differ from what the runs recorded:\n" + "\n".join(wrong[:40])


def test_scoring_a_whole_published_run_again():
    T.needs_scorer()
    runs = earlier_runs()
    chosen = of_each_kind(runs)
    if not chosen:
        T.skip("none of the runs is of a dataset whose references are in this checkout")
    kind, name, d, head = chosen[0]
    here = os.path.join(T.scratch("parity_rescore"), name)               # the run, reached through links: what scoring again writes is written here
    os.makedirs(os.path.join(here, "sessions"))
    for f in ("run.json", "targets.json", "units.jsonl", "summary.json"):
        os.symlink(os.path.join(d, f), os.path.join(here, f))
    for s in T.read_json(os.path.join(d, "targets.json")):
        for suffix in ("", ".scored.pdb"):
            if os.path.lexists(os.path.join(d, "sessions", s + suffix)):
                os.symlink(os.path.join(d, "sessions", s + suffix), os.path.join(here, "sessions", s + suffix))
    r = T.dfb("rescore", here, timeout=3600)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    out = json.loads([x for x in r.stdout.splitlines() if x.startswith("{")][-1])
    rows, more = recorded(d)
    assert out["units"] == len(rows) and out["largest_gdt_ts_difference"] == 0, f"{name}: {out}"
    again = {x["unit"]: x for x in T.read_jsonl(os.path.join(here, "units_rescored.jsonl"))}
    wrong = [u for u, x in again.items() if (x["gdt_ts"], x["tm"]) != (rows[u]["gdt_ts"], rows[u]["tm"])]
    wrong += [u for u, x in again.items() if u in more and (x["gdt_ha"], x["lddt"], x["lddt_ca"]) != (more[u]["gdt_ha"], more[u]["lddt"], more[u]["lddt_ca"])]
    assert not wrong, f"{name}: {len(wrong)} units score differently when the run is scored again: {wrong[:20]}"
    assert not os.path.exists(os.path.join(d, "units_rescored.jsonl")) or os.path.getmtime(os.path.join(d, "units_rescored.jsonl")) < os.path.getmtime(os.path.join(here, "units_rescored.jsonl"))
    print(f"{name} ({kind}): {out['units']} units scored again, the largest difference of GDT_TS is {out['largest_gdt_ts_difference']}; mean GDT_TS {out['gdt_ts_mean']}"
          + (f", mean lDDT {out['lddt_mean']}; GDT_HA and lDDT as recorded on {len([u for u in again if u in more])} units" if more else ""))


_targets = {}


def _again(job):
    """(In a process of its own.) One kept model on every unit of its target -> [(unit, the scores, or the words of what was raised)]."""
    from dfbench.scoring.score import evaluate
    dataset, target, kept = job
    if dataset not in _targets:
        _targets[dataset] = {r["target"]: r for r in datasets.load(dataset)}
    out = []
    for u in _targets[dataset][target]["units"]:
        try:
            out.append((u["unit"], evaluate(kept, u["reference_path"], u["ranges"])))
        except Exception as ex:                                          # (said with the unit below: one model that cannot be scored must not hide the others)
            out.append((u["unit"], f"{type(ex).__name__}: {ex}"))
    return out


def test_every_published_model_scores_as_published():
    T.needs_scorer()
    if os.environ.get("DFB_PARITY_QUICK"):
        T.skip("DFB_PARITY_QUICK is set: the sample and one whole run only")
    runs = earlier_runs()
    published = os.path.join(T.REPO, "results", "published")
    names = [n for n in sorted(runs) if os.path.isfile(os.path.join(published, n, "units.jsonl"))]
    if not names:
        T.skip("none of the runs given is a published one (results/published)")
    wrong, jobs, lines, further, left_out, zero, total = [], [], {}, {}, [], 0, 0
    for name in names:
        head = T.read_json(os.path.join(runs[name], "run.json"))
        if head.get("target_set") not in datasets.names() or datasets.missing_references(head["target_set"]):
            left_out.append(name)                                        # (its dataset or its references are not in this checkout)
            continue
        where = {t: s for s, t in T.read_json(os.path.join(runs[name], "targets.json")).items()}
        lines[name], further[name] = recorded(os.path.join(published, name))
        total += len(lines[name])
        length = {r["target"]: r["length"] for r in lines[name].values()}
        for r in lines[name].values():
            if not r["model"]:
                zero += 1
                if (r["gdt_ts"], r["tm"]) != (0.0, 0.0):
                    wrong.append(f"{name} {r['unit']}: a session without a model has a score that is not zero")
        for t in sorted({r["target"] for r in lines[name].values() if r["model"]}):
            kept = os.path.join(runs[name], "sessions", where.get(t, "-") + ".scored.pdb")
            if os.path.isfile(kept):
                jobs.append((length[t], name, head["target_set"], t, kept))
            else:
                wrong.append(f"{name} {t}: the model as it was scored is not here (sessions/{where.get(t, '?')}.scored.pdb): its published score cannot be held to this scorer")
    jobs.sort(key=lambda j: (-j[0], j[1], j[3]))                         # the longest first: the one that takes minutes does not come last
    workers = max(1, int(os.environ.get("DFB_PARITY_WORKERS") or len(os.sched_getaffinity(0))))
    t0, units, lddts = time.time(), 0, 0
    with ProcessPoolExecutor(workers) as pool:
        for (_, name, _, t, _), scores in zip(jobs, pool.map(_again, [j[2:] for j in jobs], chunksize=4)):
            for unit, s in scores:
                units += 1
                r, m = lines[name][unit], further[name].get(unit)
                if isinstance(s, str) or s.get("error"):
                    wrong.append(f"{name} {unit}: not scored here ({s if isinstance(s, str) else s['error']}); published: GDT_TS {r['gdt_ts']}, TM-score {r['tm']}")
                    continue
                if (s["GDT_TS"], s["TM_score"]) != (r["gdt_ts"], r["tm"]):
                    wrong.append(f"{name} {unit}: GDT_TS {s['GDT_TS']} and TM-score {s['TM_score']} here, {r['gdt_ts']} and {r['tm']} published")
                if m:
                    lddts += 1
                    here = (s["GDT_HA"], round(100 * s["lDDT"], 2), round(100 * s["lDDT_CA"], 2))
                    if here != (m["gdt_ha"], m["lddt"], m["lddt_ca"]):
                        wrong.append(f"{name} {unit}: GDT_HA, lDDT, lDDT_CA {here} here, {(m['gdt_ha'], m['lddt'], m['lddt_ca'])} published")
    print(f"{units} units of {len(jobs)} final models of {len(lines)} published runs scored again in {time.time() - t0:.0f} s, {workers} at a time: {len(wrong)} differences. GDT_TS and TM-score "
          f"on every unit, GDT_HA and lDDT on {lddts} (the others have none on record); {zero} units of sessions without a model are zero; {total} published unit lines in all")
    if left_out:
        print("(not compared, their dataset or its references are not in this checkout: " + ", ".join(left_out) + ")")
    assert not wrong, f"{len(wrong)} scores differ from the published ones:\n" + "\n".join(wrong[:40])
    assert units + zero == total, f"{units} units scored and {zero} without a model, of {total} published lines: some line was neither"


if __name__ == "__main__":
    T.main(globals())
