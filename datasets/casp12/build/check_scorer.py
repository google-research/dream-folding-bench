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
"""Does the benchmark's scorer, with our references, give what the organisers published?    python datasets/casp12/build/check_scorer.py [--raw data/casp/raw12]

For every unit of the set, the first models of five servers (Zhang-Server 479, QUARK 183, BAKER-ROSETTASERVER 005,
RaptorX 092, HHPred0 119), as the organisers publish them (server_predictions/<target>.3D.srv.tar.gz), are scored against
our reference exactly as a session's model is scored (dfbench.run.score: renumber to the target's numbering, then
dfbench.scoring.score.evaluate with the unit's ranges) and compared with the GDT_TS of the organisers' result table
(summary/<unit>.txt, computed by LGA).
  -> check_scorer.tsv   unit, source, group, published GDT_TS, ours, difference
  -> prints the mean and the largest absolute difference, per source of the reference

Second use: choosing among PDB entries found by sequence search. For a unit without an official file or a named entry,
every candidate entry (seqsearch.json, score >= 0.9) is tried as the reference; the entry whose scores agree best with the
published ones is accepted if the median absolute difference is at most 1.0 GDT_TS and the largest at most 3.0
(-> accepted_seqsearch.json; build_set.py then uses that entry, or leaves the unit out). An entry that cannot be fetched
or read ends the choice, and accepted_seqsearch.json is not written.
    python datasets/casp12/build/check_scorer.py --choose      (then run build_set.py --write-set again, then this without --choose)
"""
import argparse
import glob
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tarfile
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SET = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(SET))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "dfbench", "scoring"))
import build_set as B  # noqa: E402
from dfbench.run import renumber  # noqa: E402
from dfbench.scoring.score import evaluate  # noqa: E402
from pdbio import read_fasta, write_pdb  # noqa: E402

B.read_mmcif = __import__("pdbio").read_mmcif

GROUPS = [("479", "Zhang-Server"), ("183", "QUARK"), ("005", "BAKER-ROSETTASERVER"), ("092", "RaptorX"), ("119", "HHPred0")]
URL = "https://predictioncenter.org/download_area/CASP12/server_predictions/%s.3D.srv.tar.gz"


def published(raw, unit):
    """{group: GDT_TS of its first model} from the organisers' table of a unit."""
    out = {}
    for line in open(os.path.join(raw, "summary", unit + ".txt")):
        p = line.split()
        m = re.fullmatch(r"T0\d+TS(\d{3})_1-D\d+", p[1]) if len(p) > 4 else None
        if m:
            out[m.group(1)] = float(p[3])
    return out


def models(raw, target):
    """{group: path of its first model} of a target, from the organisers' archive of server predictions."""
    d = os.path.join(raw, "server", target)
    if not os.path.isdir(d) or not os.listdir(d):
        # Unpacked beside its place and renamed when complete. A download that failed left the target's directory there,
        # empty: the next call took the target for fetched, scored without it and said nothing (with --choose its units
        # were then not accepted, and build_set.py left them out of the set).
        part = d + ".part"
        shutil.rmtree(part, ignore_errors=True)
        os.makedirs(part)
        tgz = os.path.join(raw, "server", target + ".tgz")
        subprocess.run(["curl", "-sSfL", "--max-time", "600", "-A", "Mozilla/5.0", "-o", tgz, URL % target], check=True)
        with tarfile.open(tgz) as t:                              # the archive names a file by its group: <target>/<group name>_TS<model>
            for m in t.getmembers():
                for g, name in GROUPS:
                    if os.path.basename(m.name) == name + "_TS1":
                        with open(os.path.join(part, "%sTS%s_1" % (target, g)), "wb") as f:
                            f.write(t.extractfile(m).read())
        os.remove(tgz)
        if os.path.isdir(d):
            os.rmdir(d)                                           # (the empty one of an earlier, failed download)
        os.rename(part, d)
    return {g: os.path.join(d, "%sTS%s_1" % (target, g)) for g, _ in GROUPS if os.path.exists(os.path.join(d, "%sTS%s_1" % (target, g)))}


def ours(model, numbering, reference, ranges, tmp):
    scored = renumber(model, numbering, os.path.join(tmp, "scored.pdb"))
    s = evaluate(scored, reference, ranges)
    if s.get("error"):                                            # (the TM-score program failed: its GDT_TS of 0 is no measure; differences() takes the error for NaN)
        raise RuntimeError(s["error"])
    return float(s["GDT_TS"])


def differences(raw, target, unit, numbering, reference, ranges, tmp):
    pub, got = published(raw, unit), []
    for g, path in models(raw, target).items():
        if g in pub:
            try:
                got.append((g, pub[g], ours(path, numbering, reference, ranges, tmp)))
            except Exception as e:  # noqa: BLE001
                got.append((g, pub[g], float("nan")))
                print("  could not score", unit, g, repr(e)[:120])
    return got


def choose(raw):
    recs = {r["unit"]: r for r in B.parse_domains_summary(os.path.join(raw, "domains_summary.html"))}
    seqs = read_fasta(os.path.join(raw, "casp12.seq.txt"))
    found = json.load(open(os.path.join(raw, "seqsearch.json")))
    nps = B.published_np(raw)
    have = {f[:-4] for f in os.listdir(os.path.join(raw, "dom"))}
    accepted, report, failed = {}, [], []
    with tempfile.TemporaryDirectory() as tmp:
        for unit, rec in sorted(recs.items()):
            t = rec["target"]
            if unit in have or not (rec["pdb"] or t in found):
                continue
            seq, best = seqs[t], None
            # the entry the assessors name (all its chains), or every entry found by sequence
            for entry, s in ([(rec["pdb"], 1.0)] if rec["pdb"] else found[t]):
                if s < 0.9:
                    continue
                try:
                    cif = B.fetch_cif(entry, os.path.join(raw, "pdb"))
                    chains = sorted(B.read_mmcif(cif)[0])
                except Exception as e:  # noqa: BLE001
                    print("ERR", unit, entry, repr(e)[:100])
                    failed.append("%s %s" % (unit, entry))
                    continue
                for ch in chains:                                 # every chain of the entry: copies in one crystal can differ
                    hit = B.pdb_chain_renumbered(cif, seq, rec["ranges"], nps.get(unit), ch)
                    res = B.trim(hit[0], rec["ranges"]) if hit else []
                    if not hit:
                        continue
                    if len(res) < 10 or (nps.get(unit) and len(res) < 0.8 * nps[unit]):
                        report.append((unit, entry, "chain %s covers %d residues of %s evaluated" % (ch, len(res), nps.get(unit))))
                        continue
                    ref = os.path.join(tmp, "ref.pdb")
                    write_pdb(res, ref, chain=" ")
                    d = [abs(a - b) for _, a, b in differences(raw, t, unit, list(range(1, len(seq) + 1)), ref, rec["ranges"], tmp) if b == b]
                    if not d:
                        report.append((unit, entry, "chain %s: no model could be scored" % ch))
                        continue
                    med, worst = statistics.median(d), max(d)
                    report.append((unit, entry, "chain %s, %d residues (NP %s): median |difference| %.2f, largest %.2f over %d models" % (
                        ch, len(res), nps.get(unit), med, worst, len(d))))
                    key = (round(med, 2), round(worst, 2), abs(len(res) - (nps.get(unit) or len(res))))
                    if best is None or key < best[0]:
                        best = (key, entry + ":" + ch)
            if best and best[0][0] <= 1.0 and best[0][1] <= 3.0:
                accepted[unit] = best[1]
    for r in report:
        print("  %-10s %-5s %s" % r)
    if failed:
        # An entry that was not tried is no entry that does not fit: a choice written without it named another entry for
        # its unit, or none, and the next build of the set followed that.
        sys.exit("%d entries of the PDB could not be fetched or read (unit, entry): %s. accepted_seqsearch.json is not written. Run this again where files.rcsb.org "
                 "can be reached; a file under %s that cannot be read is removed first (it is fetched again then)." % (len(failed), ", ".join(failed), os.path.join(raw, "pdb")))
    json.dump(accepted, open(os.path.join(SET, "accepted_seqsearch.json"), "w"), indent=1, sort_keys=True)
    print("accepted:", accepted)


def check(raw):
    data = json.load(open(os.path.join(SET, "set.json")))
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for t in data["targets"]:
            for u in t["units"]:
                for g, pub, mine in differences(raw, t["target"], u["unit"], t["numbering"], os.path.join(SET, u["reference"]), u["ranges"], tmp):
                    rows.append((u["unit"], u["source"], g, pub, mine))
    with open(os.path.join(SET, "check_scorer.tsv"), "w") as f:
        f.write("unit\tsource\tgroup\tpublished_gdt_ts\tours\tdifference\n")
        for u, s, g, pub, mine in rows:
            f.write("%s\t%s\t%s\t%.2f\t%.2f\t%+.2f\n" % (u, s, g, pub, mine, mine - pub))
    ok = [r for r in rows if r[4] == r[4]]
    print("models scored: %d on %d units (%d could not be scored)" % (len(ok), len({r[0] for r in ok}), len(rows) - len(ok)))
    for src in sorted({r[1] for r in ok}) + ["all"]:
        d = [abs(r[4] - r[3]) for r in ok if src in (r[1], "all")]
        print("  %-20s n %4d  mean |difference| %.2f  median %.2f  largest %.2f" % (src, len(d), statistics.mean(d), statistics.median(d), max(d)))
    by = {}
    for r in ok:
        by.setdefault(r[0], []).append(r[4] - r[3])
    print("units whose mean |difference| is above 1.0:")
    for u, d in sorted(by.items()):
        if statistics.mean(abs(x) for x in d) > 1.0:
            print("   %s  mean %+.2f  |mean| %.2f  largest %.2f  (%d models)" % (u, statistics.mean(d), statistics.mean(abs(x) for x in d), max(abs(x) for x in d), len(d)))
    for g, name in GROUPS:
        d = [(r[3], r[4]) for r in ok if r[2] == g]
        if d:
            print("  %-22s published mean %.2f, ours %.2f over %d units" % (name, statistics.mean(x[0] for x in d), statistics.mean(x[1] for x in d), len(d)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=os.path.join(ROOT, "data", "casp", "raw12"))
    ap.add_argument("--choose", action="store_true")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.raw, "server"), exist_ok=True)
    (choose if a.choose else check)(a.raw)
