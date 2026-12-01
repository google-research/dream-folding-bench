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
"""Build the references of the CASP12 set (datasets/casp12/references/<unit>.pdb), or the set itself: set.json,
manifest.json, dropped_units.json, release_dates.txt.

    python datasets/casp12/build/build_set.py [--raw data/casp/raw12]                 the references of the set as the repository has it
    python datasets/casp12/build/build_set.py [--raw data/casp/raw12] --write-set     the set itself, as it comes out of RAW (README.md, "Rebuilding everything")

Without --write-set only the references are written, and only where what RAW gives is the set of the repository: the
targets and units of set.json, and for every unit the source of its reference and its number of residues (manifest.json).
The set says what is scored and against what, and a build of the references does not change it: where RAW gives
another one, this says which units differ and writes nothing. With either use an entry of the PDB that cannot be fetched
or read ends the build before anything is written or removed. (A build that went on without the entry left its units
out, wrote the smaller set over the one of the repository, removed their references and ended well: the runs and the
tables of that machine were then over fewer units, and nothing said so. The same with files of RAW that a download
which did not finish had not brought.)

Inputs in RAW (fetch_raw.sh downloads them from predictioncenter.org; find_pdb.py writes seqsearch.json):
  casp12.seq.txt            the target sequences as released to the predictors
  targetlist.csv            target, type, length, entry date (= the day the target was released), cancellation, description
  domains_summary.html      the official evaluation units (domains): residue ranges, class (TBM, FM/TBM, FM), PDB id if named
  summary/T0*-D*.txt        the organisers' result tables per unit (here: NP, the number of residues they evaluated)
  dom/                      casp12.domains_T0.releaseDec022016.tgz: official domain-trimmed target files
  t0/                       casp12.targets_T0.releaseDec022016.tgz: official full target files
  pdb/                      PDB entries, downloaded on demand from RCSB
  seqsearch.json            for targets without an official file or a named entry: PDB entries found by sequence

The reference of a unit, in this order (set.json "source"):
  casp_domain          the organisers' domain-trimmed target file
  casp_target_trimmed  the organisers' full target file, trimmed by us to the official ranges
  pdb_renumbered       the PDB entry the assessors name, chain chosen by sequence, renumbered to the target sequence by exact
                       sequence mapping, trimmed to the official ranges
  pdb_seqsearch        the same with an entry found by sequence search (identity >= 0.95 to the target); kept only where
                       check_scorer.py reproduces the organisers' published scores with it (accepted_seqsearch.json)
A unit is left out (dropped_units.json) when none of these gives coordinates whose residue types match the target
sequence (>= 95 %) and that cover at least 80 % of the residues the organisers evaluated (their NP).

Same rules and helpers as datasets/casp16/build/build_refs.py, which this file is adapted from.
"""
import argparse
import csv
import glob
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SET = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(SET))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "dfbench", "scoring"))
from parse_domains import parse_domains_summary  # noqa: E402
from pdbio import THREE2ONE, read_fasta, read_mmcif, read_pdb, seq_map, write_pdb  # noqa: E402

ABOUT = ("CASP12 (2016), official setting: the full target sequence, no domain boundaries, one model per target; every official "
         "evaluation unit (domain) scored separately. Targets the organisers cancelled, and units without public experimental "
         "coordinates, are left out. Targets whose protein falls into the model providers' safeguard category (viral surface "
         "proteins, toxins) are flagged in screening.tsv; whether they are left out is decided there (exclude.txt).")


def in_ranges(n, ranges):
    return any(a <= n <= b for a, b in ranges)


def has_bb(r):
    return "CA" in {a[0] for a in r["atoms"]}


def trim(residues, ranges):
    return [r for r in residues if not r["icode"] and in_ranges(r["resnum"], ranges) and has_bb(r)]


def numbering_match(residues, seq):
    """Fraction of residues whose type matches seq[resnum-1], and the number of residues counted."""
    ok = tot = 0
    for r in residues:
        if r["icode"]:
            continue
        tot += 1
        if 1 <= r["resnum"] <= len(seq) and THREE2ONE.get(r["resname"], "X") == seq[r["resnum"] - 1]:
            ok += 1
    return (ok / tot if tot else 0.0), tot


def split_chains(residues):
    chains = {}
    for r in residues:
        chains.setdefault(r["chain"], []).append(r)
    return chains


def chain_key(n_in, target_np):
    """Smaller is better: closeness of the in-range residue count to the organisers' NP, else the largest coverage."""
    return abs(n_in - target_np) if target_np else -n_in


def published_np(raw):
    """Per unit: the largest NP (number of target residues evaluated) in the organisers' result table."""
    out = {}
    for f in glob.glob(os.path.join(raw, "summary", "T0*-D*.txt")):
        header = None
        for line in open(f):
            if line.startswith("#"):
                header = line[1:].split()
                continue
            p = line.split()
            if not p or not header:
                continue
            row = dict(zip(header, p[1:]))
            m = re.match(r"(T\w+?)TS\d{3}_\d-(D\d+)$", row.get("Model", ""))
            if m and row.get("NP", "N/A") != "N/A":
                u = m.group(1) + "-" + m.group(2)
                out[u] = max(out.get(u, 0), int(float(row["NP"])))
    return out


def best_chain_by_numbering(residues, seq, ranges, target_np=None):
    """Among the chains of an official file (already in the target's numbering): the one whose in-range residues fit best."""
    best = None
    for ch, rs in split_chains(residues).items():
        frac, _ = numbering_match(rs, seq)
        if frac < 0.95:
            continue
        n_in = len(trim(rs, ranges))
        if best is None or chain_key(n_in, target_np) < chain_key(best[0], target_np):
            best = (n_in, ch, rs, frac)
    return best


def fetch_cif(pdb, outdir):
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, pdb.lower() + ".cif.gz")
    if not os.path.exists(path) or os.path.getsize(path) < 1000:
        # Fetched beside its place and renamed when complete. What a transfer that was cut left under the entry's own name
        # (more than 1000 bytes of it) was taken for the entry by every later build, with the network or without.
        part = path + ".part"
        try:
            subprocess.run(["curl", "-sSfL", "--max-time", "300", "-o", part, "https://files.rcsb.org/download/%s.cif.gz" % pdb.upper()], check=True)
            os.replace(part, path)
        finally:
            if os.path.exists(part):
                os.remove(part)
    return path


def entry_renumbered(pdb, raw, unit, failed, seq, ranges, target_np=None, only=None):
    """pdb_chain_renumbered() of an entry of the PDB, which is fetched where RAW/pdb does not have it. An entry that cannot
    be fetched or read is no entry without a fitting chain: it is noted in `failed` (unit, entry, what is wrong), and
    main() ends on it."""
    try:
        cif = fetch_cif(pdb, os.path.join(raw, "pdb"))
    except Exception as e:  # noqa: BLE001
        print("ERR", unit, pdb, e)
        said = "curl ended with exit code %d" % e.returncode if isinstance(e, subprocess.CalledProcessError) else e
        failed.append((unit, pdb, "could not be fetched from files.rcsb.org (%s)" % said))
        return None
    try:
        return pdb_chain_renumbered(cif, seq, ranges, target_np, only)
    except Exception as e:  # noqa: BLE001
        print("ERR", unit, pdb, e)
        failed.append((unit, pdb, "%s cannot be read (%s): remove the file, it is fetched again then" % (cif, e)))
        return None


def not_the_set(targets, manifest, dropped):
    """Where the set that came out of RAW is not the one of the repository -> [a line for every unit or target that differs].
    Compared: everything set.json holds of a target and its units, and of manifest.json where each reference comes from."""
    plain = lambda x: json.loads(json.dumps(x))                   # (as a file holds it)
    with open(os.path.join(SET, "set.json")) as f:
        stands = {t["target"]: t for t in json.load(f)["targets"]}
    with open(os.path.join(SET, "manifest.json")) as f:
        rows = {m["unit"]: m for m in json.load(f)}
    got, came, why, out = {m["unit"]: m for m in plain(manifest)}, {t["target"]: t for t in plain(targets)}, {d["unit"]: d["reason"] for d in dropped}, []
    for unit in sorted(set(rows) | set(got)):
        if unit not in got:
            out.append("%s: no reference (%s)" % (unit, why.get(unit, "the organisers' domain table does not have the unit")))
        elif unit not in rows:
            out.append("%s: not a unit of the set" % unit)
        else:
            other = ["%s %r (the set: %r)" % (k, got[unit].get(k), rows[unit].get(k)) for k in ("ref_source", "ref_source_detail", "n_ref_residues", "ref_seq_identity")
                     if got[unit].get(k) != rows[unit].get(k)]
            out += ["%s: %s" % (unit, ", ".join(other))] if other else []
    for t in sorted(set(stands) & set(came)):
        if stands[t] != came[t] and not any(x.startswith(t + "-") for x in out):
            out.append("%s: %s not as set.json has it" % (t, ", ".join(k for k in sorted(set(stands[t]) | set(came[t])) if stands[t].get(k) != came[t].get(k))))
    if not out and set(stands) != set(came):                      # (set.json and manifest.json of the repository do not name the same units)
        out.append("the targets of set.json are not the ones of manifest.json: %s" % " ".join(sorted(set(stands) ^ set(came))))
    return out


def pdb_chain_renumbered(cif, seq, ranges, target_np=None, only=None):
    """The chain whose SEQRES maps best onto the target sequence, its residues renumbered to target indices.
    only: a chain id, to take that chain and no other. -> (residues, chain, identity, residues in range) or None."""
    by_chain, ent_seqs, chain_ent = read_mmcif(cif)
    best = None
    for ch, rs in by_chain.items():
        if only is not None and ch != only:
            continue
        eseq = ent_seqs.get(chain_ent[ch], "")
        if not eseq:
            continue
        pairs = seq_map(eseq, seq)
        if len(pairs) < 10:
            continue
        ident = sum(eseq[i] == seq[j] for i, j in pairs) / len(pairs)
        if ident < 0.95:
            continue
        m = {i + 1: j + 1 for i, j in pairs}
        out = []
        for r in rs:
            t = m.get(r["label_seq"])
            if t is None:
                continue
            nr = dict(r)
            nr.update(resnum=t, icode="", chain=" ")
            out.append(nr)
        n_in = len(trim(out, ranges))
        if best is None or chain_key(n_in, target_np) < chain_key(best[3], target_np):
            best = (out, ch, ident, n_in)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=os.path.join(ROOT, "data", "casp", "raw12"))
    ap.add_argument("--write-set", action="store_true", help="write the set itself as it comes out of RAW (set.json, manifest.json, dropped_units.json, release_dates.txt) and "
                    "remove the references of units that are not in it; without this only the references of the set as the repository has it are written")
    args = ap.parse_args()
    raw = args.raw
    refdir = os.path.join(SET, "references")
    recs = parse_domains_summary(os.path.join(raw, "domains_summary.html"))
    seqs = read_fasta(os.path.join(raw, "casp12.seq.txt"))
    rows = [x for x in csv.reader(open(os.path.join(raw, "targetlist.csv")), delimiter=";") if len(x) >= 10]
    listed = {x[0]: dict(type=x[1].strip(), length=int(x[2]) if x[2].strip().isdigit() else None, entry=x[4].strip(), cancelled=x[8].strip() not in ("-", ""), description=x[9].strip())
              for x in rows[1:]}
    nps = published_np(raw)
    found = json.load(open(os.path.join(raw, "seqsearch.json"))) if os.path.exists(os.path.join(raw, "seqsearch.json")) else {}
    accepted_path = os.path.join(SET, "accepted_seqsearch.json")
    accepted = json.load(open(accepted_path)) if os.path.exists(accepted_path) else None        # None: the check has not been made yet
    tables = {os.path.basename(f)[:-4] for f in glob.glob(os.path.join(raw, "summary", "T0*-D*.txt"))}

    # targets left out by decision (the safeguard category; screening.py proposes, exclude.txt decides)
    excluded = {}
    if os.path.exists(os.path.join(SET, "exclude.txt")):
        for line in open(os.path.join(SET, "exclude.txt")):
            p = line.rstrip("\n").split("\t")
            if p[0].strip() and not p[0].startswith("#"):
                excluded[p[0].strip()] = " / ".join(x for x in p[1:] if x) or "named in exclude.txt"
    manifest, dropped, failed, references = [], [], [], []
    for rec in recs:
        unit, target, ranges = rec["unit"], rec["target"], rec["ranges"]
        info = listed[target]
        base = dict(rec, description=info["description"])
        if target in excluded:
            dropped.append(dict(base, reason="left out by decision (exclude.txt): " + excluded[target]))
            continue
        if info["cancelled"]:
            dropped.append(dict(base, reason="target cancelled by the organisers"))
            continue
        if unit not in tables:
            dropped.append(dict(base, reason="no result table of the organisers for this unit"))
            continue
        seq = seqs.get(target)
        if seq is None:
            dropped.append(dict(base, reason="no target sequence in the official sequence file"))
            continue
        # the length of the released sequence is the target list's; the domain table states another for T0866 (152) and T0928 (417),
        # whose released sequences have 183 and 388 residues: the sequence file and the target list agree, and the references match them
        assert len(seq) == info["length"], (unit, len(seq), info["length"])
        assert rec["release_date"] == info["entry"], (unit, rec["release_date"], info["entry"])
        pnp = nps.get(unit)
        src, note, res, pdb_id = None, "", None, rec["pdb"]
        f = os.path.join(raw, "dom", unit + ".pdb")
        if os.path.exists(f):
            res, src, note = [r for r in read_pdb(f) if has_bb(r)], "casp_domain", os.path.basename(f)
        if src is None and os.path.exists(os.path.join(raw, "t0", target + ".pdb")):
            best = best_chain_by_numbering(read_pdb(os.path.join(raw, "t0", target + ".pdb")), seq, ranges, pnp)
            if best:
                res, src, note = trim(best[2], ranges), "casp_target_trimmed", "%s.pdb chain %s" % (target, best[1].strip() or "_")
        if src is None and rec["pdb"]:
            only = accepted[unit].split(":")[1] if accepted and unit in accepted else None      # the chain check_scorer.py --choose found to fit
            if accepted is not None and unit not in accepted:
                dropped.append(dict(base, reason="no chain of the PDB entry the assessors name (%s) reproduces the organisers' scores (check_scorer.py)" % rec["pdb"]))
                continue
            best = entry_renumbered(rec["pdb"], raw, unit, failed, seq, ranges, pnp, only)
            if best:
                res, src = trim(best[0], ranges), "pdb_renumbered"
                note = "%s chain %s (SEQRES identity to target %.3f)" % (rec["pdb"], best[1], best[2])
        if src is None and not rec["pdb"]:
            cands = [(e, None) for e, s in found.get(target, []) if s >= 0.9]
            if accepted is not None:                              # check_scorer.py --choose has named the entry and the chain, or none
                cands = [tuple(accepted[unit].split(":"))] if unit in accepted else []
            tried = []
            for e, only in cands:
                best = entry_renumbered(e, raw, unit, failed, seq, ranges, pnp, only)
                if best:
                    tried.append((chain_key(best[3], pnp), e, best))
            if tried:
                tried.sort(key=lambda x: x[0])
                _, e, best = tried[0]
                res, src, pdb_id = trim(best[0], ranges), "pdb_seqsearch", e
                note = "%s chain %s (found by sequence search; SEQRES identity to target %.3f; reproduces the organisers' scores, check_scorer.py)" % (
                    e, best[1], best[2])
        if src is None:
            why = ("listed PDB entry could not be mapped to the target sequence" if rec["pdb"] else
                   "PDB entry found by sequence search did not reproduce the organisers' scores (check_scorer.py)"
                   if accepted is not None and any(s >= 0.9 for _, s in found.get(target, [])) else
                   "no public experimental coordinates: not in the organisers' target archive, no PDB entry named by the assessors, "
                   "none found by sequence search")
            dropped.append(dict(base, reason=why))
            continue
        res = trim(res, ranges)
        frac, tot = numbering_match(res, seq)
        if tot < 10 or frac < 0.95:
            dropped.append(dict(base, reason="reference residues do not match the target sequence (identity %.2f over %d residues)" % (frac, tot)))
            continue
        if pnp and len(res) < 0.8 * pnp:
            dropped.append(dict(base, reason="available coordinates cover only %d residues of the %d the organisers evaluated (NP)" % (len(res), pnp),
                                ref_source_tried=src, detail=note))
            continue
        references.append((os.path.join(refdir, unit + ".pdb"), res, ["CASP12 %s evaluation unit %s ranges %s" % (target, unit, ",".join("%d-%d" % tuple(r) for r in ranges)),
                                                                       "source: %s (%s)" % (src, note)]))
        manifest.append(dict(unit=unit, target=target, classification=rec["classification"], type=rec["type"], release_date=rec["release_date"],
                             description=info["description"], pdb=pdb_id, target_length=len(seq), ranges=ranges, domain_length=rec["domain_length"],
                             n_ref_residues=len(res), casp_published_NP=pnp, ref_seq_identity=round(frac, 4), ref_source=src, ref_source_detail=note))
    by_target = {}
    for m in manifest:
        by_target.setdefault(m["target"], []).append(m)
    targets = []
    for t in sorted(by_target):
        seq = seqs[t]
        targets.append(dict(target=t, length=len(seq), release_date=by_target[t][0]["release_date"], sequence=seq, numbering=list(range(1, len(seq) + 1)),
                            units=[dict(unit=m["unit"], ranges=m["ranges"], residues=m["n_ref_residues"], reference="references/%s.pdb" % m["unit"],
                                        source=m["ref_source"], pdb=m["pdb"], difficulty=m["classification"]) for m in by_target[t]]))
    # Nothing has been written up to here, and nothing is written where the set that came out is not what RAW gives (an entry
    # was not there) or not the one whose references were asked for.
    if failed:
        sys.exit("%d entries of the PDB could not be fetched or read (unit, entry, what is wrong):\n%s\nNothing was written: a set built without them would leave units out. "
                 "Run this again where files.rcsb.org can be reached (what %s holds is not fetched again)." % (
                     len(failed), "\n".join("  %s  %s  %s" % x for x in failed), os.path.join(raw, "pdb")))
    if not args.write_set:
        if not (os.path.isfile(os.path.join(SET, "set.json")) and os.path.isfile(os.path.join(SET, "manifest.json"))):
            sys.exit("%s has no set.json and manifest.json whose references could be built: --write-set writes the set as it comes out of %s" % (SET, raw))
        other = not_the_set(targets, manifest, dropped)
        if other:
            sys.exit("what %s gives is not the set of the repository (set.json and manifest.json in %s):\n%s\nNothing was written. Where a download of fetch_raw.sh did "
                     "not finish, run it again (it fetches what is missing), then this. Where the public files have changed since the set was built, they do not give "
                     "this dataset; --write-set writes the set as it comes out (README.md, \"Rebuilding everything\")." % (raw, SET, "\n".join("  " + x for x in other)))
    os.makedirs(refdir, exist_ok=True)
    for path, res, remarks in references:
        write_pdb(res, path, chain=" ", remarks=remarks)
    if args.write_set:
        json.dump(dict(format=1, name="casp12", about=ABOUT, note_to_the_agent=None, targets=targets), open(os.path.join(SET, "set.json"), "w"), indent=1)
        json.dump(manifest, open(os.path.join(SET, "manifest.json"), "w"), indent=1)
        json.dump(dropped, open(os.path.join(SET, "dropped_units.json"), "w"), indent=1)
        keep = {m["unit"] for m in manifest}
        for f in os.listdir(refdir):                              # a reference of a unit that is no longer in the set does not stay
            if f.endswith(".pdb") and f[:-4] not in keep:
                os.remove(os.path.join(refdir, f))
        dates = sorted({t["release_date"] for t in targets})
        open(os.path.join(SET, "release_dates.txt"), "w").write("\n".join(dates) + "\n")
    from collections import Counter
    print("targets", len(targets), "units", len(manifest), dict(Counter(m["ref_source"] for m in manifest)), "| class", dict(Counter(m["classification"] for m in manifest)))
    print("dropped units", len(dropped))
    for d in dropped:
        print("  ", d["unit"], d["classification"], d["pdb"], "|", d["reason"])
    # (What the references were held to is said as it is: `they are the ones of the set of the repository` stood here also where
    # a download gave the same residues at other places. No file of the repository holds the atoms of a reference.)
    print("%d references written to %s; %s" % (len(references), refdir, "the set written as it came out: set.json, manifest.json, dropped_units.json, release_dates.txt" if args.write_set
                                               else "each is from the source and has the number of residues that the set of the repository names for its unit (its atoms are as "
                                                    "the downloads give them); the set is not written again"))


if __name__ == "__main__":
    main()
