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
"""For the CASP12 targets whose experimental structure is neither in the organisers' public target archive nor named in
their domain table: look for the released PDB entry by sequence.    python datasets/casp12/build/find_pdb.py [--raw data/casp/raw12]

RCSB sequence search (protein, identity >= 0.95, E <= 1e-5) with the full target sequence -> RAW/seqsearch.json:
{target: [entry ids, best first]}. An entry found this way is only a candidate: build_set.py maps its chains onto the
target sequence, and check_scorer.py accepts the unit only if published CASP models score against it as the organisers
published (the entry may be another construct or crystal form than the one the assessors used).
"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "dfbench", "scoring"))
from parse_domains import parse_domains_summary  # noqa: E402
from pdbio import read_fasta  # noqa: E402


def search(seq):
    q = {"query": {"type": "terminal", "service": "sequence",
                   "parameters": {"evalue_cutoff": 1e-5, "identity_cutoff": 0.95, "sequence_type": "protein", "value": seq}},
         "request_options": {"scoring_strategy": "sequence", "paginate": {"start": 0, "rows": 25}}, "return_type": "entry"}
    r = subprocess.run(["curl", "-sS", "--max-time", "120", "-H", "Content-Type: application/json", "-d", json.dumps(q),
                        "https://search.rcsb.org/rcsbsearch/v2/query"], capture_output=True, text=True)
    if not r.stdout.strip():
        return []
    return [(x["identifier"].lower(), round(x.get("score", 0), 3)) for x in json.loads(r.stdout).get("result_set", [])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("directory", nargs="?", help="RAW as the first argument: the same as --raw")
    ap.add_argument("--raw", default=None, help="the directory fetch_raw.sh filled (default: data/casp/raw12 under the repository, as for the other scripts)")
    a = ap.parse_args()
    raw = a.raw or a.directory or os.path.join(ROOT, "data", "casp", "raw12")
    for n in ("domains_summary.html", "casp12.seq.txt", "dom"):
        if not os.path.exists(os.path.join(raw, n)):
            raise SystemExit(f"{raw} has no {n}: datasets/casp12/build/fetch_raw.sh {raw} downloads the inputs")
    recs = parse_domains_summary(os.path.join(raw, "domains_summary.html"))
    seqs = read_fasta(os.path.join(raw, "casp12.seq.txt"))
    have = {f[:-4] for f in os.listdir(os.path.join(raw, "dom"))}
    out_path = os.path.join(raw, "seqsearch.json")
    out = json.load(open(out_path)) if os.path.exists(out_path) else {}
    for t in sorted({r["target"] for r in recs if r["unit"] not in have and not r["pdb"]}):
        if t not in out:
            out[t] = search(seqs[t])
            json.dump(out, open(out_path, "w"), indent=1)
        print(t, len(seqs[t]), out[t][:6])


if __name__ == "__main__":
    main()
