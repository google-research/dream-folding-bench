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
"""What the PDB says about each target's protein, for the screening.    python datasets/casp12/build/annotations.py [--raw data/casp/raw12]

-> RAW/target_pdb.json     {target: PDB entry}: the entry the assessors name (domain table, target list) or the accepted one found by sequence
   RAW/pdb_titles.json     {entry: title, keywords, keyword text}                       (RCSB data API, core/entry)
   RAW/pdb_entities.json   {target: entry, entity, description, organism} of the chain whose sequence is the target's (core/polymer_entity)
"""
import argparse
import csv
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
from pdbio import read_fasta, seq_map  # noqa: E402


def get(url):
    r = subprocess.run(["curl", "-sS", "--max-time", "60", url], capture_output=True, text=True)
    try:
        return json.loads(r.stdout)
    except ValueError:
        return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=os.path.join(ROOT, "data", "casp", "raw12"))
    raw = ap.parse_args().raw
    seqs = read_fasta(os.path.join(raw, "casp12.seq.txt"))
    pdb = {}
    for r in parse_domains_summary(os.path.join(raw, "domains_summary.html")):
        if r["pdb"]:
            pdb[r["target"]] = r["pdb"].lower()
    if os.path.exists(os.path.join(SET, "accepted_seqsearch.json")):
        for u, v in json.load(open(os.path.join(SET, "accepted_seqsearch.json"))).items():
            pdb.setdefault(u.split("-")[0], v.split(":")[0])
    for x in csv.reader(open(os.path.join(raw, "targetlist.csv")), delimiter=";"):
        m = re.search(r"\b([0-9][a-z0-9]{3})\b\s*$", re.sub(r"<.*", "", x[9]).strip()) if len(x) >= 10 and x[0].startswith("T0") else None
        if m:
            pdb.setdefault(x[0], m.group(1))
    titles, entities = {}, {}
    for e in sorted(set(pdb.values())):
        d = get(f"https://data.rcsb.org/rest/v1/core/entry/{e}")
        titles[e] = dict(title=d.get("struct", {}).get("title"), keywords=d.get("struct_keywords", {}).get("pdbx_keywords"), text=d.get("struct_keywords", {}).get("text"))
        mine = [t for t, x in pdb.items() if x == e]
        for k in d.get("rcsb_entry_container_identifiers", {}).get("polymer_entity_ids", []) or []:
            p = get(f"https://data.rcsb.org/rest/v1/core/polymer_entity/{e}/{k}")
            s = (p.get("entity_poly", {}).get("pdbx_seq_one_letter_code_can") or "").replace("\n", "")
            for t in mine:
                if s and len(seq_map(s, seqs[t])) >= 0.6 * min(len(s), len(seqs[t])):
                    entities[t] = dict(entry=e, entity=k, description=p.get("rcsb_polymer_entity", {}).get("pdbx_description"),
                                       organism=[o.get("scientific_name") for o in p.get("rcsb_entity_source_organism", []) or []])
    json.dump(pdb, open(os.path.join(raw, "target_pdb.json"), "w"), indent=1, sort_keys=True)
    json.dump(titles, open(os.path.join(raw, "pdb_titles.json"), "w"), indent=1, sort_keys=True)
    json.dump(entities, open(os.path.join(raw, "pdb_entities.json"), "w"), indent=1, sort_keys=True)
    print(len(pdb), "targets with an entry;", len(titles), "entries;", len(entities), "targets matched to a chain description")


if __name__ == "__main__":
    main()
