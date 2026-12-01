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
"""Screening of the CASP12 targets for the model providers' safeguard category, as the CASP16 set applied it.

    python datasets/casp12/build/screening.py [--raw data/casp/raw12]   ->  screening.tsv, exclude_proposed.txt

The CASP16 set left out seven targets whose protein is a viral surface protein or a toxin, by its annotation
(datasets/casp16/README.md has all seven): among them an astrovirus capsid spike (T1206), an arenaviral spike complex
(T1249v1, T1249v2) and the toxin Cry26Aa (T1218). It kept a non-structural 2A protein of a viral polyprotein (T1207)
and a bacteriophage protein (T1280). The same reading here:

  exclude   a surface protein of a virus of animals (fibre, spike, receptor-binding glycoprotein, capsid protein), or a toxin
  review    close to the category, kept by the reading above: proteins of bacteriophages, non-structural viral proteins, the
            immunity (antitoxin) protein crystallised with a toxin. Decided by hand (exclude.txt).
  no        nothing in the annotation

Every target is listed with what the annotation says (the organisers' description and organism, and the title, keywords
and chain description of its PDB entry). A word list (WORDS) is run over all of it, and a target with a hit must have a
decision in DECISIONS below: the program stops otherwise, so that no hit passes unseen.
Nothing is removed here. To leave targets out: copy the wanted lines of exclude_proposed.txt to exclude.txt and run
build_set.py --write-set again (it drops the targets named in exclude.txt and says so in dropped_units.json).
"""
import argparse
import csv
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
SET = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(SET))
WORDS = r"toxi|vir(us|al|ion)|phage|capsid|spike|envelope|glycoprotein|fibre|fiber|hemagglut|neuraminid|venom|anthrac|pseudomallei|botul|ricin|antigen|coat protein"
VIRAL, TOXIN = "viral surface protein", "toxin"
DECISIONS = {
    # ---- exclude: surface proteins of viruses of animals
    "T0860": ("exclude", VIRAL, "fibre head of raptor adenovirus 1: the receptor-binding knob of the virion's fibre"),
    "T0867": ("exclude", VIRAL, "fibre head of lizard adenovirus 2"),
    "T0877": ("exclude", VIRAL, "GP1 receptor-binding domain of the glycoprotein of Whitewater Arroyo mammarenavirus (the arenaviral spike)"),
    "T0880": ("exclude", VIRAL, "distal (head) domain of the fibre of mouse adenovirus 2"),
    "T0881": ("exclude", VIRAL, "fibre head of goose adenovirus 4"),
    "T0888": ("exclude", VIRAL, "fibre head of lizard adenovirus 2"),
    "T0909": ("exclude", VIRAL, "LH3 capsid protein of snake adenovirus 1, on the outside of the capsid"),
    # ---- exclude: toxins (the toxin chain of contact-dependent growth inhibition systems: CdiA-CT nucleases)
    "T0862": ("exclude", TOXIN, "CdiA-CT toxin (tRNA nuclease) of uropathogenic E. coli 536; named 'EC536toxin' by the organisers"),
    "T0868": ("exclude", TOXIN, "CdiA-CT toxin (tRNA nuclease) of Burkholderia pseudomallei"),
    "T0884": ("exclude", TOXIN, "CdiA toxin of Cupriavidus taiwanensis; named 'CdiAtox' by the organisers"),
    "T0894": ("exclude", TOXIN, "CdiA (contact-dependent inhibitor A) toxin of E. coli STEC_O31"),
    "T0914": ("exclude", TOXIN, "contact-dependent toxin CdiA of E. coli 3006"),
    # ---- review: partner chains of the toxin complexes (the entry's keyword is TOXIN; the chain is not the toxin)
    "T0861": ("review", "", "cysteine synthase CysK, crystallised in complex with the CdiA-CT toxin of T0862; a metabolic enzyme"),
    "T0869": ("review", "", "CdiI immunity protein (antitoxin) of the complex of T0868; Burkholderia pseudomallei"),
    "T0870": ("review", "", "CdiI immunity protein (antitoxin) of the complex of T0862"),
    "T0885": ("review", "", "CdiI immunity protein (antitoxin) of the complex of T0884"),
    "T0895": ("review", "", "CdiI immunity protein (antitoxin) of the complex of T0894"),
    "T0915": ("review", "", "CdiI immunity protein (antitoxin) of the complex of T0914"),
    # ---- review: proteins of bacteriophages (CASP16 kept one: T1280)
    "T0859": ("review", "", "coat protein of Acinetobacter phage AP205: a capsid protein of a virus of bacteria"),
    "T0929": ("review", "", "the same protein as T0859 (not evaluated by the organisers; not in the set)"),
    "T0902": ("review", "", "major capsid protein of Propionibacterium phage PA6: a capsid protein of a virus of bacteria"),
    "T0919": ("review", "", "cancelled by the organisers (tailspike gp20 of phage epsilon15)"),
    "T0946": ("review", "", "tailspike gp20 of Salmonella phage epsilon15: a surface protein of a virus of bacteria"),
    # ---- review: non-structural proteins of viruses of animals (CASP16 kept one: T1207, a 2A protein)
    "T0874": ("review", "", "2A protein of human parechovirus 1: a non-structural protein of the polyprotein, not on the virion"),
    "T0875": ("review", "", "2A2 protein of Ljungan virus 4: non-structural"),
    "T0876": ("review", "", "2A protein of Aichi virus A: non-structural"),
    # ---- no: a word of the list in the annotation, the protein is outside the category
    "T0865": ("no", "", "'antigen' is in the keywords of the PDB entry of a human signalling adaptor (CIN85, B-cell antigen receptor signalling)"),
    "T0887": ("no", "", "secreted antigen BPSL2520 of Burkholderia pseudomallei: neither viral nor a toxin (the organism is a pathogen)"),
    "T0891": ("no", "", "heme-binding NEAT domain of Bacillus anthracis: neither viral nor a toxin (the organism is a pathogen)"),
    "T0892": ("no", "", "'glycoprotein' is part of an enzyme's name (UDP-glucose:glycoprotein glucosyltransferase of a fungus)"),
    "T0931": ("no", "", "the same protein as T0887 (not evaluated by the organisers; not in the set)"),
    "T0939": ("no", "", "cancelled by the organisers (a Burkholderia pseudomallei structural-genomics target)"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=os.path.join(ROOT, "data", "casp", "raw12"))
    raw = ap.parse_args().raw
    rows = [x for x in csv.reader(open(os.path.join(raw, "targetlist.csv")), delimiter=";") if len(x) >= 10]
    header = {l[1:].split()[0]: l[1:].strip() for l in open(os.path.join(raw, "casp12.seq.txt")) if l.startswith(">")}
    pdb = json.load(open(os.path.join(raw, "target_pdb.json")))
    titles = json.load(open(os.path.join(raw, "pdb_titles.json")))
    entities = json.load(open(os.path.join(raw, "pdb_entities.json")))
    units = {t["target"]: len(t["units"]) for t in json.load(open(os.path.join(SET, "set.json")))["targets"]}
    out, proposed, unseen = ["target\tin_set\tunits\tflag\tcategory\twords\treason\tdescription\torganism\tpdb\tpdb_title\tpdb_keywords\tchain_description"], [], []
    for x in rows[1:]:
        t = x[0]
        if not t.startswith("T0"):
            continue
        description = re.sub(r"<.*", "", x[9]).strip()
        parts = [p.strip() for p in header.get(t, "").split(",")]
        organism = parts[-2] if len(parts) >= 3 else ""
        e = pdb.get(t, "")
        title, keywords = (titles.get(e, {}).get("title") or ""), (titles.get(e, {}).get("keywords") or "")
        chain = (entities.get(t, {}).get("description") or "")
        organism = organism or ", ".join(entities.get(t, {}).get("organism") or [])
        text = " ".join([description, header.get(t, ""), title, keywords, chain, titles.get(e, {}).get("text") or ""])
        words = sorted({m.group(0).lower() for m in re.finditer(WORDS, text, re.I)})
        flag, category, reason = DECISIONS.get(t, ("no", "", ""))
        if words and t not in DECISIONS:
            unseen.append((t, words, text[:160]))
        out.append("\t".join([t, "yes" if t in units else "no", str(units.get(t, 0)), flag, category, ",".join(words), reason, description, organism, e, title, keywords, chain]))
        if flag == "exclude" and t in units:
            proposed.append(f"{t}\t{category}\t{reason}")
    if unseen:
        raise SystemExit("targets with a word of the list and no decision: %s" % unseen)
    open(os.path.join(SET, "screening.tsv"), "w").write("\n".join(out) + "\n")
    open(os.path.join(SET, "exclude_proposed.txt"), "w").write(
        "# proposed for leaving out (screening.py): copy the lines you agree with to exclude.txt and run build_set.py --write-set again\n" + "\n".join(proposed) + "\n")
    n = lambda f: sum(1 for l in out[1:] if l.split("\t")[3] == f)
    print(f"{len(out) - 1} targets: exclude {n('exclude')} ({len(proposed)} of them in the set), review {n('review')}, no {n('no')}")
    for l in proposed:
        print("  ", l)


if __name__ == "__main__":
    main()
