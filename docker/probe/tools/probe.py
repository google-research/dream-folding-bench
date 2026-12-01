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
"""Probe of an image: what a session is given works inside its sandbox (docker/check_image.sh reads what this prints).

Started as an agent program in a session, with the task text as its argument. Uses no model of any kind. Every check
prints one line that begins with `PROBE`; the commands it runs and what they answer are printed too, for the trace.
"""
import gzip
import os
import re
import subprocess
import sys

THREE = dict(A="ALA", R="ARG", N="ASN", D="ASP", C="CYS", Q="GLN", E="GLU", G="GLY", H="HIS", I="ILE", L="LEU", K="LYS", M="MET", F="PHE", P="PRO", S="SER",
             T="THR", W="TRP", Y="TYR", V="VAL")
UBIQUITIN = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"       # a protein every database knows


def chain(seq, path):
    """A straight strand with backbone and CB (as agents/baseline-extended)."""
    out, n = [], 0
    for i, aa in enumerate(seq):
        x, y = 3.3 * i, (0.0 if i % 2 == 0 else 1.4)
        atoms = [("N", x - 1.2, y + 0.4, 0.0, "N"), ("CA", x, y, 0.0, "C"), ("C", x + 1.2, y + 0.5, 0.0, "C"), ("O", x + 1.3, y + 1.7, 0.0, "O")]
        if aa != "G":
            atoms.append(("CB", x, y - 0.8, 1.3 if i % 2 == 0 else -1.3, "C"))
        for name, ax, ay, az, el in atoms:
            n += 1
            out.append("ATOM  %5d  %-3s %3s A%4d    %8.3f%8.3f%8.3f  1.00  0.00          %2s" % (n, name, THREE.get(aa, "UNK"), i + 1, ax, ay, az, el))
    with open(path, "w") as f:
        f.write("\n".join(out) + "\nTER\nEND\n")


def run(cmd, seconds=300):
    """Run a command; print it and the end of what it said. -> (exit code or None, its output)."""
    print("$ " + " ".join(cmd), flush=True)
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=seconds, errors="replace")
    except (OSError, subprocess.TimeoutExpired) as ex:
        print(f"(could not run: {ex!r})", flush=True)
        return None, ""
    text = r.stdout + r.stderr
    print(text.rstrip()[-4000:], flush=True)
    return r.returncode, text


def say(what, ok, detail=""):
    print(f"PROBE {'ok  ' if ok else 'FAIL'} {what}" + (f": {detail}" if detail else ""), flush=True)


if sys.argv[1:] == ["--version"]:
    print("image probe 1.0")
    sys.exit(0)
prompt = sys.argv[1] if len(sys.argv) > 1 else ""
seq = max((x.strip() for x in prompt.split("\n") if re.fullmatch(r"[A-Z]{10,}", x.strip())), key=len, default="")

try:
    import matplotlib
    import numba
    import numpy
    import scipy
    say("python", True, f"{sys.version.split()[0]}, numpy {numpy.__version__}, scipy {scipy.__version__}, numba {numba.__version__}, matplotlib {matplotlib.__version__}")
except ImportError as ex:
    say("python", False, str(ex))

chain("A" * 12, "ala.pdb")                              # twelve alanines: every heavy atom is there, so the force field applies
if os.path.isdir("evaluate"):
    code, text = run(["evaluate/evaluate.py", "ala.pdb"])
    for name in ("geometry", "physics", "rosetta"):
        if os.path.exists(f"evaluate/{name}.py"):
            part = text.split(f"===== {name} =====")[-1].split("=====")[0] if f"===== {name} =====" in text else ""
            worked = {"geometry": "SUMMARY" in part, "physics": "AFTER A SHORT RELAXATION" in part, "rosetta": "ref2015" in part or "total" in part}[name]
            say(f"evaluator {name}", code == 0 and worked, "a report" if worked else (part.strip().split("\n")[0][:200] or "no report"))
code, text = run([sys.executable, "view/view.py", "ala.pdb", "--out", "ala.png"])
# In the published runs the viewer was a file one reads (`python3 view/view.py`), with no execute bit: the image holds it so.
program = os.path.isfile("view/view.py") and bool(os.stat("view/view.py").st_mode & 0o111)
say("viewer", code == 0 and os.path.exists("ala.png") and os.path.getsize("ala.png") > 1000 and not program,
    "a picture of %d bytes" % (os.path.getsize("ala.png") if os.path.exists("ala.png") else 0)
    + ("; BUT view.py can be run as a program here, which it could not in the published runs (docker/Dockerfile makes its mode)" if program else ""))
code, text = run(["time_left"])
say("time_left", code == 0 and "minutes left" in text, text.strip()[:80])

if os.path.exists("pdb/entries.tsv"):                   # open-book: the PDB as released before the target
    try:
        lines = open("pdb/entries.tsv").read().splitlines()
        head = open("pdb/README.txt").readline().strip()
        last = lines[-1].split("\t")
        n = len(gzip.open("pdb/" + last[2]).read())
        late = [x.split("\t")[0] for x in lines if x.split("\t")[1] >= head[-10:]]
        say("pdb view", not late, f"{head}; {len(lines)} entries; {last[0]} read ({n} bytes)" + (f"; {len(late)} ENTRIES OF THAT DAY OR LATER" if late else ""))
    except OSError as ex:
        say("pdb view", False, str(ex))
if os.path.isdir("seqdb"):                              # open-book and sequence-only: every file of every database can be read
    for d in sorted(os.listdir("seqdb")):
        names, unreadable = sorted(os.listdir("seqdb/" + d)), []
        for n in names:
            try:
                with open(f"seqdb/{d}/{n}", "rb") as f:
                    f.read(64)
            except OSError as ex:
                unreadable.append(f"{n} ({ex.strerror})")
        say(f"seqdb/{d}", not unreadable, f"{len(names)} files readable" if not unreadable else "CANNOT READ " + ", ".join(unreadable))
    with open("query.fasta", "w") as f:
        f.write(">query\n" + UBIQUITIN + "\n")
    dbs = sorted(f"seqdb/{d}/{n[:-len('_cs219.ffdata')]}" for d in os.listdir("seqdb") for n in os.listdir("seqdb/" + d) if n.endswith("_cs219.ffdata"))
    if dbs:                                             # one search of the smallest hhblits database
        db = min(dbs, key=lambda p: os.path.getsize(p + "_a3m.ffdata"))
        code, text = run(["hhblits", "-i", "query.fasta", "-d", db, "-n", "1", "-cpu", "2", "-oa3m", "query.a3m", "-o", "query.hhr", "-v", "1"], 2400)
        n = open("query.a3m").read().count(">") if os.path.exists("query.a3m") else 0
        say("hhblits", code == 0 and n > 1, f"{n} sequences in the alignment from {db}")
    else:
        code, text = run(["hhblits", "-h"])
        say("hhblits", "HHblits" in text, text.strip().split("\n")[0][:60])
    fasta = "pdb/pdb_seqres_nr.fasta" if os.path.exists("pdb/pdb_seqres_nr.fasta") else None
    if fasta:                                           # one search of the view's sequences
        code, text = run(["mmseqs", "easy-search", "query.fasta", fasta, "hits.m8", "mmtmp", "--threads", "2", "-v", "1"], 2400)
        n = sum(1 for _ in open("hits.m8")) if os.path.exists("hits.m8") else 0
        say("mmseqs", code == 0 and n > 0, f"{n} hits in {fasta}")
    else:
        code, text = run(["mmseqs", "version"])
        say("mmseqs", code == 0, text.strip()[:60])
else:
    code, text = run(["bash", "-c", "command -v hhblits mmseqs"])
    say("no search program in the closed-book setting", code != 0 and not text.strip(), text.strip()[:100])
if seq:
    chain(seq, "model.pdb")
print("done", flush=True)
