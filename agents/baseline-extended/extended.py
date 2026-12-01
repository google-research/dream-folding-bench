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
"""Writes the chain of the task text as one straight strand (backbone and CB) to model.pdb. Uses no model of any kind."""
import re
import sys

THREE = dict(A="ALA", R="ARG", N="ASN", D="ASP", C="CYS", Q="GLN", E="GLU", G="GLY", H="HIS", I="ILE", L="LEU", K="LYS", M="MET", F="PHE", P="PRO", S="SER",
             T="THR", W="TRP", Y="TYR", V="VAL")
if sys.argv[1:] == ["--version"]:
    print("baseline-extended 1.0")
    sys.exit(0)
prompt = sys.argv[1] if len(sys.argv) > 1 else sys.stdin.read()
lines = [x.strip() for x in prompt.split("\n")]
seq = max((x for x in lines if re.fullmatch(r"[A-Z]{10,}", x)), key=len, default="")
if not seq:
    sys.exit("no sequence found in the task text")
print(f"writing a straight chain of {len(seq)} residues to model.pdb", flush=True)
out, n = [], 0
for i, aa in enumerate(seq):
    x, y = 3.3 * i, (0.0 if i % 2 == 0 else 1.4)            # a zigzag along x, as in an extended strand
    atoms = [("N", x - 1.2, y + 0.4, 0.0, "N"), ("CA", x, y, 0.0, "C"), ("C", x + 1.2, y + 0.5, 0.0, "C"), ("O", x + 1.3, y + 1.7, 0.0, "O")]
    if aa != "G":
        atoms.append(("CB", x, y - 0.8, 1.3 if i % 2 == 0 else -1.3, "C"))
    for name, ax, ay, az, el in atoms:
        n += 1
        out.append("ATOM  %5d  %-3s %3s A%4d    %8.3f%8.3f%8.3f  1.00  0.00          %2s" % (n, name, THREE.get(aa, "UNK"), i + 1, ax, ay, az, el))
with open("model.pdb", "w") as f:
    f.write("\n".join(out) + "\nTER\nEND\n")
print("done", flush=True)
