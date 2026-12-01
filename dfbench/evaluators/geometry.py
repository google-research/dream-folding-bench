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
"""Evaluator "geometry": is the model a well-formed protein chain? Pure geometry, no knowledge of any protein structure.

    geometry.py model.pdb

Reports: completeness (residues, heavy atoms of each residue type), the chain (peptide bonds, breaks), bond lengths and
angles of the backbone against their standard values, peptide planes (cis, twisted), handedness at CA (D-residues),
backbone torsions (positive phi outside glycine), atoms that overlap, and three plain measurements of the whole chain
(radius of gyration, longest dimension, how many neighbours apolar and polar residues have). It says what is malformed,
not whether the fold is right.
"""
import sys

import numpy as np
from scipy.spatial import cKDTree

HEAVY = dict(GLY=4, ALA=5, SER=6, CYS=6, VAL=7, THR=7, PRO=7, ILE=8, LEU=8, ASP=8, ASN=8, MET=8, GLU=9, GLN=9, LYS=9, HIS=10, PHE=11, ARG=11, TYR=12, TRP=14)
APOLAR = {"VAL", "ILE", "LEU", "MET", "PHE", "TRP", "CYS", "ALA", "TYR"}
IDEAL = {("N", "CA"): 1.458, ("CA", "C"): 1.525, ("C", "O"): 1.231}          # backbone bond lengths, A (standard geometry)
ANGLE = {("N", "CA", "C"): 111.0}


def read(path):
    """-> [(residue number, residue name, {atom name: xyz})] in file order, first conformation, heavy atoms only."""
    res, index = [], {}
    with open(path, errors="replace") as f:
        for line in f:
            if not line.startswith("ATOM") or line[16] not in " A":
                continue
            name, element = line[12:16].strip(), line[76:78].strip()
            if element == "H" or name[:1] == "H" or (name[:1].isdigit() and name[1:2] == "H"):
                continue
            try:
                key, xyz = (line[21], int(line[22:26]), line[26]), np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])
            except ValueError:
                continue
            if key not in index:
                index[key] = len(res)
                res.append((key[1], line[17:20].strip(), {}))
            res[index[key]][2].setdefault(name, xyz)
    return res


def dihedral(a, b, c, d):
    b0, b1, b2 = a - b, c - b, d - c
    b1 = b1 / (np.linalg.norm(b1) + 1e-9)
    v, w = b0 - np.dot(b0, b1) * b1, b2 - np.dot(b2, b1) * b1
    return float(np.degrees(np.arctan2(np.dot(np.cross(b1, v), w), np.dot(v, w))))


def angle(a, b, c):
    u, v = a - b, c - b
    return float(np.degrees(np.arccos(np.clip(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9), -1, 1))))


def spans(numbers, limit=12):
    """[3,4,5,9] -> '3-5, 9' (at most `limit` pieces)."""
    out, start, prev = [], None, None
    for n in sorted(set(numbers)):
        if start is None:
            start = prev = n
        elif n == prev + 1:
            prev = n
        else:
            out.append(f"{start}-{prev}" if prev > start else str(start))
            start = prev = n
    if start is not None:
        out.append(f"{start}-{prev}" if prev > start else str(start))
    return ", ".join(out[:limit]) + (f", ... ({len(out) - limit} more)" if len(out) > limit else "")


def main():
    res = read(sys.argv[1])
    if not res:
        sys.exit("no ATOM records of a protein chain in this file")
    n, problems = len(res), []
    print(f"{n} residues, numbered {res[0][0]} to {res[-1][0]}; {sum(len(r[2]) for r in res)} heavy atoms ({sum(len(r[2]) for r in res) / n:.2f} per residue)")

    # ---- completeness
    numbers = [r[0] for r in res]
    gaps = [(a, b) for a, b in zip(numbers, numbers[1:]) if b != a + 1]
    no_bb = [r[0] for r in res if not all(k in r[2] for k in ("N", "CA", "C", "O"))]
    lacking = [(r[0], r[1], HEAVY[r[1]] - len(r[2])) for r in res if r[1] in HEAVY and len(r[2]) < HEAVY[r[1]]]
    unknown = [r[0] for r in res if r[1] not in HEAVY]
    print("\nCOMPLETENESS")
    print(f"  numbering: {'consecutive' if not gaps else 'NOT consecutive after residue ' + ', '.join(str(a) for a, b in gaps[:10])}")
    print(f"  residues without a full backbone (N, CA, C, O): {len(no_bb)}" + (f" ({spans(no_bb)})" if no_bb else ""))
    print(f"  residues with fewer heavy atoms than their type has: {len(lacking)} of {n}" + (f" ({spans([x[0] for x in lacking])})" if lacking else ""))
    if len(lacking) > 0.5 * n:
        problems.append(f"{len(lacking)} of {n} residues lack side-chain atoms: the model is backbone only or nearly so")
    elif lacking:
        problems.append(f"{len(lacking)} residues lack heavy atoms ({spans([x[0] for x in lacking], 6)})")
    if unknown:
        print(f"  residues of a type this check does not know: {len(unknown)} ({spans(unknown)})")
    if gaps:
        problems.append("residue numbers are not consecutive")
    if no_bb:
        problems.append(f"{len(no_bb)} residues lack backbone atoms")

    # ---- the chain and the backbone
    full = [r for r in res if all(k in r[2] for k in ("N", "CA", "C"))]
    breaks, long_ca, cis, cis_pro, twisted, omegas = [], [], [], [], [], 0
    for a, b in zip(res, res[1:]):
        if not ("C" in a[2] and "N" in b[2] and "CA" in a[2] and "CA" in b[2]):
            continue
        d = float(np.linalg.norm(a[2]["C"] - b[2]["N"]))
        if not 1.20 <= d <= 1.46:
            breaks.append((a[0], d))
        w = dihedral(a[2]["CA"], a[2]["C"], b[2]["N"], b[2]["CA"])
        omegas += 1
        if abs(w) < 30:
            (cis_pro if b[1] == "PRO" else cis).append(b[0])
        elif abs(w) < 150:
            twisted.append(b[0])
        if float(np.linalg.norm(a[2]["CA"] - b[2]["CA"])) > 4.2:
            long_ca.append(a[0])
    bad_bond, bad_angle = [], []
    for r in res:
        for (x, y), ideal in IDEAL.items():
            if x in r[2] and y in r[2] and abs(float(np.linalg.norm(r[2][x] - r[2][y])) - ideal) > 0.08:
                bad_bond.append(r[0])
        if all(k in r[2] for k in ("N", "CA", "C")) and abs(angle(r[2]["N"], r[2]["CA"], r[2]["C"]) - 111.0) > 12:
            bad_angle.append(r[0])
    print("\nCHAIN AND BACKBONE")
    print(f"  peptide bonds C-N outside 1.20-1.46 A (a break or a squeezed bond): {len(breaks)} of {omegas}"
          + (" (after residue " + ", ".join(f"{a}: {d:.2f} A" for a, d in breaks[:8]) + (" ..." if len(breaks) > 8 else "") + ")" if breaks else ""))
    print(f"  backbone bonds more than 0.08 A from their standard length: residues {spans(bad_bond) or 'none'}")
    print(f"  angle N-CA-C more than 12 degrees from 111: residues {spans(bad_angle) or 'none'}")
    print(f"  peptide planes: cis before proline {len(cis_pro)}" + (f" ({spans(cis_pro)})" if cis_pro else "") + f"; cis before another residue {len(cis)}"
          + (f" ({spans(cis)})" if cis else "") + f"; twisted (30-150 degrees) {len(twisted)}" + (f" ({spans(twisted)})" if twisted else ""))
    if breaks:
        problems.append(f"{len(breaks)} peptide bonds are broken or squeezed (after residue {spans([a for a, d in breaks], 6)})")
    if twisted:
        problems.append(f"{len(twisted)} twisted peptide planes ({spans(twisted, 6)})")
    if len(cis) > max(1, 0.005 * n):
        problems.append(f"{len(cis)} cis peptides before a residue that is not proline (rare in proteins: about 3 in 10,000)")
    if len(set(bad_bond)) > 0.02 * n or len(bad_angle) > 0.02 * n:
        problems.append(f"backbone geometry off its standard values in {len(set(bad_bond) | set(bad_angle))} residues")

    # ---- handedness and torsions
    d_res, pos_phi, phis = [], [], 0
    for r in res:
        if r[1] != "GLY" and all(k in r[2] for k in ("N", "CA", "C", "CB")):
            if dihedral(r[2]["N"], r[2]["C"], r[2]["CA"], r[2]["CB"]) < 0:            # L: about +34 degrees (improper N, C, CA, CB)
                d_res.append(r[0])
    for a, b in zip(res, res[1:]):
        if "C" in a[2] and all(k in b[2] for k in ("N", "CA", "C")) and b[0] == a[0] + 1:
            phis += 1
            if b[1] != "GLY" and dihedral(a[2]["C"], b[2]["N"], b[2]["CA"], b[2]["C"]) > 0:
                pos_phi.append(b[0])
    print("\nHANDEDNESS AND TORSIONS")
    print(f"  residues with the side chain on the D side of CA: {len(d_res)}" + (f" ({spans(d_res)})" if d_res else ""))
    print(f"  residues other than glycine with positive phi: {len(pos_phi)} of {phis} ({100 * len(pos_phi) / max(1, phis):.1f} %; in proteins a few per cent)"
          + (f": {spans(pos_phi)}" if pos_phi else ""))
    if d_res:
        problems.append(f"{len(d_res)} residues have the wrong hand at CA (D-residues): {spans(d_res, 6)}" + ("; if most do, the whole model is a mirror image" if len(d_res) > 0.5 * n else ""))
    if len(pos_phi) > 0.12 * max(1, phis):
        problems.append(f"{100 * len(pos_phi) / phis:.0f} % of the non-glycine residues have positive phi (a few per cent is normal): elements may be built with the wrong hand")

    # ---- overlaps
    xyz, owner, names = [], [], []
    for k, r in enumerate(res):
        for name, p in r[2].items():
            xyz.append(p)
            owner.append(k)
            names.append(name)
    xyz, owner = np.array(xyz), np.array(owner)
    pairs = cKDTree(xyz).query_pairs(2.6, output_type="ndarray")
    clash = []
    for i, j in pairs:
        a, b = owner[i], owner[j]
        if a == b:
            continue
        if abs(a - b) == 1 and {names[i], names[j]} <= {"C", "N", "CA", "O", "CD"}:      # atoms joined through the peptide bond (and proline's ring)
            continue
        if {names[i], names[j]} == {"SG"}:                                                 # a disulfide
            continue
        d = float(np.linalg.norm(xyz[i] - xyz[j]))
        if d < 2.2 or (d < 2.6 and not (names[i][0] in "NO" and names[j][0] in "NO")):      # N/O pairs down to 2.6 A can be hydrogen bonds
            clash.append((d, res[a][0], names[i], res[b][0], names[j]))
    clash.sort()
    ca = np.array([r[2]["CA"] for r in res if "CA" in r[2]])
    ca_num = [r[0] for r in res if "CA" in r[2]]
    close_ca = [(ca_num[i], ca_num[j]) for i, j in cKDTree(ca).query_pairs(3.0) if abs(i - j) > 1] if len(ca) > 2 else []
    print("\nOVERLAPS")
    print(f"  pairs of heavy atoms of different residues that overlap (closer than 2.2 A; 2.6 A unless both are N or O): {len(clash)}"
          + f" ({1000 * len(clash) / max(1, len(xyz)):.1f} per 1000 atoms)")
    for d, a, x, b, y in clash[:8]:
        print(f"    {d:.2f} A  residue {a} {x}  -  residue {b} {y}")
    print(f"  pairs of CA atoms of residues not next to each other closer than 3.0 A: {len(close_ca)}" + (f" ({', '.join(f'{a}/{b}' for a, b in close_ca[:8])})" if close_ca else ""))
    if len(clash) > 0.005 * len(xyz):
        worst = {}
        for d, a, x, b, y in clash:
            worst[a] = worst.get(a, 0) + 1
            worst[b] = worst.get(b, 0) + 1
        problems.append(f"{len(clash)} overlapping atom pairs; most in residues {spans(sorted(worst, key=lambda k: -worst[k])[:12], 12)}")
    if close_ca:
        problems.append(f"{len(close_ca)} pairs of CA atoms pass through each other (closer than 3.0 A)")

    # ---- the whole chain: plain measurements, no judgement
    if len(ca) > 4:
        rg = float(np.sqrt(((ca - ca.mean(0)) ** 2).sum(1).mean()))
        cb = np.array([r[2].get("CB", r[2].get("CA")) for r in res if "CA" in r[2]])
        counts = np.array([len(x) - 1 for x in cKDTree(cb).query_ball_point(cb, 10.0)])
        kind = np.array([r[1] in APOLAR for r in res if "CA" in r[2]])
        print("\nTHE WHOLE CHAIN (measurements only)")
        print(f"  radius of gyration of the CA atoms {rg:.1f} A; longest distance between two CA atoms {float(np.max(np.linalg.norm(ca[:, None] - ca[None], axis=2))) if len(ca) < 3000 else float('nan'):.1f} A")
        print(f"  for comparison: a sphere of {len(ca)} residues packed as densely as protein interiors has a radius of gyration of about {0.77 * (len(ca) * 135.0 / (4.19)) ** (1 / 3.0):.1f} A")
        if kind.any() and (~kind).any():
            print(f"  residues within 10 A (CB atoms): apolar residues (A, V, I, L, M, F, W, Y, C) have {counts[kind].mean():.1f} on average, the others {counts[~kind].mean():.1f}"
                  f" (apolar residues are expected to be buried more)")
        lonely = [ca_num[i] for i in np.where(counts < 4)[0]]
        print(f"  residues with fewer than 4 residues within 10 A (they touch almost nothing): {len(lonely)}" + (f" ({spans(lonely)})" if lonely else ""))

    print("\nSUMMARY")
    if problems:
        for p in problems:
            print("  - " + p)
    else:
        print("  nothing malformed found. This says the chain is well formed, not that the fold is right.")


if __name__ == "__main__":
    main()
